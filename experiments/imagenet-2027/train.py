"""Train one ImageNet classifier on one graphics card, and write down what it cost.

python train.py --recipe alexnet --epochs 90          the 2012 network with its 2012 recipe
python train.py --recipe modern --arch r18 --epochs 4 the 2027 recipe

Every run appends one line of JSON to results.jsonl: the settings, the clock, the arithmetic
(floating point operations), the energy and the accuracy.
"""
import argparse, json, math, os, queue, subprocess, threading, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.environ.get('IMAGENET_ROOT', '/content/imagenet')
OUT = os.environ.get('IMAGENET_OUT', '/content/out')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
DEV_N = 20_000          # training pictures kept aside to choose settings on; the real test set is not used for that


# ---------------------------------------------------------------- pictures

def find(path):
    """The copy in main memory that hold.py keeps, if there is one, else the file itself."""
    try:
        p = json.load(open(f'{ROOT}/held.json'))[path]
        return p if os.path.exists(p) else path
    except (OSError, KeyError):
        return path


class Store:
    """All pictures as two blocks of bytes, on the graphics card if they fit, else in main memory."""

    def __init__(self, folder, split, where):
        d = f'{ROOT}/{folder}/{split}'
        m = json.load(open(f'{d}/meta.json'))
        n, S = m['n'], m['size']
        self.n, self.S, self.where, self.kinds = n, S, where, m.get('kinds', 1000)
        self.Y = torch.from_numpy(np.memmap(find(f'{d}/Y.bin'), np.uint8, 'r+', shape=(n, 1, S, S)))
        self.C = torch.from_numpy(np.memmap(find(f'{d}/C.bin'), np.uint8, 'r+', shape=(n, 2, S // 2, S // 2)))
        self.label = torch.from_numpy(np.fromfile(f'{d}/label.bin', np.int16).astype(np.int64)).to(DEV)
        self.aspect = torch.from_numpy(np.fromfile(f'{d}/aspect.bin', np.float32)).to(DEV)
        if m['mode'] == 'centre':                               # already square, nothing was squeezed
            self.aspect.fill_(1)
        if where == 'gpu':
            self.Y, self.C = self._to_gpu(self.Y), self._to_gpu(self.C)

    def _to_gpu(self, t, step=20_000):
        g = torch.empty(t.shape, dtype=torch.uint8, device=DEV)
        for i in range(0, len(t), step):
            g[i:i + step] = t[i:i + step].to(DEV)
        return g

    def take(self, idx):
        """idx is on the card (gpu store) or in main memory (cpu store)."""
        if self.where == 'gpu':
            idx = idx.to(DEV)
            return self.Y[idx], self.C[idx], self.label[idx], self.aspect[idx]
        y, c = self.Y.index_select(0, idx), self.C.index_select(0, idx)
        if DEV == 'cuda':
            y, c = y.pin_memory(), c.pin_memory()
        i = idx.to(DEV, non_blocking=True)
        return y.to(DEV, non_blocking=True), c.to(DEV, non_blocking=True), self.label[i], self.aspect[i]

    def batches(self, order, bs, threads=6):
        """Batches in the given order. With a cpu store, helper threads stay a few batches ahead."""
        parts = [order[i:i + bs] for i in range(0, len(order), bs)]
        if self.where == 'gpu':
            for p in parts:
                yield self.take(p)
            return
        slots = [queue.Queue(1) for _ in parts]
        todo, room = iter(range(len(parts))), threading.Semaphore(threads * 2)
        lock = threading.Lock()

        def work():
            while True:
                room.acquire()
                with lock:
                    k = next(todo, None)
                if k is None:
                    room.release()
                    return
                slots[k].put(self.take(parts[k]))
        for _ in range(threads):
            threading.Thread(target=work, daemon=True).start()
        for s in slots:
            yield s.get()
            room.release()


class Jpegs:
    """For AlexNet: the JPEG files in main memory, unpacked on the card, and of each the middle 256 x 256 pixels."""
    S, kinds = 256, 1000

    def __init__(self, split):
        d = f'{ROOT}/jpeg/{split}'
        self.blob = torch.from_numpy(np.memmap(find(f'{d}/blob.bin'), np.uint8, 'r+'))
        self.start = np.fromfile(f'{d}/start.bin', np.int64)
        self.label = torch.from_numpy(np.fromfile(f'{d}/label.bin', np.int16).astype(np.int64)).to(DEV)
        self.n = len(self.label)
        self.own = threading.local()

    def take(self, idx):
        """The unpacker writes its pictures on a queue of its own, next to the one where the network computes. If both draw on the same
        memory, it can write over numbers that the network still needs. So each helper thread has its own memory, and waits before it frees any."""
        if DEV != 'cuda':
            return self.unpack(idx)
        if not hasattr(self.own, 'queue'):
            self.own.queue = torch.cuda.Stream()
        with torch.cuda.stream(self.own.queue):
            x, lab = self.unpack(idx, self.own.queue.synchronize)
        for v in (x, lab):
            v.record_stream(torch.cuda.default_stream())
        return x, lab

    def unpack(self, idx, wait=lambda: None):
        from torchvision.io import ImageReadMode, decode_jpeg
        rows = idx.tolist()
        ims = decode_jpeg([self.blob[self.start[i]:self.start[i + 1]] for i in rows], ImageReadMode.RGB, device=DEV)
        out = []
        for im in ims:
            h, w = im.shape[1:]
            if min(h, w) < 256:
                im = F.interpolate(im[None].float(), (max(h, 256), max(w, 256)), mode='bilinear', antialias=True)[0].round().byte()
                h, w = im.shape[1:]
            y, x = (h - 256) // 2, (w - 256) // 2
            out.append(im[:, y:y + 256, x:x + 256])
        x, lab = torch.stack(out), self.label[idx.to(DEV)]
        wait()                                                  # only now may the unpacked pictures be freed
        return x, lab

    def batches(self, order, bs, threads=2):
        big = bs * max(1, 1024 // bs)                           # unpack many at once, hand them out in small batches
        parts = [order[i:i + big] for i in range(0, len(order), big)]
        slots, room, todo, lock = [queue.Queue(1) for _ in parts], threading.Semaphore(4), iter(range(len(parts))), threading.Lock()

        def work():
            while True:
                room.acquire()
                with lock:
                    k = next(todo, None)
                if k is None:
                    room.release()
                    return
                slots[k].put(self.take(parts[k]))
        for _ in range(threads):
            threading.Thread(target=work, daemon=True).start()
        for s in slots:
            x, lab = s.get()
            room.release()
            for i in range(0, len(x), bs):
                yield x[i:i + bs], lab[i:i + bs]


def piece(x, x0, y0, flip, colour=None, res=224):
    """Cut res x res pixels out of every picture at (x0, y0), turn some around, take the mean colour away."""
    n, r = len(x), torch.arange(res, device=x.device)
    cols = x0[:, None] + torch.where(flip[:, None], res - 1 - r, r)
    rows = y0[:, None] + r
    who, ch = torch.arange(n, device=x.device)[:, None, None, None], torch.arange(3, device=x.device)[None, :, None, None]
    x = x[who, ch, rows[:, None, :, None], cols[:, None, None, :]].float() - _MEAN.to(x.device)[None, :, None, None]
    if colour is not None:
        x = x + colour[:, :, None, None]
    return x.contiguous(memory_format=torch.channels_last)


def alex_train_view(batch, g):
    x, lab = batch
    n, d = len(x), x.device
    alpha = torch.randn(n, 3, device=d, generator=g) * 0.1
    colour = (alpha * _VAL.to(d)) @ _EIG.to(d).T
    x0, y0 = torch.randint(0, 33, (2, n), device=d, generator=g)
    return piece(x, x0, y0, torch.rand(n, device=d, generator=g) < 0.5, colour), lab


# JPEG colours (Y, Cb, Cr) -> red, green, blue, and then the usual ImageNet scaling
_M = torch.tensor([[1, 0, 1.402], [1, -0.344136, -0.714136], [1, 1.772, 0]])
_MEAN = torch.tensor([123.675, 116.28, 103.53])
_STD = torch.tensor([58.395, 57.12, 57.375])
# how ImageNet colours vary together (principal components), for the 2012 colour jitter
_EIG = torch.tensor([[-0.5675, 0.7192, 0.4009], [-0.5808, -0.0045, -0.8140], [-0.5836, -0.6948, 0.4203]])
_VAL = torch.tensor([0.2175, 0.0188, 0.0045]).sqrt() * 255     # the numbers are variances, and the 2012 code uses their roots


def look(y, c, cx, cy, fw, fh, flip, res, src):
    """Cut a window out of every picture, turn it into res x res pixels, all on the card.

    cx, cy, fw, fh: middle and size of the window, as shares of the picture's width and height.
    """
    n, k = len(y), 2 if src * 0.72 > res else 1                 # look twice as finely if we shrink a lot
    r = res * k
    lin = (torch.arange(r, device=y.device) * 2 + 1) / r - 1    # pixel middles, from -1 to 1
    sign = torch.where(flip, -1.0, 1.0)
    gx = (2 * cx - 1)[:, None] + lin[None] * (fw * sign)[:, None]
    gy = (2 * cy - 1)[:, None] + lin[None] * fh[:, None]
    grid = torch.stack([gx[:, None, :].expand(n, r, r), gy[:, :, None].expand(n, r, r)], -1)
    y = F.grid_sample(y.float(), grid, 'bilinear', 'reflection', False)
    c = F.grid_sample(c.float(), grid, 'bilinear', 'reflection', False) - 128
    x = torch.cat([y, c], 1)
    if k > 1:
        x = F.avg_pool2d(x, k)
    M, mean, sd = _M.to(x.device), _MEAN.to(x.device), _STD.to(x.device)
    w = (M / sd[:, None])[:, :, None, None]
    x = F.conv2d(x, w, -mean / sd)
    return x.contiguous(memory_format=torch.channels_last)


def train_view(batch, res, src, a, g):
    if a.recipe == 'alexnet':
        return alex_train_view(batch, g)
    y, c, lab, asp = batch
    n = len(y)
    u = torch.rand(5, n, device=y.device, generator=g)
    flip = u[4] < 0.5
    area = a.min_area + (1 - a.min_area) * u[0]                 # a random window, 1/min_area to all of the picture
    ratio = torch.exp((u[1] * 2 - 1) * math.log(4 / 3))
    fw, fh = (area * ratio / asp).sqrt(), (area / ratio * asp).sqrt()
    s = torch.maximum(fw, fh).clamp(min=1)
    fw, fh = fw / s, fh / s
    return look(y, c, fw / 2 + u[2] * (1 - fw), fh / 2 + u[3] * (1 - fh), fw, fh, flip, res, src), lab


def test_view(batch, res, src, frac, flip, dx=0, dy=0):
    """The middle of the picture. For AlexNet, dx and dy (-1, 0, 1) move the window to the corners."""
    if len(batch) == 2:
        x, lab = batch
        full = lambda v: torch.full((len(x),), v, device=x.device)
        return piece(x, full(16 + 16 * dx), full(16 + 16 * dy), full(flip)), lab
    y, c, lab, asp = batch
    fw, fh = frac * (1 / asp).clamp(max=1), frac * asp.clamp(max=1)
    fl = torch.full((len(y),), flip, device=y.device)
    mid = torch.full_like(asp, 0.5)
    return look(y, c, mid, mid, fw, fh, fl, res, src), lab


# ---------------------------------------------------------------- the 2012 network

class Bright(nn.Module):
    """The brightness normalisation of the paper: each map is divided by what its five neighbours see at the same place.
    The same sums as nn.LocalResponseNorm(5, 1e-4, 0.75, 2), written so that the compiler can make one step of them."""

    def forward(self, x):
        s = F.pad(x.float().square(), (0, 0, 0, 0, 2, 2))
        near = s[:, :-4] + s[:, 1:-3] + s[:, 2:-2] + s[:, 3:-1] + s[:, 4:]
        r = torch.rsqrt(2 + 1e-4 / 5 * near)                    # the 2012 code also divides 1e-4 by 5
        return (x * r * r.sqrt()).to(x.dtype)                   # to the power of -0.75, but quicker


class Drop(nn.Dropout):
    """Dropout as in 2012: half of the outputs are 0 in training, and in the exam all of them count half."""

    def forward(self, x):
        return super().forward(x) * 0.5                         # PyTorch doubles the ones that it keeps in training


class AlexNet(nn.Module):
    """As in the paper, and with the numbers of the 2012 code (computerhistory/AlexNet-Source-Code). plan.md lists what differs.
    groups=2 is its split over two cards: each half sees only its own channels."""

    def __init__(self, classes=1000):
        super().__init__()
        pool = lambda: nn.MaxPool2d(3, 2)
        r = lambda: nn.ReLU(inplace=True)
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, 11, 4, 2), r(), Bright(), pool(),
            nn.Conv2d(96, 256, 5, 1, 2, groups=2), r(), Bright(), pool(),
            nn.Conv2d(256, 384, 3, 1, 1), r(),
            nn.Conv2d(384, 384, 3, 1, 1, groups=2), r(),
            nn.Conv2d(384, 256, 3, 1, 1, groups=2), r(), pool())
        self.head = nn.Sequential(
            nn.Linear(256 * 6 * 6, 4096), r(), Drop(0.5),
            nn.Linear(4096, 4096), r(), Drop(0.5),
            nn.Linear(4096, classes))
        layers = [m for m in self.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        for i, m in enumerate(layers, 1):
            nn.init.normal_(m.weight, 0, 0.03 if i in (3, 4, 5) else 0.01)
            nn.init.constant_(m.bias, 1.0 if i in (2, 4, 5, 6, 7) else 0.0)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


# ---------------------------------------------------------------- the 2027 network: a ResNet with a few repairs

def conv(i, o, k, s=1):
    return nn.Conv2d(i, o, k, s, k // 2, bias=False)


class Blur(nn.Module):
    """A small fixed blur, so that skipping every second pixel afterwards loses less."""

    def __init__(self, ch, s=1):
        super().__init__()
        f = torch.tensor([1., 2., 1.])
        self.register_buffer('f', (f[:, None] * f[None] / 16)[None, None].repeat(ch, 1, 1, 1), persistent=False)
        self.s = s

    def forward(self, x):
        return F.conv2d(x, self.f.to(x.dtype), stride=self.s, padding=1, groups=x.shape[1])


class Block(nn.Module):
    def __init__(self, i, o, s, deep, blur=False):
        super().__init__()
        w = o // 4 if deep else o
        r = lambda: nn.ReLU(inplace=True)
        if deep:
            f = [conv(i, w, 1), nn.BatchNorm2d(w), r(), conv(w, w, 3, s), nn.BatchNorm2d(w), r(), conv(w, o, 1), nn.BatchNorm2d(o)]
        else:
            f = [conv(i, o, 3, s), nn.BatchNorm2d(o), r(), conv(o, o, 3), nn.BatchNorm2d(o)]
        if blur and s > 1:
            f.insert(3 if deep else 0, Blur(w if deep else i))
        self.f = nn.Sequential(*f)
        nn.init.zeros_(self.f[-1].weight)                       # each block starts as "change nothing"
        short = []
        if s > 1:
            short.append(nn.AvgPool2d(2, 2, ceil_mode=True))
        if s > 1 or i != o:
            short += [conv(i, o, 1), nn.BatchNorm2d(o)]
        self.short = nn.Sequential(*short)

    def forward(self, x):
        return F.relu(self.short(x) + self.f(x), inplace=True)


class ResNet(nn.Module):
    PLANS = {'r10': ((1, 1, 1, 1), False), 'r18': ((2, 2, 2, 2), False), 'r34': ((3, 4, 6, 3), False),
             'r26': ((2, 2, 2, 2), True), 'r50': ((3, 4, 6, 3), True), 'r101': ((3, 4, 23, 3), True)}

    def __init__(self, arch, classes=1000, width=1.0, stem='deep', blur=False):
        super().__init__()
        plan, deep = self.PLANS[arch]
        ch = [int(round(c * width / 8)) * 8 for c in (64, 128, 256, 512)]
        r = lambda: nn.ReLU(inplace=True)
        s = ch[0]
        if stem == 'deep':
            stem = [conv(3, s // 2, 3, 2), nn.BatchNorm2d(s // 2), r(), conv(s // 2, s // 2, 3), nn.BatchNorm2d(s // 2), r(),
                    conv(s // 2, s, 3), nn.BatchNorm2d(s), r()]
        else:
            stem = [conv(3, s, 7, 2), nn.BatchNorm2d(s), r()]
        layers, i = [*stem, *([nn.MaxPool2d(2, 1), Blur(s, 2)] if blur else [nn.MaxPool2d(3, 2, 1)])], s
        for stage, (n, c) in enumerate(zip(plan, ch)):
            o = c * 4 if deep else c
            for b in range(n):
                layers.append(Block(i, o, 2 if stage and not b else 1, deep, blur))
                i = o
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(i, classes)
        nn.init.zeros_(self.head.bias)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        return self.head(self.body(x).mean((2, 3)))


# ---------------------------------------------------------------- Muon: every direction of a layer gets an equal push

def even_out(G, steps=5):
    """Newton-Schulz: push all singular values of each matrix in the stack towards 1."""
    X = G.to(torch.float32 if DEV == 'cpu' else torch.bfloat16)
    X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7).to(X.dtype)
    for _ in range(steps):
        A = X @ X.mT
        X = 3.4445 * X + (2.0315 * (A @ A) - 4.7750 * A) @ X
    return X.float()


class Muon:
    """For the 4-dimensional filters. Filters of one shape are handled together, which is much faster."""

    def __init__(self, params, momentum=0.6, keep_norm=True):
        self.groups, self.mom, self.keep = {}, momentum, keep_norm
        for p in params:
            self.groups.setdefault(tuple(p.shape), []).append(p)
        self.buf = {k: [torch.zeros_like(p) for p in v] for k, v in self.groups.items()}
        for ps in self.groups.values():
            for p in ps:
                p.data.mul_(len(p) ** 0.5 / p.data.norm())

    @torch.no_grad()
    def step(self, lr):
        for shape, ps in self.groups.items():
            bufs, gs = self.buf[shape], [p.grad for p in ps]
            torch._foreach_mul_(bufs, self.mom)
            torch._foreach_add_(bufs, gs)
            G = torch.stack(torch._foreach_add(gs, bufs, alpha=self.mom)).flatten(2)       # Nesterov
            wide = G.shape[1] <= G.shape[2]
            U = even_out(G if wide else G.mT)
            U = (U if wide else U.mT).reshape(len(ps), *shape)
            if self.keep:
                norms = torch._foreach_norm(ps)
                torch._foreach_mul_(ps, [shape[0] ** 0.5 / n for n in norms])
            torch._foreach_add_(ps, list(U.unbind(0)), alpha=-lr)


# ---------------------------------------------------------------- measuring

def flops_per_image(model, res):
    """Operations to train on one picture once: forward as PyTorch counts it, times 3 (the way back costs about two
    forwards). A multiplication and an addition are two operations."""
    from torch.utils.flop_counter import FlopCounterMode
    was = model.training
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(torch.randn(1, 3, res, res, device=next(model.parameters()).device))
    model.train(was)
    return 3 * fc.get_total_flops(), fc.get_total_flops()


class Power(threading.Thread):
    """Reads the card's power draw once a second, while the training clock runs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.watts, self.on, self.clock = [], True, False

    def run(self):
        while self.on:
            try:
                o = subprocess.run(['nvidia-smi', '--query-gpu=power.draw', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
                if self.clock:
                    self.watts.append(float(o.stdout.split()[0]))
            except Exception:
                pass
            time.sleep(1)


@torch.no_grad()
def evaluate(model, store, idx, res, frac=0.875, tta=True, ten=False, bs=1000, keep=None):
    """Share of pictures with the right answer first (top-1) and among the first five (top-5).
    keep: a file name for the five answers to every picture and how sure the network was of the first."""
    model.eval()
    kept = []
    hit1 = hit5 = 0
    views = [(0, 0, f) for f in (False, True)] if tta else [(0, 0, False)]
    if ten:
        views = [(x, y, f) for x, y in ((0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)) for f in (False, True)]
    for batch in store.batches(idx, bs):
        p = 0
        for dx, dy, fl in views:
            x, lab = test_view(batch, res, store.S, frac, fl, dx, dy)
            with torch.autocast(DEV, torch.bfloat16):
                p = p + model(x).float().softmax(1)
        sure, top = (p / len(views)).topk(5, 1)
        if keep:
            kept.append(torch.cat([top.float(), sure[:, :1], lab[:, None].float()], 1).cpu())
        ok = top == lab[:, None]
        hit1, hit5 = hit1 + ok[:, 0].sum(), hit5 + ok.any(1).sum()
    n = len(idx)
    if keep:
        np.save(f'{OUT}/{keep}.npy', torch.cat(kept).numpy().astype(np.float32))
    return round(hit1.item() / n * 100, 3), round(hit5.item() / n * 100, 3)


# ---------------------------------------------------------------- training

def plan_res(a, epochs):
    """Picture size for each epoch: small first, then larger (in steps of 16 pixels)."""
    if a.recipe == 'alexnet' or a.res0 == a.res1:
        return [a.res1] * epochs
    end = max(1, round(epochs * a.grow_until))
    out = []
    for e in range(epochs):
        t = min(1, e / max(1, end - 1)) if end > 1 else 1
        out.append(int(round((a.res0 + (a.res1 - a.res0) * t) / 16) * 16))
    return out


def main():
    p = argparse.ArgumentParser()
    A = p.add_argument
    A('--name', default='')
    A('--recipe', choices=['alexnet', 'modern'], default='modern')
    A('--arch', default='r18')
    A('--body', default='')                            # with --recipe alexnet: this ResNet instead of AlexNet
    A('--falling', type=int, default=0)                # with --recipe alexnet: the learning rate of 2027
    A('--width', type=float, default=1.0)
    A('--stem', default='deep')
    A('--blur', type=int, default=0)
    A('--muon_first', type=int, default=1)             # 0: leave the very first filters to SGD
    A('--epochs', type=int, default=4)
    A('--bs', type=int, default=1024)
    A('--res0', type=int, default=112)
    A('--res1', type=int, default=128)
    A('--grow_until', type=float, default=0.8)
    A('--eval_res', type=int, default=0)
    A('--opt', choices=['muon', 'sgd'], default='muon')
    A('--lr', type=float, default=0.0)                 # for the filters with Muon, for everything with SGD
    A('--lr_rest', type=float, default=1.0)            # for the last layer and the norms, with Muon
    A('--wd', type=float, default=5e-5)
    A('--mom', type=float, default=0.6)
    A('--warm', type=float, default=0.15)              # share of the run spent speeding up
    A('--smooth', type=float, default=0.1)
    A('--min_area', type=float, default=0.35)
    A('--ema', type=float, default=0.0)
    A('--store', default='squash192')
    A('--where', default='gpu')
    A('--val_store', default='squash256')
    A('--seed', type=int, default=0)
    A('--final', action='store_true')                  # train on everything and use the real test set
    A('--compile', type=int, default=1)
    A('--save', default='')
    A('--max_steps', type=int, default=0)              # only to time the code
    A('--eval_every', type=int, default=1)
    a = p.parse_args()
    if a.recipe == 'alexnet':
        a.opt, a.res0, a.res1, a.store, a.val_store, a.eval_res, a.ema = 'sgd', 224, 224, 'jpeg', 'jpeg', 224, 0.0
        if a.body:                                     # a step between the two recipes: the pictures of 2012 with another network
            a.arch, a.falling = a.body, 1
        else:
            a.arch, a.bs, a.wd, a.mom, a.smooth, a.lr = 'alexnet', 128, 5e-4, 0.9, 0.0, a.lr or 0.01
    a.lr = a.lr or (0.2 if a.opt == 'muon' else 2.0 * a.bs / 1024)
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    alex, old_net = a.recipe == 'alexnet', a.arch == 'alexnet'      # the pictures of 2012, the network of 2012

    t_load = time.time()
    train = Jpegs('train') if alex else Store(a.store, 'train', a.where)
    shuffled = torch.from_numpy(np.random.default_rng(2027).permutation(train.n))
    dev_n = min(DEV_N, train.n // 8)
    pool, dev = (shuffled, None) if a.final else (shuffled[dev_n:], shuffled[:dev_n])
    val = None if not a.final else Jpegs('val') if alex else Store(a.val_store, 'val', 'gpu' if DEV == 'cuda' else 'cpu')
    t_load = time.time() - t_load

    model = (AlexNet() if old_net else ResNet(a.arch, train.kinds, a.width, a.stem, bool(a.blur))).to(DEV, memory_format=torch.channels_last)
    n_params = sum(q.numel() for q in model.parameters())
    sizes = plan_res(a, a.epochs)
    cost = {r: flops_per_image(model, r) for r in sorted(set(sizes))}
    eval_res = a.eval_res or int(round(max(sizes) * 1.25 / 32) * 32)

    filters = [q for q in model.parameters() if q.ndim == 4][0 if a.muon_first else 1:] if a.opt == 'muon' else []
    fid = {id(q) for q in filters}
    rest = [q for q in model.parameters() if id(q) not in fid]
    decay, plain = [q for q in rest if q.ndim > 1], [q for q in rest if q.ndim <= 1]
    sgd = torch.optim.SGD([{'params': decay, 'weight_decay': a.wd, 'times': 1}, {'params': plain, 'weight_decay': 0, 'times': 2 if old_net else 1}],
                          lr=0.1, momentum=0.9, nesterov=not old_net, fused=DEV == 'cuda')
    muon = Muon(filters, a.mom) if filters else None

    avg = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()} if a.ema else None
    live = [v for k, v in model.state_dict().items() if v.is_floating_point()]

    def forward_loss(x, y):
        with torch.autocast(DEV, torch.bfloat16):
            out = model(x)
        return F.cross_entropy(out.float(), y, label_smoothing=a.smooth)
    step_fn = torch.compile(forward_loss, dynamic=False) if a.compile and DEV == 'cuda' else forward_loss

    bs = a.bs
    per_epoch = len(pool) // bs
    total = per_epoch * a.epochs
    g = torch.Generator(device=DEV).manual_seed(a.seed + 1)

    def lr_at(t):                                               # t runs from 0 to 1 over the whole training
        if alex and not a.falling:                              # divided by 10 three times, where the 2012 notes say
            return a.lr * 0.1 ** sum(t >= q for q in (25 / 91, 51 / 91, 79 / 91))
        return a.lr * (t / a.warm if t < a.warm else (1 - t) / (1 - a.warm))

    # get the compiler's work done before the clock starts (reported on its own)
    t_comp = time.time()
    keep = {k: v.clone() for k, v in model.state_dict().items()}
    for r in sorted(set(sizes)):
        b = train.take(pool[:bs])
        for _ in range(3):
            x, y = train_view(b, r, train.S, a, g)
            step_fn(x, y).backward()
        model.zero_grad(set_to_none=True)
    model.load_state_dict(keep)
    if DEV == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t_comp = time.time() - t_comp

    log, step, clock, work = [], 0, 0.0, 0.0
    if old_net and a.save:
        np.save(f'{OUT}/{a.save}-filters-00.npy', model.features[0].weight.detach().float().cpu().numpy().astype(np.float16))
    power = Power(); power.start()
    losses = []
    for e in range(a.epochs):
        t0, power.clock = time.time(), True
        model.train()
        order = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(a.seed * 1000 + e))][:per_epoch * bs]
        if a.where == 'gpu' and not alex:
            order = order.to(DEV)
        run = torch.zeros((), device=DEV)
        for batch in train.batches(order, bs):
            t = step / total
            lr = lr_at(t)
            x, y = train_view(batch, sizes[e], train.S, a, g)
            loss = step_fn(x, y)
            loss.backward()
            for grp in sgd.param_groups:
                grp['lr'] = grp['times'] * (lr if a.opt == 'sgd' else a.lr_rest * lr / a.lr)
            if old_net and not a.falling:                       # in 2012 only the weights got smaller steps, the biases didn't
                sgd.param_groups[1]['lr'] = 2 * a.lr
            if muon:
                muon.step(lr)
            sgd.step()
            model.zero_grad(set_to_none=True)
            run += loss.detach()
            step += 1
            if avg and step % 5 == 0:
                d = min(a.ema ** 5, step / (step + 50))         # a running average of the weights
                torch._foreach_lerp_(list(avg.values()), [v.float() for v in live], 1 - d)
            if a.max_steps and step >= a.max_steps:
                break
        seen = (step - e * per_epoch) * bs
        loss = run.item() / max(1, step - e * per_epoch)         # waits for the card to finish
        dt, power.clock = time.time() - t0, False
        clock += dt
        work += seen * cost[sizes[e]][0]
        rec = {'epoch': e + 1, 'res': sizes[e], 'loss': round(loss, 4), 'seconds': round(dt, 2), 'img_s': round(seen / dt), 'clock': round(clock, 1), 'flop': work}
        if dev is not None and ((e + 1) % a.eval_every == 0 or e + 1 == a.epochs):
            rec['dev'] = evaluate(model, train, dev, eval_res, 0.875, not alex)
        if val is not None and alex and (e + 1) % a.eval_every == 0:
            rec['val_centre'] = evaluate(model, val, torch.arange(val.n), 224, 0.875, False)
        if old_net and a.save:                                     # the 96 first filters, to see them grow
            np.save(f'{OUT}/{a.save}-filters-{e + 1:02d}.npy', model.features[0].weight.detach().float().cpu().numpy().astype(np.float16))
        log.append(rec)
        print(json.dumps(rec), flush=True)
        losses.append(loss)
        if not math.isfinite(loss) or (a.max_steps and step >= a.max_steps):
            break
    power.on = False

    res = {'name': a.name, 'args': vars(a), 'params': n_params, 'gpu': torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu',
           'torch': torch.__version__, 'train_images': len(pool), 'steps': step, 'load_s': round(t_load, 1), 'compile_s': round(t_comp, 1),
           'train_s': round(clock, 1), 'flop': work, 'flop_per_image': {str(k): v for k, v in cost.items()},
           'watts': round(float(np.mean(power.watts)), 1) if power.watts else None, 'eval_res': eval_res, 'log': log,
           'peak_gb': round(torch.cuda.max_memory_allocated() / 1e9, 1) if DEV == 'cuda' else None, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    score = {}
    if not a.max_steps:
        target, idx = (val, torch.arange(val.n)) if a.final else (train, dev)
        tag = 'val' if a.final else 'dev'

        def report(kind):
            if alex:
                score[f'{tag}_centre{kind}'] = evaluate(model, target, idx, 224, 0.875, False)
                score[f'{tag}_flip{kind}'] = evaluate(model, target, idx, 224, 0.875, True)
                score[f'{tag}_ten{kind}'] = evaluate(model, target, idx, 224, 0.875, False, ten=True, keep=a.save and a.save + '-answers')
            else:
                score[f'{tag}_centre{kind}'] = evaluate(model, target, idx, eval_res, 0.875, False)
                score[f'{tag}_flip{kind}'] = evaluate(model, target, idx, eval_res, 0.875, True, keep=a.save and a.save + '-answers' + kind)
                if not a.final:
                    for r in (max(32, eval_res - 32), eval_res + 32):
                        score[f'{tag}_flip{kind}_r{r}'] = evaluate(model, target, idx, r, 0.875, True)
        report('')
        if avg:
            sd = model.state_dict()
            sd.update({k: v.to(sd[k].dtype) for k, v in avg.items()})
            model.load_state_dict(sd)
            report('_ema')
    res['score'] = score
    print(json.dumps({k: v for k, v in res.items() if k != 'log'}), flush=True)
    with open(f'{OUT}/results.jsonl', 'a') as f:
        f.write(json.dumps(res) + '\n')
    if a.save:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, f'{OUT}/{a.save}.pt')


if __name__ == '__main__':
    main()
