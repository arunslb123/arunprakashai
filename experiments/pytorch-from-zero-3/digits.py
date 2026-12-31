"""Handwritten digits: the data, the networks and the measurements of parts 1 and 2."""
import json
import time

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.datasets import MNIST

from shared import CACHE, HERE, MNIST_HOME, save, step_on, weights_of


def load(train):
    data = MNIST(MNIST_HOME, train=train, download=True)
    return data.data.float().div(255).unsqueeze(1), data.targets


def plain(hidden=26):
    return nn.Sequential(nn.Flatten(), nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, 10))


def cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10))


def cnn_mean():
    """Global average pooling: one number for each map. 131 maps, so that it has as many weights as cnn()."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 131, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(131, 10))


def cnn_mean3():
    """The same with a third layer, which sees more of the picture at once."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 52, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(52, 10))


MODELS = dict(plain=plain, plain32=lambda: plain(32), cnn=cnn, cnn_mean=cnn_mean, cnn_mean3=cnn_mean3)


def move(x, right, down):
    """Moves each picture by its own number of pixels. Empty places are filled with 0."""
    n, _, high, wide = x.shape
    rim = 28
    big = F.pad(x, (rim, rim, rim, rim))
    rows = torch.arange(high)[None, :] + rim - down[:, None]
    columns = torch.arange(wide)[None, :] + rim - right[:, None]
    return big[torch.arange(n)[:, None, None], 0, rows[:, :, None], columns[:, None, :]].unsqueeze(1)


def moved_right(x, pixels):
    return F.pad(x, (pixels, 0, 0, 0))[..., :28]


def fit(model, x, y, seed, epochs=5, moves=0, lr=0.001, batch=64):
    g = torch.Generator().manual_seed(1000 + seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        total = 0
        for rows in torch.randperm(len(x), generator=g).split(batch):
            pictures = x[rows]
            if moves:
                right, down = torch.randint(-moves, moves + 1, (2, len(rows)), generator=g)
                pictures = move(pictures, right, down)
            total += step_on(model, optimizer, pictures, y[rows]) * len(rows)
    return total / len(x)


def wrong(model, x, y):
    model.eval()
    with torch.inference_mode():
        return sum((model(a).argmax(1) != b).sum().item() for a, b in zip(x.split(1000), y.split(1000)))


ORDER = torch.randperm(784, generator=torch.Generator().manual_seed(1))


def shuffled(x): return x.flatten(1)[:, ORDER].view(x.shape)


STEPS = (0, 2, 4, 6, 8)


def pictures(name, how="normal", seeds=3, epochs=5, lr=0.001, tag=""):
    """One kind of network, trained in one way: normal, moved (each digit moved at random by up to 8 pixels) or shuffled."""
    x, y = load(True)
    x_test, y_test = load(False)
    if how == "shuffled": x, x_test = shuffled(x), shuffled(x_test)
    out = {k: [] for k in STEPS}
    losses = []
    for seed in range(seeds):
        start = time.time()
        torch.manual_seed(seed)
        model = MODELS[name]()
        losses.append(fit(model, x, y, seed, epochs, moves=8 if how == "moved" else 0, lr=lr))
        for k in STEPS if how != "shuffled" else (0,):
            out[k].append(wrong(model, moved_right(x_test, k), y_test))
        torch.save(model.state_dict(), CACHE / f"{name}-{how}{tag.replace('/', '-')}-{seed}.pt")
        print(name, how, lr, seed, {k: v[-1] for k, v in out.items() if v}, round(time.time() - start), "s", flush=True)
    save(f"digits/{name}/{how}{tag}", "test digits wrong, of 10,000, by how many pixels they were moved to the right", 10000,
         {k: v for k, v in out.items() if v}, seeds=seeds, epochs=epochs, batch=64, optimizer=f"Adam, {lr}",
         weights=weights_of(model), training_digits=60000, last_epoch_loss=[round(v, 4) for v in losses])


RATES = (0.001, 0.003, 0.01)


def rates(name, how="normal", epochs=5):
    """Which learning rate suits a network? The same three for all, one start. Learned from the first 50,000 training
    digits, judged on the last 10,000 (for "moved": each moved at random). The test digits play no part."""
    x, y = load(True)
    judge, tries = x[50000:], {}
    if how == "moved":
        g = torch.Generator().manual_seed(7)
        judge = move(judge, *torch.randint(-8, 9, (2, len(judge)), generator=g))
    for lr in RATES:
        torch.manual_seed(100)
        model = MODELS[name]()
        fit(model, x[:50000], y[:50000], 100, epochs, moves=8 if how == "moved" else 0, lr=lr)
        tries[lr] = [wrong(model, judge, y[50000:])]
        print("rates", name, how, lr, tries[lr], flush=True)
    save(f"digits/rates/{name}/{how}", "digits for choosing wrong, of 10,000, by learning rate", 10000, tries, seeds=1,
         best=min(tries, key=tries.get), weights=weights_of(model), epochs=epochs, training_digits=50000)


def best_rate(name, how="normal", lr=None):
    """The same as pictures, with the learning rate that rates() found for this network. Or another one: cnn_mean3 is as good
    with 0.003 as with 0.01 in rates(), but with 0.01 start 0 breaks down (it says one digit for everything), so its row was
    made with 0.003."""
    lr = float(lr or json.loads((HERE / "results.json").read_text())[f"digits/rates/{name}/{how}"]["best"])
    pictures(name, how, lr=lr, tag="/best_rate")


def ink_lost():
    """How much of the digits falls off the picture when they are moved."""
    x, _ = load(False)
    save("digits/ink_lost", "share of the ink (sum of the grey values) that leaves the picture, in percent", 10000,
         {k: [100 * (1 - moved_right(x, k).sum().item() / x.sum().item())] for k in STEPS}, seeds=1)


def filters(seeds=3):
    """Does the network find our hand-made filter by itself? 1: a filter has the same direction as ours, -1: the opposite (after taking away its mean)."""
    edge = torch.tensor([1, 1, 1, 0, 0, 0, -1, -1, -1.])
    def alike(model):
        flat = model[0].weight.detach().flatten(1)
        return F.cosine_similarity(flat - flat.mean(1, keepdim=True), edge[None])
    out = {k: [] for k in ("most alike of 16, after training", "the same filter, before training", "most opposite of 16, after training", "that filter, before training")}
    for seed in range(seeds):
        torch.manual_seed(seed)
        model = cnn()
        before = alike(model)
        model.load_state_dict(torch.load(CACHE / f"cnn-normal-{seed}.pt", weights_only=True))
        after = alike(model)
        for name, earlier, i in zip(list(out)[::2], list(out)[1::2], (after.argmax(), after.argmin())):
            out[name].append(after[i].item())
            out[earlier].append(before[i].item())
    generator = torch.Generator().manual_seed(9)
    chance = torch.stack([F.cosine_similarity((r := torch.rand(16, 9, generator=generator)) - r.mean(1, keepdim=True), edge[None]).max() for _ in range(5000)])
    save("digits/filters", "how alike a filter of the first layer is to 1 1 1 / 0 0 0 / -1 -1 -1", 16, out, seeds=seeds,
         best_of_16_random_filters=dict(mean=round(chance.mean().item(), 2), share_of_draws_with_093_or_more=(chance >= 0.93).float().mean().item()))
