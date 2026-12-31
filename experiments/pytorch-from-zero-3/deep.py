"""Deeper got worse: the same narrow network with 8 to 44 layers, with and without shortcuts."""
import json
import time

import torch
import torch.nn.functional as F
from torch import nn

from digits import load, wrong
from shared import CACHE, HERE, save, weights_of, write_json


def layer(norm=True):
    parts = [nn.BatchNorm2d(16)] if norm else []
    return nn.Sequential(*parts, nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1))


class Block(nn.Module):
    def __init__(self, norm=True):
        super().__init__()
        self.layers = nn.Sequential(layer(norm), layer(norm))

    def forward(self, x):
        return x + self.layers(x)


def network(depth, shortcuts, norm=True):
    """depth counts the layers with weights: one at the start, depth - 2 in the middle, one at the end."""
    middle = [Block(norm) for _ in range((depth - 2) // 2)] if shortcuts else [layer(norm) for _ in range(depth - 2)]
    return nn.Sequential(nn.Conv2d(1, 16, 4, stride=4), *middle, nn.ReLU(), nn.Flatten(), nn.Linear(16 * 7 * 7, 10))


def blame(model, x, y):
    """The mean size of the slopes of each layer's weights, from the first layer to the last, before any training."""
    model.zero_grad()
    F.cross_entropy(model(x), y).backward()
    sizes = [m.weight.grad.abs().mean().item() for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.zero_grad()
    return sizes


def train(depth, shortcuts, norm, seed, data, epochs=1, lr=0.001, prepare=lambda model: model, watch=None):
    """watch(model): called after every epoch, with the model ready for use."""
    x, y, x_test, y_test = data
    torch.manual_seed(seed)
    model = prepare(network(depth, shortcuts, norm))
    sizes = blame(network_copy(model, depth, shortcuts, norm), x[:256], y[:256])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(1000 + seed)
    losses = []
    for epoch in range(epochs):
        for rows in torch.randperm(len(x), generator=g).split(64):
            loss = F.cross_entropy(model(x[rows]), y[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if watch:
            watch(model.eval())
            model.train()
    model.eval()
    with torch.inference_mode():
        end = F.cross_entropy(torch.cat([model(a) for a in x[:10000].split(1000)]), y[:10000]).item()
    curve = [sum(losses[i:i + 25]) / len(losses[i:i + 25]) for i in range(0, len(losses), 25)]
    return dict(train_loss=end, train_wrong=wrong(model, x[:10000], y[:10000]), test_wrong=wrong(model, x_test, y_test),
                blame_first=sizes[0], sizes=sizes, curve=curve, weights=weights_of(model))


def network_copy(model, depth, shortcuts, norm):
    copy = network(depth, shortcuts, norm)
    copy.load_state_dict(model.state_dict())
    return copy


def for_relu(model):
    """Start values made for ReLU (He and others, 2015). PyTorch's own are smaller: each layer with a ReLU passes on about
    1 / sqrt(6) = 0.41 of the size, in both directions, and 0.41 times itself 36 times is 1e-14."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return model


def start_values():
    """Without batch norm: is it the depth that lets the blame fade, or how the weights start? Same steps and digits as depth."""
    data = (*load(True), *load(False))
    x, y, x_test, y_test = data
    size, loss, bad = {}, {}, {}
    for layers in DEPTHS:
        for shortcuts in (False, True):
            name = f"{layers} {'with' if shortcuts else 'without'}"
            size[name] = []
            for seed in range(SEEDS):
                torch.manual_seed(seed)
                size[name].append(torch.tensor(blame(for_relu(network(layers, shortcuts, False)), x[:256], y[:256])[0]).log10().item())
        runs = [train(layers, False, False, seed, data, prepare=for_relu) for seed in range(SEEDS)]
        loss[f"{layers} without"], bad[f"{layers} without"] = [r["train_loss"] for r in runs], [r["test_wrong"] for r in runs]
        print("start values", layers, loss[f"{layers} without"], bad[f"{layers} without"], flush=True)
    more = dict(seeds=SEEDS, steps=938, batch=64, optimizer="Adam, 0.001", width=16, batch_norm=False, start="kaiming_normal_, nonlinearity relu, bias 0")
    save("deep/no_norm_relu_start/blame_first_log10", "power of ten of the mean size of a slope in the first layer, before training", 256, size, **more)
    save("deep/no_norm_relu_start/train_loss", "loss on training digits after 938 steps (guessing: 2.30)", 10000, loss, **more)
    save("deep/no_norm_relu_start/test_wrong", "test digits wrong, of 10,000", 10000, bad, **more)


KEYS = ("train_loss", "train_wrong", "test_wrong", "blame_first")
DEPTHS, SEEDS = (8, 20, 32, 44), 3


def runs_of(layers, shortcuts, norm, data=None):
    """Three runs of one network, from the cache when they are there."""
    file = CACHE / f"deep-{'norm' if norm else 'no_norm'}-{layers}-{'with' if shortcuts else 'without'}.json"
    if not file.exists():
        start = time.time()
        data = data or (*load(True), *load(False))
        runs = [train(layers, shortcuts, norm, seed, data) for seed in range(SEEDS)]
        file.write_text(json.dumps(runs))
        print(file.stem, {k: [float(f"{r[k]:.3g}") for r in runs] for k in KEYS}, round(time.time() - start), "s", flush=True)
    return json.loads(file.read_text())


def depth(norm="norm", *only):
    """All depths with and without shortcuts. depth norm 44: trains one depth only, into the cache."""
    norm = norm == "norm"
    if only:
        for layers in only:
            for shortcuts in (False, True): runs_of(layers, shortcuts, norm)
        return
    out, pictures = {k: {} for k in KEYS}, {}
    for layers in DEPTHS:
        for shortcuts in (False, True):
            name = f"{layers} {'with' if shortcuts else 'without'}"
            runs = runs_of(layers, shortcuts, norm)
            for k in KEYS: out[k][name] = [r[k] for r in runs]
            pictures[name] = dict(curve=[round(sum(v) / SEEDS, 4) for v in zip(*(r["curve"] for r in runs))],
                                  blame=[float(f"{sum(v) / SEEDS:.3g}") for v in zip(*(r["sizes"] for r in runs))], weights=runs[0]["weights"])
    how = "norm" if norm else "no_norm"
    more = dict(seeds=SEEDS, steps=938, batch=64, optimizer="Adam, 0.001", width=16, batch_norm=norm,
                weights={k: v["weights"] for k, v in pictures.items()})
    save(f"deep/{how}/train_loss", "loss on training digits after 938 steps (guessing: 2.30)", 10000, out["train_loss"], **more)
    save(f"deep/{how}/train_wrong", "training digits wrong, of 10,000", 10000, out["train_wrong"], **more)
    save(f"deep/{how}/test_wrong", "test digits wrong, of 10,000", 10000, out["test_wrong"], **more)
    logs = {k: [torch.tensor(v).log10().item() for v in vs] for k, vs in out["blame_first"].items()}
    save(f"deep/{how}/blame_first_log10", "power of ten of the mean size of a slope in the first layer, before training", 256, logs, **more)
    write_json(HERE / "figures" / f"deep-{how}.json", dict(what="mean of 3 seeds. curve: training loss, mean of each 25 steps. blame: mean size of a slope, layer by layer from first to last, before training", runs=pictures))


def depth_check():
    """Is it the learning rate, or the short training? One seed, 32 layers."""
    data = (*load(True), *load(False))
    out = {}
    for shortcuts in (False, True):
        for lr in (0.0003, 0.001, 0.003):
            r = train(32, shortcuts, True, 0, data, lr=lr)
            out[f"{'with' if shortcuts else 'without'}, rate {lr}"] = [r["train_loss"]]
            print(shortcuts, lr, r["train_loss"], r["test_wrong"], flush=True)
        r = train(32, shortcuts, True, 0, data, epochs=4)
        out[f"{'with' if shortcuts else 'without'}, rate 0.001, 4 epochs"] = [r["train_loss"]]
        print(shortcuts, "4 epochs", r["train_loss"], r["test_wrong"], flush=True)
    save("deep/check", "loss on training digits, 32 layers with batch norm, other learning rates and longer training", 10000, out, seeds=1)


LONGER = ((8, False), (44, False), (44, True))


def longer(layers=None, how=None, seed=None, epochs=6):
    """Does longer training close the gap? The same networks, digits and starts as depth norm, and the counts after each of
    six epochs. depth_longer 44 without 0: trains one start only, into the cache."""
    def one(layers, shortcuts, seed):
        file = CACHE / f"deep-longer-{layers}-{'with' if shortcuts else 'without'}-{seed}.json"
        if not file.exists():
            data, start = (*load(True), *load(False)), time.time()
            x, y, x_test, y_test = data
            counts = dict(train_wrong=[], test_wrong=[])
            def watch(model):
                counts["train_wrong"].append(wrong(model, x[:10000], y[:10000]))
                counts["test_wrong"].append(wrong(model, x_test, y_test))
                print(file.stem, "epoch", len(counts["test_wrong"]), counts["train_wrong"][-1], counts["test_wrong"][-1], round(time.time() - start), "s", flush=True)
            train(layers, shortcuts, True, seed, data, epochs=epochs, watch=watch)
            file.write_text(json.dumps(counts))
        return json.loads(file.read_text())
    if layers: return one(layers, how == "with", seed)
    for key, what in (("train_wrong", "training digits wrong, of 10,000"), ("test_wrong", "test digits wrong, of 10,000")):
        for a, b in LONGER:
            runs = [one(a, b, s)[key] for s in range(SEEDS)]
            save(f"deep/longer/{a} {'with' if b else 'without'}/{key}", f"{what}, after each of {epochs} epochs", 10000,
                 {n + 1: [r[n] for r in runs] for n in range(epochs)}, seeds=SEEDS, steps_per_epoch=938, batch=64, optimizer="Adam, 0.001", width=16, batch_norm=True)


def likeness():
    """How alike a map is to the map before it, two layers earlier, in trained networks of 32 layers with batch norm.
    1: the same picture. 0: nothing in common. Both maps lose their mean over 256 test digits first."""
    x, y = load(True)
    pictures = load(False)[0][:256]
    out = {"with shortcuts": [], "without shortcuts": []}
    for seed in range(SEEDS):
        for name, values in out.items():
            shortcuts = name == "with shortcuts"
            torch.manual_seed(seed)
            model = network(32, shortcuts)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            g = torch.Generator().manual_seed(1000 + seed)
            for rows in torch.randperm(len(x), generator=g).split(64):
                loss = F.cross_entropy(model(x[rows]), y[rows])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            maps, step = [], 1 if shortcuts else 2      # a block holds two layers
            with torch.inference_mode():
                h = model[0](pictures)
                for i, part in enumerate(model[1:-3]):
                    if i % step == 0: maps.append(h - h.mean(0, keepdim=True))
                    h = part(h)
                maps.append(h - h.mean(0, keepdim=True))
                like = [F.cosine_similarity(a.flatten(1), b.flatten(1)).mean().item() for a, b in zip(maps, maps[1:])]
            torch.save(model.state_dict(), CACHE / f"deep32-{'with' if shortcuts else 'without'}-{seed}.pt")
            values.append(like)
            print(seed, name, [round(v, 2) for v in like], flush=True)
    steps = {name: {f"{2 * i + 1} to {2 * i + 3}": [run[i] for run in runs] for i in range(15)} for name, runs in out.items()}
    for name, runs in steps.items():
        save(f"deep/likeness/{name}", "likeness of the maps after a layer to those two layers later (1: the same, 0: nothing in common)", 256, runs,
             seeds=SEEDS, layers=32, steps=938, batch=64, optimizer="Adam, 0.001", batch_norm=True)
