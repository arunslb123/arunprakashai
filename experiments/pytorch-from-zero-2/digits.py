"""Helpers for the handwritten digits (MNIST), used by run.py and browser.py.

The pictures come through torchvision into the folder in the environment
variable PYTORCH_DATA (or into ./data beside this file).

    X, y, X_test, y_test = load()      # grey values from 0 to 1
    model = plain(32)                  # 784 -> 32 -> 10
    train(model, X, y, epochs=5)
    accuracy(model, X_test, y_test)
    accuracy(model, shift(X_test, right=4), y_test)
"""
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PYTORCH_DATA", HERE / "data"))
SEEDS = (0, 1, 2)
EPOCHS = 5
BATCH = 64
RATE = 0.001


def load():
    """60,000 training and 10,000 test pictures as [n, 1, 28, 28], 0 to 1."""
    out = []
    for train_part in (True, False):
        d = torchvision.datasets.MNIST(DATA, train=train_part, download=True)
        out += [d.data[:, None].float() / 255, d.targets]
    return tuple(out)


def plain(*hidden, seed=0):
    """A plain network: 784 grey values, hidden layers with ReLU, 10 scores.

    plain(32) is the network of the post, plain() has one layer only.
    """
    torch.manual_seed(seed)
    sizes = [784, *hidden, 10]
    parts = [nn.Flatten()]
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        parts += ([nn.ReLU()] if i else []) + [nn.Linear(a, b)]
    return nn.Sequential(*parts)


def count(model):
    """How many weights (the biases too)."""
    return sum(p.numel() for p in model.parameters())


def train(model, X, y, epochs=EPOCHS, batch=BATCH, rate=RATE, seed=0,
          loss_fn=None, each_step=None, each_epoch=None):
    """Adam, shuffled batches. Gives back the mean loss of every epoch."""
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    shuffle = torch.Generator().manual_seed(seed)
    losses, step = [], 0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for take in torch.randperm(len(X), generator=shuffle).split(batch):
            loss = loss_fn(model(X[take]), y[take])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(take)
            step += 1
            if each_step:
                each_step(step, model, loss.item())
        losses.append(total / len(X))
        if each_epoch:
            each_epoch(epoch + 1, model, losses[-1])
    return losses


@torch.inference_mode()
def scores(model, X):
    model.eval()
    return torch.cat([model(part) for part in X.split(2000)])


def accuracy(model, X, y):
    """Share of the pictures it reads right, 0 to 1."""
    return (scores(model, X).argmax(1) == y).float().mean().item()


def shift(X, right=0, down=0):
    """Moves the pictures. What comes in is empty (0), what leaves is lost."""
    out = torch.zeros_like(X)
    h, w = X.shape[-2:]
    r, d = right, down
    out[..., max(d, 0):h + min(d, 0), max(r, 0):w + min(r, 0)] = \
        X[..., max(-d, 0):h - max(d, 0), max(-r, 0):w - max(r, 0)]
    return out


if __name__ == "__main__":
    X, y, X_test, y_test = load()
    start = time.time()
    model = plain(32)
    print(count(model), "weights")
    train(model, X, y, each_epoch=lambda e, m, l: print(
        f"epoch {e}: loss {l:.3f}, test digits right "
        f"{accuracy(m, X_test, y_test):.2%}, {time.time() - start:.0f} s"))
    for r in (0, 2, 4, 6, 8):
        moved = shift(X_test, right=r)
        kept = moved.sum() / X_test.sum()
        print(f"moved right by {r}: {accuracy(model, moved, y_test):.1%}"
              f", ink kept {kept:.2%}")
