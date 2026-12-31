"""The measurements of the post. Every function writes its own part of
results.json.

    python run.py                 # all of them, one after another
    python run.py widths batches  # only these
"""
import contextlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import digits as mnist
from blocks import B
from run_blocks import local

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PUBLIC = REPO / "public" / "data" / "pytorch"
RESULTS = HERE / "results.json"
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))

SIX = torch.arange(1.0, 7.0)[:, None]
SIX_READY = torch.tensor([0, 0, 0, 1, 1, 1.0])[:, None]
NINE = torch.arange(1.0, 10.0)[:, None]
NINE_READY = torch.tensor([0, 0, 0, 1, 1, 1, 0, 0, 0.0])[:, None]
yes_no = nn.BCEWithLogitsLoss()


# ---------------------------------------------------------------- helpers

def number(what, values, examples, seeds=1, digits=4):
    """One result: what it counts, on how many examples, over how many seeds."""
    v = [float(a) for a in values] if isinstance(values, (list, tuple)) \
        else [float(values)]
    out = {"what": what, "examples": examples, "seeds": seeds,
           "mean": round(sum(v) / len(v), digits)}
    if len(v) > 1:
        m = sum(v) / len(v)
        sd = math.sqrt(sum((a - m) ** 2 for a in v) / (len(v) - 1))
        out |= {"low": round(min(v), digits), "high": round(max(v), digits),
                "spread": round(sd, digits)}
        if len(v) <= 10:
            out["each"] = [round(a, digits) for a in v]
    return out


def save(name, result):
    all_results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    all_results[name] = result
    ordered = {k: all_results[k] for k in ORDER if k in all_results}
    RESULTS.write_text(json.dumps(ordered, indent=1) + "\n")


def r(values, digits=4):
    if torch.is_tensor(values):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        return [r(v, digits) for v in values]
    return round(values, digits)


def fit(model, x, y, steps, lr, loss_fn=yes_no, kind="Adam"):
    """All examples at once, as the function train of the post does it."""
    optimizer = getattr(torch.optim, kind)(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


@torch.inference_mode()
def right(model, x, y):
    s = model(x)
    if y.dtype == torch.long:
        return (s.argmax(1) == y).float().mean().item()
    return ((s > 0) == (y == 1)).float().mean().item()


# ------------------------------------------------------- part 1: avocados

def line():
    """The best straight line through 0 0 0 1 1 1, worked out exactly."""
    A = torch.cat([SIX, torch.ones(6, 1)], 1).double()
    w, b = torch.linalg.lstsq(A, SIX_READY.double()).solution.flatten()
    at = {str(d): r((w * d + b).item()) for d in (1, 2, 3, 3.5, 4, 5, 6, 10)}
    save("line", {"w": r(w.item()), "b": r(b.item()), "says_on_day": at})


def neuron():
    """One neuron on six days: how w and b grow, and what stops them."""
    out = {}

    def path(name, x, y, decay=0.0, marks=(1, 10, 100, 1000, 10000, 100000)):
        rows = []
        for seed in range(5):
            torch.manual_seed(seed)
            m = nn.Linear(1, 1).double()
            opt = torch.optim.SGD(m.parameters(), lr=0.5, weight_decay=decay)
            row = {}
            for step in range(1, marks[-1] + 1):
                loss = yes_no(m(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step in marks:
                    w, b = m.weight.item(), m.bias.item()
                    share = torch.sigmoid(m(SIX.double())).flatten()
                    row[step] = (w, b, -b / w, share[2].item(),
                                 share[3].item(), loss.item())
            rows.append(row)
            if marks[-1] > 10000:
                break
        cols = ("w", "b", "turns_on_day", "share_day_3", "share_day_4", "loss")
        out[name] = {str(k): {c: number(
            f"{c} after {k} steps", [q[k][i] for q in rows], len(x), len(rows))
            for i, c in enumerate(cols)} for k in marks}

    x, y = SIX.double(), SIX_READY.double()
    path("six_days", x, y, marks=(1, 10, 100, 1000, 10000))
    path("six_days_long", x, y)
    path("with_weight_decay_0.01", x, y, 0.01, (100, 1000, 10000))
    messy = torch.tensor([0, 0, 1, 0, 1, 1.0]).double()[:, None]
    path("two_avocados_that_disagree", torch.cat([x, x]),
         torch.cat([y, messy]), marks=(100, 1000, 10000))
    out["how"] = ("nn.Linear(1, 1), BCEWithLogitsLoss, SGD, rate 0.5, all days "
                  "at once. The second avocado is ready on day 3, not on day "
                  "4, and ready on days 5 and 6.")
    save("neuron", out)


def adam_steps(w, b, x, y, lr, squared):
    """The same as the loop in stuck, with Adam instead of plain descent."""
    p = torch.stack([w, b]).requires_grad_()
    optimizer = torch.optim.Adam([p], lr=lr)
    for _ in range(10000):
        s = p[0] * x + p[1]
        loss = ((torch.sigmoid(s) - y) ** 2).mean() if squared \
            else yes_no(s, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        yield p[0].item(), p[1].item()


def plain_steps(w, b, x, y, lr, squared):
    for _ in range(10000):
        p = torch.sigmoid(w * x + b)
        push = p - y
        if squared:
            push = 2 * push * p * (1 - p)
        w = w - lr * (push * x).mean()
        b = b - lr * push.mean()
        yield w.item(), b.item()


def stuck():
    """A very wrong start: surprise against squared error."""
    rates = (0.01, 0.03, 0.1, 0.3, 0.5, 1, 3, 10, 30, 100)
    adam_rates = (0.01, 0.03, 0.05, 0.1, 0.3, 1)
    out = {"how": "One neuron, six days, all days at once, 10,000 steps. "
                  "surprise and squared: plain gradient descent. The two "
                  "with _adam: Adam. Days right means: on the right side of "
                  "50%. all_six_from_step_on: from this step to the last one "
                  "all six days are right (null: not at the end). With a big "
                  "rate all six can be right once and wrong again, so "
                  "first_step_with_all_six alone would reward a lucky pass."}
    for name, w0, b0 in (("start_-10_35", -10, 35), ("start_-2_7", -2, 7)):
        shares = torch.sigmoid(w0 * SIX + b0).flatten()
        part = {"share_at_start": r(shares, 5)}
        x, y = SIX.double().flatten(), SIX_READY.double().flatten()
        for kind in ("surprise", "squared", "surprise_adam", "squared_adam"):
            rows, adam = {}, kind.endswith("adam")
            for lr in adam_rates if adam else rates:
                w = torch.tensor(float(w0), dtype=torch.float64)
                b = torch.tensor(float(b0), dtype=torch.float64)
                seen, first, wrong = {}, None, 0
                walk = adam_steps if adam else plain_steps
                for step, (w, b) in enumerate(
                        walk(w, b, x, y, lr, kind.startswith("squared")), 1):
                    ok = int((((w * x + b) > 0) == (y == 1)).sum())
                    if ok < 6:
                        wrong = step
                    elif first is None:
                        first = step
                    if step in (100, 1000, 10000):
                        seen[str(step)] = {
                            "days_right": ok, "w": r(w, 2), "b": r(b, 2),
                            "shares": r(torch.sigmoid(w * x + b), 3)}
                rows[str(lr)] = {
                    "first_step_with_all_six": first,
                    "all_six_from_step_on": wrong + 1 if wrong < 10000
                    else None} | seen
            part[kind] = rows
        out[name] = part
    save("stuck", out)


def normal_start():
    """Surprise against squared error from PyTorch's own random start."""
    rates, starts, steps = (0.01, 0.03, 0.1, 0.3, 0.5, 1, 3, 10, 30, 100), \
        100, 10000
    x, y = SIX.double().flatten(), SIX_READY.double().flatten()
    w0, b0 = [], []
    for seed in range(starts):
        torch.manual_seed(seed)
        m = nn.Linear(1, 1)
        w0.append(m.weight.item())
        b0.append(m.bias.item())
    w0, b0 = (torch.tensor(v).double()[:, None] for v in (w0, b0))
    out = {"how": f"One neuron, six days, all days at once, {steps:,} steps "
                  f"of plain gradient descent from {starts} random starts: "
                  "nn.Linear(1, 1) with torch.manual_seed(0) to "
                  f"{starts - 1}. arrived: how many starts have all six days "
                  "right at the end. step: from this step to the last one all "
                  "six are right, over the starts that arrived. surprise and "
                  "squared run from the same starts.",
           "all_six_right_before_training": int(
               (((w0 * x + b0) > 0) == (y == 1)).all(1).sum())}
    for kind in ("surprise", "squared"):
        rows = {}
        for lr in rates:
            w, b = w0, b0
            wrong = torch.zeros(starts, dtype=torch.long)
            for step in range(1, steps + 1):
                p = torch.sigmoid(w * x + b)
                push = p - y
                if kind == "squared":
                    push = 2 * push * p * (1 - p)
                w = w - lr * (push * x).mean(1, keepdim=True)
                b = b - lr * push.mean(1, keepdim=True)
                ok = (((w * x + b) > 0) == (y == 1)).all(1)
                wrong[~ok] = step
            at = (wrong[wrong < steps] + 1).tolist()
            rows[str(lr)] = {"arrived": len(at)} | ({"step": number(
                "step from which all six days stay right", at, 6, len(at), 1)
                | {"middle": sorted(at)[len(at) // 2]}} if at else {})
            print(kind, lr, rows[str(lr)], flush=True)
        out[kind] = rows
    save("normal_start", out)


def penalty():
    """Penalty and push for a share given to the truth."""
    rows = []
    for p in (0.99, 0.9, 0.75, 0.5, 0.25, 0.1, 0.01):
        rows.append({"share_of_truth": p, "surprise": r(-math.log(p), 3),
                     "squared": r((1 - p) ** 2, 4),
                     "push_surprise": r(1 - p, 4),
                     "push_squared": r(2 * p * (1 - p) ** 2, 4)})
    save("penalty", {"what": "Penalty for one example, and how far the penalty "
                     "falls when the score moves by 1 in the right direction "
                     "(its slope in the score, without the sign).",
                     "rows": rows})


# --------------------------------------------------- part 2: wide and deep

def many(x, y, width, bend, lr, steps, nets=200, seed=0, marks=()):
    """Trains many small networks 1 -> width -> 1 at once, each with its own
    random start (PyTorch's default) and its own Adam numbers."""
    g = torch.Generator().manual_seed(seed)

    def start(*size, fan):
        return ((torch.rand(*size, generator=g) * 2 - 1)
                / math.sqrt(fan)).requires_grad_()
    w1, b1 = start(nets, 1, width, fan=1), start(nets, 1, width, fan=1)
    w2, b2 = start(nets, width, 1, fan=width), start(nets, 1, 1, fan=width)
    optimizer = torch.optim.Adam([w1, b1, w2, b2], lr=lr)
    y = y.expand(nets, -1, -1)
    seen = {}
    for step in range(1, steps + 1):
        scores = bend(x @ w1 + b1) @ w2 + b2
        loss = F.binary_cross_entropy_with_logits(
            scores, y, reduction="none").mean((1, 2))
        optimizer.zero_grad()
        loss.sum().backward()
        optimizer.step()
        if step in marks or step == steps:
            with torch.no_grad():
                s = bend(x @ w1 + b1) @ w2 + b2
            seen[step] = ((s > 0) == (y == 1)).sum((1, 2))
    return seen


def nine_one():
    """One neuron, and three layers without a bend, on nine days."""
    out = {}
    for name, build in (
            ("one_neuron", lambda: nn.Linear(1, 1)),
            ("three_layers_no_bend", lambda: nn.Sequential(
                nn.Linear(1, 8), nn.Linear(8, 8), nn.Linear(8, 1)))):
        ok, low, high = [], [], []
        for seed in range(20):
            torch.manual_seed(seed)
            m = build()
            fit(m, NINE, NINE_READY, 1000, 0.05)
            s = torch.sigmoid(m(NINE)).detach()
            ok.append(9 * right(m, NINE, NINE_READY))
            low.append(s.min().item())
            high.append(s.max().item())
        out[name] = {
            "days_right": number("days right of 9", ok, 9, 20),
            "smallest_share": number("smallest share on any day", low, 9, 20),
            "largest_share": number("largest share on any day", high, 9, 20)}
    # the plain optimizer of part 1, at its rate: it does not come to rest
    torch.manual_seed(0)
    m, losses = nn.Linear(1, 1), []
    for steps in (1000, 20000):
        while len(losses) < steps:
            losses.append(fit(m, NINE, NINE_READY, 1, 0.5, kind="SGD"))
        out[f"one_neuron_plain_rate_0.5_after_{steps}"] = {
            "shares": r(torch.sigmoid(m(NINE)).flatten()),
            "loss_lowest_of_last_100_steps": r(min(losses[-100:])),
            "loss_highest_of_last_100_steps": r(max(losses[-100:]))}
    out["always_no"] = number("days right of 9 for always saying no", 6, 9)
    out["how"] = "Adam, rate 0.05, 1,000 steps, all nine days at once."
    save("nine_one", out)


def widths():
    """How many random starts find the bump, for each width and bend."""
    out = {"how": "1 -> width -> 1, 200 random starts, all nine days at once, "
                  "Adam. Counted: starts with all 9 days right at the end."}
    middle, spread = NINE.mean(), NINE.std()
    for days, x in (("days_1_to_9", NINE),
                    ("days_standardised", (NINE - middle) / spread)):
        for lr in (0.05, 0.01):
            rows = {}
            for name, bend in (("sigmoid", torch.sigmoid),
                               ("relu", torch.relu)):
                for width in (2, 3, 4, 8, 16):
                    seen = many(x, NINE_READY, width, bend, lr, 3000,
                                marks=(1000,))
                    rows[f"{name}_{width}"] = {
                        str(k): number("% of starts with 9 of 9 days right",
                                       100 * (v == 9).float().mean().item(),
                                       9, 200, 1)["mean"]
                        for k, v in seen.items()} | {
                        "how_many_right_after_1000": {
                            str(int(n)): int((seen[1000] == n).sum())
                            for n in seen[1000].unique()}}
                print(days, lr, name, {k: v["1000"] for k, v in rows.items()
                                       if k.startswith(name)}, flush=True)
            out[f"{days}_rate_{lr}"] = rows
    save("widths", out)


def deep(bend, first, last, width=32, layers=10, init=None):
    sizes = [first] + [width] * (layers - 1) + [last]
    parts = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        parts += ([bend()] if i else []) + [nn.Linear(a, b)]
        if init:
            init(parts[-1].weight)
            nn.init.zeros_(parts[-1].bias)
    return nn.Sequential(*parts)


def depth():
    """The blame that reaches each of ten layers, sigmoid against ReLU."""
    X, y, X_test, y_test = mnist.load()
    X, X_test = X.flatten(1), X_test.flatten(1)

    def he(w):
        nn.init.kaiming_normal_(w, nonlinearity="relu")
    kinds = {
        "sigmoid": (nn.Sigmoid, None),
        "relu": (nn.ReLU, None),
        "tanh": (nn.Tanh, None),
        "sigmoid_xavier_start": (nn.Sigmoid, nn.init.xavier_normal_),
        "relu_he_start": (nn.ReLU, he)}
    out = {"how": "Ten linear layers, 32 wide, a bend after each of the first "
                  "nine. Mean size (without sign) of the slope of the loss "
                  "for the weights of each layer, before any training, 10 "
                  "random starts. On digits: 256 training digits, ten "
                  "answers. On days: the nine avocado days, yes or no."}
    for data in ("digits", "days"):
        part = {}
        for name, (bend, init) in kinds.items():
            sizes = []
            for seed in range(10):
                torch.manual_seed(seed)
                if data == "digits":
                    take = torch.randperm(len(X))[:256]
                    m = deep(bend, 784, 10, init=init)
                    F.cross_entropy(m(X[take]), y[take]).backward()
                else:
                    m = deep(bend, 1, 1, init=init)
                    yes_no(m(NINE), NINE_READY).backward()
                sizes.append([p.weight.grad.abs().mean().item()
                              for p in m if isinstance(p, nn.Linear)])
            t = torch.tensor(sizes, dtype=torch.float64)
            part[name] = {
                "mean_of_each_layer": [float(f"{v:.3g}")
                                       for v in t.mean(0).tolist()],
                "lowest": [float(f"{v:.3g}") for v in t.amin(0).tolist()],
                "highest": [float(f"{v:.3g}") for v in t.amax(0).tolist()],
                "last_over_second": float(
                    f"{(t.mean(0)[-1] / t.mean(0)[1]).item():.3g}"),
                "last_over_first": float(
                    f"{(t.mean(0)[-1] / t.mean(0)[0]).item():.3g}")}
        out[data] = part
    trained = {}
    for name in ("sigmoid", "relu", "relu_he_start"):
        bend, init = kinds[name]
        ok = []
        for seed in mnist.SEEDS:
            torch.manual_seed(seed)
            m = deep(bend, 784, 10, init=init)
            mnist.train(m, X, y, epochs=2, seed=seed)
            ok.append(100 * mnist.accuracy(m, X_test, y_test))
        trained[name] = number("% of test digits right after 2 epochs",
                               ok, 10000, 3, 2)
        print(name, trained[name], flush=True)
    out["trained_2_epochs"] = trained
    # two fair questions: is it the sigmoid or the depth, and does it need
    # only more time?
    rivals = {}
    for name, bend, layers, epochs in (
            ("sigmoid_one_hidden_layer_2_epochs", nn.Sigmoid, 2, 2),
            ("relu_one_hidden_layer_2_epochs", nn.ReLU, 2, 2),
            ("sigmoid_ten_layers_6_epochs", nn.Sigmoid, 10, 6),
            ("relu_ten_layers_6_epochs", nn.ReLU, 10, 6)):
        ok = []
        for seed in mnist.SEEDS:
            torch.manual_seed(seed)
            m = deep(bend, 784, 10, layers=layers)
            mnist.train(m, X, y, epochs=epochs, seed=seed)
            ok.append(100 * mnist.accuracy(m, X_test, y_test))
        rivals[name] = number(f"% of test digits right after {epochs} epochs",
                              ok, 10000, 3, 2)
        print(name, rivals[name], flush=True)
    out["trained_rivals"] = rivals
    save("depth", out)


def load_birds():
    birds = pd.read_csv(PUBLIC / "penguins.csv")
    x = torch.tensor(birds.iloc[:, 1:5].to_numpy("float32"))
    y = torch.tensor((birds["sex"] == "male").to_numpy("float32"))[:, None]
    kinds = ["Adelie", "Chinstrap", "Gentoo"]
    k = torch.tensor([kinds.index(s) for s in birds["species"]])
    return x, y, k


def split(seed, x, *labels):
    order = torch.randperm(333, generator=torch.Generator().manual_seed(seed))
    a, b = order[:267], order[267:]
    z = (x - x[a].mean(0)) / x[a].std(0)
    return z[a], z[b], [(q[a], q[b]) for q in labels], (a, b)


def bird_net(hidden, answers=1):
    sizes = [4] + [16] * hidden + [answers]
    parts = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        parts += ([nn.ReLU()] if i else []) + [nn.Linear(a, b)]
    return nn.Sequential(*parts)


def best_cut(x, y):
    """The cut-off on one number that gets most training birds right."""
    values = x.unique()
    cuts = (values[1:] + values[:-1]) / 2
    ok = ((x[:, None] > cuts) == (y == 1)).float().mean(0)
    return cuts[ok.argmax()].item(), ok.max().item()


SPLITS = 50


def birds():
    """Male or female, and which kind, with 0, 1 and 2 hidden layers."""
    x, y, k = load_birds()
    out = {"how": f"{SPLITS} random splits into 267 training and 66 new birds. "
                  "Four numbers of each bird, standardised with the training "
                  "birds. All 267 at once, Adam, rate 0.01, 1,000 steps for "
                  "every network. Hidden layers are 16 wide with ReLU."}
    for task, label, answers in (("sex", y, 1), ("kind", k, 3)):
        part, new_right = {}, {}
        for hidden in (0, 1, 2):
            tr, te, ltr, lte = [], [], [], []
            for seed in range(SPLITS):
                a, b, [(ya, yb)], _ = split(seed, x, label)
                torch.manual_seed(seed)
                m = bird_net(hidden, answers)
                f = yes_no if answers == 1 else nn.CrossEntropyLoss()
                fit(m, a, ya, 1000, 0.01, f)
                tr.append(100 * right(m, a, ya))
                te.append(100 * right(m, b, yb))
                with torch.inference_mode():
                    ltr.append(f(m(a), ya).item())
                    lte.append(f(m(b), yb).item())
            new_right[hidden] = te
            part[f"hidden_layers_{hidden}"] = {
                "weights": sum(p.numel() for p in m.parameters()),
                "training": number("% of training birds right", tr, 267,
                                   SPLITS, 2),
                "new": number("% of new birds right", te, 66, SPLITS, 2),
                "training_loss": number("loss, training birds", ltr, 267,
                                        SPLITS, 3),
                "new_loss": number("loss, new birds", lte, 66, SPLITS, 3)}
            print(task, hidden, part[f"hidden_layers_{hidden}"]["training"]
                  ["mean"], part[f"hidden_layers_{hidden}"]["new"]["mean"],
                  flush=True)
        for hidden in (1, 2):
            gap = [a - b for a, b in zip(new_right[hidden], new_right[0])]
            part[f"hidden_{hidden}_minus_one_layer"] = number(
                "% of new birds right, minus that of the network without a "
                "hidden layer on the same split", gap, 66, SPLITS, 2) | {
                "splits_better": sum(g > 0.01 for g in gap),
                "splits_equal": sum(abs(g) <= 0.01 for g in gap),
                "splits_worse": sum(g < -0.01 for g in gap)}
        always, cut_tr, cut_te, cuts = [], [], [], []
        for seed in range(SPLITS):
            _, _, [(ya, yb)], (ia, ib) = split(seed, x, label)
            if answers == 1:
                always.append(100 * yb.mean().item())
                c, ok = best_cut(x[ia, 3], ya)
                cuts.append(c)
                cut_tr.append(100 * ok)
                cut_te.append(100 * ((x[ib, 3:4] > c) == (yb == 1))
                              .float().mean().item())
            else:
                common = ya.bincount().argmax()
                always.append(100 * (yb == common).float().mean().item())
        if answers == 1:
            part["always_male"] = number("% of new birds right", always, 66,
                                         SPLITS, 2)
            part["cut_on_weight"] = {
                "cut_in_grams": number("best cut-off, grams", cuts, 267,
                                       SPLITS, 0),
                "training": number("% of training birds right", cut_tr, 267,
                                   SPLITS, 2),
                "new": number("% of new birds right", cut_te, 66, SPLITS, 2)}
        else:
            part["always_adelie"] = number("% of new birds right", always, 66,
                                           SPLITS, 2)
        out[task] = part
    save("birds", out)


def birds_by_steps():
    """The penguins of birds(), looked at after fewer steps."""
    x, y, _ = load_birds()
    marks = (50, 100, 200, 400, 1000)
    out = {"how": "Male or female, the same splits, starts and rate as in "
                  "birds, looked at after 50 to 1,000 steps. Nobody chose a "
                  "step with the new birds: all of them are listed."}
    for hidden in (0, 1, 2):
        seen = {k: ([], [], []) for k in marks}
        for seed in range(SPLITS):
            a, b, [(ya, yb)], _ = split(seed, x, y)
            torch.manual_seed(seed)
            m = bird_net(hidden)
            optimizer = torch.optim.Adam(m.parameters(), lr=0.01)
            for step in range(1, marks[-1] + 1):
                loss = yes_no(m(a), ya)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if step in marks:
                    seen[step][0].append(100 * right(m, a, ya))
                    seen[step][1].append(100 * right(m, b, yb))
                    with torch.inference_mode():
                        seen[step][2].append(yes_no(m(b), yb).item())
        out[f"hidden_layers_{hidden}"] = {str(k): {
            "training": number("% of training birds right", tr, 267, SPLITS,
                               1),
            "new": number("% of new birds right", new, 66, SPLITS, 1),
            "new_loss": number("loss, new birds", loss_new, 66, SPLITS, 3)}
            for k, (tr, new, loss_new) in seen.items()}
        print(hidden, {k: v["new"]["mean"] for k, v in
                       out[f"hidden_layers_{hidden}"].items()}, flush=True)
    save("birds_by_steps", out)


# ----------------------------------------------- part 3: feeding the model

def with_batches(model, x, y, batch, epochs, lr, loss_fn=yes_no, shuffle=True,
                 seed=0, after=None):
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch,
                        shuffle=shuffle, generator=g)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses, steps, start = [], 0, time.process_time()
    seconds = 0.0
    for epoch in range(epochs):
        for a, b in loader:
            loss = loss_fn(model(a), b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps += 1
        seconds += time.process_time() - start
        with torch.inference_mode():
            losses.append(loss_fn(model(x), y).item())
        if after:
            after(epoch)
        start = time.process_time()
    return losses, steps, seconds


def batches():
    """Hands of 1, 32 and all 267 birds, the same number of epochs."""
    x, y, _ = load_birds()
    epochs, rates = 20, (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
    out = {"how": f"Male or female, 4 -> 16 -> 1, ReLU, Adam, {epochs} epochs. "
                  "The rate of each batch size is the one with the lowest "
                  "loss on all training birds after the last epoch, out of "
                  f"{list(rates)}, chosen on splits 100 to 104. Reported on "
                  "splits 0 to 9. Loss of all 267 training birds after each "
                  "epoch. Seconds: processor time on one core, training only."}
    for size in (1, 32, 267):
        tried = {}
        for lr in rates:
            end = []
            for seed in range(100, 105):
                a, _, [(ya, _)], _ = split(seed, x, y)
                torch.manual_seed(seed)
                end.append(with_batches(bird_net(1), a, ya, size, epochs, lr,
                                        seed=seed)[0][-1])
            tried[lr] = sum(end) / len(end)
        best = min(tried, key=tried.get)
        curves, times, new, first = [], [], [], []
        for seed in range(10):
            a, b, [(ya, yb)], _ = split(seed, x, y)
            torch.manual_seed(seed)
            m = bird_net(1)
            with torch.inference_mode():
                first.append(yes_no(m(a), ya).item())
            losses, steps, seconds = with_batches(m, a, ya, size, epochs, best,
                                                  seed=seed)
            curves.append(losses)
            times.append(seconds)
            new.append(100 * right(m, b, yb))
        t = torch.tensor(curves)
        out[f"batch_{size}"] = {
            "rate": best, "tried": {str(q): r(v, 4) for q, v in tried.items()},
            "steps": steps, "steps_for_each_epoch": steps // epochs,
            "loss_before": r(sum(first) / 10, 3),
            "loss_after_each_epoch": r(t.mean(0), 3),
            "lowest": r(t.amin(0), 3), "highest": r(t.amax(0), 3),
            "one_run": r(t[0], 3),
            "seconds": number("seconds of training", times, 267, 10, 3),
            "new": number("% of new birds right", new, 66, 10, 1)}
        print(size, best, steps, out[f"batch_{size}"]["loss_after_each_epoch"],
              out[f"batch_{size}"]["seconds"]["mean"], flush=True)
    save("batches", out)


def ordered():
    """A sorted file without shuffling against the same file shuffled."""
    x, y, k = load_birds()
    epochs = 20
    out = {"how": f"Hands of 32, 4 -> 16 -> answers, ReLU, Adam, rate 0.01, "
                  f"{epochs} epochs, 20 splits, % of new birds right after "
                  "each epoch. sorted: all birds of one answer first, never "
                  "shuffled. mixed_once: mixed one time, then always the same "
                  "order. shuffled: mixed again for each epoch."}
    for task, label, answers in (("sex", y, 1), ("kind", k, 3)):
        part, f = {}, (yes_no if answers == 1 else nn.CrossEntropyLoss())
        for way in ("sorted", "mixed_once", "shuffled"):
            curves, says_last = [], []
            for seed in range(20):
                a, b, [(ya, yb)], _ = split(seed, x, label)
                if way == "sorted":
                    order = ya.flatten().argsort(stable=True)
                    a, ya = a[order], ya[order]
                torch.manual_seed(seed)
                m, curve = bird_net(1, answers), []

                def after(epoch):
                    curve.append(100 * right(m, b, yb))
                with_batches(m, a, ya, 32, epochs, 0.01, f, way == "shuffled",
                             seed, after)
                curves.append(curve)
                with torch.inference_mode():
                    s = m(b)
                    last = (s > 0).float() if answers == 1 else \
                        (s.argmax(1) == answers - 1).float()
                says_last.append(100 * last.mean().item())
            t = torch.tensor(curves)
            part[way] = {
                "right_after_each_epoch": r(t.mean(0), 1),
                "after_5": number("% of new birds right after 5 epochs",
                                  t[:, 4].tolist(), 66, 20, 1),
                "after_20": number("% of new birds right after 20 epochs",
                                   t[:, -1].tolist(), 66, 20, 1),
                "says_the_last_answer": number(
                    "% of new birds given the answer that comes last in the "
                    "sorted file (male, Gentoo)", says_last, 66, 20, 1)}
            print(task, way, part[way]["right_after_each_epoch"], flush=True)
        out[task] = part
    save("ordered", out)


# ---------------------------------------------------- part 4: ten answers

def digit_models():
    """Table of the digits: models, rivals, and every digit moved."""
    X, y, X_test, y_test = mnist.load()
    out = {"how": "60,000 training digits, tested on 10,000 others. Adam, rate "
                  "0.001, hands of 64, 5 epochs for every network, seeds 0, 1 "
                  "and 2. Hidden layers use ReLU."}
    common = y.bincount().argmax().item()
    out["most_common_digit"] = {
        "digit": common, "weights": 0,
        "right": number("% of test digits right",
                        100 * (y_test == common).float().mean().item(),
                        10000, digits=2)}
    means = torch.stack([X[y == d].mean(0) for d in range(10)]).flatten(1)
    far = torch.cdist(X_test.flatten(1), means)
    out["nearest_average_picture"] = {
        "weights": 7840,
        "right": number("% of test digits right",
                        100 * (far.argmin(1) == y_test).float().mean().item(),
                        10000, digits=2)}
    moved = {}
    for hidden in ((), (32,), (128,), (32,) * 4, (128,) * 4):
        name = "784-" + "".join(f"{h}-" for h in hidden) + "10"
        test, train_right, losses, first, secs = [], [], [], [], []
        for seed in mnist.SEEDS:
            m = mnist.plain(*hidden, seed=seed)
            with torch.inference_mode():
                first.append(F.cross_entropy(m(X[:10000]), y[:10000]).item())
            start = time.process_time()
            losses.append(mnist.train(m, X, y, seed=seed)[-1])
            secs.append(time.process_time() - start)
            test.append(100 * mnist.accuracy(m, X_test, y_test))
            train_right.append(100 * mnist.accuracy(m, X, y))
            if hidden == (32,):
                for way, dx, dy in (("right", 1, 0), ("left", -1, 0),
                                    ("down", 0, 1), ("up", 0, -1)):
                    for n in (0, 2, 4, 6, 8):
                        z = mnist.shift(X_test, right=dx * n, down=dy * n)
                        moved.setdefault((way, n), []).append(
                            100 * mnist.accuracy(m, z, y_test))
        right_ = number("% of test digits right", test, 10000, 3, 2)
        out[name] = {
            "weights": mnist.count(m), "right": right_,
            "wrong_of_10000": round(100 * (100 - right_["mean"])),
            "training_right": number("% of training digits right",
                                     train_right, 60000, 3, 2),
            "loss_before": number("loss on 10,000 training digits before "
                                  "training", first, 10000, 3, 3),
            "loss_last_epoch": number("mean training loss, epoch 5", losses,
                                      60000, 3, 3),
            "seconds": number("processor seconds of training", secs,
                              60000, 3, 1)}
        print(name, mnist.count(m), right_, flush=True)
    save("digit_models", out)
    ink = {}
    for n in (0, 2, 4, 6, 8):
        z = mnist.shift(X_test, right=n)
        left = X_test.sum((1, 2, 3)) - z.sum((1, 2, 3))
        ink[str(n)] = {
            "ink_lost_percent": r(100 * (1 - z.sum() / X_test.sum()).item(),
                                  2),
            "pictures_that_lose_ink_percent": r(
                100 * (left > 0.5).float().mean().item(), 1)}
    save("shifts", {
        "how": "The network 784-32-10 of the table, seeds 0, 1 and 2, never "
               "trained on moved digits. The empty side is filled with 0. "
               "Ink lost: what falls off at the right edge.",
        "ink": ink} | {way: {str(n): number(
            f"% of test digits right, moved {way} by {n} pixels", v, 10000, 3,
            1) for (w, n), v in moved.items() if w == way}
            for way in ("right", "left", "down", "up")})


def digit_time():
    """Where the time goes when the digit reader of the post trains."""
    space, clock = {"torch": torch, "nn": nn, "DataLoader": DataLoader}, \
        time.perf_counter
    with contextlib.redirect_stdout(io.StringIO()):
        for name in ("digits_data", "digits_model"):
            for part in ("ready", "code", "after"):
                exec(compile(local(B[name][part]), name, "exec"), space)
    loader, pictures = space["digit_loader"], space["digits"]
    loss_fn = nn.CrossEntropyLoss()

    def epoch(model, optimizer, hands):
        """Seconds of waiting for the next hand, and of the model's work."""
        waiting = learning = 0.0
        deck, t = iter(loader), clock()
        for _ in range(hands):
            x, y = next(deck)
            got = clock()
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss.item()
            waiting, learning, t = (waiting + got - t,
                                    learning + clock() - got, clock())
        return waiting, learning

    out = {"how": f"The loader and the loop of the blocks, "
                  f"{torch.get_num_threads()} processor core, no graphics "
                  "card. pictures: seconds of waiting for the next hand "
                  "(fetch, ToTensor, stack). network: guess, loss, slopes and "
                  "nudge. seeds: how often it was timed. "
                  "at_most_times_as_fast: if the network took no time at all. "
                  "The larger network was timed on the first 100 hands only."}
    for name, model, hands, times in (
            ("784-32-10", space["model"], len(loader), 5),
            ("784-2048-2048-10", mnist.plain(2048, 2048), 100, 3)):
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        rows = [epoch(model, optimizer, hands) for _ in range(times)]
        shares = [100 * a / (a + b) for a, b in rows]
        n = min(hands * 64, 60000)
        out[name] = {
            "weights": mnist.count(model), "hands": hands,
            "pictures_seconds": number("seconds", [a for a, _ in rows], n,
                                       times, 2),
            "network_seconds": number("seconds", [b for _, b in rows], n,
                                      times, 2),
            "pictures_percent_of_the_time": number(
                "% of the time", shares, n, times, 1),
            "at_most_times_as_fast": number(
                "times", [100 / a for a in shares], n, times, 2)}
        print(name, json.dumps(out[name], indent=1), flush=True)

    # the three things that happen to a picture before the network sees it
    to_tensor, pictures.transform = pictures.transform, None
    t = clock()
    plain = [pictures[i] for i in range(6400)]
    fetched = clock()
    ready = [(to_tensor(p), a) for p, a in plain]
    turned = clock()
    for i in range(0, 6400, 64):
        torch.utils.data.default_collate(ready[i:i + 64])
    parts = (fetched - t, turned - fetched, clock() - turned)
    out["of_the_pictures_time_percent"] = {
        k: r(100 * v / sum(parts), 0)
        for k, v in zip(("fetch", "ToTensor", "stack"), parts)}
    print(out["of_the_pictures_time_percent"])
    save("digit_time", out)


def ordered_digits():
    """The digits sorted (all 0 first, all 9 last), never shuffled."""
    X, y, X_test, y_test = mnist.load()
    order = y.argsort(stable=True)
    out = {"how": "784-32-10, Adam, rate 0.001, hands of 64, 5 epochs, seeds "
                  "0, 1 and 2. sorted: all pictures of 0 first, then all of "
                  "1, and so on, never shuffled. shuffled: mixed again for "
                  "each epoch. Same start, same number of steps."}
    for way in ("sorted", "shuffled"):
        curves, nines = [], []
        for seed in mnist.SEEDS:
            m, curve = mnist.plain(32, seed=seed), []
            if way == "shuffled":
                mnist.train(m, X, y, seed=seed, each_epoch=lambda e, q, l:
                            curve.append(100 * mnist.accuracy(
                                q, X_test, y_test)))
            else:
                optimizer = torch.optim.Adam(m.parameters(), lr=mnist.RATE)
                for epoch in range(mnist.EPOCHS):
                    for take in order.split(mnist.BATCH):
                        loss = F.cross_entropy(m(X[take]), y[take])
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    curve.append(100 * mnist.accuracy(m, X_test, y_test))
            curves.append(curve)
            says = mnist.scores(m, X_test).argmax(1)
            nines.append(100 * (says == 9).float().mean().item())
        t = torch.tensor(curves)
        out[way] = {
            "right_after_each_epoch": r(t.mean(0), 1),
            "after_1": number("% of test digits right after 1 epoch",
                              t[:, 0].tolist(), 10000, 3, 1),
            "after_5": number("% of test digits right after 5 epochs",
                              t[:, -1].tolist(), 10000, 3, 1),
            "says_9": number("% of test digits read as a 9 after 5 epochs "
                             "(10.1% are)", nines, 10000, 3, 1)}
        print(way, out[way], flush=True)
    save("ordered_digits", out)


def twice():
    """A softmax at the end of the model, and again inside the loss."""
    X, y, X_test, y_test = mnist.load()
    out = {"how": "784-32-10, seeds 0, 1 and 2, the same start, the same order "
                  "of the pictures, the same steps, Adam, rate 0.001, hands of "
                  "64, 5 epochs. Checked on the test digits every 10 steps "
                  "until 90% are right.",
           "lowest_possible_loss": {
               str(n): r(-math.log(math.e / (math.e + n - 1)), 4)
               for n in (3, 10)},
           "highest_possible_share": {
               str(n): r(math.e / (math.e + n - 1), 4) for n in (3, 10)}}
    for name in ("scores", "extra_softmax"):
        losses, ok, first90 = [], [], []
        for seed in mnist.SEEDS:
            m = mnist.plain(32, seed=seed)
            if name == "extra_softmax":
                m = nn.Sequential(*m, nn.Softmax(dim=1))
            reached, curve = [], []

            def each_step(step, model, loss):
                if not reached and step % 10 == 0:
                    if mnist.accuracy(model, X_test, y_test) >= 0.9:
                        reached.append(step)
                    model.train()

            def each_epoch(epoch, model, loss):
                curve.append(100 * mnist.accuracy(model, X_test, y_test))
            losses.append(mnist.train(m, X, y, seed=seed, each_step=each_step,
                                      each_epoch=each_epoch))
            ok.append(curve)
            first90.append(reached[0] if reached else -1)
        out[name] = {
            "loss_of_each_epoch": r(torch.tensor(losses).mean(0), 3),
            "right_after_each_epoch": r(torch.tensor(ok).mean(0), 2),
            "right_after_5": number("% of test digits right",
                                    [c[-1] for c in ok], 10000, 3, 2),
            "steps_to_90": number("steps until 90% of the test digits are "
                                  "right (-1: never)", first90, 10000, 3, 0)}
        print(name, out[name], flush=True)
    # how long until 90%: three starts are too few, the runs differ a lot
    more = {"how": "The same, with ten starts (seeds 0 to 9), at two rates. "
                   "middle_steps_to_90: half of the starts need fewer steps."}
    for rate in (0.001, 0.003):
        for name in ("scores", "extra_softmax"):
            first90, ok = [], []
            for seed in range(10):
                m = mnist.plain(32, seed=seed)
                if name == "extra_softmax":
                    m = nn.Sequential(*m, nn.Softmax(dim=1))
                reached = []

                def each_step(step, model, loss):
                    if not reached and step % 10 == 0:
                        if mnist.accuracy(model, X_test, y_test) >= 0.9:
                            reached.append(step)
                        model.train()
                mnist.train(m, X, y, rate=rate, seed=seed,
                            each_step=each_step)
                ok.append(100 * mnist.accuracy(m, X_test, y_test))
                first90.append(reached[0] if reached else -1)
            more[f"{name}_rate_{rate}"] = {
                "right_after_5": number("% of test digits right", ok, 10000,
                                        10, 2),
                "steps_to_90": number("steps until 90% of the test digits are "
                                      "right (-1: never)", first90, 10000, 10,
                                      0),
                "middle_steps_to_90": sorted(first90)[4:6]}
            print(rate, name, more[f"{name}_rate_{rate}"], flush=True)
    out["ten_starts"] = more
    x, _, k = load_birds()
    for name in ("scores", "extra_softmax"):
        ok, end = [], []
        for seed in range(20):
            a, b, [(ka, kb)], _ = split(seed, x, k)
            torch.manual_seed(seed)
            m = bird_net(0, 3)
            if name == "extra_softmax":
                m = nn.Sequential(*m, nn.Softmax(dim=1))
            end.append(fit(m, a, ka, 1000, 0.01, nn.CrossEntropyLoss()))
            ok.append(100 * right(m, b, kb))
        out[f"penguins_{name}"] = {
            "loss": number("training loss after 1,000 steps", end, 267, 20, 3),
            "new": number("% of new birds right", ok, 66, 20, 1)}
    save("twice", out)


def run_blocks_with(names, edit=lambda name, text: text):
    """Runs these blocks one after another, each with a change, and gives back
    what the last one printed."""
    space, said = {}, io.StringIO()
    torch.manual_seed(0)
    for name in names:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            for part in ("ready", "code", "after"):
                exec(compile(edit(name, local(B[name][part])), name, "exec"),
                     space)
    return said.getvalue().strip().split("\n")


def changes():
    """The three things to change, with what they give, and the weights that
    the block matrix sets by hand."""
    start = ["line", "yesno", "train"]
    birds_ = start + ["penguins_load", "dataset", "loader"]
    digits_ = birds_ + ["digits_data", "digits_model", "digits_train",
                        "digits_test"]
    out = {"how": "What the last block prints when one thing in the blocks is "
                  "changed. One start each, the seed of the block."}

    def two_neurons(seed):
        def edit(name, text):
            if name != "hidden":
                return text
            return text.replace("8", "2").replace("manual_seed(0)",
                                                  f"manual_seed({seed})")
        said = run_blocks_with(start + ["nine_one", "hidden"], edit)
        return next(line for line in said if "right" in line)
    out["hidden_with_2_neurons"] = {
        f"seed {seed}": two_neurons(seed) for seed in (0, 1)}

    def one_hand(name, text):
        return text.replace("batch_size=32", "batch_size=267") \
            if name == "loader" else text
    out["loop2_hands_of_32"] = run_blocks_with(birds_ + ["loop2"])[-2:]
    out["loop2_one_hand_of_267"] = run_blocks_with(
        birds_ + ["loop2"], one_hand)[-2:]

    def wider(name, text):
        return text.replace("32", "128") if name == "digits_model" else text
    out["digits_128_neurons"] = run_blocks_with(
        digits_ + ["one_digit", "device", "shifted"], wider)

    space = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for name in start + ["penguins_load", "matrix"]:
            for part in ("ready", "code", "after"):
                exec(compile(local(B[name][part]), name, "exec"), space)
    right_ = (space["scores"] > 0) == (space["y"] == 1)
    out["weights_set_by_hand"] = {
        "of_267_training_birds": int(right_[:267].sum()),
        "of_66_new_birds": int(right_[267:].sum())}
    save("changes", out)
    print(json.dumps(out, indent=1))


def one_neuron_longer():
    """The block one_neuron, with more steps: the weight of the flipper still
    changes its sign after 1,000."""
    out = {"how": "The block one_neuron with other numbers of steps. right: of "
                  "all 333 birds. ours: the weights that the block matrix sets "
                  "by hand."}
    for steps in (1000, 3000, 10000):
        space = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for name in ("line", "yesno", "train", "penguins_load", "matrix",
                         "one_neuron"):
                for part in ("ready", "code", "after"):
                    text = local(B[name][part])
                    if name == "one_neuron":
                        text = text.replace("steps=1000", f"steps={steps}")
                    exec(compile(text, name, "exec"), space)
        m, x, y = space["model"], space["x"], space["y"]
        out[str(steps)] = {"weights": r(m.weight[0], 2),
                           "bias": r(m.bias.item(), 2),
                           "right": space["count_right"](m, x, y)}
    out["ours"] = {"weights": [1, 3, -1, 4], "bias": 0.1, "right": int((
        (space["scores"] > 0) == (space["y"] == 1)).sum())}
    save("one_neuron_longer", out)
    print(json.dumps(out, indent=1))


def cases():
    """Single answers that the text names, from the models of the blocks."""
    out = {"how": "The models of the blocks, with their seeds, asked about "
                  "single cases."}
    space = {}

    def run(*names):
        with contextlib.redirect_stdout(io.StringIO()):
            for name in names:
                for part in ("ready", "code", "after"):
                    exec(compile(local(B[name][part]), name, "exec"), space)

    def asked(model, x):
        with torch.inference_mode():
            score = model(x).flatten()[0]
        return {"score": r(score.item(), 3),
                "share": r(torch.sigmoid(score).item(), 4)}

    torch.manual_seed(0)
    run("line", "yesno")
    out["half_past_day_3"] = asked(space["model"], torch.tensor([[3.5]]))
    run("train", "nine_one")
    out["nine_days_one_neuron_day_5"] = asked(
        space["model"], torch.tensor([[5.0]]))

    # the light male among the 267 training birds
    run("penguins_load", "one_neuron")
    birds_, x = space["birds"], space["x"]
    rows = [i for i in range(267) if birds_.iloc[i]["bill_depth_mm"] == 17.0
            and birds_.iloc[i]["body_mass_g"] == 3725]
    assert len(rows) == 1 and birds_.iloc[rows[0]]["sex"] == "male"
    bird = x[rows[0]][None]
    one = asked(space["model"], bird)
    run("deeper")
    out["light_male"] = {
        "row": rows[0],
        "measured": [float(v) for v in birds_.iloc[rows[0], 1:5]],
        "average_of_267": r(space["mean"], 1),
        "one_neuron": one, "two_hidden_layers": asked(space["model"], bird)}

    # the reader of digits before its first nudge, and how long it trains
    run("dataset", "digits_data", "digits_model")
    pictures, answers = next(iter(space["new_loader"]))
    with torch.inference_mode():
        first = nn.CrossEntropyLoss()(space["model"](pictures), answers)
    out["digits_loss_before_training"] = number(
        "loss on the first 1,000 new digits before any nudge", first.item(),
        1000, 1, 3)
    start = time.process_time()
    run("digits_train")
    out["digits_train_processor_seconds"] = number(
        "processor seconds for five epochs, pictures decoded one by one",
        time.process_time() - start, 60000, 1, 1)
    save("cases", out)
    print(json.dumps(out, indent=1))


ORDER = ["line", "neuron", "penalty", "stuck", "normal_start", "nine_one",
         "widths", "depth", "birds", "birds_by_steps", "batches", "ordered",
         "ordered_digits", "digit_models", "digit_time", "shifts", "twice",
         "changes", "one_neuron_longer", "cases", "browser", "centring"]
RUN = {f.__name__: f for f in (
    line, neuron, penalty, stuck, normal_start, nine_one, widths, depth, birds,
    birds_by_steps, batches, ordered, ordered_digits, digit_models, digit_time,
    twice, changes, one_neuron_longer, cases)}

if __name__ == "__main__":
    for name in sys.argv[1:] or RUN:
        start = time.time()
        RUN[name]()
        print(f"{name}: {time.time() - start:.0f} s", flush=True)
