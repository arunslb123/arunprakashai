"""The measurements of the post. Every number goes into results.json, longer lists for the drawings into drawings.json.

python run.py            everything, about half an hour on one core
python run.py race pile  only these two, the other results stay as they are
"""
import json
import math
import os
import random
import statistics as st
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import SGD, Adam

from blocks import B

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('PYTORCH_DATA', HERE.parents[1] / 'public/data/pytorch'))
RESULTS, DRAWINGS = {}, {}
JOBS = {}

FLOORS = [1.0, 2.0, 4.0]
MOVING = [3.0, 6.0, 12.0]     # from the start of the ride to the end
BUTTON = [5.0, 8.0, 14.0]     # from the press of the button


def job(f):
    JOBS[f.__name__] = f
    return f


def note(where, name, what, value, examples, seeds=0, **more):
    """seeds 0: nothing in it is random. value: one number, or the numbers of all seeds."""
    many = isinstance(value, (list, tuple))
    values = [float(v) for v in value] if many else None
    entry = dict(what=what, examples=examples, seeds=seeds,
                 mean=st.mean(values) if many else value,
                 low=min(values) if many else value, high=max(values) if many else value, **more)
    if many and len(values) > 2:
        entry['median'] = st.median(values)
    RESULTS.setdefault(where, {})[name] = entry
    return entry


def r(v, digits=4):
    return [r(x, digits) for x in v] if isinstance(v, (list, tuple)) else (round(v, digits) if isinstance(v, float) and math.isfinite(v) else v if not isinstance(v, float) else str(v))


# ---------- one dial, in plain Python (float64) ----------
def one_dial(w, ys=MOVING, b=0.0):
    guess = [w * x + b for x in FLOORS]
    error = [g - y for g, y in zip(guess, ys)]
    square = [e * e for e in error]
    slopes = [2 * e * x for e, x in zip(error, FLOORS)]
    return dict(w=w, guess=guess, error=error, square=square, loss=sum(square) / 3, slopes=slopes, slope=sum(slopes) / 3, slope_b=sum(2 * e for e in error) / 3)


@job
def by_hand():
    t = torch.tensor
    loss32 = lambda w: ((w * t(FLOORS) - t(MOVING)) ** 2).mean()
    note('by_hand', 'dials', 'one dial, no bias: guesses, errors, squares, loss and slope at each setting', None, 3,
         settings=[r(one_dial(float(w))) for w in (0, 1, 2, 3, 4, 5, 6)])
    for w in (2.0, 3.0, 4.0):
        a, b = one_dial(w)['loss'], one_dial(w + 0.01)['loss']
        note('by_hand', f'nudge_at_{w:.0f}', f'loss at {w} and {w + 0.01}, and the difference divided by 0.01', (b - a) / 0.01, 3,
             before=a, after=b, float32=((loss32(w + 0.01) - loss32(w)) / 0.01).item(), exact=one_dial(w)['slope'])
    w, rows = 2.0, []
    for step in range(5):
        d = one_dial(w)
        new = w - 0.05 * d['slope']
        rows.append(dict(step=step + 1, w=w, guess=d['guess'], error=d['error'], loss=d['loss'], slope=d['slope'], nudge=-0.05 * d['slope'], new_w=new, new_loss=one_dial(new)['loss']))
        w = new
    note('by_hand', 'five_steps', 'the dial after five steps from 2 with learning rate 0.05', w, 3, steps=r(rows, 6))
    note('by_hand', 'settings_ten_dials', 'how many settings to try with 7 for each of ten dials', 7 ** 10, 0)
    DRAWINGS['steps'] = r(rows, 6)
    DRAWINGS['bowl'] = [dict(w=i / 10, loss=round(7 * (i / 10 - 3) ** 2, 4)) for i in range(0, 61)]


@job
def rates():
    """The learning rates of the figure where the ball rolls."""
    for rate in (0.002, 0.02, 0.05, 0.1, 0.14, 1 / 7, 0.15):
        w, path = 2.0, [2.0]
        close = None
        for step in range(1, 3001):
            w = w - rate * 14 * (w - 3)
            if step <= 20:
                path.append(w)
            if close is None and abs(w - 3) < 0.01:
                close = step
        note('rates', f'{rate:.4g}', f'the dial after 20 steps from 2 with learning rate {rate:.4g}', path[-1], 3,
             factor=round(1 - 14 * rate, 6), steps_until_within_0_01=close, path=r(path, 4), loss_after_20=7 * (path[-1] - 3) ** 2)


# ---------- two dials ----------
def two_dials(rate, steps, w=0.0, b=0.0):
    path = []
    for step in range(steps + 1):
        d = one_dial(w, BUTTON, b)
        path.append((w, b, d['loss'], d['slope'], d['slope_b']))
        w, b = w - rate * d['slope'], b - rate * d['slope_b']
    return path


@job
def doors():
    x, y = np.array(FLOORS), np.array(BUTTON)
    best = float(x @ y / (x @ x))
    note('doors', 'one_dial_best', 'the best single dial for 5, 8 and 14 seconds, without a bias', best, 3, **r(one_dial(best, BUTTON)))
    descent = 0.0
    for _ in range(200):
        descent -= 0.05 * one_dial(descent, BUTTON)['slope']
    note('doors', 'one_dial_trained', 'the same dial found by 200 steps with learning rate 0.05 from 0', descent, 3, loss=one_dial(descent, BUTTON)['loss'])
    path = two_dials(0.05, 5000)
    table = [dict(step=s, w=path[s][0], b=path[s][1], loss=path[s][2], slope_w=path[s][3], slope_b=path[s][4]) for s in (0, 1, 2, 3, 5, 10, 20, 50, 100, 128, 200, 500, 1000)]
    note('doors', 'two_dials_200', 'the loss after 200 steps with two dials from (0, 0), learning rate 0.05', path[200][2], 3, w=path[200][0], b=path[200][1], first_step=r(one_dial(0.0, BUTTON)), table=r(table, 6))
    note('doors', 'steps_until_0_001', 'steps from (0, 0) until the loss is below 0.001', next(i for i, p in enumerate(path) if p[2] < 0.001), 3)
    A = np.c_[x, np.ones(3)]
    flat, steep = np.linalg.eigvalsh(2 * A.T @ A / 3)
    note('doors', 'edge', 'the largest learning rate that still works with two dials (with one dial it is 1/7 = 0.1429)', 2 / steep, 3, steepest=steep, flattest=flat)
    DRAWINGS['valley'] = dict(what='w, b and loss before each step, 0 to 200, learning rate 0.05. The loss is 7u^2 + (14/3)uv + v^2 with u = w - 3, v = b - 2',
                              path=[[round(p[0], 4), round(p[1], 4), round(p[2], 6)] for p in path[:201]], rides=[FLOORS, BUTTON],
                              one_dial=round(best, 4), valley_floor='w = 3 - (b - 2) / 3')


# ---------- the chain ----------
def chain(w, b, x, y):
    times = w * x
    plus = times + b
    error = plus - y
    loss = error ** 2
    d_error = 2 * error
    return dict(times=times, plus=plus, error=error, loss=loss, blame_error=d_error, blame_plus=d_error, blame_y=-d_error, blame_b=d_error, blame_times=d_error, blame_w=d_error * x, blame_x=d_error * w)


@job
def blame():
    start = dict(w=2.0, b=1.0, x=4.0, y=14.0)
    c = chain(**start)
    note('blame', 'chain', 'one ride, 4 floors in 14 seconds, w 2 and b 1: the loss', c['loss'], 1, **c)
    leaves = {k: torch.tensor(v, requires_grad=True, dtype=torch.float64) for k, v in start.items()}
    ((leaves['w'] * leaves['x'] + leaves['b'] - leaves['y']) ** 2).backward()
    for k in start:
        moved = chain(**{**start, k: start[k] + 0.01})['loss']
        note('blame', f'nudge_{k}', f'the change of the loss divided by 0.01 when {k} moves by 0.01', (moved - c['loss']) / 0.01, 1,
             moved=moved, by_hand=c[f'blame_{k}'], pytorch=leaves[k].grad.item())
    f = lambda w: w * w
    note('blame', 'used_twice', 'y = w * w at w = 3: the change of y divided by 0.01 when w moves by 0.01', (f(3.01) - f(3.0)) / 0.01, 1, by_hand='3 + 3 = 6')
    e = torch.tensor(-5.0, requires_grad=True)
    (e * e).backward()
    note('blame', 'square_as_times', 'the square as (-5) x (-5): each side gets -5, together', e.grad.item(), 1)


# ---------- forward against forward and backward ----------
def digit_net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))


@job
def backward_time():
    torch.set_num_threads(1)
    net, loss_fn = digit_net(), nn.CrossEntropyLoss()
    weights = sum(p.numel() for p in net.parameters())
    note('backward', 'weights', 'weights and biases of the 784-32-10 network', weights, 0, sum='784 x 32 + 32 + 32 x 10 + 10')
    clock = time.perf_counter
    for batch, repeats in ((1, 3000), (64, 3000), (1024, 300)):
        x, y = torch.rand(batch, 784), torch.randint(0, 10, (batch,))
        times = {k: [] for k in ('use', 'forward', 'both')}
        for i in range(repeats + 50):
            for k in (list(times) * 2)[i % 3:i % 3 + 3]:     # another order each time
                net.zero_grad()
                t = clock()
                if k == 'use':
                    with torch.inference_mode():
                        loss_fn(net(x), y)
                elif k == 'forward':
                    loss = loss_fn(net(x), y)
                else:
                    loss_fn(net(x), y).backward()
                if i >= 50:
                    times[k].append((clock() - t) * 1e6)
        mid = {k: st.median(v) for k, v in times.items()}
        note('backward', f'batch_{batch}', 'forward and backward together, as a multiple of forward alone (medians, one core)', mid['both'] / mid['forward'], batch,
             repeats=repeats, microseconds_use=mid['use'], microseconds_forward=mid['forward'], microseconds_both=mid['both'],
             nudging_all_weights_seconds=(weights + 1) * mid['use'] / 1e6)


@job
def nudge_all():
    """Really nudge each of the 25,450 weights once, and compare with backward()."""
    torch.set_num_threads(1)
    net, loss_fn = digit_net().double(), nn.CrossEntropyLoss()
    x, y = torch.rand(64, 784, dtype=torch.float64), torch.randint(0, 10, (64,))
    start = time.process_time()
    for _ in range(101):
        net.zero_grad()
        loss_fn(net(x), y).backward()
    back = (time.process_time() - start) / 101
    grads = torch.cat([p.grad.flatten() for p in net.parameters()])
    slopes, step, runs = [], 1e-6, 1
    start = time.process_time()
    with torch.inference_mode():
        before = loss_fn(net(x), y).item()
        for p in net.parameters():
            flat = p.view(-1)
            for i in range(len(flat)):
                old = flat[i].item()
                flat[i] = old + step
                slopes.append((loss_fn(net(x), y).item() - before) / step)
                flat[i] = old
                runs += 1
    took = time.process_time() - start
    note('backward', 'nudge_all', 'seconds of processor time to get all slopes by nudging each weight once (float64, one core)', took, 64, runs=runs, forward_and_backward_seconds=back,
         largest_difference=(torch.tensor(slopes, dtype=torch.float64) - grads).abs().max().item(), largest_slope=grads.abs().max().item())


@job
def paper():
    """How many numbers autograd keeps for the way back."""
    def kept(run, weights=()):
        """The shapes of the kept tensors, each piece of memory once, the weights left out."""
        mine, sizes = {p.untyped_storage().data_ptr() for p in weights}, {}

        def look(t):
            place = t.untyped_storage().data_ptr()
            if place not in mine:
                sizes[place] = list(t.shape)
            return t
        with torch.autograd.graph.saved_tensors_hooks(look, lambda t: t):
            out = run()
        del out
        return list(sizes.values())

    def held(run):
        found = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: found.append(t) or t, lambda t: t):
            run()
        return found
    w, b = torch.tensor(2.0, requires_grad=True), torch.tensor(1.0, requires_grad=True)
    x, y = torch.tensor(4.0), torch.tensor(14.0)
    note('paper', 'chain', 'numbers kept for the way back in the chain of one ride (the 4 and the -5)', len(kept(lambda: (w * x + b - y) ** 2)), 1)
    net = digit_net()
    pictures = torch.rand(64, 784)
    sizes = kept(lambda: net(pictures), net.parameters())
    count = sum(math.prod(s) for s in sizes)
    note('paper', 'digits', 'numbers kept for the way back by the 784-32-10 network, weights not counted: the pictures, and the 32 numbers after the first layer', count, 64, kept=sizes, for_each_picture=count / 64,
         the_pictures_themselves=64 * 784, new=count - 64 * 784)     # the pictures are kept as they are, no copy is made
    there = pictures.untyped_storage().data_ptr()
    assert there in [t.untyped_storage().data_ptr() for t in held(lambda: net(pictures))], 'the pictures were copied'
    labels = torch.randint(0, 10, (64,))
    note('paper', 'digits_with_loss', 'the same with the loss step: numbers kept, weights not counted', sum(math.prod(s) for s in kept(lambda: nn.CrossEntropyLoss()(net(pictures), labels), net.parameters())), 64)
    with torch.inference_mode():
        note('paper', 'digits_inference', 'the same inside torch.inference_mode()', len(kept(lambda: net(pictures), net.parameters())), 64)


# ---------- the small autograd ----------
@job
def value_check():
    names = {}
    exec(B['value']['code'], names)
    Value = names['Value']
    rand, off, twice = random.Random(0), [], 0
    for _ in range(100):
        numbers = [rand.uniform(-1.5, 1.5) for _ in range(3)]
        ours, theirs = [Value(n) for n in numbers], [torch.tensor(n, dtype=torch.float64, requires_grad=True) for n in numbers]
        used = []
        for _ in range(8):
            i, last = rand.randrange(len(ours)), len(ours) - 1
            used += [i, last]
            if rand.random() < 0.5:
                ours.append(ours[-1] + ours[i]); theirs.append(theirs[-1] + theirs[i])
            else:
                ours.append(ours[-1] * ours[i]); theirs.append(theirs[-1] * theirs[i])
        twice += len(used) > len(set(used))
        ours[-1].backward(); theirs[-1].backward()
        right = [0.0 if t.grad is None else t.grad.item() for t in theirs[:3]]
        off.append(max(abs(o.grad - g) / max(1.0, abs(g)) for o, g in zip(ours[:3], right)))
    note('value', 'largest_difference', 'largest difference between the small autograd and PyTorch, 100 random chains of 8 sums (float64, relative above 1)', max(off), 100, seeds=1, chains_that_use_a_value_twice=twice)
    for n in (10, 15, 20):
        x = Value(1.0)
        end = x
        for _ in range(n):
            end = end + end
        t = time.perf_counter()
        end.backward()
        t = time.perf_counter() - t
        p, walked = torch.tensor(1.0, dtype=torch.float64, requires_grad=True), []
        q = p
        for _ in range(n):
            q = q + q
            q.grad_fn.register_hook(lambda *_: walked.append(1))
        q.backward()
        assert p.grad.item() == x.grad
        note('value', f'doubling_{n}', f'seconds for backward() when {n} sums in a row use the last value twice', t, 1, visits=2 ** (n + 1) - 1, grad=x.grad, sums_that_pytorch_walks_back_through=len(walked))


# ---------- the slope that piles up ----------
@job
def pile():
    def dials(clear, steps, rate=0.05):
        w, path = torch.tensor(2.0, requires_grad=True), [2.0]
        for _ in range(steps):
            loss = ((w * torch.tensor(FLOORS) - torch.tensor(MOVING)) ** 2).mean()
            if clear:
                w.grad = None
            loss.backward()
            with torch.no_grad():
                w -= rate * w.grad
            path.append(w.item())
        return path
    long = dials(False, 10000)
    note('pile', 'without_clearing', 'the dial over 10,000 steps when .grad is never cleared: lowest and highest', st.mean(long), 3, last_30=r(long[-30:], 2))
    e = RESULTS['pile']['without_clearing']
    e['low'], e['high'] = min(long), max(long)
    late = long[-1000:]
    note('pile', 'without_clearing_late', 'the same for the last 1,000 of the 10,000 steps', st.mean(late), 3)
    e = RESULTS['pile']['without_clearing_late']
    e['low'], e['high'] = min(late), max(late)
    for rate in (0.001, 0.01, 0.05, 0.1, 0.2):
        p = dials(False, 3000, rate)[-1000:]
        note('pile', f'without_clearing_rate_{rate}', f'lowest and highest dial in steps 2,001 to 3,000, learning rate {rate}', st.mean(p), 3)
        RESULTS['pile'][f'without_clearing_rate_{rate}'].update(low=min(p), high=max(p))
    w, b, path = torch.tensor(0.0, requires_grad=True), torch.tensor(0.0, requires_grad=True), []     # by_hand_autograd without its line 6
    for _ in range(10000):
        loss = ((w * torch.tensor(FLOORS) + b - torch.tensor(BUTTON)) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            w -= 0.05 * w.grad
            b -= 0.05 * b.grad
        path.append(w.item())
    note('pile', 'two_dials_without_clearing', 'w over 10,000 steps of the loop with the doors, from both dials at 0, when .grad is never cleared: lowest and highest', st.mean(path), 3, last_30=r(path[-30:], 2))
    RESULTS['pile']['two_dials_without_clearing'].update(low=min(path), high=max(path))
    w = torch.tensor(2.0, requires_grad=True)
    opt, path = SGD([w], lr=0.05, momentum=1.0), [2.0]
    for _ in range(30):
        loss = ((w * torch.tensor(FLOORS) - torch.tensor(MOVING)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        path.append(w.item())
    note('pile', 'same_as_momentum_1', 'largest gap over 30 steps between "never cleared" and SGD with clearing and momentum 1', max(abs(a - b) for a, b in zip(path, long)), 3)
    clean = dials(True, 30)
    loss = lambda p: [round(7 * (v - 3) ** 2, 4) for v in p]
    DRAWINGS['pile'] = dict(what='dial and loss before step 1 and after each of 30 steps, first data, learning rate 0.05', without_clearing=r(long[:31]), with_clearing=r(clean), loss_without=loss(long[:31]), loss_with=loss(clean))


# ---------- the optimizer race ----------
KINDS = {'SGD': (SGD, {}), 'SGD with momentum 0.9': (SGD, dict(momentum=0.9)), 'Adam': (Adam, {})}
RATES = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]


WINDOW = 500


def losses(kind, settings, rate, starts, steps, rides=(FLOORS, BUTTON), dtype=torch.float32):
    """Many starts at once. The starts don't touch each other: each has its own w and b."""
    x, y = (torch.tensor(v, dtype=dtype) for v in rides)
    w, b = (torch.tensor([s[i] for s in starts], dtype=dtype, requires_grad=True) for i in (0, 1))
    opt, out = kind([w, b], lr=rate, **settings), []
    for _ in range(steps):
        each = ((w[:, None] * x + b[:, None] - y) ** 2).mean(1)
        out.append(each.detach())
        opt.zero_grad()
        each.sum().backward()
        opt.step()
    return torch.stack(out)


def needed(column, limit=0.001):
    """The first step with a loss below the limit, and the first from which it stays there to the end of the run (500 steps at least).
    The third answer is for a loss that had settled for 500 steps and then jumped out again: the step where it had settled."""
    ok = (column < limit).tolist()
    first = next((i for i, good in enumerate(ok) if good), None)
    stays = next((i + 1 for i in range(len(ok) - 1, -1, -1) if not ok[i]), 0)
    if len(ok) - stays < WINDOW:
        stays = None
    run, settled = 0, None
    for i, good in enumerate(ok):
        run = run + 1 if good else 0
        if run == WINDOW:
            settled = i - WINDOW + 1
            break
    return first, stays, settled if settled != stays else None


def compete(rides, starts, steps):
    table = {}
    for name, (kind, settings) in KINDS.items():
        rows = []
        for rate in RATES:
            L = losses(kind, settings, rate, starts, steps, rides)
            broken = not math.isfinite(L[-1, 0].item())
            first, stays, settled = needed(L[:, 0])
            rows.append(dict(rate=rate, grows_without_end=broken, first_below=None if broken else first, stays_below=None if broken else stays))
            if settled is not None and not broken:
                rows[-1].update(settled_for_a_while_at=settled, jumped_out_at=next(i for i in range(settled, steps) if not L[i, 0] < 0.001), highest_loss_after_that=L[settled:, 0].max().item())
            if len(starts) > 1 and not broken:
                rest = [needed(L[:, i]) for i in range(1, len(starts))]
                got = [q[1] for q in rest if q[1] is not None]
                rows[-1].update(other_starts_that_arrive=len(got), other_starts=[st.median(got), min(got), max(got)] if got else None, other_starts_that_jump_out_later=sum(q[2] is not None for q in rest))
        table[name] = rows
    return table


def report(where, table, what, steps):
    for name, rows in table.items():
        good = [q for q in rows if q['stays_below'] is not None]
        best = min(good, key=lambda q: q['stays_below'])
        i = rows.index(best)
        note(where, name, f'{what}: steps from (0, 0) until the loss is below 0.001 and stays there to the end of the {steps:,} steps, at the best rate of the list', best['stays_below'], 3,
             best_rate=best['rate'], first_below=best['first_below'], one_rate_lower=rows[i - 1] if i else None, one_rate_higher=rows[i + 1] if i + 1 < len(rows) else None,
             rates_within_twice_the_best=[q['rate'] for q in good if q['stays_below'] <= 2 * best['stays_below']], all_rates=rows, steps_tried=steps)


@job
def race():
    draw = torch.Generator().manual_seed(0)
    others = (torch.rand(20, 2, generator=draw) * 10 - 5).tolist()     # w and b between -5 and 5
    report('race', compete((FLOORS, BUTTON), [(0.0, 0.0)] + others, 5000), 'rides of 1, 2 and 4 floors', 5000)
    # Adam at its default rate needs more than 5,000 steps here
    L = losses(Adam, {}, 0.001, [(0.0, 0.0)], 12000)
    note('race', 'Adam at its default 0.001', 'the same with the rate that Adam has when you give none', needed(L[:, 0])[1], 3, loss_after_1000=L[1000, 0].item())
    keep = {'SGD': 0.1, 'SGD with momentum 0.9': 0.01, 'Adam': 1.0}
    DRAWINGS['optimizers'] = dict(what='loss before each step from (0, 0), doors data', curves={f'{k}, rate {v}': r(losses(*KINDS[k], v, [(0.0, 0.0)], 150)[:, 0].tolist(), 5) for k, v in keep.items()})


@job
def race_second_knob():
    """The race lets each optimizer choose its learning rate. Momentum and Adam have a second setting, which the race leaves at its usual 0.9.
    In float64: in float32 Adam with 0.5 and rate 2 looks settled after 21 steps, but only rounding holds it there."""
    tries = {f'SGD with momentum {m}': (SGD, dict(momentum=m)) for m in (0.3, 0.5, 0.7, 0.9, 0.95)}
    tries['Adam, first setting 0.5'] = (Adam, dict(betas=(0.5, 0.999)))
    for name, x, steps in (('rides of 1, 2 and 4 floors', FLOORS, 1000), ('rides of 5, 6 and 8 floors', [5.0, 6.0, 8.0], 2500)):
        for kind, (make, settings) in tries.items():
            found = []
            for rate in RATES:
                L = losses(make, settings, rate, [(0.0, 0.0)], steps, (x, [3 * v + 2 for v in x]), torch.float64)[:, 0]
                stays = needed(L)[1] if math.isfinite(L[-1].item()) else None
                if stays is not None:
                    found.append((stays, rate))
            best = min(found) if found else (None, None)
            note('race_second_knob', f'{name}: {kind}', f'steps until the loss is below 0.001 and stays there to the end of the {steps:,} steps, at the best of the twelve rates', best[0], 3, best_rate=best[1], steps_tried=steps)


@job
def first_steps():
    """The first three steps of each optimizer from (0, 0), doors data: what momentum and Adam do with the same slopes."""
    x, y = torch.tensor(FLOORS), torch.tensor(BUTTON)
    for name, rate in (('SGD', 0.01), ('SGD with momentum 0.9', 0.01), ('Adam', 0.5)):
        kind, settings = KINDS[name]
        w, b = torch.zeros((), requires_grad=True), torch.zeros((), requires_grad=True)
        opt, rows = kind([w, b], lr=rate, **settings), []
        for step in range(1, 4):
            loss = ((w * x + b - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            before = w.item(), b.item()
            opt.step()
            rows.append(dict(step=step, slope_w=w.grad.item(), slope_b=b.grad.item(), move_w=w.item() - before[0], move_b=b.item() - before[1], w=w.item(), b=b.item()))
        note('first_steps', name, f'w after three steps from (0, 0), learning rate {rate}', w.item(), 3, steps=[{k: r(v) for k, v in q.items()} for q in rows])


@job
def race_long_valley():
    """The same rule, but rides of 5, 6 and 8 floors: the valley is much longer and narrower."""
    x = [5.0, 6.0, 8.0]
    y = [3 * v + 2 for v in x]
    A = np.c_[x, np.ones(3)]
    flat, steep = np.linalg.eigvalsh(2 * A.T @ A / 3)
    report('race_long_valley', compete((x, y), [(0.0, 0.0)], 12000), 'rides of 5, 6 and 8 floors, same rule', 12000)
    note('race_long_valley', 'shape', 'how many times steeper the valley is across than along (rides of 1, 2 and 4 floors: 39)', steep / flat, 3, edge=2 / steep)


# ---------- penguins ----------
def birds():
    d = pd.read_csv(DATA / 'penguins.csv')
    return d.flipper_length_mm.to_numpy(float), d.body_mass_g.to_numpy(float) / 1000, d


def same_split():
    """The split of the post: shuffled by pandas with random_state=0, 267 to learn from and 66 new ones."""
    d = pd.read_csv(DATA / 'penguins.csv').sample(frac=1, random_state=0)
    x, y = d.flipper_length_mm.to_numpy(float), d.body_mass_g.to_numpy(float) / 1000
    return x[:267], y[:267], x[267:], y[267:], d


def start():
    torch.manual_seed(0)
    m = nn.Linear(1, 1)
    return m.weight.item(), m.bias.item()


def ahead(x, y, rate, w, b, steps):
    """w and b after many steps at once (float64): each step is the same linear map, so its power does all of them."""
    n = len(x)
    A = np.c_[x, np.ones(n)]
    H, g = 2 * A.T @ A / n, 2 * A.T @ y / n
    M = np.eye(3)
    M[:2, :2] -= rate * H
    M[:2, 2] = rate * g
    v = np.linalg.matrix_power(M, steps) @ np.array([w, b, 1.0])
    return v[0], v[1]


@job
def penguins_raw():
    x, y, nx, ny, _ = same_split()
    X, Y = torch.tensor(x, dtype=torch.float32)[:, None], torch.tensor(y, dtype=torch.float32)[:, None]
    torch.manual_seed(0)
    m = nn.Linear(1, 1)
    opt, rows = SGD(m.parameters(), lr=0.05), []
    for step in range(1, 15):
        w, b = m.weight.item(), m.bias.item()
        loss = nn.functional.mse_loss(m(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        rows.append(dict(step=step, w=w, b=b, loss=loss.item(), slope_w=m.weight.grad.item(), slope_b=m.bias.grad.item()))
    bad = lambda v: not math.isfinite(v)
    note('penguins_raw', 'first_inf', 'the first step whose loss is too big for float32 (learning rate 0.05, millimetres and kilograms)', next(q['step'] for q in rows if bad(q['loss'])), 267, seeds=1)
    note('penguins_raw', 'first_nan', 'the first step whose loss is nan', next(q['step'] for q in rows if math.isnan(q['loss'])), 267, seeds=1)
    DRAWINGS['nan'] = [{k: v if isinstance(v, int) else str(v) if bad(v) else float(f'{v:.6g}') for k, v in q.items()} for q in rows]
    A = np.c_[x, np.ones(267)]
    flat, steep = np.linalg.eigvalsh(2 * A.T @ A / 267)
    note('penguins_raw', 'largest_rate', 'the largest learning rate that does not blow up on raw millimetres', 2 / steep, 267, steepest=steep, flattest=flat, factor_at_0_05=1 - 0.05 * steep)
    best_w, best_b = np.linalg.lstsq(A, y, rcond=None)[0]
    miss = lambda w, b: float(np.abs(w * nx + b - ny).mean())
    note('penguins_raw', 'best_line', 'average miss on the 66 new birds of the best straight line (solved, not trained), kg', miss(best_w, best_b), 66, w=best_w, b=best_b)
    w0, b0 = start()
    table = []
    for steps in (10, 200, 1000, 10_000, 100_000, 1_000_000, 10_000_000, 20_000_000, 50_000_000):
        w, b = ahead(x, y, 2e-5, w0, b0, steps)
        table.append(dict(steps=steps, w=w, b=b, miss=miss(w, b), training_loss=float(((w * x + b - y) ** 2).mean())))
    note('penguins_raw', 'tiny_rate_200', 'average miss on 66 new birds after 200 steps with learning rate 0.00002 on raw millimetres, kg', table[1]['miss'], 66, seeds=1, table=table)
    # a check by really taking the steps, in float32 as in the post
    torch.manual_seed(0)
    m = nn.Linear(1, 1)
    opt = SGD(m.parameters(), lr=2e-5)
    for _ in range(10_000):
        opt.zero_grad()
        nn.functional.mse_loss(m(X), Y).backward()
        opt.step()
    note('penguins_raw', 'tiny_rate_10000_really_taken', 'the same after 10,000 steps, really taken with PyTorch', miss(m.weight.item(), m.bias.item()), 66, seeds=1, w=m.weight.item(), b=m.bias.item())
    fit = lambda x, w, b: float(((w * x + b - y) ** 2).mean())
    goal = 1.01 * fit(x, best_w, best_b)
    # really taken, one after the other, in plain Python with 16 digits (float64). PyTorch's usual numbers get stuck before: see penguins_raw_in_pytorch
    (hww, hwb), (_, hbb) = (2 * A.T @ A / 267).tolist()
    gw, gb = (2 * A.T @ y / 267).tolist()
    w, b, steps = w0, b0, 0
    while fit(x, w, b) > goal:
        for _ in range(10_000):
            w, b = w - 2e-5 * (hww * w + hwb * b - gw), b - 2e-5 * (hwb * w + hbb * b - gb)
        steps += 10_000
    jump = ahead(x, y, 2e-5, w0, b0, steps)
    note('penguins_raw', 'tiny_rate_until_good', 'steps (counted in blocks of 10,000) until the loss is within 1% of the best possible one, learning rate 0.00002, raw millimetres', steps, 267, seeds=1, miss_on_new_birds=miss(w, b), w=w, b=b, same_with_matrix_power=[float(v) for v in jump])
    z = (x - x.mean()) / x.std(ddof=1)
    zn = (nx - x.mean()) / x.std(ddof=1)
    for rate in (0.05, 0.5):
        steps = next(k for k in range(1, 5000) if fit(z, *ahead(z, y, rate, w0, b0, k)) < goal)
        w, b = ahead(z, y, rate, w0, b0, steps)
        note('penguins_raw', f'standardised_until_good_{rate}', f'the same with standardised millimetres and learning rate {rate}', steps, 267, seeds=1, miss_on_new_birds=float(np.abs(w * zn + b - ny).mean()))
    e = np.linalg.eigvalsh(2 * np.c_[z, np.ones(267)].T @ np.c_[z, np.ones(267)] / 267)
    note('penguins_raw', 'largest_rate_standardised', 'the largest learning rate that does not blow up on standardised millimetres', 2 / e[-1], 267)


@job
def penguins_raw_in_pytorch():
    """The tiny rate again, with the numbers that the post uses (float32): every step really taken by PyTorch, until nothing moves any more. That happens after nearly 8 million steps, so this one job takes about 20 minutes."""
    x, y, *_ = same_split()
    X, Y = torch.tensor(x, dtype=torch.float32)[:, None], torch.tensor(y, dtype=torch.float32)[:, None]
    fit = lambda w, b: float(((w * x + b - y) ** 2).mean())
    best = fit(*np.linalg.lstsq(np.c_[x, np.ones(267)], y, rcond=None)[0])
    torch.manual_seed(0)
    m = nn.Linear(1, 1)
    w, b, rows, before = m.weight, m.bias, [], None
    for block in range(1, 201):
        for _ in range(100_000):     # the five lines, without the helpers around them
            slopes = torch.autograd.grad(nn.functional.mse_loss(nn.functional.linear(X, w, b), Y), (w, b))
            with torch.no_grad():
                w.add_(slopes[0], alpha=-2e-5)
                b.add_(slopes[1], alpha=-2e-5)
        now = w.item(), b.item()
        rows.append(dict(steps=block * 100_000, w=now[0], b=now[1], loss=fit(*now), above_the_best=fit(*now) / best - 1))
        print(rows[-1], file=sys.stderr, flush=True)
        if now == before:
            break
        before = now
    note('penguins_raw_in_pytorch', 'stands_still', 'how far the loss is above the best possible one when training stops moving, as a share: PyTorch\'s usual float32, learning rate 0.00002, raw millimetres', rows[-1]['above_the_best'], 267, seeds=1,
         the_same_after=rows[-2]['steps'], lowest_loss=best, table=rows[9::10] + rows[-2:])


@job
def penguins_raw_rounding():
    """Why it stands still: from the place where penguins_raw_in_pytorch stopped, one more nudge against the smallest change that float32 can hold there."""
    x, y, *_ = same_split()
    X, Y = torch.tensor(x, dtype=torch.float32)[:, None], torch.tensor(y, dtype=torch.float32)[:, None]
    last = RESULTS['penguins_raw_in_pytorch']['stands_still']['table'][-1]
    m = nn.Linear(1, 1)
    with torch.no_grad():
        m.weight.fill_(last['w'])
        m.bias.fill_(last['b'])
    opt = SGD(m.parameters(), lr=2e-5)
    for _ in range(1000):
        loss = nn.functional.mse_loss(m(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert (m.weight.item(), m.bias.item()) == (last['w'], last['b'])
    for name, p in (('w', m.weight), ('b', m.bias)):
        nudge, half = 2e-5 * abs(p.grad.item()), float(np.spacing(np.abs(p.detach().numpy().ravel()[0]))) / 2
        assert nudge < half
        note('penguins_raw_rounding', name, f'the nudge of {name} where training stands still. It is smaller than half of the last step that float32 can make there, so the sum is rounded back to the old {name}', nudge, 267, seeds=1, stands_at=p.item(), half_of_the_last_step=half)


@job
def penguins_raw_adam():
    """The rival that the 8 million steps leave out: Adam on raw millimetres. Twelve rates at once, each with its own w and b (float64)."""
    x, y, *_ = same_split()
    n, w0, b0 = len(x), *start()
    xx, xm, xy, ym, yy = (x @ x) / n, x.mean(), (x @ y) / n, y.mean(), (y @ y) / n      # all that the loss needs to know about the birds
    best = np.linalg.lstsq(np.c_[x, np.ones(n)], y, rcond=None)[0]
    goal = 1.01 * float(((best[0] * x + best[1] - y) ** 2).mean())
    pairs = [[torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (w0, b0)] for _ in RATES]
    opt, steps, first, bad = Adam([dict(params=p, lr=rate) for p, rate in zip(pairs, RATES)]), 20_000, [None] * len(RATES), [0] * len(RATES)
    for step in range(steps):
        w, b = torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])
        loss = w * w * xx + 2 * w * b * xm + b * b - 2 * w * xy - 2 * b * ym + yy
        for i, good in enumerate((loss < goal).tolist()):
            if good and first[i] is None:
                first[i] = step
            if not good:
                bad[i] = step + 1
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    got = [(f, rate) for f, rate in zip(first, RATES) if f is not None]
    note('penguins_raw_adam', 'first_within_1_percent', 'steps until the loss is within 1% of the best possible one for the first time, Adam on raw millimetres at the best of twelve rates', min(got)[0], 267, seeds=1, best_rate=min(got)[1],
         all_rates=[dict(rate=rate, first=f, last_step_above=b if b < steps else None) for rate, f, b in zip(RATES, first, bad)], steps_tried=steps)


@job
def penguins():
    x, y, d = birds()
    species = d.species.to_numpy()
    note('penguins', 'birds', 'birds with all their measurements', len(d), len(d), **{k: int(v) for k, v in d.species.value_counts().items()})
    model, average, solved, both, kind = [], [], [], [], []
    for seed in range(100):
        g = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(x), generator=g).numpy()
        tr, te = order[:267], order[267:]
        mean, spread = x[tr].mean(), x[tr].std(ddof=1)
        X, Y = torch.tensor((x[tr] - mean) / spread, dtype=torch.float32)[:, None], torch.tensor(y[tr], dtype=torch.float32)[:, None]
        N = torch.tensor((x[te] - mean) / spread, dtype=torch.float32)[:, None]
        torch.manual_seed(seed)
        m = nn.Linear(1, 1)
        opt = SGD(m.parameters(), lr=0.05)
        for _ in range(200):
            loss = nn.functional.mse_loss(m(X), Y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.inference_mode():
            model.append(float(np.abs(m(N)[:, 0].numpy() - y[te]).mean()))
        average.append(float(np.abs(y[tr].mean() - y[te]).mean()))
        means = {s: y[tr][species[tr] == s].mean() for s in set(species)}
        kind.append(float(np.mean([abs(means[s] - v) for s, v in zip(species[te], y[te])])))
        w, b = np.polyfit(x[tr], y[tr], 1)
        solved.append(float(np.abs(w * x[te] + b - y[te]).mean()))
        both.append(model[-1] < average[-1])
    note('penguins', 'model', 'average miss on 66 birds it has not seen, kg: line trained on 267 others', model, 66, seeds=100, better_than_average_bird=sum(both))
    note('penguins', 'average_bird', 'the same birds, always guessing the average of the 267', average, 66, seeds=100)
    note('penguins', 'average_of_its_kind', 'the same birds, always guessing the average of its own kind (Adelie, Gentoo or Chinstrap) among the 267', kind, 66, seeds=100, line_is_better=sum(a < b for a, b in zip(model, kind)))
    note('penguins', 'solved_line', 'the same birds, the best straight line solved exactly', solved, 66, seeds=100)
    # the split of the post
    x, y, nx, ny, d = same_split()
    mean, spread = x.mean(), x.std(ddof=1)
    w, b = ahead((x - mean) / spread, y, 0.05, *start(), 200)
    miss, avg = float(np.abs(w * (nx - mean) / spread + b - ny).mean()), float(np.abs(y.mean() - ny).mean())
    note('penguins', 'model_split_of_the_post', 'average miss on the 66 new birds of the split in the post, kg', miss, 66, seeds=1, w=w, b=b, mean_mm=mean, spread_mm=spread, w_in_kg_per_mm=w / spread, b_in_kg=b - w * mean / spread, average_bird=avg, average_kilos=y.mean())
    DRAWINGS['penguins'] = dict(what='flipper in mm, weight in grams, 1 for a bird held out in the split of the post, all in the shuffled order of the post', points=[[int(a), round(k * 1000), int(i >= 267)] for i, (a, k) in enumerate(zip(np.r_[x, nx], np.r_[y, ny]))],
                                species=''.join(s[0] for s in d.species), line=dict(kg_per_mm=round(w / spread, 6), kg_at_0=round(b - w * mean / spread, 5)), average_bird=round(float(y.mean()), 4),
                                ends=[[v, round(b + w * (v - mean) / spread, 3)] for v in (int(np.r_[x, nx].min()), int(np.r_[x, nx].max()))])


@job
def standardised():
    """The first steps with standardised flippers, and what standardising does to three birds."""
    x, y, *_ = same_split()
    mean, spread = x.mean(), x.std(ddof=1)
    X, Y = torch.tensor((x - mean) / spread, dtype=torch.float32)[:, None], torch.tensor(y, dtype=torch.float32)[:, None]
    torch.manual_seed(0)
    m = nn.Linear(1, 1)
    opt, rows = SGD(m.parameters(), lr=0.05), []
    for step in range(1, 201):
        w, b = m.weight.item(), m.bias.item()
        loss = nn.functional.mse_loss(m(X), Y)
        opt.zero_grad()
        loss.backward()
        rows.append(dict(step=step, w=w, b=b, loss=loss.item(), slope_w=m.weight.grad.item(), slope_b=m.bias.grad.item()))
        opt.step()
    keep = [q for q in rows if q['step'] in (1, 2, 3, 4, 5, 10, 20, 44, 100, 200)]
    note('standardised', 'loss_after_200', 'training loss before step 200 with standardised flippers, learning rate 0.05', rows[-1]['loss'], 267, seeds=1, steps=[{k: r(v) for k, v in q.items()} for q in keep])
    DRAWINGS['standardised'] = dict(mean_mm=round(mean, 2), spread_mm=round(spread, 2), smallest_mm=int(x.min()), largest_mm=int(x.max()), smallest=round((x.min() - mean) / spread, 2), largest=round((x.max() - mean) / spread, 2),
                                    birds=[dict(mm=int(v), standardised=round((v - mean) / spread, 2), grams=round(k * 1000)) for v, k in zip(x[:3], y[:3])], steps=[{k: r(v) for k, v in q.items()} for q in keep])


# ---------- two rounds of the five lines, for the film ----------
@job
def five():
    X, Y = torch.tensor(FLOORS)[:, None], torch.tensor(BUTTON)[:, None]
    torch.manual_seed(0)
    m = nn.Linear(1, 1)
    with torch.inference_mode():
        before = m(torch.tensor([[7.0]])).item()
    opt, rows = SGD(m.parameters(), lr=0.05), []
    grad = lambda p: None if p.grad is None else p.grad.item()
    for step in range(1, 201):
        q = dict(step=step, w=m.weight.item(), b=m.bias.item(), grad_w_before=grad(m.weight), grad_b_before=grad(m.bias))
        guess = m(X)
        loss = nn.functional.mse_loss(guess, Y)
        opt.zero_grad()
        q['grad_w_cleared'] = grad(m.weight)
        loss.backward()
        q.update(guess=guess[:, 0].tolist(), loss=loss.item(), grad_w=grad(m.weight), grad_b=grad(m.bias))
        opt.step()
        q.update(new_w=m.weight.item(), new_b=m.bias.item())
        rows.append(q)
    DRAWINGS['five'] = [r(q, 4) if not isinstance(q, dict) else {k: r(v, 4) for k, v in q.items()} for q in rows[:3] + rows[-1:]]
    with torch.inference_mode():
        seven = m(torch.tensor([[7.0]])).item()
    note('five', 'seven_floors', 'the guess for 7 floors after 200 rounds, from PyTorch\'s own start with seed 0', seven, 3, seeds=1, w=m.weight.item(), b=m.bias.item(), start_w=rows[0]['w'], start_b=rows[0]['b'], before_training=before)
    ends = []
    for seed in range(100):
        torch.manual_seed(seed)
        m = nn.Linear(1, 1)
        w, b = two_dials(0.05, 200, m.weight.item(), m.bias.item())[-1][:2]
        ends.append(7 * w + b)
    note('five', 'seven_floors_100_starts', 'the same from 100 random starts', ends, 3, seeds=100)


# ---------- older code, and the first errors that a beginner meets ----------
def try_out(where, tries):
    """What each line gives, or the error or warning that it brings."""
    for name, f in tries.items():
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always')
            try:
                got, error = str(f()), None
            except Exception as e:
                got, error = None, f'{type(e).__name__}: {str(e)[:160]}'
        RESULTS.setdefault(where, {})[name] = dict(gives=got, error=error, warning=str(seen[0].message)[:220] if seen else None)
    RESULTS[where]['version'] = torch.__version__.split('+')[0]


@job
def first_errors():
    whole = torch.tensor([1, 2, 4])
    rides = torch.tensor([[1.0, 3.0], [2.0, 6.0], [4.0, 12.0]])

    class Forgot(nn.Module):
        def __init__(self):
            self.line = nn.Linear(1, 1)
    try_out('first_errors', {
        'torch.tensor([1, 2, 4]).dtype': lambda: whole.dtype, 'torch.tensor([1., 2., 4.]).dtype': lambda: torch.tensor(FLOORS).dtype,
        'torch.tensor(2, requires_grad=True)': lambda: torch.tensor(2, requires_grad=True), '2.0 * torch.tensor([1, 2, 4])': lambda: 2.0 * whole,
        'nn.Linear(1, 1) on whole numbers': lambda: nn.Linear(1, 1)(whole[:, None]),
        'rides[0]': lambda: rides[0], 'rides[:, 0]': lambda: rides[:, 0], 'rides[0, 1]': lambda: rides[0, 1],
        'a class without super().__init__()': Forgot})


@job
def old_code():
    from torch.autograd import Variable
    x, w = torch.tensor([1.0, 2.0]), torch.tensor(2.0, requires_grad=True)
    loss = (w * 4 + 1 - 14) ** 2

    def nudge():
        v = torch.tensor(2.0, requires_grad=True)
        ((v * 4) ** 2).backward()
        v -= 0.05 * v.grad

    def new_box():
        v = torch.tensor(2.0, requires_grad=True)
        ((v * 4) ** 2).backward()
        v = v - 0.05 * v.grad
        ((v * 4) ** 2).backward()
        return f'v.grad is {v.grad}'

    def twice():
        c = (w * 4) ** 2
        c.backward()
        c.backward()
    tries = {'Variable(x)': lambda: Variable(x), 'Variable(x, volatile=True)': lambda: Variable(x, volatile=True), 'loss.data[0]': lambda: loss.data[0], 'loss.item()': lambda: loss.item(),
             'nn.MSELoss(size_average=False)': lambda: nn.MSELoss(size_average=False)(x, x + 1), 'nn.MSELoss(reduction="sum")': lambda: nn.MSELoss(reduction='sum')(x, x + 1),
             'torch.nn.functional.sigmoid(x)': lambda: nn.functional.sigmoid(x), 'torch.sigmoid(x)': lambda: torch.sigmoid(x), 'x.cuda() without an NVIDIA card': lambda: x.cuda(), 'x.to("cpu")': lambda: x.to('cpu'),
             'w -= 0.05 * w.grad without no_grad': nudge, 'w = w - 0.05 * w.grad without no_grad, one round later': new_box, 'backward() twice on one loss': twice,
             'nn.MSELoss() on [3, 1] and [3]': lambda: nn.MSELoss()(torch.tensor([[5.0], [8.0], [14.0]]), torch.tensor([5.0, 8.0, 14.0]))}
    try_out('old_code', tries)


# ---------- the three things to change ----------
@job
def changes():
    """Runs the blocks of the post with the change that the last section asks for."""
    import contextlib
    import io

    def printed(names, edits, start):
        box = io.StringIO()
        with contextlib.redirect_stdout(box), warnings.catch_warnings():
            warnings.simplefilter('error')
            for name in names:
                b = {k: v for k, v in B[name].items()}
                for block, old, new in edits:
                    if block == name:
                        assert b['code'].count(old) == 1, old
                        b['code'] = b['code'].replace(old, new)
                exec(b['ready'], start)
                if name == 'penguins_load':
                    start['HOME'] = str(DATA) + '/'
                exec(b['code'] + '\n' + b['after'], start)
        return box.getvalue().rstrip().split('\n')
    out = {}
    for rate in ('0.1', '0.15'):
        out[f'1: rate {rate}'] = printed(['guess', 'descent'], [('descent', '0.05', rate)], {})
    out['2: the ride of 4 floors takes 20 s'] = printed(['guess', 'parts', 'train'], [('parts', '[14.]', '[20.]')], {})
    twenty = 'kilos, new_kilos = kilos.split([267, 66])'
    out['3: learn from 20 birds only'] = printed(['guess', 'parts', 'penguins_load', 'standardise', 'penguins_train', 'penguins_test'], [('penguins_load', twenty, twenty + '\nflipper, kilos = flipper[:20], kilos[:20]')], {})
    RESULTS['changes'] = out
    # two changes to the five lines themselves: the rides with the doors, seed 0
    X, Y = torch.tensor(FLOORS)[:, None], torch.tensor(BUTTON)[:, None]
    for name, how, clear, steps in (('zero_grad() left out', 'mean', False, 10_000), ('reduction="sum" at the same rate', 'sum', True, 200)):
        torch.manual_seed(0)
        m, loss_fn, w = nn.Linear(1, 1), nn.MSELoss(reduction=how), []
        opt = SGD(m.parameters(), lr=0.05)
        for _ in range(steps):
            loss = loss_fn(m(X), Y)
            if clear:
                opt.zero_grad()
            loss.backward()
            opt.step()
            w.append(m.weight.item())
        ok = all(map(math.isfinite, w)) and max(map(abs, w)) < 1e6
        RESULTS['changes'][name] = dict(what=f'the weight during {steps} rounds of the five lines, learning rate 0.05', lowest=min(w) if ok else None, highest=max(w) if ok else None, explodes=not ok)
    flat, steep = np.linalg.eigvalsh(2 * np.c_[FLOORS, np.ones(3)].T @ np.c_[FLOORS, np.ones(3)])
    RESULTS['changes']['reduction="sum" at the same rate']['largest_rate_that_works'] = 2 / steep
    x, y, _ = birds()
    few = []
    for seed in range(100):
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed)).numpy()
        tr, te = order[:20], order[267:]
        w, b = np.polyfit(x[tr], y[tr], 1)
        few.append(float(np.abs(w * x[te] + b - y[te]).mean()))
    RESULTS['changes']['20 birds, 100 splits'] = dict(what='average miss on 66 new birds of the best line through 20 birds, kg', examples=66, seeds=100, mean=st.mean(few), low=min(few), high=max(few))


if __name__ == '__main__':
    os.chdir(HERE)
    for path, store in (('results.json', RESULTS), ('drawings.json', DRAWINGS)):
        if Path(path).exists():
            store.update(json.loads(Path(path).read_text()))
    for name in sys.argv[1:] or JOBS:
        t = time.time()
        RESULTS.pop({'backward_time': '', 'nudge_all': '', 'value_check': 'value'}.get(name, name), None)     # the first two share one entry
        JOBS[name]()
        print(f'{name}: {time.time() - t:.1f} s', flush=True)
    order = ['by_hand', 'rates', 'doors', 'blame', 'backward', 'paper', 'value', 'pile', 'five', 'penguins_raw', 'penguins_raw_in_pytorch', 'penguins_raw_rounding', 'penguins_raw_adam', 'standardised', 'penguins', 'race', 'race_second_knob', 'first_steps', 'race_long_valley', 'first_errors', 'old_code', 'changes']
    RESULTS = {k: RESULTS[k] for k in order if k in RESULTS}      # the order of the post
    Path('results.json').write_text(json.dumps(RESULTS, indent=1, ensure_ascii=False) + '\n')
    Path('drawings.json').write_text(json.dumps(DRAWINGS, separators=(',', ':'), ensure_ascii=False) + '\n')
