"""Every piece of code of the post, in the order of the post.

ready: what has to exist first (a cell of its own in the notebook, not shown in the post)
code:  the lines that the post shows (used_twice, exact, penguins_train and optimizers are only in the notebook)
after: the lines that print the result, when they are not part of the code
"""
B = {}


def block(name, ready, code, after=''):
    B[name] = {k: v.strip('\n') for k, v in dict(ready=ready, code=code, after=after).items()}


# ---------- Part 1: one dial ----------
block('guess', '', '''
import torch

floors = torch.tensor([1., 2., 4.])
seconds = torch.tensor([3., 6., 12.])

w = 2.0
guess = w * floors
print(guess)
''')

block('shapes', '', '''
one = torch.tensor(3.)
floors = torch.tensor([1., 2., 4.])
rides = torch.tensor([[1., 3.],
                      [2., 6.],
                      [4., 12.]])
days = torch.stack([rides, rides])

for thing in [one, floors, rides, days]:
    print(thing.shape)
''')

block('loss', '', '''
guess = w * floors
error = guess - seconds
square = error ** 2
loss = square.mean()

print(error)
print(square)
print(loss)
''')

block('try_all', '', '''
for w in range(7):
    guess = w * floors
    error = guess - seconds
    loss = (error ** 2).mean()
    print(w, loss.item())
''')

# ---------- Part 2: downhill ----------
block('nudge', '', '''
def loss_at(w):
    error = w * floors - seconds
    return (error ** 2).mean()

before = loss_at(2.0)
after = loss_at(2.01)
print(before, after)
print((after - before) / 0.01)
''')

block('exact', '', '''
w = 2.0
guess = w * floors
error = guess - seconds
slopes = 2 * error * floors

print(slopes)
print(slopes.mean())
''')

block('descent', '', '''
w = 2.0
for step in range(5):
    guess = w * floors
    error = guess - seconds
    loss = (error ** 2).mean()
    slope = (2 * error * floors).mean()
    w = w - 0.05 * slope
    print(f"loss {loss:.4f} new w {w:.4f}")
''')

block('two_dials', '', '''
seconds = torch.tensor([5., 8., 14.])
w, b = 0.0, 0.0
for step in range(1, 201):
    guess = w * floors + b
    error = guess - seconds
    loss = (error ** 2).mean()
    slope_w = (2 * error * floors).mean()
    slope_b = (2 * error).mean()
    w = w - 0.05 * slope_w
    b = b - 0.05 * slope_b
    if step in [1, 2, 10, 50, 100, 200]:
        print(step, f"loss {loss:.4f}",
              f"w {w:.2f} b {b:.2f}")
''')

# ---------- Part 3: who is to blame ----------
block('autograd', '', '''
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

guess = w * 4 + b
error = guess - 14
loss = error ** 2
print(loss)

loss.backward()
print(w.grad, b.grad)
''')

block('used_twice', '', '''
w = torch.tensor(3.0, requires_grad=True)
y = w * w
y.backward()
print(w.grad)
''')

block('value', '', '''
class Value:
    def __init__(self, number, paper=()):
        self.number = number
        self.grad = 0.0
        self.paper = paper

    def __add__(self, other):
        total = self.number + other.number
        paper = [(self, 1.0), (other, 1.0)]
        return Value(total, paper)

    def __mul__(self, other):
        total = self.number * other.number
        paper = [(self, other.number),
                 (other, self.number)]
        return Value(total, paper)

    def backward(self, blame=1.0):
        self.grad += blame
        for value, slope in self.paper:
            value.backward(blame * slope)
''', '''
w, b = Value(2.0), Value(1.0)
error = w * Value(4.0) + b + Value(-14.0)
loss = error * error
loss.backward()
print(loss.number, w.grad, b.grad)
''')

block('by_hand_autograd', '''
floors = torch.tensor([1., 2., 4.])
seconds = torch.tensor([5., 8., 14.])
''', '''
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
for step in range(200):
    guess = w * floors + b
    loss = ((guess - seconds) ** 2).mean()
    w.grad, b.grad = None, None
    loss.backward()
    with torch.no_grad():
        w -= 0.05 * w.grad
        b -= 0.05 * b.grad
''', '''
print(f"w {w:.2f} b {b:.2f}")
''')

block('pile', '', '''
w = torch.tensor(2.0, requires_grad=True)

for turn in range(2):
    loss = (w * 4 + 1 - 14) ** 2
    loss.backward()
    print(w.grad)
''')

block('forgot', '''
floors = torch.tensor([1., 2., 4.])
seconds = torch.tensor([3., 6., 12.])
''', '''
w = torch.tensor(2.0, requires_grad=True)
for step in range(12):
    guess = w * floors
    loss = ((guess - seconds) ** 2).mean()
    # w.grad = None is missing here
    loss.backward()
    with torch.no_grad():
        w -= 0.05 * w.grad
    print(f"{w:.2f}", end="  ")
''')

# ---------- Part 4: the PyTorch way ----------
block('parts', '', '''
from torch import nn

floors = torch.tensor([[1.], [2.], [4.]])
seconds = torch.tensor([[5.], [8.], [14.]])

torch.manual_seed(0)
model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.05)
''', '''
print(floors.shape)
print(f"w {model.weight.item():.4f} b {model.bias.item():.4f}")
''')

block('shape_trap', '', '''
guess = torch.tensor([[5.], [8.], [14.]])
answers = torch.tensor([5., 8., 14.])
error = guess - answers

print(guess.shape, answers.shape)
print(error)
print((error ** 2).mean())
''')

block('train', '', '''
for step in range(200):
    guess = model(floors)
    loss = loss_fn(guess, seconds)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
''', '''
print(f"w {model.weight.item():.3f}",
      f"b {model.bias.item():.3f}")
print(f"loss {loss.item():.6f}")
''')

block('use', '', '''
with torch.inference_mode():
    print(model(torch.tensor([[7.]])))

torch.save(model.state_dict(), "elevator.pt")

again = nn.Linear(1, 1)
saved = torch.load("elevator.pt")
again.load_state_dict(saved)
''', '''
with torch.inference_mode():
    print(again(torch.tensor([[7.]])))
''')

block('klass', '', '''
class Elevator(nn.Module):
    def __init__(self):
        super().__init__()
        self.line = nn.Linear(1, 1)

    def forward(self, floors):
        return self.line(floors)

torch.manual_seed(0)
model = Elevator()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.05)
''', '''
for step in range(200):
    guess = model(floors)
    loss = loss_fn(guess, seconds)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print(model)
with torch.inference_mode():
    print(model(torch.tensor([[7.]])))
''')

# ---------- Part 5: real birds ----------
block('penguins_load', '''
import pandas as pd
HOME = "https://raw.githubusercontent.com/arunslb123/arunprakashai/main/public/data/pytorch/"
''', '''
birds = pd.read_csv(HOME + "penguins.csv")
birds = birds.sample(frac=1, random_state=0)

flipper = birds[["flipper_length_mm"]].values
kilos = birds[["body_mass_g"]].values / 1000
flipper = torch.tensor(
    flipper, dtype=torch.float32)
kilos = torch.tensor(
    kilos, dtype=torch.float32)

flipper, new_flipper = flipper.split([267, 66])
kilos, new_kilos = kilos.split([267, 66])
''', '''
print(flipper.shape, new_flipper.shape)
print(flipper[0], kilos[0])
''')

block('penguins_fail', '', '''
torch.manual_seed(0)
model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.05)

for step in range(13):
    guess = model(flipper)
    loss = loss_fn(guess, kilos)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"{loss:.2g}")
''')

block('standardise', '', '''
mean = flipper.mean()
spread = flipper.std()
x = (flipper - mean) / spread
''')

block('penguins_train', '', '''
torch.manual_seed(0)
model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.05)

for step in range(200):
    guess = model(x)
    loss = loss_fn(guess, kilos)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
''')

block('penguins_test', '', '''
x = (new_flipper - mean) / spread
with torch.inference_mode():
    guess = model(x)
miss = (guess - new_kilos).abs().mean()
''', '''
average = kilos.mean()
print(f"mean {mean:.1f} mm, spread {spread:.1f} mm")
print(f"w {model.weight.item():.3f}  b {model.bias.item():.3f}")
print(f"the model: off by {miss:.2f} kg")
print("always the average:",
      f"off by {(average - new_kilos).abs().mean():.2f} kg")
print(f"first new bird: {new_flipper[0].item():.0f} mm,",
      f"guess {guess[0].item():.2f} kg,")
print(f"  really {new_kilos[0].item():.2f} kg")
''')

block('optimizers', '''
from torch.optim import SGD, Adam
floors = torch.tensor([[1.], [2.], [4.]])
seconds = torch.tensor([[5.], [8.], [14.]])
''', '''
def steps_needed(kind, **settings):
    model = nn.Linear(1, 1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = kind(model.parameters(), **settings)
    for step in range(1, 501):
        loss = loss_fn(model(floors), seconds)
        if not loss < 0.001:  # also true for nan
            last_bad = step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return last_bad
''', '''
print(steps_needed(SGD, lr=0.1))
print(steps_needed(SGD, lr=0.01, momentum=0.9))
print(steps_needed(Adam, lr=1.0))
print(steps_needed(SGD, lr=0.1, momentum=0.5))
''')

# ---------- only in the notebook ----------
NOTEBOOK = {}
NOTEBOOK['version'] = '''
import torch
print(torch.__version__)
'''.strip('\n')

NOTEBOOK['take_out'] = '''
print(rides[0])
print(rides[:, 0])
print(rides.dtype, torch.tensor([1, 2, 4]).dtype)
'''.strip('\n')

NOTEBOOK['value_check'] = '''
import random

r = random.Random(0)
furthest = 0.0
for chain in range(100):
    numbers = [r.uniform(-1.5, 1.5) for _ in range(3)]
    ours = [Value(n) for n in numbers]
    theirs = [torch.tensor(n, dtype=torch.float64, requires_grad=True) for n in numbers]
    for step in range(8):                     # 8 random sums, each with the last result and an earlier number
        i = r.randrange(len(ours))
        if r.random() < 0.5:
            ours.append(ours[-1] + ours[i])
            theirs.append(theirs[-1] + theirs[i])
        else:
            ours.append(ours[-1] * ours[i])
            theirs.append(theirs[-1] * theirs[i])
    ours[-1].backward()
    theirs[-1].backward()
    for a, b in zip(ours[:3], theirs[:3]):
        right = 0.0 if b.grad is None else b.grad.item()
        furthest = max(furthest, abs(a.grad - right) / max(1.0, abs(right)))
print("100 chains, largest difference:", furthest)
'''.strip('\n')

# The blocks that a film shows: at most 13 lines of 43 letters.
FILMS = ['loss', 'descent', 'autograd', 'pile', 'by_hand_autograd', 'forgot', 'parts', 'train', 'penguins_fail']

if __name__ == '__main__':
    for name, b in B.items():
        lines = b['code'].split('\n')
        n, wide = len(lines), max(map(len, lines))
        film = name in FILMS
        fits = wide <= 60 and (not film or (n <= 13 and wide <= 43))
        print(f"{name:15} {n:3} lines, {wide:3} wide{'  film' if film else ''}{'' if fits else '   TOO BIG'}")
