"""Every code block of the post, by name, in its order.

ready: what a reader needs first (imports, addresses), a cell of its own in
       the notebook.
code:  the lines the post shows.
after: lines that only print.

    python blocks.py     # checks the size of every block
"""
B = {}


def block(name, ready, code, after=""):
    B[name] = {"ready": ready.strip("\n"), "code": code.strip("\n"),
               "after": after.strip("\n")}


# ---------- part 1: yes or no ----------

block("line", """
import torch
from torch import nn
torch.set_printoptions(precision=3, sci_mode=False)
""", """
days = torch.tensor([[1.], [2.], [3.], [4.], [5.], [6.]])
ready = torch.tensor([[0.], [0.], [0.], [1.], [1.], [1.]])

torch.manual_seed(0)
model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
for step in range(2000):
    guess = model(days)
    loss = loss_fn(guess, ready)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
""", """
print(f"w {model.weight.item():.3f}  b {model.bias.item():.3f}")
with torch.inference_mode():
    print(model(torch.tensor([[1.], [3.5], [10.]])))
""")

block("sigmoid", "", """
def sigmoid(score):
    return 1 / (1 + torch.exp(-score))

scores = torch.tensor([-4., -2., 0., 2., 4.])
print(sigmoid(scores))
print(torch.sigmoid(scores))

three_days = torch.tensor([3.0, 3.5, 4.0])
print(sigmoid(2 * three_days - 7))
print(sigmoid(6 * three_days - 21))
""")

block("surprise", "", """
share_of_truth = torch.tensor([0.99, 0.9, 0.5, 0.1, 0.01])
surprise = -torch.log(share_of_truth)
squared = (1 - share_of_truth) ** 2
print(surprise)
print(squared)
""")

block("yesno", "", """
torch.manual_seed(0)
model = nn.Linear(1, 1)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.5)
for step in range(1000):
    scores = model(days)
    loss = loss_fn(scores, ready)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
with torch.inference_mode():
    shares = torch.sigmoid(model(days))
""", """
print(shares)
w, b = model.weight.item(), model.bias.item()
print(f"w {w:.3f}  b {b:.3f}  turns on day {-b / w:.2f}")
""")

block("unsafe", "", """
score = torch.tensor([200.])
truth = torch.tensor([0.])
share = torch.sigmoid(score)
print(share)
print(-torch.log(1 - share))
print(nn.BCEWithLogitsLoss()(score, truth))
""")

# ---------- part 2: wide and deep ----------

block("train", "", """
def train(model, loss_fn, x, y, lr, steps):
    optimizer = torch.optim.Adam(model.parameters(), lr)
    for step in range(steps):
        scores = model(x)
        loss = loss_fn(scores, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def count_right(model, x, y):
    says_yes = model(x) > 0     # above 0: a share over 50%
    is_yes = y == 1
    return (says_yes == is_yes).sum().item()
""")

block("nine_one", "", """
days = torch.arange(1., 10.).reshape(9, 1)
ready = torch.tensor(
    [0., 0., 0., 1., 1., 1., 0., 0., 0.])
ready = ready.reshape(9, 1)

torch.manual_seed(0)
model = nn.Linear(1, 1)
train(model, loss_fn, days, ready, lr=0.05, steps=1000)
with torch.inference_mode():
    print(torch.sigmoid(model(days)).flatten())
print(count_right(model, days, ready), "of 9 right")
""")

block("hidden", "", """
torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(1, 8),
    nn.Sigmoid(),
    nn.Linear(8, 1),
)
train(model, loss_fn, days, ready,
      lr=0.05, steps=1000)
with torch.inference_mode():
    shares = torch.sigmoid(model(days))
print(shares.reshape(3, 3))
""", """
print(count_right(model, days, ready), "of 9 right")
parts = [days, model[0](days), shares]
print(*[list(part.shape) for part in parts])
""")

block("widths", "", """
for neurons in [2, 4, 8]:
    found = 0
    for seed in range(20):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(1, neurons), nn.Sigmoid(),
            nn.Linear(neurons, 1))
        train(model, loss_fn, days, ready,
              lr=0.05, steps=1000)
        if count_right(model, days, ready) == 9:
            found += 1
    print(neurons, "neurons:", found, "of 20 starts")
""")

block("nobend", "", """
for x in [0, 1, 2]:
    print(3 * (2 * x + 1) + 4, 6 * x + 7)

torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(1, 8), nn.Linear(8, 8), nn.Linear(8, 1))
train(model, loss_fn, days, ready, lr=0.05, steps=1000)
with torch.inference_mode():
    print(torch.sigmoid(model(days)).flatten())
print(count_right(model, days, ready), "of 9 right")
""")

block("blame_depth", "", """
def deep(bend):
    layers = [nn.Linear(1, 32), bend]
    for i in range(8):
        layers += [nn.Linear(32, 32), bend]
    return nn.Sequential(*layers, nn.Linear(32, 1))

for bend in [nn.Sigmoid(), nn.ReLU()]:
    torch.manual_seed(0)
    model = deep(bend)
    loss_fn(model(days), ready).backward()
    first = model[0].weight.grad.abs().mean()
    last = model[-1].weight.grad.abs().mean()
    print(f"{bend} last {last:.4f} first {first:.10f}")
""")

block("penguins_load", """
import pandas as pd
HOME = "https://raw.githubusercontent.com/arunslb123/arunprakashai/main/public/data/pytorch/"
""", """
birds = pd.read_csv(HOME + "penguins.csv")
birds = birds.sample(frac=1, random_state=0)  # mix the rows
columns = ["bill_length_mm", "bill_depth_mm",
           "flipper_length_mm", "body_mass_g"]
measures = birds[columns].to_numpy()
male = (birds[["sex"]] == "male").to_numpy()
x = torch.tensor(measures, dtype=torch.float32)
y = torch.tensor(male, dtype=torch.float32)

mean, spread = x[:267].mean(0), x[:267].std(0)
x = (x - mean) / spread
x_train, x_test = x.split([267, 66])
y_train, y_test = y.split([267, 66])
""", """
print(birds.iloc[3])
print(x[3])
print(y[3])
print(list(x_train.shape), list(y_train.shape))
print(list(x_test.shape), list(y_test.shape))
""")

block("matrix", "", """
w = torch.tensor([[1.], [3.], [-1.], [4.]])
b = 0.1
four = x[:4].round(decimals=1)
print(four)
print(four @ w + b)

scores = x @ w + b
print(x.shape, w.shape)
print(scores.shape)
layer = nn.Linear(4, 16)
print(layer(x).shape)
""")

block("one_neuron", "", """
torch.manual_seed(0)
model = nn.Linear(4, 1)
train(model, loss_fn, x_train, y_train, lr=0.01, steps=1000)
print(count_right(model, x_train, y_train), "of 267 right")
print(count_right(model, x_test, y_test), "of 66 new ones")
""", """
print("weights", [round(w, 2) for w in model.weight[0].tolist()])
print("bias", round(model.bias.item(), 2))
""")

block("deeper", "", """
torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(4, 16), nn.ReLU(),
    nn.Linear(16, 16), nn.ReLU(),
    nn.Linear(16, 1),
)
train(model, loss_fn, x_train, y_train, lr=0.01, steps=1000)
print(count_right(model, x_train, y_train), "of 267 right")
print(count_right(model, x_test, y_test), "of 66 new ones")
""")

# ---------- part 3: feeding the model ----------

block("dataset", """
from torch.utils.data import Dataset, DataLoader
""", """
class Penguins(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]
""", """
train_birds = Penguins(x_train, y_train)
print(len(train_birds))
measured, is_male = train_birds[3]
print(measured)
print(is_male)
""")

block("loader", "", """
torch.manual_seed(0)
loader = DataLoader(
    Penguins(x_train, y_train),
    batch_size=32, shuffle=True)
for x, y in loader:
    print(x.shape, y.shape)
""")

block("loop2", "", """
torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(10):
    for x, y in loader:
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    all_birds = loss_fn(model(x_train), y_train)
    print(f"epoch {epoch + 1}: loss {all_birds:.3f}")
""", """
print(count_right(model, x_test, y_test), "of 66 new ones")
""")

# ---------- part 4: ten answers ----------

block("gap", "", """
scores = torch.tensor([3., 1., -4.])
print(scores / scores.sum())
print(torch.softmax(scores, dim=0))

two = torch.tensor([3., 1.])
print(torch.softmax(two, dim=0))
print(torch.sigmoid(two[0] - two[1]))
""")

block("softmax", "", """
scores = torch.tensor([3., 1., 0.])
powers = torch.exp(scores)
shares = powers / powers.sum()
print(powers)
print(shares)
print(torch.softmax(scores, dim=0))

truth = torch.tensor(0)
print(-torch.log(shares[truth]))
print(nn.CrossEntropyLoss()(scores, truth))
""")

block("negative", "", """
scores = torch.tensor([[3., 1., 0.]])
truth = torch.tensor([0])
print(nn.NLLLoss()(scores, truth))    # wrong: raw scores
logs = torch.log_softmax(scores, dim=1)
print(nn.NLLLoss()(logs, truth))
print(nn.CrossEntropyLoss()(scores, truth))
""")

block("species", "", """
kinds = ["Adelie", "Chinstrap", "Gentoo"]
k = torch.tensor([kinds.index(s) for s in birds["species"]])
k_train, k_test = k.split([267, 66])

torch.manual_seed(0)
model = nn.Linear(4, 3)
train(model, nn.CrossEntropyLoss(), x_train, k_train,
      lr=0.01, steps=1000)
with torch.inference_mode():
    scores = model(x_test)
guess = scores.argmax(dim=1)
print((guess == k_test).sum().item(), "of 66 new ones")
""", """
print(scores[0])
print(torch.softmax(scores[0], dim=0))
print(k_test[0])
""")

block("digits_data", """
from torchvision import datasets
from torchvision.transforms import ToTensor
""", """
digits = datasets.MNIST("data", train=True,
    download=True, transform=ToTensor())
new_digits = datasets.MNIST("data", train=False,
    transform=ToTensor())
digit_loader = DataLoader(
    digits, batch_size=64, shuffle=True)
new_loader = DataLoader(
    new_digits, batch_size=1000)

picture, answer = new_digits[0]
print(len(digits), len(new_digits))
print(picture.shape, answer)
""")

block("digits_model", "", """
torch.manual_seed(0)
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 32),
    nn.ReLU(),
    nn.Linear(32, 10),
)
""", """
print(model(picture).shape)
print(sum(p.numel() for p in model.parameters()), "weights")
""")

block("digits_train", "", """
digit_loss = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001)

for epoch in range(5):
    model.train()
    total = 0
    for pictures, answers in digit_loader:
        loss = digit_loss(model(pictures), answers)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    mean = total / len(digit_loader)
    print(f"epoch {epoch + 1}: loss {mean:.3f}")
""")

block("digits_test", "", """
model.eval()
right = 0
with torch.inference_mode():
    for pictures, answers in new_loader:
        guess = model(pictures).argmax(dim=1)
        right += (guess == answers).sum().item()
print(right, "of 10,000 new digits")
""")

block("one_digit", "", """
picture, answer = new_digits[0]
with torch.inference_mode():
    scores = model(picture)[0]
    shares = torch.softmax(scores, dim=0)
print(scores)
print(shares)
print(shares.argmax(), answer)
""")

block("device", "", """
if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator()
else:
    device = torch.device("cpu")
print(device)

model = model.to(device)
print(model(picture.to(device)).argmax())
""")

block("twice", "", """
perfect = torch.zeros(1, 10)
perfect[0, 7] = 1     # all of the share on answer 7
truth = torch.tensor([7])
again = torch.softmax(perfect, dim=1)
print(again)
print(-torch.log(again[0, 7]))
print(nn.CrossEntropyLoss()(perfect, truth))
""")

block("shifted", "", """
for pixels in [0, 2, 4, 6]:
    right = 0
    for pictures, answers in new_loader:
        # empty columns on the left, then cut off the right
        wider = nn.functional.pad(pictures, (pixels, 0))
        moved = wider[:, :, :, :28]
        with torch.inference_mode():
            guess = model(moved.to(device)).argmax(dim=1)
        right += (guess.cpu() == answers).sum().item()
    print("moved by", pixels, "pixels:", right, "of 10,000")
""")

# The blocks that a film shows: at most 13 lines of 43 letters.
FILMS = ["yesno", "hidden", "matrix", "dataset", "loader", "softmax",
         "digits_model", "one_digit"]

if __name__ == "__main__":
    for name, b in B.items():
        lines = b["code"].split("\n")
        n, wide = len(lines), max(map(len, lines))
        film = name in FILMS
        fits = n <= 15 and wide <= 60 and (
            not film or (n <= 13 and wide <= 43))
        print(f"{name:14} {n:3} lines, {wide:3} wide"
              f"{'  film' if film else ''}{'' if fits else '   TOO BIG'}")
