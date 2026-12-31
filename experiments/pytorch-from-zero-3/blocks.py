"""Every code block of the post, in its order.

ready: what a reader needs first (imports, data, or a step from an earlier
post), a cell of its own in the notebook. code: the lines of the post.
after: lines that only print. NOTEBOOK_ONLY: blocks that the post leaves out.
"""
B = {}
NOTEBOOK_ONLY = ["shuffled", "one_letter", "rnn_same", "both_ways", "count_pairs"]


def block(name, ready, code, after=""):
    B[name] = {"ready": ready.strip("\n"), "code": code.strip("\n"),
               "after": after.strip("\n")}


# Opening

block("shuffled", """
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

torch.manual_seed(1)
torch.set_printoptions(
    precision=3, sci_mode=False, linewidth=40)

def load(train):
    digits = datasets.MNIST("data", train=train, download=True)
    return digits.data.unsqueeze(1) / 255, digits.targets

pictures, answers = load(train=True)
new_pictures, new_answers = load(train=False)
""", """
seven = new_pictures[0]
order = torch.randperm(784)
shuffled = seven.flatten()[order].reshape(1, 28, 28)
""", """
print(seven.shape, shuffled.shape)
print(seven.sum(), shuffled.sum())
""")

# Part 1: a small window that slides

block("by_hand_conv", "", """
picture = torch.tensor([
    [1., 1., 1., 1., 1.],
    [0., 0., 0., 0., 1.],
    [0., 0., 0., 1., 0.],
    [0., 0., 1., 0., 0.],
    [0., 0., 1., 0., 0.]])
window = torch.tensor([
    [1., 1., 1.],
    [0., 0., 0.],
    [-1., -1., -1.]])
sums = torch.zeros(3, 3)
for row in range(3):
    for column in range(3):
        patch = picture[row:row + 3, column:column + 3]
        sums[row, column] = (patch * window).sum()
print(sums)
""")

block("conv", "", """
x = picture.reshape(1, 1, 5, 5)
w = window.reshape(1, 1, 3, 3)
feature_map = F.conv2d(x, w)
print(feature_map.shape)
print(feature_map[0, 0])
""")

block("sizes", "", """
def size(n, window, padding, stride):
    return (n + 2 * padding - window) // stride + 1

x = torch.zeros(1, 1, 28, 28)
for padding, stride in [(0, 1), (1, 1), (1, 2)]:
    layer = nn.Conv2d(1, 1, 3, stride=stride,
                      padding=padding)
    print(size(28, 3, padding, stride), layer(x).shape)
""")

block("count", "", """
def count(model):
    return sum(w.numel() for w in model.parameters())

layer = nn.Conv2d(16, 32, 3, padding=1)
print(layer.weight.shape, layer.bias.shape)
print(count(layer))
""", """
stack = torch.zeros(1, 16, 14, 14)
print(stack.shape, layer(stack).shape)
goes_in, comes_out = 16 * 14 * 14, 32 * 14 * 14
print(goes_in * comes_out + comes_out)
""")

block("pool", "", """
small = torch.tensor([
    [1., 3., 0., 2.],
    [4., 2., 1., 1.],
    [0., 1., 5., 0.],
    [2., 0., 3., 1.]])
x = small.reshape(1, 1, 4, 4)
print(F.max_pool2d(x, 2)[0, 0])
""")

block("cnn", "torch.manual_seed(1)", """
cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * 7 * 7, 10),
)
""", """
x = new_pictures[:1]
for layer in cnn:
    x = layer(x)
    kind = type(layer).__name__
    print(kind, list(x.shape))
print(count(cnn), "weights")
""")

block("train", """
data = TensorDataset(pictures, answers)
loss_fn = nn.CrossEntropyLoss()
""", """
def train(model, data, epochs, lr=0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr)
    loader = DataLoader(data, batch_size=64, shuffle=True)
    model.train()
    for epoch in range(epochs):
        for x, y in loader:
            scores = model(x)
            loss = loss_fn(scores, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

train(cnn, data, epochs=1)
""")

block("moved", """
torch.manual_seed(1)
plain = nn.Sequential(
    nn.Flatten(), nn.Linear(784, 26),
    nn.ReLU(), nn.Linear(26, 10))
train(plain, data, epochs=1)
""", """
def wrong(model, x, y):
    model.eval()
    with torch.inference_mode():
        guess = model(x).argmax(1)
    return (guess != y).sum().item()

for pixels in [0, 2, 4, 6]:
    wider = F.pad(new_pictures, (pixels, 0))
    moved = wider[:, :, :, :28]
    print(pixels, wrong(plain, moved, new_answers),
          wrong(cnn, moved, new_answers))
""")

# Part 2: deeper

block("one_by_one", "", """
place = torch.tensor([2., 5., 1.]).reshape(1, 3, 1, 1)
w = torch.tensor([1., 0., -1.]).reshape(1, 3, 1, 1)
print(F.conv2d(place, w).item())

def road(maps, out, window):
    return nn.Sequential(
        nn.Conv2d(maps, 8, 1), nn.ReLU(),
        nn.Conv2d(8, out, window, padding="same"))
""", """
straight = 14 * 14 * 5 * 5 * 32 * 64
thin_first = 14 * 14 * 32 * 8 + 14 * 14 * 5 * 5 * 8 * 64
print(straight, thin_first)
""")

block("inception", "", """
class Inception(nn.Module):
    def __init__(self, maps):
        super().__init__()
        self.one = nn.Conv2d(maps, 8, 1)
        self.three = road(maps, 16, 3)
        self.five = road(maps, 8, 5)
        self.pool = nn.MaxPool2d(3, stride=1, padding=1)
        self.thin = nn.Conv2d(maps, 8, 1)

    def forward(self, x):
        roads = [self.one(x), self.three(x),
                 self.five(x), self.thin(self.pool(x))]
        return torch.cat(roads, dim=1)
""", """
stack = torch.zeros(1, 32, 14, 14)
print(stack.shape, Inception(32)(stack).shape)
""")

block("plain_deep", "torch.manual_seed(1)", """
def layer():
    return nn.Sequential(
        nn.BatchNorm2d(16), nn.ReLU(),
        nn.Conv2d(16, 16, 3, padding=1))

def network(middle):
    return nn.Sequential(
        nn.Conv2d(1, 16, 4, stride=4),
        *middle,
        nn.ReLU(), nn.Flatten(),
        nn.Linear(16 * 7 * 7, 10))

plain_deep = network([layer() for i in range(30)])
""", """
print(count(plain_deep), "weights")
""")

block("block", "", """
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            layer(), layer())

    def forward(self, x):
        return x + self.layers(x)
""")

block("deepnet", """
torch.manual_seed(1)
some = TensorDataset(pictures[:10000], answers[:10000])
""", """
deepnet = network([Block() for i in range(15)])
for model in [plain_deep, deepnet]:
    train(model, some, epochs=1)
    print(count(model),
          wrong(model, pictures[:10000], answers[:10000]),
          wrong(model, new_pictures, new_answers))
""")

block("borrowed", "", """
from torchvision.models import resnet18

big = resnet18(weights="DEFAULT")
big.requires_grad_(False)
big.fc = nn.Linear(512, 10)
""", """
print(big(torch.zeros(1, 3, 224, 224)).shape)
print(count(big), "weights,", count(big.fc), "of them learn")
""")

# Part 3: reading one letter at a time

block("one_letter", "", """
word = "mississippi"
right = 0
for letter in "misp":
    after = [b for a, b in zip(word, word[1:])
             if a == letter]
    best = max(after, key=after.count)
    right += after.count(best)
    print(letter, after, "say", best)
print(right, "of", len(word) - 1)
""")

block("note_by_hand", "", """
table = torch.tensor([
    [1., 0.],     # m
    [0., 1.],     # i
    [-1., 0.],    # s
    [0., -1.]])   # p
w = torch.tensor([[0.5, -0.5],
                  [0.5, 0.5]])
note = torch.zeros(2)
for letter in [0, 1, 2, 2]:    # m i s s
    both = table[letter] + w @ note
    note = torch.tanh(both)
    print(note)
""")

block("rnn_same", "", """
rnn = nn.RNN(2, 2, bias=False, batch_first=True)
x = table[[0, 1, 2, 2]].reshape(1, 4, 2)
with torch.no_grad():
    rnn.weight_ih_l0.copy_(torch.eye(2))
    rnn.weight_hh_l0.copy_(w)
    notes, last = rnn(x)

print(x.shape, notes.shape, last.shape)
print(notes)
print(last)
""")

block("embedding", "torch.manual_seed(1)", """
word, letters = "mississippi", "misp"
ids = torch.tensor([letters.index(c) for c in word])
table = nn.Embedding(4, 3)
one_hot = F.one_hot(ids[2], 4).float()

with torch.inference_mode():
    print(table(torch.arange(4)))
    print(table(ids[2]))
    print(one_hot)
    print(one_hot @ table.weight)
    print(table(ids).shape)
""")

block("speller", "torch.manual_seed(1)", """
x, y = ids[:-1].reshape(1, 10), ids[1:]

class Speller(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(4, 3)
        self.rnn = nn.RNN(
            3, 8, batch_first=True)
        self.out = nn.Linear(8, 4)

    def forward(self, x):
        x = self.table(x)
        notes, last = self.rnn(x)
        return self.out(notes)
""", """
print(x)
print(y)
print(Speller()(x).shape, count(Speller()), "weights")
""")

block("spell", "torch.manual_seed(5)", """
model = Speller()
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.02)
for step in range(61):
    guess = model(x)[0]
    loss = loss_fn(guess, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 10 == 0:
        best = guess.argmax(1)
        says = [letters[i] for i in best]
        print(step, "".join(says))
""")

# Part 4: a whole word in, one answer out

block("towns_data", """
import pandas as pd
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

HOME = ("https://raw.githubusercontent.com/arunslb123/"
        "arunprakashai/main/public/data/pytorch/")
""", """
towns = pd.read_csv(HOME + "towns.csv")
signs = " '-abcdefghijklmnopqrstuvwxyz"
countries = sorted(set(towns["country"]))

def to_ids(name):
    numbers = [signs.index(c) + 1 for c in name]
    return torch.tensor(numbers)

names = [to_ids(name) for name in towns["name"]]
y = [countries.index(c) for c in towns["country"]]
y = torch.tensor(y)
""", """
print(len(names), "names")
print(towns.head(3))
print(names[0])
print(y[0], "of", len(countries), "countries")
""")

block("reader", "", """
class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(30, 16)
        self.rnn = nn.RNN(
            16, 115, batch_first=True)
        self.out = nn.Linear(115, 10)

    def forward(self, x):
        x = self.table(x)
        notes, last = self.rnn(x)
        return self.out(last[-1])
""", """
one_name = names[0].reshape(1, -1)
print(one_name.shape, Reader()(one_name).shape)
print(count(Reader()), "weights")
""")

block("padding_wrong", "torch.manual_seed(1)", """
x = pad_sequence(names, batch_first=True)
print(x.shape)
print(x[0])

data = TensorDataset(x[:15200], y[:15200])
x_test, y_test = x[17100:], y[17100:]
model = Reader()
train(model, data, epochs=3)

short = (x_test > 0).sum(1) <= 6
print(wrong(model, x_test[short], y_test[short]),
      "of", short.sum().item(), "short names wrong")
""")

block("pack", "", """
class PackedReader(Reader):
    def forward(self, x):
        lengths = (x > 0).sum(1)
        packed = pack_padded_sequence(
            self.table(x), lengths.cpu(),
            batch_first=True,
            enforce_sorted=False)
        notes, last = self.rnn(packed)
        return self.out(last[-1])
""", """
model = PackedReader()
train(model, data, epochs=3)
print(wrong(model, x_test[short], y_test[short]),
      "of", short.sum().item(), "short names wrong")
""")

block("both_ways", "", """
both = nn.GRU(16, 43, batch_first=True,
              bidirectional=True)
notes, last = both(torch.zeros(1, 12, 16))
print(notes.shape, last.shape)
note = torch.cat([last[0], last[1]], dim=1)
print(note.shape)
""")

block("compare", "torch.manual_seed(1)", """
cells = {
    "RNN": nn.RNN(16, 115, batch_first=True),
    "two layers": nn.GRU(16, 39, num_layers=2,
                         batch_first=True),
    "GRU": nn.GRU(16, 64, batch_first=True)}
for name, cell in cells.items():
    model = PackedReader()
    model.rnn = cell
    model.out = nn.Linear(cell.hidden_size, 10)
    train(model, data, epochs=3)
    mistakes = wrong(model, x_test, y_test)
    print(name, count(model), mistakes)
""")

block("ask", "", """
def ask(name):
    x = to_ids(name).reshape(1, -1)
    with torch.inference_mode():
        shares = model(x)[0].softmax(0)
    best = shares.argmax().item()
    print(name, countries[best], f"{shares[best]:.0%}")

for name in ["miyazaki", "guildford", "sapporo"]:
    ask(name)
""")

block("count_pairs", "torch.manual_seed(1)", """
class Pairs(nn.Module):
    def __init__(self):
        super().__init__()
        self.votes = nn.Embedding(900, 10, padding_idx=0)
        nn.init.zeros_(self.votes.weight)

    def forward(self, x):
        x = F.pad(x, (1, 1))
        # every pair of signs gets a number of its own
        pairs = 30 * x[:, :-1] + x[:, 1:]
        return self.votes(pairs).sum(1)
""", """
model = Pairs()
train(model, data, epochs=3)
print("pairs", count(model), wrong(model, x_test, y_test))
""")

block("faster", "", """
if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator()
else:
    device = torch.device("cpu")

cnn = cnn.to(device)
fast = torch.compile(cnn)
""", """
print(device)
""")

FILMS = ["conv", "cnn", "block", "spell", "reader", "pack"]

if __name__ == "__main__":
    for name, b in B.items():
        lines = b["code"].split("\n")
        n, wide = len(lines), max(map(len, lines))
        film = name in FILMS
        fits = n <= 16 and wide <= 60 and (not film or (n <= 13 and wide <= 43))
        print(f"{name:15} {n:3} lines, {wide:3} wide{'  film' if film else ''}{'' if fits else '   TOO BIG'}")
