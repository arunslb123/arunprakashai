"""mississippi: ten times "which letter comes next?", with a note and without."""
import torch
import torch.nn.functional as F
from torch import nn

from shared import HERE, cut, save, weights_of, write_json

LETTERS = "misp"
IDS = torch.tensor([LETTERS.index(c) for c in "mississippi"])
X, Y = IDS[:-1].reshape(1, 10), IDS[1:]


class Speller(nn.Module):
    def __init__(self, note=8):
        super().__init__()
        self.table = nn.Embedding(4, 3)
        self.rnn = nn.RNN(3, note, batch_first=True)
        self.out = nn.Linear(note, 4)

    def forward(self, ids):
        notes, last = self.rnn(self.table(ids))
        return self.out(notes)


def no_note():
    """Sees one letter at a time, and has more weights than Speller(8)."""
    return nn.Sequential(nn.Embedding(4, 3), nn.Linear(3, 20), nn.Tanh(), nn.Linear(20, 4))


def teach(model, steps, lr=0.02, each=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps + 1):
        guess = model(X)[0]
        if each: each(step, guess)
        loss = F.cross_entropy(guess, Y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return (guess.argmax(1) == Y).sum().item(), loss.item()


def says(guess): return "".join(LETTERS[i] for i in guess.argmax(1))


def mississippi(seeds=20):
    word = "mississippi"
    best = {}
    for letter in LETTERS:
        after = [b for a, b in zip(word, word[1:]) if a == letter]
        best[letter] = [max(after.count(c) for c in after)]
    save("spell/count", "for each letter: how often its most common next letter comes. Together: the best without memory, of 10", 10,
         {**best, "together": [sum(v[0] for v in best.values())]}, seeds=1)
    for steps in (100, 300):
        out, full = {}, {}
        for note in (1, 2, 3, 4, 6, 8, 12, 16):
            runs = []
            for seed in range(seeds):
                torch.manual_seed(seed)
                runs.append(teach(Speller(note), steps)[0])
            out[f"note of {note}"] = runs
            full[f"note of {note}"] = [sum(r == 10 for r in runs)]
        runs = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            runs.append(teach(no_note(), steps)[0])
        out["no note"], full["no note"] = runs, [sum(r == 10 for r in runs)]
        save(f"spell/right_after_{steps}", f"next letters right, of 10, after {steps} steps", 10, out, seeds=seeds, lr=0.02)
        save(f"spell/perfect_after_{steps}", f"how many of {seeds} starts got all 10 right after {steps} steps", seeds, full, seeds=seeds)
    print("weights: with a note of 8:", weights_of(Speller()), " without:", weights_of(no_note()))
    first = {"with": [], "without": []}
    for seed in range(seeds):
        for kind, make in (("with", Speller), ("without", no_note)):
            torch.manual_seed(seed)
            when = []
            teach(make(), 300, each=lambda s, g: when.append(s) if says(g) == word[1:] else None)
            first[kind].append(when[0] if when else -1)
    save("spell/first_perfect_step", "the first step at which it says ississippi (-1: never in 300 steps)", seeds, first, seeds=seeds,
         weights=dict(with_note=weights_of(Speller()), without=weights_of(no_note())))


def path():
    """The run of the code block "spell", step by step, for the film. And what the model without a note says in the end."""
    torch.manual_seed(5)
    model, steps = Speller(), []
    def keep(step, guess):
        steps.append(dict(step=step, says=says(guess), right=(guess.argmax(1) == Y).sum().item(), loss=round(F.cross_entropy(guess, Y).item(), 3),
                          shares=cut(guess.detach().softmax(1), 3) if step % 10 == 0 else None))
    teach(model, 60, each=keep)
    with torch.inference_mode(): notes, last = model.rnn(model.table(X))
    torch.manual_seed(5)
    single = no_note()
    teach(single, 300)
    with torch.inference_mode(): alone = single(X)[0]
    out = dict(what="mississippi: 10 letters in, 10 letters out. shares: for each place, the shares of the letters m, i, s, p. notes: the 8 numbers after each letter, after the last step",
               letters=LETTERS, goes_in="mississipp", should_say="ississippi", steps=steps, notes=cut(notes[0], 3),
               without_a_note=dict(says=says(alone), right=(alone.argmax(1) == Y).sum().item(), loss=round(F.cross_entropy(alone, Y).item(), 3), shares=cut(alone.softmax(1), 3)))
    print([(s["step"], s["says"], s["right"], s["loss"]) for s in steps if s["step"] % 10 == 0], out["without_a_note"]["says"], out["without_a_note"]["loss"])
    print("changes at", [(b["step"], b["says"]) for a, b in zip(steps, steps[1:]) if a["says"] != b["says"]])
    write_json(HERE / "figures" / "spell.json", out)


if __name__ == "__main__":
    mississippi()
