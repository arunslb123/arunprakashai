"""Names of towns: the data, the readers, and the simple rivals that only count letters."""
import csv
import json
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from shared import CACHE, HERE, PUBLIC, save, step_on, weights_of, write_json

LETTERS = " '-abcdefghijklmnopqrstuvwxyz"          # 29 signs, numbers 1 to 29. 0 is the empty place.
SIGNS = len(LETTERS) + 1


def to_ids(name): return torch.tensor([LETTERS.index(c) + 1 for c in name])


def table(names): return pad_sequence([to_ids(n) for n in names], batch_first=True)


def load():
    rows = list(csv.DictReader(open(PUBLIC / "towns.csv")))
    names = [r["name"] for r in rows]
    countries = sorted({r["country"] for r in rows})
    x = table(names)
    y = torch.tensor([countries.index(r["country"]) for r in rows])
    cut = [0, 15200, 17100, 19000]                  # training, choosing, test: the file is in this order
    return names, countries, [(x[a:b], y[a:b]) for a, b in zip(cut, cut[1:])]


class Letters(nn.Module):
    """Counts the letters. Each letter has ten votes, one for each country."""
    def __init__(self):
        super().__init__()
        self.votes = nn.Embedding(SIGNS, 10, padding_idx=0)
        self.start = nn.Parameter(torch.zeros(10))
        nn.init.zeros_(self.votes.weight)

    def forward(self, x):
        return self.votes(x).sum(1) + self.start


def groups(x, size):
    """The number of each group of 2 or 3 signs, with an empty place before and after the name. 0: nothing."""
    x = F.pad(x, (1, 1))
    parts = [x[:, i:x.shape[1] - size + 1 + i] for i in range(size)]
    number = sum(p * SIGNS ** (size - 1 - i) for i, p in enumerate(parts))
    return number * (parts[1] > 0) if size == 3 else number


class Pairs(nn.Module):
    """Counts the pairs of letters, with the start and the end of the name."""
    def __init__(self, triples=False, drop=0.0):
        super().__init__()
        self.drop = nn.Dropout(drop)
        self.pairs = nn.Embedding(SIGNS ** 2, 10, padding_idx=0)
        nn.init.zeros_(self.pairs.weight)
        self.triples = nn.Embedding(SIGNS ** 3, 10, padding_idx=0) if triples else None
        if triples: nn.init.zeros_(self.triples.weight)

    def forward(self, x):
        votes = self.drop(self.pairs(groups(x, 2))).sum(1)
        return votes if self.triples is None else votes + self.drop(self.triples(groups(x, 3))).sum(1)


class Filters(nn.Module):
    """The filters of part 1, sliding over letters: a window of three signs at every place, and the strongest answer of each filter."""
    def __init__(self, filters=282):
        super().__init__()
        self.table = nn.Embedding(SIGNS, 16, padding_idx=0)
        self.slide = nn.Conv1d(16, filters, 3, padding=1, bias=False)      # no bias: windows over empty places give 0
        self.out = nn.Linear(filters, 10)

    def forward(self, x):
        rows = self.table(F.pad(x, (1, 1)))
        maps = F.relu(self.slide(rows.transpose(1, 2)))          # Conv1d wants the 16 numbers first, then the places
        return self.out(maps.amax(2))


class Reader(nn.Module):
    """Reads letter by letter and answers from the last note."""
    def __init__(self, kind="GRU", note=64, both=False, layers=1, numbers=16, drop=0.0, drop_letters=0.0, pack=True):
        super().__init__()
        self.table = nn.Embedding(SIGNS, numbers)
        self.rnn = getattr(nn, kind)(numbers, note, layers, batch_first=True, bidirectional=both, dropout=drop if layers > 1 else 0)
        self.drop, self.drop_letters = nn.Dropout(drop), nn.Dropout(drop_letters)
        self.out = nn.Linear(note * (2 if both else 1), 10)
        self.both, self.pack = both, pack

    def forward(self, x):
        rows = self.drop_letters(self.table(x))
        if self.pack: rows = pack_padded_sequence(rows, (x > 0).sum(1), batch_first=True, enforce_sorted=False)
        notes, last = self.rnn(rows)
        note = torch.cat([last[-2], last[-1]], 1) if self.both else last[-1]
        return self.out(self.drop(note))


MODELS = {
    "letters": lambda: Letters(),
    "pairs": lambda: Pairs(),
    "pairs+triples": lambda: Pairs(triples=True),
    "filters": lambda: Filters(),
    "RNN": lambda: Reader("RNN", 115),
    "GRU": lambda: Reader("GRU", 64),
    "GRU, both directions": lambda: Reader("GRU", 43, both=True),
    "GRU, two layers": lambda: Reader("GRU", 39, layers=2),
    # the strong versions of both sides, at about 280,000 weights: pairs+triples above, and this one
    "big GRU": lambda: Reader("GRU", 197, both=True, numbers=32, drop=0.3),
}


def right(model, x, y):
    model.eval()
    with torch.inference_mode():
        found = torch.cat([model(a).argmax(1) for a in x.split(500)])
    model.train()
    return (found == y).float().mean().item(), found


def fit(model, train, choose, seed, epochs, lr, decay=0.0, batch=64, show=False):
    """Trains, and keeps the weights of the epoch that was best on the names for choosing."""
    x, y = train
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    g = torch.Generator().manual_seed(1000 + seed)
    best, at, kept, curve = -1, 0, None, []
    for epoch in range(1, epochs + 1):
        for rows in torch.randperm(len(x), generator=g).split(batch):
            batch_x = x[rows]
            if getattr(model, "pack", True): batch_x = batch_x[:, :(batch_x > 0).sum(1).max()]   # faster, same result
            step_on(model, optimizer, batch_x, y[rows])
        share, _ = right(model, *choose)
        curve.append(round(share, 4))
        if share > best: best, at, kept = share, epoch, {k: v.clone() for k, v in model.state_dict().items()}
    if show: print("   by epoch", curve, flush=True)
    model.load_state_dict(kept)
    return best, at


RATES, DECAYS = (0.001, 0.003, 0.01), (0.01, 0.3)


def tune(only=None, epochs=15):
    """The learning rate and the weight decay of each model: the same six pairs for all, one seed, best on the names for choosing."""
    names, countries, (train, choose, test) = load()
    for name in [only] if only else MODELS:
        tries = {}
        for lr in RATES:
            for decay in DECAYS:
                torch.manual_seed(100)
                model = MODELS[name]()
                share, epoch = fit(model, train, choose, 100, epochs, lr, decay)
                tries[f"{lr} {decay}"] = [share]
                print(name, lr, decay, round(share, 4), "epoch", epoch, flush=True)
        best = max(tries, key=tries.get)
        save(f"towns/tune/{name}", "share right of the 1,900 names for choosing, by learning rate and weight decay", 1900, tries,
             seeds=1, best=best, weights=weights_of(model), epochs=epochs)


def settings(name):
    """What tune() found."""
    lr, decay = json.loads((HERE / "results.json").read_text())[f"towns/tune/{name}"]["best"].split()
    return float(lr), float(decay)


def compare(only=None, seeds=3, epochs=15):
    """The table of the post. The epoch is chosen on the 1,900 names for choosing. Nothing is chosen with the test names."""
    names, countries, (train, choose, test) = load()
    for name in [only] if only else MODELS:
        lr, decay = settings(name)
        shares, at, seen, found, chosen = [], [], [], [], []
        for seed in range(seeds):
            start = time.time()
            torch.manual_seed(seed)
            model = MODELS[name]()
            best, epoch = fit(model, train, choose, seed, epochs, lr, decay)
            share, answers = right(model, *test)
            shares.append(100 * share), at.append(epoch), found.append(answers), chosen.append(100 * best)
            seen.append(100 * right(model, *train)[0])
            torch.save(model.state_dict(), CACHE / f"towns-{name.replace(' ', '_')}-{seed}.pt")
            print(name, seed, round(shares[-1], 2), "epoch", epoch, round(time.time() - start), "s", flush=True)
        torch.save(torch.stack(found), CACHE / f"towns-{name.replace(' ', '_')}-answers.pt")
        save(f"towns/compare/{name}", "new names right, in percent (always the same country: 10)", 1900, shares, seeds=seeds, weights=weights_of(model),
             epochs=epochs, chosen_epoch=at, learning_rate=lr, weight_decay=decay, training_names=15200,
             right_of_training_names=[round(v, 1) for v in seen], right_of_names_for_choosing=[round(v, 1) for v in chosen])


DROPPED = {
    "GRU": lambda drop: Reader("GRU", 64, drop=drop, drop_letters=drop),
    "pairs": lambda drop: Pairs(drop=drop),
    "big GRU": lambda drop: Reader("GRU", 197, both=True, numbers=32, drop=drop, drop_letters=drop),
    "pairs+triples": lambda drop: Pairs(triples=True, drop=drop),
}


def dropout_tune(only=None, epochs=30):
    """Dropout for the GRU (on the numbers of each letter and on the last note) and for the pairs (on their votes). Both get the
    same twelve tries, two shares of dropout for each of the six pairs of tune(), one start, best on the names for choosing.
    Twice as many epochs, because dropout slows the learning down. The big GRU gets six tries, all with a weight decay of
    0.01, because 0.3 was worse for the small one at every rate."""
    names, countries, (train, choose, test) = load()
    for name in [only] if only else DROPPED:
        tries = {}
        for drop in (0.2, 0.4):
            for lr in RATES:
                for decay in DECAYS[:1] if name == "big GRU" else DECAYS:
                    torch.manual_seed(100)
                    share, epoch = fit(DROPPED[name](drop), train, choose, 100, epochs, lr, decay)
                    tries[f"{drop} {lr} {decay}"] = [share]
                    print("dropout", name, drop, lr, decay, round(share, 4), "epoch", epoch, flush=True)
        save(f"towns/dropout_tune/{name}", "share right of the 1,900 names for choosing, by dropout, learning rate and weight decay", 1900, tries,
             seeds=1, best=max(tries, key=tries.get), epochs=epochs)


def dropped(name):
    """What dropout_tune() found: dropout, learning rate, weight decay."""
    return [float(v) for v in json.loads((HERE / "results.json").read_text())[f"towns/dropout_tune/{name}"]["best"].split()]


def dropout(only=None, seeds=3, epochs=30):
    """The same as compare, for the two models with dropout. dropout GRU 3 60: twice as long again, because the GRU was
    best near the end of the 30 epochs."""
    names, countries, (train, choose, test) = load()
    for name in [only] if only else DROPPED:
        drop, lr, decay = dropped(name)
        shares, at, chosen = [], [], []
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = DROPPED[name](drop)
            best, epoch = fit(model, train, choose, seed, epochs, lr, decay)
            shares.append(100 * right(model, *test)[0]), at.append(epoch), chosen.append(round(100 * best, 1))
            print("dropout", name, seed, round(shares[-1], 2), "epoch", epoch, flush=True)
        save(f"towns/dropout/{name}, {epochs} epochs", "new names right, in percent, with dropout", 1900, shares, seeds=seeds, weights=weights_of(model), epochs=epochs,
             chosen_epoch=at, dropout=drop, learning_rate=lr, weight_decay=decay, training_names=15200, right_of_names_for_choosing=chosen)


LENGTHS = {"3 to 5": (3, 5), "6 to 8": (6, 8), "9 to 12": (9, 12), "13 to 20": (13, 20), "all": (3, 20)}


def by_length(model, x, y):
    length = (x > 0).sum(1)
    _, found = right(model, x, y)
    return {k: 100 * (found == y)[(length >= a) & (length <= b)].float().mean().item() for k, (a, b) in LENGTHS.items()}


def padding(seeds=3, epochs=10):
    """The note at the last column of the table against the note at the last letter. Then each trained model reads the other way."""
    names, countries, (train, choose, test) = load()
    length = (test[0] > 0).sum(1)
    counts = {k: ((length >= a) & (length <= b)).sum().item() for k, (a, b) in LENGTHS.items()}
    for kind, note in (("RNN", 115), ("GRU", 64)):
        lr, decay = settings(kind)
        rows = {}
        for seed in range(seeds):
            for how, other in (("last column", "last letter"), ("last letter", "last column")):
                torch.manual_seed(seed)
                model = Reader(kind, note, pack=how == "last letter")
                fit(model, train, choose, seed, epochs, lr, decay)
                rows.setdefault(how, []).append(by_length(model, *test))
                model.pack = not model.pack
                rows.setdefault(f"trained on the {how}, read at the {other}", []).append(by_length(model, *test))
                print(kind, seed, how, {k: round(v, 1) for k, v in rows[how][-1].items()}, "read the other way", round(by_length(model, *test)["all"], 1), flush=True)
        save(f"towns/padding/{kind}", "new names right, in percent, by the length of the name", counts,
             {f"{how}, {k}": [r[k] for r in runs] for how, runs in rows.items() for k in LENGTHS}, seeds=seeds, epochs=epochs,
             table="every name stands in a table of 20 columns, with empty places at the end")


SIZES = (1900, 3800, 7600, 15200)


def more_names(only=None, seeds=3, epochs=15):
    """Does the reader need more names than the counting of pairs? The first 1,900 to 15,200 names of the training part."""
    names, countries, (train, choose, test) = load()
    for name in [only] if only else ("pairs", "GRU"):
        lr, decay = settings(name)
        out = {}
        for size in SIZES:
            out[size] = []
            for seed in range(seeds):
                torch.manual_seed(seed)
                model = MODELS[name]()
                fit(model, (train[0][:size], train[1][:size]), choose, seed, epochs * 15200 // size, lr, decay)     # the same number of steps
                out[size].append(100 * right(model, *test)[0])
            print(name, size, [round(v, 1) for v in out[size]], flush=True)
        save(f"towns/more_names/{name}", "new names right, in percent, by the number of training names (all ten countries together)", 1900, out, seeds=seeds,
             steps=epochs * 15200 // 64, chosen="the epoch that was best on the 1,900 names for choosing")


def answers(name): return torch.load(CACHE / f"towns-{name.replace(' ', '_')}-answers.pt", weights_only=True)


def shares_of(name, seed, x):
    model = MODELS[name]()
    model.load_state_dict(torch.load(CACHE / f"towns-{name.replace(' ', '_')}-{seed}.pt", weights_only=True))
    model.eval()
    with torch.inference_mode(): return model(x).softmax(1)


def who_is_right(seeds=3):
    """After compare: which countries get mixed up, and what the reader gets right that the pairs of letters don't."""
    names, countries, (_, _, (x, y)) = load()
    test, length = names[17100:], (x > 0).sum(1)
    found = {k: answers(k) for k in ("letters", "pairs", "RNN", "GRU")}
    out = {k: [] for k in ("both right", "only the GRU", "only the pairs", "neither")}
    for g, p in zip(found["GRU"] == y, found["pairs"] == y):
        for k, v in zip(out, (g & p, g & ~p, ~g & p, ~g & ~p)): out[k].append(v.sum().item())
    save("towns/overlap", "names of the test: who is right, the GRU of one start against the pairs of the same start", 1900, out, seeds=seeds)
    lengths = {f"{k}, {part}": [100 * (a == y)[(length >= lo) & (length <= hi)].float().mean().item() for a in found[k]]
               for k in found for part, (lo, hi) in LENGTHS.items()}
    save("towns/by_length", "new names right, in percent, by the number of letters", {part: ((length >= lo) & (length <= hi)).sum().item() for part, (lo, hi) in LENGTHS.items()}, lengths, seeds=seeds)
    save("towns/by_country", "new names right, in percent, by country (190 names each)", 190,
         {k: {c: [100 * (a == y)[y == i].float().mean().item() for a in found[k]] for i, c in enumerate(countries)} for k in ("pairs", "GRU")}, seeds=seeds)
    together = {}
    for a, b in (("GRU", "pairs"), ("GRU", "GRU"), ("pairs", "pairs"), ("big GRU", "pairs+triples")):
        together[f"{a} and {b}"] = [100 * ((shares_of(a, s, x) + shares_of(b, (s + 1) % seeds, x)).argmax(1) == y).float().mean().item() for s in range(seeds)]
    save("towns/together", "new names right, in percent, when two models add up their shares (each from another start)", 1900, together, seeds=seeds)
    mixed = {}
    for k in ("pairs", "GRU"):
        table_ = torch.zeros(10, 10)
        for a in found[k]: table_.index_put_((y, a), torch.ones(len(y)), accumulate=True)
        mixed[k] = (table_ / seeds).round(decimals=1).tolist()
    # the pairs that speak loudest for each country, among those that at least 40 training names have
    model = Pairs()
    model.load_state_dict(torch.load(CACHE / "towns-pairs-0.pt", weights_only=True))
    votes = model.pairs.weight.detach()
    votes = votes - votes.mean(1, keepdim=True)
    often = torch.bincount(groups(table(names[:15200]), 2).flatten(), minlength=SIGNS ** 2)
    signs = "|" + LETTERS                                            # | is the start or the end of the name
    loud = {}
    for i, c in enumerate(countries):
        order = torch.where(often >= 40, votes[:, i], -99.0).argsort(descending=True)[:6].tolist()
        loud[c] = [dict(pair=signs[k // SIGNS] + signs[k % SIGNS], vote=round(votes[k, i].item(), 1), times=often[k].item()) for k in order if k]
    print({c: " ".join(v["pair"] for v in loud[c]) for c in loud})
    g, p = (found["GRU"] == y).all(0), (found["pairs"] == y).all(0)
    never_g, never_p = (found["GRU"] != y).all(0), (found["pairs"] != y).all(0)
    say = lambda rows: [dict(name=test[i], country=countries[y[i]], pairs_say=[countries[a[i]] for a in found["pairs"]], gru_says=[countries[a[i]] for a in found["GRU"]]) for i in rows.nonzero().flatten().tolist()]
    write_json(HERE / "figures" / "towns.json", dict(
        what="mixed_up: 10 x 10, row: the true country, column: what the model says, mean of 3 starts, of 190 names. The lists: names where all three starts of one are right and all three of the other are wrong",
        loudest="pairs of signs with the biggest vote for a country, compared with its mean vote for all ten, among pairs that occur 40 times or more in the training names. | is the start or the end",
        countries=countries, mixed_up=mixed, loudest_pairs=loud, only_the_gru=say(g & never_p), only_the_pairs=say(p & never_g), nobody=len(say(never_g & never_p)), all_right=int((g & p).sum())))


def votes(name="guildford"):
    """How the pairs of one test name vote, in the first of the three starts. Goes into figures/towns.json."""
    names, countries, _ = load()
    assert name in names[17100:], name
    model = Pairs()
    model.load_state_dict(torch.load(CACHE / "towns-pairs-0.pt", weights_only=True))
    each = model.pairs(groups(to_ids(name)[None], 2)[0]).detach()
    signs, one = f"|{name}|", lambda row: {c: round(v, 1) for c, v in zip(countries, row.tolist())}
    path = HERE / "figures" / "towns.json"
    data = json.loads(path.read_text())
    data["votes_of"] = dict(what="the votes of each pair of signs in one test name, and their sums. | is the start or the end", name=name,
                            pairs={a + b: one(row) for a, b, row in zip(signs, signs[1:], each)}, sum=one(each.sum(0)))
    print(data["votes_of"])
    write_json(path, data)


def mixed_letters(seeds=3, epochs=15):
    """The test of the opening, with letters: every name with its letters in a random order of its own."""
    names, countries, (train, choose, test) = load()
    lr, decay = settings("GRU")
    out = []
    for seed in range(seeds):
        g = torch.Generator().manual_seed(seed)
        def mix(part):
            x, y = part
            order = torch.where(x > 0, torch.rand(x.shape, generator=g), 2.0).argsort(1)     # the empty places stay at the end
            return x.gather(1, order), y
        torch.manual_seed(seed)
        model = MODELS["GRU"]()
        a, b, c = mix(train), mix(choose), mix(test)
        fit(model, a, b, seed, epochs, lr, decay)
        out.append(100 * right(model, *c)[0])
        print("mixed letters", seed, round(out[-1], 1), flush=True)
    save("towns/mixed_letters", "new names right, in percent, by a GRU that learned and is tested on names with their letters in random order", 1900, out, seeds=seeds, weights=weights_of(model), epochs=epochs)


def longer(only=None, epochs=45, seeds=3):
    """Is 15 rounds too short for the readers? Three times as long, the same settings, the epoch again chosen on the names for choosing."""
    names, countries, (train, choose, test) = load()
    for name in [only] if only else ("RNN", "GRU", "pairs"):
        lr, decay = settings(name)
        shares, at = [], []
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = MODELS[name]()
            at.append(fit(model, train, choose, seed, epochs, lr, decay)[1])
            shares.append(100 * right(model, *test)[0])
            print("longer", name, seed, round(shares[-1], 1), "epoch", at[-1], flush=True)
        save(f"towns/longer/{name}", "new names right, in percent, after up to 45 instead of 15 epochs", 1900, shares, seeds=seeds, epochs=epochs, chosen_epoch=at)


def seven_countries(only=None, how=None, seeds=3, epochs=15):
    """More names than Japan has: the seven countries with 4,900 names or more. Does the reader get ahead?
    seven_countries GRU dropout: with dropout, for the largest number of names only, and as many epochs as dropout()."""
    import random
    import towns_csv
    r, alone, parts = random.Random(3), towns_csv.read(), [[], [], []]
    northern = towns_csv.northern_irish()
    alone["GB"] = [name for name in alone["GB"] if towns_csv.key(name) not in northern]
    some = sorted(c for c, names in alone.items() if len(names) >= 4900)
    for i, country in enumerate(some):
        for part, names in zip(parts, towns_csv.split(r, r.sample(alone[country], 4900), [4200, 300, 400])[2]): part += [(name, i) for name in names]
    for part in parts: r.shuffle(part)
    train, choose, test = [(table([n for n, _ in part]), torch.tensor([i for _, i in part])) for part in parts]
    print(some, [len(part) for part in parts], flush=True)
    drop, sizes, build = 0.0, (1050, 2100, 4200), MODELS
    if how == "dropout": sizes, epochs = (4200,), 30
    for name in [only] if only else ("pairs", "GRU"):
        lr, decay = settings(name)
        if how == "dropout":
            drop, lr, decay = dropped(name)
            build = {name: lambda: DROPPED[name](drop)}
        out = {}
        for size in sizes:
            out[size] = []
            for seed in range(seeds):
                torch.manual_seed(seed)
                model = build[name]()
                fit(model, (train[0][:7 * size], train[1][:7 * size]), choose, seed, epochs * 4200 // size, lr, decay)
                out[size].append(100 * right(model, *test)[0])
            print(name, size, [round(v, 1) for v in out[size]], flush=True)
        save(f"towns/seven_countries{'_dropout' if how == 'dropout' else ''}/{name}", "new names right, in percent (always the same country: 14.3), by the number of training names for each country, about", len(test[0]), out,
             seeds=seeds, countries=[towns_csv.COUNTRIES[c] for c in some], steps=epochs * 7 * 4200 // 64, dropout=drop)


def padding_check(seed=0):
    """Is it the learning rate, or the short training? The note at the last column, one start, other settings. Judged on the names for choosing."""
    names, countries, (train, choose, test) = load()
    out = {}
    for kind, note in (("RNN", 115), ("GRU", 64)):
        for lr, epochs in ((0.0003, 10), (0.001, 10), (0.003, 10), (0.001, 30)):
            torch.manual_seed(seed)
            model = Reader(kind, note, pack=False)
            best, epoch = fit(model, train, choose, seed, epochs, lr, 0.01)
            out[f"{kind}, rate {lr}, {epochs} epochs"] = [100 * best]
            print("last column", kind, lr, epochs, round(100 * best, 1), "epoch", epoch, flush=True)
    save("towns/padding_check", "names for choosing right, in percent, note read after the empty places", 1900, out, seeds=1)
