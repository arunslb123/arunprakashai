"""The trained networks for the browser, in 8 bits for each weight, and numbers to check another version of them.

Writes public/data/pytorch/digits-cnn, digits-plain26 and towns-gru (.json and .bin), here fixtures.json (inputs with
exact outputs), and figures/pictures.json (a real 7, the same 7 shuffled, the 16 filters and their maps).
Needs the trained networks of "pictures cnn", "pictures plain" and "compare GRU" in the cache.
"""
import json

import torch
import torch.nn.functional as F

import digits
import towns
from shared import CACHE, HERE, PUBLIC, cut, save, weights_of, write_json

HOW = ("The .bin file holds whole numbers from -127 to 127, one byte each. A tensor starts at byte `at`, row by row, "
       "and has the shape `shape`. Its real numbers are the whole numbers times `scale`. The names are those of PyTorch.")


def pack(model, name, about, **more):
    """Writes the two files, and gives back the network that they hold."""
    tensors, blob = {}, b""
    small = {}
    for key, value in model.state_dict().items():
        scale = float(f"{value.abs().max().item() / 127:.8g}")
        whole = (value / scale).round().clamp(-127, 127).to(torch.int8)
        tensors[key] = dict(shape=list(value.shape), at=len(blob), scale=scale)
        blob += whole.flatten().numpy().tobytes()
        small[key] = whole.double() * scale
    (PUBLIC / f"{name}.bin").write_bytes(blob)
    write_json(PUBLIC / f"{name}.json", dict(about=about, how=HOW, weights=weights_of(model), **more, tensors=tensors))
    print(name, len(blob), "bytes")
    copy = model.double()
    copy.load_state_dict(small)
    return copy.eval()


def from_cache(model, file):
    model.load_state_dict(torch.load(CACHE / file, weights_only=True))
    return model.eval()


def letters(text): return torch.tensor([int(text[i:i + 2], 16) for i in range(0, len(text), 2)]).double() / 255


def digit_networks(fixtures):
    x, y = digits.load(False)
    result = {}
    for kind, name, about in (("cnn", "digits-cnn", "Reads a digit of 28 x 28 grey values (0 empty, 1 full ink): 16 filters of 3 x 3, ReLU, pool, 32 filters, ReLU, pool, 10 scores. All windows have a rim of one 0."),
                              ("plain", "digits-plain26", "Reads a digit of 784 grey values (0 empty, 1 full ink): 26 neurons, ReLU, 10 scores. About as many weights as digits-cnn.")):
        full = from_cache(digits.MODELS[kind](), f"{kind}-normal-0.pt")
        before = {k: digits.wrong(full, digits.moved_right(x, k), y) for k in digits.STEPS}
        small = pack(full, name, about, trained_on="60,000 digits of MNIST, 5 times each")
        after = {k: digits.wrong(small, digits.moved_right(x, k).double(), y) for k in digits.STEPS}
        result[name] = {f"{when}, moved by {k}": [v] for when, values in (("32 bits", before), ("8 bits", after)) for k, v in values.items()}
        fixtures[name] = []
        for i in (0, 1, 2, 8, 1234):
            text = "".join(f"{v:02x}" for v in (x[i] * 255).round().int().flatten().tolist())
            with torch.inference_mode():
                picture = letters(text).view(1, 1, 28, 28)
                steps = [picture]
                for layer in small: steps.append(layer(steps[-1]))
            one = dict(place=i, digit=y[i].item(), pixels=text, scores=cut(steps[-1][0], 6), shares=cut(steps[-1][0].softmax(0), 6))
            if kind == "cnn" and i == 0: one["maps_after_the_first_relu"] = cut(steps[2][0].flatten(), 4)
            if kind == "plain": one["after_relu"] = cut(steps[3][0], 6)
            fixtures[name].append(one)
    save("browser/digits", "test digits wrong, of 10,000, with all bits and with 8 bits for each weight", 10000, result, seeds=1)


GAME = ("miyazaki", "aschaffenburg", "villajoyosa", "inowroclaw", "guildford", "sapporo", "ronda", "wladyslawow", "chandrapur baghicha")


def town_reader(fixtures):
    names, countries, (_, choose, (x, y)) = towns.load()
    full = from_cache(towns.MODELS["GRU"](), "towns-GRU-0.pt")
    before = [100 * towns.right(full, *part)[0] for part in (choose, (x, y))]
    small = pack(full, "towns-gru", "Reads a name letter by letter: a row of 16 numbers for each sign, a GRU with a note of 64 numbers, 10 scores from the last note.",
                 signs=towns.LETTERS, first_sign_has_number=1, countries=countries, trained_on="15,200 names of towns from GeoNames, CC BY 4.0")
    after = [100 * towns.right(small, *part)[0] for part in (choose, (x, y))]
    save("browser/towns", "new names right, in percent, with all bits and with 8 bits for each weight", 1900,
         {"32 bits, test": [before[1]], "8 bits, test": [after[1]], "32 bits, for choosing": [before[0]], "8 bits, for choosing": [after[0]]}, seeds=1)
    fixtures["towns-gru"] = []
    test = {name: countries[k] for name, k in zip(names[17100:], y.tolist())}
    for name in GAME:
        ids = towns.to_ids(name)
        with torch.inference_mode():
            notes, _ = small.rnn(small.table(ids[None]))
            shares = small.out(notes)[0].softmax(1)
        fixtures["towns-gru"].append(dict(name=name, country=test[name], ids=ids.tolist(), notes=cut(notes[0], 6), shares=cut(shares, 6)))
        print(f"{name:20} {test[name]:8}", " ".join(f"{c}:{countries[s.argmax()][:3]}{100 * s.max():.0f}" for c, s in zip(name, shares)))


def pictures():
    """For the drawings: one letter 0 to f for each square, in 16 steps from empty to full."""
    grey = lambda t, most=1.0: "".join(f"{round(15 * v / most):x}" for v in t.flatten().tolist())
    x, y = digits.load(False)
    model = from_cache(digits.cnn(), "cnn-normal-0.pt")
    filters = model[0].weight.detach()[:, 0]
    edge = torch.tensor([[1, 1, 1], [0, 0, 0], [-1, -1, -1.]])
    flat = filters.flatten(1)
    alike = F.cosine_similarity(flat - flat.mean(1, keepdim=True), edge.flatten()[None])
    with torch.inference_mode():
        first = model[:2](x[:1])[0]
        second = model[:5](x[:1])[0]
    write_json(HERE / "figures" / "pictures.json", dict(
        what="Test digit 0 of MNIST, a 7. order: square k of the shuffled picture is square order[k] of the 7. filters: the 16 filters of the first layer of digits-cnn, before rounding. "
             "like_the_edge: how alike each filter is to the filter 1 1 1 / 0 0 0 / -1 -1 -1 (1: the same direction, -1: the opposite). maps: after ReLU, 15 is the largest number of all maps of that layer",
        seven=grey(x[0]), shuffled=grey(digits.shuffled(x[:1])[0]), order=digits.ORDER.tolist(),
        filters=cut(filters, 3), bias=cut(model[0].bias, 3), like_the_edge=cut(alike, 2),
        first_maps=[grey(m, first.max().item()) for m in first], largest_of_first=round(first.max().item(), 3), largest_of_each_map=cut(first.flatten(1).max(1).values, 2),
        second_maps=[grey(m, second.max().item()) for m in second], largest_of_second=round(second.max().item(), 3)))
    print("like the edge", cut(alike, 2))


def browser():
    fixtures = dict(how="Exact outputs of the networks in the .bin files, worked out in 64 bits. pixels: two letters (00 to ff) for each of the 784 squares, divide by 255. "
                        "notes and shares of a name: one row after each letter.")
    pictures()
    digit_networks(fixtures)
    town_reader(fixtures)
    write_json(HERE / "fixtures.json", fixtures)


if __name__ == "__main__":
    browser()
