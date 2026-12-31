"""The small digit network for the browser, with examples and mistakes.

    python browser.py

Writes public/data/pytorch/digits-plain.bin and .json (the network in 8 bits
for each weight), digits-examples.json (ten clear digits), and here
fixtures.json (inputs with exact scores, to test another version of the
network), mistakes.json and samples.json (for the drawings). Adds the parts
"browser" and "centring" to results.json.
"""
import json
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader

import digits as mnist
from blocks import B
from run_blocks import local
from run import HERE, PUBLIC, number, r, save

# chosen by eye among the test digits: one clear example of each digit, and
# eight that a person can read and this network can't
EXAMPLES = (1333, 4670, 3482, 7458, 5096, 1752, 2759, 1919, 4707, 788)
OTHER_HANDS = (0, 586, 228, 4114, 2985, 3561, 6548, 2383, 41, 3343, 7828)
MISTAKES = (9634, 321, 1681, 1751, 8, 259, 9015, 9280)


def hex_levels(picture):
    """28 x 28 grey values, 0 to 1, as 784 letters 0 to f (0 is empty)."""
    return "".join(f"{v:x}" for v in
                   (picture.flatten() * 15).round().int().tolist())


def from_hex(text):
    return torch.tensor([int(c, 16) for c in text]).float() / 15


def quantise(table):
    """Whole numbers from -127 to 127, with one scale for each row."""
    scale = table.abs().amax(1, keepdim=True) / 127
    return (table / scale).round().clamp(-127, 127).to(torch.int8), scale


def network_of_the_post():
    """Trains it with the very lines of the post, so that the figure, the film
    and the text all speak of the same network."""
    torch.manual_seed(0)
    names = {"torch": torch, "nn": nn, "DataLoader": DataLoader}
    for name in ("digits_data", "digits_model", "digits_train"):
        for part in ("ready", "code"):
            exec(compile(local(B[name][part]), name, "exec"), names)
    return names["model"].eval()


def small_network(model):
    """The network that the browser runs, and the files it runs from."""
    layers, blob = [], b""
    copy = mnist.plain(32)
    for i, name, bend in ((1, "hidden", "relu"), (3, "answers", "none")):
        whole, scale = quantise(model[i].weight.detach())
        # the scales and biases are written with 7 digits and read back
        scale = torch.tensor([float(f"{v:.7g}") for v in
                              scale.flatten().tolist()])
        bias = torch.tensor([float(f"{v:.7g}") for v in
                             model[i].bias.tolist()])
        layers.append({"name": name, "rows": whole.shape[0],
                       "columns": whole.shape[1], "start": len(blob),
                       "scale": [float(f"{v:.7g}") for v in scale.tolist()],
                       "bias": [float(f"{v:.7g}") for v in bias.tolist()],
                       "bend": bend})
        blob += whole.numpy().tobytes()
        with torch.no_grad():
            copy[i].weight.copy_(whole * scale[:, None])
            copy[i].bias.copy_(bias)
    return copy, layers, blob


# ------------------------------------------- how MNIST places its digits

def box(p):
    """First and last row and column with ink."""
    rows = (p > 0).any(1).nonzero().flatten()
    cols = (p > 0).any(0).nonzero().flatten()
    return rows[0].item(), rows[-1].item(), cols[0].item(), cols[-1].item()


def heart(p):
    """Centre of mass (row, column). Pixels are counted from 0."""
    at = torch.arange(p.shape[0])
    return ((p.sum(1) * at).sum() / p.sum()).item(), \
        ((p.sum(0) * at).sum() / p.sum()).item()


def stroke(p, times=8):
    """About how thick the pen is, in pixels: twice the ink, divided by the
    length of its edge."""
    big = F.interpolate(p[None, None], scale_factor=times, mode="bilinear",
                        align_corners=False)[0, 0] > 0.5
    b = F.pad(big.float(), (1, 1, 1, 1))
    gx, gy = b[:, 2:] - b[:, :-2], b[2:] - b[:-2]
    edge = (gx[1:-1] ** 2 + gy[:, 1:-1] ** 2).sqrt().sum() / 2
    return (2 * big.sum() / edge / times).item()


def place(p):
    """What a drawing needs before the network reads it: cut out the ink,
    make its longer side 20 pixels, put its centre of mass on pixel 14 (counted
    from 0) of a picture of 28 x 28."""
    a, b, c, d = box(p)
    ink = p[a:b + 1, c:d + 1]
    h, w = ink.shape
    big = 20 / max(h, w)
    size = max(1, round(h * big)), max(1, round(w * big))
    ink = F.interpolate(ink[None, None], size=size, mode="bilinear",
                        align_corners=False, antialias=True)[0, 0].clamp(0, 1)
    room = torch.zeros(68, 68)
    room[20:20 + size[0], 20:20 + size[1]] = ink
    row, col = heart(room)
    top, left = round(row - 14), round(col - 14)
    return room[top:top + 28, left:left + 28]


def centring(model, X, X_test, y_test):
    side, rows, cols = [], [], []
    for p in X[:10000, 0]:
        a, b, c, d = box(p)
        side.append(max(b - a, d - c) + 1)
        row, col = heart(p)
        rows.append(row)
        cols.append(col)
    many = len(side)
    sides = {str(n): r(100 * side.count(n) / many, 1)
             for n in sorted(set(side))}
    pen = [stroke(p) for p in X[:1000, 0]]
    out = {"how": "Measured on the first 10,000 training digits (the pen on the "
                  "first 1,000). Centre of mass: the average place of the "
                  "ink, with rows and columns counted from 0 to 27.",
           "longer_side_in_pixels_percent_of_digits": sides,
           "centre_row": number("centre of mass, row", rows, many, digits=2),
           "centre_column": number("centre of mass, column", cols, many,
                                   digits=2),
           "pen_in_pixels": number("about how thick the pen is", pen, 1000,
                                   digits=1)}
    # a digit drawn small in a corner of a fine square of 280 x 280, and the
    # same after place()
    n = 2000
    fine = F.interpolate(X_test[:n], size=(160, 160), mode="bilinear",
                         align_corners=False)
    square = torch.zeros(n, 1, 280, 280)
    square[:, :, 10:170, 10:170] = fine
    corner = F.avg_pool2d(square, 10)
    placed = torch.stack([place(p) for p in square[:, 0]])[:, None]
    again = torch.stack([place(p) for p in X_test[:n, 0]])[:, None]
    y = y_test[:n]
    out["test"] = {
        "how": "First 2,000 test digits. Corner: shrunk from 28 to 16 pixels "
               "and put at the top left. Placed: cut out, longer side made "
               "20 pixels, centre of mass put on pixel 14.",
        "as_they_are": r(100 * mnist.accuracy(model, X_test[:n], y), 1),
        "as_they_are_placed": r(100 * mnist.accuracy(model, again, y), 1),
        "corner": r(100 * mnist.accuracy(model, corner, y), 1),
        "corner_placed": r(100 * mnist.accuracy(model, placed, y), 1)}
    save("centring", out)
    print(json.dumps(out, indent=1))


def card(i, X_test, y_test, model):
    """One test digit with what the browser network says about it."""
    text = hex_levels(X_test[i, 0])
    with torch.inference_mode():
        shares = model(from_hex(text)[None]).softmax(1)[0]
    says = shares.argmax().item()
    return {"index": i, "digit": y_test[i].item(), "says": says,
            "share": r(shares[says].item(), 3),
            "share_of_digit": r(shares[y_test[i]].item(), 3),
            "shares": r(shares, 3), "pixels": text}


def main():
    X, y, X_test, y_test = mnist.load()
    model = network_of_the_post()
    small, layers, blob = small_network(model)
    (PUBLIC / "digits-plain.bin").write_bytes(blob)
    levels = (X_test * 15).round() / 15
    right = {name: 100 * mnist.accuracy(m, pics, y_test) for name, m, pics in (
        ("full", model, X_test), ("8_bits", small, X_test),
        ("8_bits_16_grey_levels", small, levels))}
    a = mnist.scores(model, X_test)
    b = mnist.scores(small, X_test)
    away = (a.softmax(1) - b.softmax(1)).abs()
    share, says = b.softmax(1).max(1)
    if "--look" in sys.argv:
        torch.save((says, share), sys.argv[-1])
        return
    ok = says == y_test
    sure = {}
    for low, high in ((0, .5), (.5, .9), (.9, .99), (.99, 1.01)):
        here = (share >= low) & (share < high)
        sure[f"{low} to {min(high, 1)}"] = {
            "digits": int(here.sum()), "right": int((here & ok).sum())}
    (PUBLIC / "digits-plain.json").write_text(json.dumps({
        "about": "Reads a digit: 784 grey values (0 empty to 1 full ink, row "
                 "by row), 32 neurons, 10 scores for the digits 0 to 9.",
        "how": "digits-plain.bin holds whole numbers of 8 bits with a sign. A "
               "layer starts at byte start and is stored row by row, one row "
               "for each neuron. output[row] = sum(number[row][column] * "
               "scale[row] * input[column]) + bias[row]. relu: below 0 "
               "becomes 0. Shares: softmax of the 10 scores.",
        "test_right_percent": r(right["8_bits"], 2),
        "layers": layers}) + "\n")
    lost = share[~ok]
    save("browser", {
        "how": "The network of the code blocks digits_model and "
               "digits_train. 8 bits for each weight with "
               "one scale for each neuron; scales and biases stay exact.",
        "bytes": len(blob),
        "right": {k: r(v, 2) for k, v in right.items()},
        "answers_that_change": int((a.argmax(1) != b.argmax(1)).sum()),
        "largest_change_of_a_share": r(away.max().item(), 4),
        "mean_change_of_a_share": r(away.mean().item(), 6),
        "how_sure_and_how_right": sure,
        "mistakes": {
            "digits": len(lost),
            "middle_share": r(lost.median().item(), 3),
            "over_90_percent_sure": int((lost > 0.9).sum()),
            "of_all_digits_over_90_percent_sure": int((share > 0.9).sum()),
            "under_50_percent_sure": int((lost < 0.5).sum())}})
    print(len(blob), right)
    centring(small, X, X_test, y_test)

    exact = mnist.plain(32).double()       # straight from the two files
    with torch.no_grad():
        for i, layer in zip((1, 3), layers):
            n = layer["rows"] * layer["columns"]
            whole = torch.frombuffer(bytearray(blob), dtype=torch.int8,
                                     offset=layer["start"], count=n)
            scale = torch.tensor(layer["scale"], dtype=torch.float64)
            exact[i].weight.copy_(whole.reshape(layer["rows"], -1)
                                  * scale[:, None])
            exact[i].bias.copy_(torch.tensor(layer["bias"],
                                             dtype=torch.float64))
    tests = []
    for i in (0, 1, 2, 8, 1234):
        whole = (X_test[i, 0] * 255).round().int().flatten().tolist()
        with torch.inference_mode():
            x = torch.tensor(whole, dtype=torch.float64)[None] / 255
            hidden = exact[2](exact[1](x))[0]
            s = exact(x)[0]
        tests.append({"index": i, "digit": y_test[i].item(),
                      "pixels": "".join(f"{v:02x}" for v in whole),
                      "after_relu": r(hidden, 6), "scores": r(s, 6),
                      "shares": r(s.softmax(0), 6)})
    (HERE / "fixtures.json").write_text(json.dumps({
        "how": "pixels: two letters (00 to ff) for each of the 784 pixels, "
               "divide by 255. after_relu, scores and shares come from the "
               "network in digits-plain.bin, worked out in 64 bits.",
        "tests": tests}) + "\n")
    cards = [card(i, X_test, y_test, small) for i in EXAMPLES]
    assert all(c["says"] == c["digit"] for c in cards)
    about = ("Real test digits of MNIST (Y. LeCun, C. Cortes, C. Burges; "
             "CC BY-SA 3.0), in 16 grey levels. pixels: 784 letters, 0 (empty) "
             "to f (full ink), row by row, divide by 15. index: place "
             "among the 10,000 test digits. shares: what the network in "
             "digits-plain.bin says for 0 to 9.")
    (PUBLIC / "digits-examples.json").write_text(json.dumps(
        {"about": about, "digits": cards}) + "\n")
    more = [card(i, X_test, y_test, small) for i in OTHER_HANDS]
    (HERE / "samples.json").write_text(json.dumps(
        {"about": about + " The first is the 7 of the film, then one more of "
         "each digit, from other hands.", "digits": more}) + "\n")
    wrong = [card(i, X_test, y_test, small) for i in MISTAKES]
    assert all(c["says"] != c["digit"] for c in wrong)
    (HERE / "mistakes.json").write_text(json.dumps(
        {"about": about + " All eight are read wrong. digit: the truth. "
         "says and share: the answer and how sure it was.",
         "digits": wrong}) + "\n")


if __name__ == "__main__":
    main()
