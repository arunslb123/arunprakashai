"""The same blocks with small edits: what happens in the three "things to change" of the notebook, and the
network of 32 layers from other starts."""
import contextlib
import io

import torch

from blocks import B
from run_blocks import local
from shared import HERE, save, write_json


def said(names, order, edits=()):
    """Runs the blocks in this order. edits: (block, old text, new text), for what a reader sees and for the seed.
    Gives back what the last one printed."""
    for name in order:
        b, out = B[name], io.StringIO()
        for part in ("ready", "code", "after"):
            source = b[part]
            for where, old, new in edits:
                if where == name and part == ("ready" if "seed" in old else "code"):
                    assert old in source, (name, old)
                    source = source.replace(old, new)
            with contextlib.redirect_stdout(out): exec(compile(local(source), name, "exec"), names)
    return out.getvalue().strip().split("\n")


def changes():
    torch.set_printoptions(precision=3, sci_mode=False)
    out, words = {}, ["shuffled", "train", "one_letter", "embedding", "speller", "spell"]
    small = [("speller", "3, 8, batch", "3, 2, batch"), ("speller", "nn.Linear(8, 4)", "nn.Linear(2, 4)")]
    start = [n for n in words if n != "train"]
    names = {}
    said(names, ["shuffled"])
    exec("loss_fn = nn.CrossEntropyLoss()", names)
    out["1. a note of 8"] = said(names, ["count", *start[1:]])
    said(names, ["towns_data"])                                     # a reader changes things after the whole notebook has run
    out["1. a note of 2"] = said(names, start[1:], small)
    longer = [*small, ("spell", "range(61)", "range(601)"), ("spell", "step % 10", "step % 100")]
    out["1. a note of 2, 600 steps"] = said(names, start[1:], longer)
    side = "    [1., 0., -1.],\n    [1., 0., -1.],\n    [1., 0., -1.]]"
    out["2. the filter on its side"] = said(names, ["by_hand_conv"], [("by_hand_conv", "    [1., 1., 1.],\n    [0., 0., 0.],\n    [-1., -1., -1.]]", side)])
    names["data"] = names["TensorDataset"](names["pictures"], names["answers"])
    for block in ("train", "moved"):                                # only the functions, without the training that follows
        source = B[block]["code"].split("\n\n")[0]
        exec(source, names)
    out["3. 32 layers"] = said(names, ["plain_deep", "block", "deepnet"])
    out["3. 8 layers"] = said(names, ["plain_deep", "block", "deepnet"], [("plain_deep", "range(30)", "range(6)"), ("deepnet", "range(15)", "range(3)")])
    for k, v in out.items(): print(k, v)
    write_json(HERE / "figures" / "changes.json", out)


def other_starts():
    """The block deepnet from four starts: 1 is the one in the post. 10,000 training digits, once through."""
    names = {}
    said(names, ["shuffled"])
    exec("loss_fn = nn.CrossEntropyLoss()", names)
    said(names, ["count"])
    for block in ("train", "moved"): exec(B[block]["code"].split("\n\n")[0], names)
    keys, starts = ("without shortcuts", "with shortcuts"), (1, 2, 3, 4)
    learned, new = {k: [] for k in keys}, {k: [] for k in keys}
    for seed in starts:
        edits = [(b, "manual_seed(1)", f"manual_seed({seed})") for b in ("plain_deep", "deepnet")]
        for key, line in zip(keys, said(names, ["plain_deep", "block", "deepnet"], edits)):
            learned[key].append(int(line.split()[1]))
            new[key].append(int(line.split()[2]))
        print(seed, learned, new, flush=True)
    more = dict(seeds=len(starts), starts=starts, layers=32, digits=10000, steps=157, batch=64, optimizer="Adam, 0.001", weights=78682)
    save("deep/post_code/train_wrong", "the code of the post: wrong answers for the 10,000 training digits, after one round", 10000, learned, **more)
    save("deep/post_code/test_wrong", "the code of the post: wrong answers for new digits, after one round", 10000, new, **more)


if __name__ == "__main__":
    changes()
