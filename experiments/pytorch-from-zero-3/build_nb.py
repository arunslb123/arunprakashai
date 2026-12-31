"""Builds public/notebooks/pytorch-from-zero-3.ipynb from blocks.py, runs it, and saves it with what it printed.

    python build_nb.py [another path]

While it runs here, the digits come from the folder in PYTORCH_DATA (or ./data) and the names from this repository.
The saved notebook holds the addresses that everybody can use.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

from blocks import B
from run_blocks import local

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "public/notebooks/pytorch-from-zero-3.ipynb"
POST = "https://arunprakash.ai/posts/2026/pytorch-from-zero-3.html"

INTRO = f"""# PyTorch from zero, 3: how a model sees and reads

This goes with the post [PyTorch from zero, 3: how a model sees and reads]({POST}). Every piece of code of the post is here, in the same order. It needs no graphics card, and all of it runs in two to four minutes.

**How to run it:** click into a grey cell and press Shift and Enter. Start with the first one and go down, because later cells use what earlier ones made. Then change a number, guess what will happen, and run the cell again.

**If you come back another day,** the computer has forgotten what the cells made. Click into the cell where you want to go on, and choose Runtime, then Run before. That runs everything above it again.

On Colab everything is installed. On your own computer, install these first: `pip install torch torchvision pandas notebook`. PyTorch 2.6 or newer is fine. Your last digits can differ a little from ours."""

# a name of blocks.py: code. Anything else: a text cell.
PLAN = [
    "## A 7, and the same 7 with its squares shuffled\n\nThe first cell gets the 70,000 handwritten digits (about 12 MB, once).", "shuffled",
    "# Part 1: A small window that slides",
    "## One filter, by hand\n\nNine products and one sum, at each of the nine places. Then the same with one line of PyTorch.", "by_hand_conv", "conv",
    "## How big is the map?\n\nThe rule on the left, what PyTorch makes on the right.", "sizes",
    "## Many filters make a stack\n\nHow many weights 32 filters have, and how many a plain layer between the same sizes would need.", "count",
    "## Keep the strongest\n\nThe largest number of each block of 2 × 2.", "pool",
    "## The whole network\n\nOne digit goes through, and we print the shape after each layer.", "cnn",
    "## Does it help?\n\nOnce through the 60,000 digits. This takes 10 to 60 seconds. Run the cell a second time, and the network goes on from where it was.", "train",
    "Now the test digits move to the right. The two numbers in each line are wrong answers of 10,000: first the plain network with as many weights, then the one with filters.", "moved",
    "# Part 2: Deeper",
    "## A window of one square\n\nA weighted sum through the stack, and what it saves: the number of multiplications straight there, and through 8 maps first.", "one_by_one",
    "## Several windows at once\n\nFour roads, and their maps on one stack.", "inception",
    "## Fifteen blocks in code\n\nFirst a network of 32 layers, one after the other.", "plain_deep",
    "The same layers in blocks of two, each with a shortcut around it.", "block",
    "Both learn from the same 10,000 digits, once through. In each line: the number of weights, wrong answers on those 10,000 digits, and wrong answers on 10,000 new ones. The long network without shortcuts can land far from our number, because luck plays a large part in it.", "deepnet",
    "## Borrow a trained network\n\nIt has already learned to see, and gets a new last layer (the download is 45 MB).", "borrowed",
    "# Part 3: Reading one letter at a time",
    "## One letter isn’t enough\n\nWhat comes after each letter of mississippi, and the best that a model without a note can do.", "one_letter",
    "## A note that goes along\n\nFour letters by hand, with a note of two numbers.", "note_by_hand",
    "The same numbers from PyTorch’s own cell, with our weights copied into it.", "rnn_same",
    "## From letters to numbers\n\nA table with a row for each letter. Looking up a row, and multiplying with a list that holds a single 1, give the same numbers.", "embedding",
    "## Teach it one word\n\nThe model first. We send the word through once before training, only to see that the shapes fit.", "speller",
    "What it says after 0, 10, 20 and more steps. It should say `ississippi`.", "spell",
    "# Part 4: A whole word in, one answer out",
    "## Which country is this town in?\n\n19,000 names of towns in ten countries, from [GeoNames](https://www.geonames.org/) (CC BY 4.0), in small letters without accents.", "towns_data", "reader",
    "## Names of different lengths\n\nShort names get empty places at the end. Here the answer comes from the last place of the table, after all the empty ones.", "padding_wrong",
    "Now the answer comes from the note after the last real letter.", "pack",
    "## A note with gates\n\nFirst the shapes when one cell starts at the front and another at the end.", "both_ways",
    "Three cells with about the same number of weights. The last number in each line: wrong answers for the 1,900 names of the test.", "compare",
    "Ask the last one, the GRU. Put in a name of your own, in small letters without accents.", "ask",
    "## The number that could fool you\n\nA rival that can’t read in order at all. It only adds up votes for the pairs of letters in a name.", "count_pairs",
    "## When you go on with code\n\nA faster chip, if PyTorch finds one, and a compiled model.", "faster",
    """# Then change something

Guess what will happen before you run it. After a change, run the cells of that section again from its first one. Then put the old line back before you try the next. The answers are at the end of the post.

1. In “One filter, by hand”, lay the filter on its side, with `1., 0., -1.` in each of its three rows. What does the map show now?
2. In “Fifteen blocks in code”, take 8 layers and not 32: `range(6)` for the network without shortcuts, `range(3)` for the blocks. How much does the shortcut help?
3. In “Teach it one word”, give the note 2 numbers, not 8: `3, 2` in the RNN and `nn.Linear(2, 4)`. Can it still learn the word?""",
]


def cells():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    out = [md(INTRO)]
    for item in PLAN:
        if item not in B:
            out.append(md(item))
            continue
        b, first = B[item], ""
        if b["ready"].startswith("torch.manual_seed") and "\n" not in b["ready"]: first = b["ready"] + "\n"
        elif b["ready"]: out.append(code("# getting ready\n" + b["ready"]))
        out.append(code(first + b["code"] + ("\n\n" + b["after"] if b["after"] else "")))
    missing = set(B) - set(PLAN)
    assert not missing, missing
    return out


def notebook():
    nb = nbf.v4.new_notebook(cells=cells(), metadata={
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    for i, c in enumerate(nb.cells): c["id"] = f"c{i:02}"
    return nb


def run(nb):
    """Runs a copy that reads the files of this computer, and gives back what each cell printed."""
    copy = nbf.from_dict(nb)
    for c in copy.cells:
        if c.cell_type == "code": c.source = local(c.source)
    with tempfile.TemporaryDirectory() as scratch:
        NotebookClient(copy, timeout=900, kernel_name="python3", resources={"metadata": {"path": scratch}}).execute()
    return copy


if __name__ == "__main__":
    start = time.time()
    nb = notebook()
    for c, d in zip(nb.cells, run(nb).cells):
        if c.cell_type != "code": continue
        c.execution_count, c.outputs = d.execution_count, []
        for o in d.outputs:                          # one box for what one cell printed
            assert o.output_type == "stream" and o.name == "stdout", (c.source[:80], o)
            if c.outputs: c.outputs[-1].text += o.text
            else: c.outputs.append(o)
    nbf.validate(nb)
    text = nbf.writes(nb)
    for private in ("/home/", "/tmp/", "/root/", "/mnt/", "Warning"): assert private not in text, private
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out.write_text(text + "\n")
    print(f"{len(nb.cells)} cells, {time.time() - start:.0f} s, {len(text) / 1000:.0f} KB")
