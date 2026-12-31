"""Builds public/notebooks/pytorch-from-zero-2.ipynb from blocks.py, runs it
from top to bottom, and saves it with what it printed.

    python build_nb.py             # reads the data from this repository
    python build_nb.py --online    # reads it from the address in the notebook

The handwritten digits are looked for in PYTORCH_DATA, else downloaded.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

from blocks import B
from run_blocks import URL

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "public" / "notebooks" / "pytorch-from-zero-2.ipynb"
POST = "https://arunprakash.ai/posts/2026/pytorch-from-zero-2.html"
TITLE = "PyTorch from zero, 2: how a model decides"

# a text cell, or the name of a block
PLAN = [
    f"""# {TITLE}

This goes with the post [{TITLE}]({POST}). Every piece of code of the post is here, in the same order. It needs no graphics card, and all of it runs in one to three minutes. The last digits may differ a little on your computer, because computers round in different ways.

**How to run it:** a cell is a box with text or code. Click into a grey cell and press Shift and Enter. Start with the first one and go down, because later cells use what earlier ones made. Then change a number, guess what will happen, and run the cell again.

**If you come back another day,** the computer has forgotten what the cells made. Click into the cell where you want to go on, and choose Runtime, then Run before. That runs everything above it again.

On Colab everything is installed. On your own computer, install these first: `pip install torch torchvision pandas notebook`. PyTorch 2.6 or newer is fine.""",
    "# Part 1: Yes or no",
    "## A straight line can’t say maybe\n\nSix days with an avocado: 0 means not ready, 1 means ready. The best line says 2.17 for day 10.", "line",
    "## Squash the score\n\nThe sigmoid turns any score into a share between 0 and 1.", "sigmoid",
    "## A fairer penalty\n\nThe penalty for giving the truth a share of 99%, 90%, 50%, 10% or 1%. First the surprise, then the squared error.", "surprise",
    "## Yes or no in PyTorch\n\nThe same five lines as in the first post. Only the loss is new.", "yesno",
    "Why the loss takes the raw score: for a score of 200 the share is exactly 1, and the surprise has no end.", "unsafe",
    "# Part 2: Wide and deep",
    "The five lines go into a function, so that we don’t have to write them again. The optimizer in it is Adam. The second function counts the right answers.", "train",
    "## The avocado gets too old\n\nNine days now. One neuron gives up and says 33% for each of them.", "nine_one",
    "## Two neurons make a bump\n\nA hidden layer of eight neurons.", "hidden",
    "How many of 20 random starts get all nine days right? This cell takes the longest in this part, up to a minute.", "widths",
    "## Without a bend, layers are wasted\n\nThree layers in a row, but no bend between them.", "nobend",
    "## Which bend?\n\nThe size of the blame at the last and at the first of ten layers.", "blame_depth",
    "## Many inputs: the matrix\n\nFour numbers for each penguin. Is it male or female? The data is [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) (free to use, CC0).", "penguins_load",
    "One row of birds goes over the column of weights. We chose these weights by hand.", "matrix",
    "One neuron, trained on 267 birds, and tested on 66 others.", "one_neuron",
    "Two hidden layers know all 267 birds by heart, and do worse with the new ones.", "deeper",
    "# Part 3: Feeding the model",
    "## Dataset and DataLoader\n\nA Dataset says how many examples there are, and hands over number i.", "dataset",
    "A DataLoader shuffles and deals: eight hands of 32 birds, and one of 11. From here on, `x` and `y` are one hand, no longer all the birds.", "loader",
    "Two loops: epochs outside, hands inside.", "loop2",
    "# Part 4: Ten answers",
    "## Three scores, one choice\n\nWhy not divide the scores by their sum? It doesn’t work when a score can be under 0. And with two answers, softmax is the sigmoid of the gap between them.", "gap",
    "## The same penalty, for any number of answers\n\nThree scores become three shares that add up to 1. The last two lines are the penalty, by hand and by PyTorch.", "softmax",
    "A loss below 0 can’t be right. Here a loss that wants logarithms of shares got raw scores.", "negative",
    "Which of three kinds is it?", "species",
    "## Reading handwritten digits\n\nThe digits are MNIST, by Yann LeCun, Corinna Cortes and Christopher Burges. The first run downloads about 12 MB.", "digits_data", "digits_model",
    "Five times through 60,000 pictures. This takes 10 to 60 seconds.", "digits_train", "digits_test",
    "One picture of a 7: ten scores, and ten shares.", "one_digit",
    "How to send the model and a picture to a graphics card, if there is one. It would hardly make our training faster, because about four fifths of the time goes into fetching the pictures and turning them into tensors.", "device",
    "## The softmax you add twice\n\nThe model is completely sure and right, and the loss is still 1.46.", "twice",
    "## Draw one yourself\n\nThe same digits, moved to the right by a few pixels.", "shifted",
    """# Things to change

Guess what will happen before you run it. After a change, run the cells of that section again from its first one. Then put the old line back before you try the next.

1. In “Two neurons make a bump”, change both `8` to `2`. Does it still find the bump? Then try `torch.manual_seed(1)`.
2. In “Dataset and DataLoader”, change `batch_size=32` to `batch_size=267`, and run the section again. How low does the loss get in ten epochs, and how many steps is that?
3. In “Reading handwritten digits”, change both `32` to `128`, and run every cell from there to the end. How many more digits does it read right, and does it help with the moved ones?""",
]


def build():
    cells = []
    for item in PLAN:
        if item not in B:
            cells.append(nbf.v4.new_markdown_cell(item))
            continue
        b = B[item]
        if b["ready"]:
            cells.append(nbf.v4.new_code_cell(b["ready"]))
        cells.append(nbf.v4.new_code_cell(
            b["code"] + ("\n\n" + b["after"] if b["after"] else "")))
    for i, c in enumerate(cells):
        c["id"] = f"c{i:02}"
    assert [p for p in PLAN if p in B] == list(B), "a block is missing"
    return nbf.v4.new_notebook(cells=cells, metadata={
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python"}})


def run(nb, online):
    """Runs it in an empty folder. The local folder is only used here and is
    never written into the notebook."""
    sources = [c.source for c in nb.cells]
    here = str(REPO / "public" / "data" / "pytorch") + "/"
    with tempfile.TemporaryDirectory() as folder:
        if os.environ.get("PYTORCH_DATA"):
            os.symlink(os.environ["PYTORCH_DATA"], Path(folder) / "data")
        if not online:
            for c in nb.cells:
                c.source = c.source.replace(URL, here)
        try:
            NotebookClient(nb, timeout=600, kernel_name="python3",
                           coalesce_streams=True, resources={
                               "metadata": {"path": folder}}).execute()
        finally:
            for c, source in zip(nb.cells, sources):
                c.source = source
        used = (folder, here, str(REPO), os.environ.get("PYTORCH_DATA", "-"))
    for c in nb.cells:
        c.metadata.pop("execution", None)
        for o in c.get("outputs", []):
            text = o.get("text", "") + str(o.get("data", ""))
            assert o.output_type == "stream" and o.name == "stdout", o
            assert not any(u in text for u in used), text
    return nb


if __name__ == "__main__":
    start = time.time()
    nb = run(build(), "--online" in sys.argv)
    nbf.validate(nb)
    nbf.write(nb, OUT)
    print(f"{len(nb.cells)} cells, ran in {time.time() - start:.0f} s")
