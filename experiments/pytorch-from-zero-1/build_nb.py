"""Builds public/notebooks/pytorch-from-zero-1.ipynb from blocks.py, runs it, and saves it with what it printed.

python build_nb.py            reads the data from this repository while it runs
PYTORCH_DATA=online python build_nb.py    reads the data from the address that is in the notebook
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

from blocks import B, NOTEBOOK

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'public/notebooks/pytorch-from-zero-1.ipynb'
DATA = os.environ.get('PYTORCH_DATA', str(ROOT / 'public/data/pytorch'))
POST = 'https://arunprakash.ai/posts/2026/pytorch-from-zero-1.html'
ONLINE = 'https://raw.githubusercontent.com/arunslb123/arunprakashai/main/public/data/pytorch/'

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

INTRO = f'''# PyTorch from zero, 1: how a model learns

This goes with the post [PyTorch from zero, 1: how a model learns]({POST}). Every piece of code of the post is here, in the same order. It needs no graphics card, and all of it runs in less than a minute.

**How to run it:** a cell is a box with text or code. Click into a grey cell and press Shift and Enter. Start with the first one and go down, because later cells use what earlier ones made. Then change a number, guess what will happen, and run the cell again.

**If you come back another day,** the computer has forgotten what the cells made. Click into the cell where you want to go on, and choose Runtime, then Run before. That runs everything above it again.

On Colab everything is installed. On your own computer, install these first: `pip install torch pandas notebook`. PyTorch 2.6 or newer is fine. The first cell says which one you have.'''

# a string: a text cell. ('block', name) or ('notebook', name): code.
PLAN = [
    ('notebook', 'version'),
    '# Part 1: One dial',
    '## A model with one dial\n\nFloors go in, the model multiplies them by its dial `w`, guesses come out.', 'guess',
    '### What a tensor looks like\n\nOne number, a list, a table, a stack of two tables. The shape says how many there are in each direction.', 'shapes',
    'Taking something out: counting starts at 0, so `rides[0]` is the first ride. `rides[:, 0]` is the first column, the floors. The dtype is the kind of number: with dots they are decimals, without dots whole numbers, and a model works with decimals.', ('notebook', 'take_out'),
    '## How wrong is it?\n\nError, square, mean: one number for all three rides.', 'loss',
    '## Turn it yourself\n\nThe loss for every dial setting from 0 to 6.', 'try_all',
    '# Part 2: Downhill',
    '## Which way is down?\n\nFirst with a test turn: turn the dial a tiny bit and measure again. Then the exact way.', 'nudge', 'exact',
    '## One step, and then another\n\nGuess, measure, nudge, five times.', 'descent',
    '## The doors take time too\n\nNow there are two dials, `w` and `b`, and each has its own slope.', 'two_dials',
    '# Part 3: Who is to blame?',
    '## PyTorch keeps track for you\n\nThe same −40 and −10 as by hand.', 'autograd',
    'A number that is used twice gets the blame of both uses: 3 and 3.', 'used_twice',
    '## For the curious: a small autograd\n\nTwo kinds of sums and a way back, in 21 lines.', 'value',
    'Is it right? This cell makes 100 random chains, sends each through our small autograd and through PyTorch, and compares the slopes. There is no need to read it.', ('notebook', 'value_check'),
    '## The slope that piles up\n\nThe training loop with autograd, and the nudge still by hand.', 'by_hand_autograd',
    '`backward()` adds to what is already in `w.grad`.', 'pile',
    'This is the code of the video. The line that empties the slope is missing. The dial swings, and no error message appears.', 'forgot',
    '# Part 4: The PyTorch way',
    '## Three ready-made parts\n\nThe model, the loss, and the optimizer that nudges.', 'parts',
    'The guesses are perfect here, so the loss should be 0. But one shape is `[3, 1]` and the other `[3]`, and PyTorch compares each guess with each answer.', 'shape_trap',
    '## Five lines that train everything', 'train',
    'Use it for a ride of 7 floors, save it, and load it again.', 'use',
    '## Your own model as a class\n\nIt starts with the same numbers and learns with the same five lines, so it gives the same answer.', 'klass',
    '# Part 5: Real birds',
    '## The same lines on real penguins\n\nThe length of a flipper in millimetres goes in. How heavy the bird is, in kilograms, should come out. The data is [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) (free to use, CC0).', 'penguins_load',
    'With the learning rate that worked for the elevator, the loss explodes. `e+08` means: move the point 8 places to the right.', 'penguins_fail',
    'Subtract the average from each flipper, and divide by the spread. Now they lie around 0.', 'standardise',
    'The same five lines with `x` in place of `flipper`. The model starts fresh, because the last one is full of `nan`.', 'penguins_train',
    'Now the 66 birds that it has not seen.', 'penguins_test',
    '## Other ways down\n\nThe number of steps until the loss is below 0.001 and stays there, for the plain optimizer, momentum and Adam. Each has its best learning rate out of twelve. The fourth number is momentum again, but it keeps only 0.5 of its last nudge, where the usual setting is 0.9. The new slope is added as before. (An answer of 500 means that 500 steps were not enough.)', 'optimizers',
    '''# Things to change

Guess what will happen before you run it. After a change, run the cells of that section again from its first one. Then put the old line back before you try the next.

1. In “Three ready-made parts”, let the ride of 4 floors take 20 seconds, because somebody held the door. Then run “Five lines that train everything” again. Which `w` and `b` does the model find now?
2. In “The same lines on real penguins”, let the model learn from 20 birds, where it had 267: put `flipper, kilos = flipper[:20], kilos[:20]` under the two lines that split the birds. How much worse is it on new birds?
3. Run “Three ready-made parts” again, so that the model starts fresh. Then take `optimizer.zero_grad()` out of the five lines, and put `print(model.weight.item())` at the end of the loop, pushed in like the lines above it. What does the weight do?

The answers are at the end of the post.''',
]


def cells():
    out = [md(INTRO)]
    for item in PLAN:
        if isinstance(item, tuple):
            out.append(code(NOTEBOOK[item[1]]))
        elif item not in B:
            out.append(md(item))
        else:
            b = B[item]
            if b['ready']:
                out.append(code('# getting ready\n' + b['ready']))
            out.append(code(b['code'] + ('\n\n' + b['after'] if b['after'] else '')))
    missing = set(B) - {p for p in PLAN if isinstance(p, str)}
    assert not missing, missing
    return out


def notebook():
    nb = nbf.v4.new_notebook(cells=cells(), metadata={
        'colab': {'provenance': []},
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}})
    for i, c in enumerate(nb.cells):
        c['id'] = f'c{i:02}'
    return nb


def run(nb, kernel='python3'):
    """Runs a copy that reads the local data, and returns what each cell printed."""
    copy = nbf.from_dict(nb)
    if DATA != 'online':
        for c in copy.cells:
            c.source = c.source.replace(ONLINE, DATA.rstrip('/') + '/')
    with tempfile.TemporaryDirectory() as scratch:
        NotebookClient(copy, timeout=300, kernel_name=kernel, resources={'metadata': {'path': scratch}}).execute()
    return copy


if __name__ == '__main__':
    start = time.time()
    nb = notebook()
    done = run(nb)
    for c, d in zip(nb.cells, done.cells):
        if c.cell_type != 'code':
            continue
        c.execution_count = d.execution_count
        c.outputs = []
        for o in d.outputs:                   # one box for what one cell printed
            assert o.output_type == 'stream' and o.name == 'stdout', (c.source[:80], o)
            if c.outputs:
                c.outputs[-1].text += o.text
            else:
                c.outputs.append(o)
    nbf.validate(nb)
    text = nbf.writes(nb)
    for private in ('/home/', '/tmp/', '/root/', '/mnt/', 'Warning'):
        assert private not in text, private
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out.write_text(text + '\n')
    print(f'{len(nb.cells)} cells, {time.time() - start:.0f} s, {len(text) / 1000:.0f} KB')
