# PyTorch from zero, 1: the code and the measurements

Everything behind the numbers of [PyTorch from zero, 1: how a model learns](https://arunprakash.ai/posts/2026/pytorch-from-zero-1.html). It is small: no graphics card, and about half an hour on one processor core. One job takes 20 minutes of that, `penguins_raw_in_pytorch`, because it really takes nearly eight million steps. The rest needs five to ten minutes.

## Run it

You need Python 3.12 or newer with `torch` (2.6 or newer), `numpy` and `pandas`, and for the notebook also `nbformat`, `nbclient` and `ipykernel`. Our numbers come from PyTorch 2.16.0 with Python 3.13, on one core.

| Command | What it does |
| --- | --- |
| `python run_blocks.py` | Runs every piece of code of the post in order, a few seconds. Writes what each one printed to `out.json` and `out.txt`. |
| `python run.py` | All measurements, about half an hour. Writes `results.json` and `drawings.json`. |
| `python run.py race pile` | Only the ones you name. The other results stay as they are. |
| `python build_nb.py` | Builds and runs [the notebook](../../public/notebooks/pytorch-from-zero-1.ipynb). |

The data is read from `public/data/pytorch/` of this repository. Another folder: set `PYTORCH_DATA`.

## The files

- `blocks.py`: the code of the post, by name. `ready` is what has to exist first, `code` is what the post shows, `after` prints the result.
- `results.json`: every measured number. For each: `what` it counts, on how many `examples`, with how many `seeds` (0 means that nothing in it is random), then `mean`, `low` and `high`. The rest of an entry holds the details, for example every learning rate of the race. `first_errors` holds the messages that a beginner meets first, `old_code` what today’s PyTorch does with older lines, and `changes` what happens in the three things to change at the end of the post, and when `zero_grad()` is left out or the loss adds up in place of averaging. `race_second_knob` repeats the race with other settings of momentum. In all races a setting counts only if the loss stays below 0.001 to the end of the run. Adam with a large rate can settle for more than 500 steps and then jump out again: such a row has `settled_for_a_while_at`, `jumped_out_at` and `highest_loss_after_that`. `penguins_raw_rounding` shows why the tiny rate stops before the goal: the nudge is smaller than half of the last step that a 32-bit number can make there. `value` counts how often the small autograd runs its `backward`, and through how many sums PyTorch walks for the same chain.
- `drawings.json`: longer lists for the drawings and films. `steps` and `bowl` (one dial), `valley` (200 steps with two dials), `pile`, `optimizers`, `five` (the first three rounds of the five lines and the last one), `nan` (the loss that explodes), `standardised`, `penguins` (all points and the line).

## What can differ on your machine

- The times in `backward`. The ratio of the two times should be close to ours.
- The late digits of the exploding loss. They are rounding noise, and they change with the PyTorch version and the number of threads. That is why the post prints only two digits of it. That it ends in `inf` and then `nan` doesn’t change.
- The place where training on raw millimetres comes to a stop (`penguins_raw_in_pytorch`). It is rounding that stops it, so another version can stop a little earlier or later.

## The data

The rides are made up. The penguins are real: [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) by Allison Horst, Alison Hill and Kristen Gorman (2020), measured on islands near Palmer Station, Antarctica, with the licence CC0. `public/data/pytorch/penguins.csv` holds the 333 of the 344 birds that have every value and six of the columns. We took the table from [seaborn-data](https://github.com/mwaskom/seaborn-data), in its order (by species), and compared it with the original: the values are the same.

The 7 in the first drawing is the first test picture of MNIST, by Yann LeCun, Corinna Cortes and Christopher Burges. The [Keras documentation](https://keras.io/api/datasets/mnist/) gives [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), and we follow it.
