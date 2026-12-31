# PyTorch from zero, 2: how a model decides

The code and the measurements behind [the post](https://arunprakash.ai/posts/2026/pytorch-from-zero-2.html). The notebook with every piece of code of the post is [`public/notebooks/pytorch-from-zero-2.ipynb`](../../public/notebooks/pytorch-from-zero-2.ipynb).

## Run it

Python 3.12 or newer. `pip install torch torchvision pandas nbclient nbformat ipykernel`. Made with PyTorch 2.16.0. The code blocks also ran on 2.6.0 and gave the same numbers. No graphics card is needed. The handwritten digits (12 MB) are downloaded into `data/`, or into the folder in the environment variable `PYTORCH_DATA`.

| Command | What it does | About how long, on one processor core |
| --- | --- | --- |
| `python run_blocks.py` | runs every code block of the post in order and writes what each printed (`out.json`, `out.txt`) | 1 minute |
| `python run.py` | all measurements, into `results.json` | half an hour |
| `python run.py widths birds` | only these two | 1 to 3 minutes each |
| `python browser.py` | trains the network of the post, writes it for the browser, and the example digits | half a minute |
| `python drawings.py` | the numbers behind the drawings and films, into `drawings.json` | half a minute |
| `node check_browser.mjs` | runs the browser files in JavaScript and compares the scores with PyTorch’s | 1 second |
| `python build_nb.py` | builds the notebook from `blocks.py`, runs it, and saves it with its outputs | 1 to 2 minutes |

Seeds are fixed. Another version of PyTorch or another processor can change the last digits, and with them a few of the 10,000 test digits. With two processor cores (`OMP_NUM_THREADS=2`) the digit reader gets 9,567 right, not 9,568.

## What is in results.json

Every number says what it counts (`what`), on how many examples (`examples`), over how many random starts or splits (`seeds`), its mean, its lowest and highest value, and its standard deviation (`spread`). `how` says how the runs of a part were done.

| Part | What was measured |
| --- | --- |
| `line` | the best straight line through six days of yes and no |
| `neuron` | one neuron on six days: weight, bias and shares after 1 to 100,000 steps, with weight decay, and with two avocados that disagree |
| `penalty` | surprise and squared error for a share given to the truth, and how hard each pushes |
| `stuck` | two wrong starts, trained with both penalties at ten learning rates, and with Adam at six |
| `normal_start` | the same two penalties at the same ten rates, from 100 of PyTorch’s own random starts: how many have all six days right at the end, and from which step on |
| `nine_one` | nine days: one neuron, also with the plain optimizer of part 1, and three layers without a bend |
| `widths` | how many of 200 random starts find the bump, with 2 to 16 neurons, sigmoid and ReLU |
| `depth` | the size of the slopes in each of ten layers, what these networks learn, and what one hidden layer or more time gives |
| `birds` | penguins, male or female and which kind: 50 splits, 0, 1 and 2 hidden layers, simple rivals |
| `birds_by_steps` | the same penguins, male or female, looked at after 50 to 1,000 steps |
| `batches` | hands of 1, 32 and all 267 birds: loss after each epoch, steps, time |
| `ordered`, `ordered_digits` | a sorted file that is never shuffled, penguins and digits |
| `digit_models` | digits: five networks and two rivals |
| `digit_time` | where one epoch of the digit reader spends its time: getting the pictures ready, or the network. Also for a network with 5.8 million weights |
| `shifts` | the same digits moved by 0 to 8 pixels in four directions |
| `twice` | a softmax at the end of the model and another in the loss, three starts, then ten starts at two rates |
| `changes` | what the three things to change at the end of the notebook give |
| `one_neuron_longer` | the penguins’ single neuron after 1,000, 3,000 and 10,000 steps, beside the weights that we chose by hand |
| `cases` | single answers that the post names: the share for day 3.5, a light male among the training birds, the loss of the digit reader before its first nudge |
| `browser` | the network with 8 bits for each weight, and how sure it is when it is wrong |
| `centring` | where MNIST puts its digits, and what that does for a digit drawn in a corner |

## Other files

- `blocks.py`: the code of the post, by name. `digits.py`: the helpers for the digits.
- `../../public/data/pytorch/digits-plain.bin` and `.json`: the network 784-32-10 in 8 bits for each weight. The json says how to read it. `digits-examples.json`: ten clear test digits.
- `fixtures.json`: five digits with the exact scores, to test another version of the network.
- `mistakes.json`: eight test digits that the network reads wrong, chosen by eye out of its 438 mistakes. `samples.json`: eleven more test digits.

## Data

- **Avocados**: made up.
- **Penguins**: [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) by Allison Horst, Alison Hill and Kristen Gorman, CC0. We left out the 11 birds with missing values.
- **Handwritten digits**: MNIST by Yann LeCun, Corinna Cortes and Christopher Burges, made from data of NIST. The [Keras documentation](https://keras.io/api/datasets/mnist/) gives CC BY-SA 3.0, and we follow it: the digit pictures in this repository are under [that licence](https://creativecommons.org/licenses/by-sa/3.0/).
