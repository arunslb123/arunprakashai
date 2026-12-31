# PyTorch from zero, 3: the code and the measurements

Everything behind the numbers of [PyTorch from zero, 3: how a model sees and reads](https://arunprakash.ai/posts/2026/pytorch-from-zero-3.html). No graphics card is needed. The code of the post runs in two to three minutes. All measurements together take about five hours on one processor core, and each can be run alone.

## Run it

You need Python 3.12 or newer with `torch` (2.6 or newer), `torchvision` and `pandas`, for the notebook also `nbformat`, `nbclient` and `ipykernel`, and to make the list of towns again `geonamescache` (3.0). Our numbers come from PyTorch 2.16.0 with Python 3.13, on one core.

| Command | What it does |
| --- | --- |
| `python run_blocks.py` | Runs every piece of code of the post in order. Writes what each one printed to `out.json` and `out.txt`. |
| `python run.py <name>` | One measurement, see below. Its numbers go into `results.json`, the others stay as they are. |
| `python build_nb.py` | Builds and runs [the notebook](../../public/notebooks/pytorch-from-zero-3.ipynb). While it runs here, the cell with the borrowed network starts from random weights, because the 45 MB are not needed for the shapes that it prints. |
| `python towns_csv.py` | Makes `public/data/pytorch/towns.csv` again. |
| `node check_browser.mjs` | Runs the networks of the page with the arithmetic of the page, and compares with `fixtures.json`. Needs Node 22.18 or newer. |

The handwritten digits are loaded into `data/` the first time. Another folder: set `PYTORCH_DATA`. Trained networks are kept in `cache/`, or in the folder that `CACHE` names.

| `python run.py …` | What it measures |
| --- | --- |
| `pictures <network> <how>` | Wrong answers for the test digits, in place and moved to the right. Networks: `plain` (26 neurons), `plain32`, `cnn`, `cnn_mean` and `cnn_mean3` (each map becomes one number at the end). How: `normal`, `moved` (each digit moved at random while training), `shuffled`. |
| `rates <network> <how>`, `best_rate <network> <how>` | The same table with a learning rate for each network: first three rates on 50,000 training digits, judged on the other 10,000, then three starts at the best one. |
| `filters`, `ink_lost` | How alike the learned filters are to the one we made by hand, and how much of a digit falls off the picture. Needs `pictures cnn normal`. |
| `depth norm`, `depth no_norm`, `depth_check` | 8, 20, 32 and 44 layers, with and without shortcuts, with and without batch norm. `depth norm 44` trains one depth only. |
| `depth_longer` | After each of six epochs: 8 layers, and 44 layers with and without shortcuts. The same starts and digits as `depth norm`, so the first epoch gives the same counts. |
| `start_values` | The same without batch norm, but with start values made for ReLU. |
| `likeness` | How alike the maps are from one block to the next in 32 trained layers, with and without shortcuts. |
| `other_starts` | The 32 layers of the post’s own code (one epoch over 10,000 digits) from three more starts. |
| `mississippi`, `spell_path` | The word, for notes of 1 to 16 numbers, and the run of the post step by step. |
| `tune`, `compare` | The town models (letters, pairs, filters over the letters, RNN, GRU and larger ones): first the learning rate and weight decay for each (six pairs, the same for all), then three starts each. |
| `dropout_tune`, `dropout` | Dropout for the GRU and for the pairs, and for the large version of each. New settings for each, chosen with the names for choosing, then three starts. `dropout GRU 3 60`: up to 60 epochs. `seven_countries GRU dropout`: with 29,400 names. |
| `padding`, `padding_check`, `more_names`, `seven_countries`, `longer`, `mixed_letters`, `who_is_right` | The note after the empty places, fewer training names, more of them in seven countries, longer training, names with their letters in random order, and who gets which names right. Need `tune`, and the last one `compare`. |
| `votes` | The votes of each pair of letters in one name, guildford, and their sums. |
| `compiled` | How long one hand of 64 digits takes with and without `torch.compile`, for training and for use, with one thread and with two. |
| `browser` | The networks in 8 bits for the page. Needs `pictures plain normal`, `pictures cnn normal` and `compare GRU`. |
| `checks`, `changes` | Small facts, each in a second or two, and what happens in the three things to change. |

## The files

- `blocks.py`: the code of the post, by name. `ready` is what has to exist first, `code` is what the post shows, `after` prints the result.
- `results.json`: every measured number. For each entry: `what` it counts, on how many `examples`, with how many `seeds` (starts), and `result` with `mean`, `low`, `high` and `each`. The rest says how: rounds, steps, number of weights.
- `figures/`: longer lists for the drawings and films. `pictures.json` (a real 7, the same 7 shuffled, the 16 learned filters and their maps), `deep-norm.json` and `deep-no_norm.json` (loss while training, and the size of the slopes layer by layer), `spell.json` (what the model says at every step), `towns.json` (which countries get mixed up), `checks.json` and `changes.json`.
- `fixtures.json`: inputs with the exact outputs of the three networks of the page.

## What can differ on your machine

The last digits of everything that is trained. The long network without shortcuts (block `deepnet`) can land far away: 5,451 mistakes on new digits with one thread, 3,602 with four. Another processor, another number of threads or another version of PyTorch adds up numbers in another order, and the differences grow while training. The ranges over three starts show how much that matters.

## The data

- **Digits:** MNIST by Yann LeCun, Corinna Cortes and Christopher Burges, made from data of NIST: 60,000 pictures for training and 10,000 for the test, loaded through torchvision. The [Keras documentation](https://keras.io/api/datasets/mnist/) gives CC BY-SA 3.0, and we follow it: the few test digits in `fixtures.json` and `figures/pictures.json` are under [that licence](https://creativecommons.org/licenses/by-sa/3.0/).
- **Towns:** `public/data/pytorch/towns.csv` is made from [GeoNames](https://www.geonames.org/), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), through the Python package `geonamescache`. We changed it: places with 500 people or more in ten countries, names of 3 to 20 signs in small letters without accents (only a to z, space, hyphen and apostrophe), 1,900 for each country, drawn at random. Names that occur in more than one of the ten countries are left out. Britain means England, Scotland and Wales. Regions that two countries claim are left out. The first 15,200 rows are for training, the next 1,900 for choosing settings, the last 1,900 for the test, each with the same number of names from every country. Names of one country that share a rare long word (“frankfurt am main” and “frankfurt an der oder”) stand in the same part.
