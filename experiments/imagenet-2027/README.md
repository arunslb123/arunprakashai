# ImageNet in 2012 and in 2027

The experiment behind [ImageNet then and now: six days in 2012, six minutes in 2027](https://arunprakash.ai/posts/2027/imagenet-2027.html): AlexNet’s recipe and a recipe of today, both trained on one rented Google Colab card, on the same photos and with the same exam.

`plan.md` was written before the first run. Every change to it has a date, at the end of the file.

| File | What it does |
| --- | --- |
| `prep.py` | Fetches the public copy of ImageNet (about 23 GB) and unpacks it: JPEG files for the recipe of 2012, squares of 176 and 256 dots for the recipe of 2027 |
| `train.py` | Both recipes in one file. It trains one network, takes the exam and adds one line to `results.jsonl`, with time, power, operations and scores |
| `check.py` | The exam once more for a saved network, with other picture sizes |
| `dev256.py` | Prepares the 20,000 training photos that we set aside for choosing the settings at 256 dots |
| `speed.py` | How fast AlexNet trains when its photos are already unpacked |
| `push.py` | How uneven a correction is before and after Muon |
| `filters.py` | The picture of AlexNet’s 96 first filters after each pass |
| `borrowed.py` | A network that other people trained (DINOv2) takes the same exam |
| `export_web.py` | Packs the small network for the figure that runs in the browser |
| `hold.py` | Keeps the prepared photos in main memory, so that each run starts at once |
| `runner.py` | Works through a folder of jobs, one after the other |
| `show.py`, `collect.py` | Print the results; `collect.py` also writes the numbers for the post’s figures |

`out/` holds the logs: one line per training in `results.jsonl`, the exams that were taken again in `checks.jsonl`, and the times of all jobs in `runner.log`. There are no photos and no trained weights in this folder.

## Run it

You need a card with about 40 GB, 80 GB of main memory and 150 GB of disk. Read [ImageNet’s terms](https://www.image-net.org/download.php) first: research and teaching that isn’t commercial.

```bash
python prep.py                          # once, about 12 minutes on a machine with 12 cores
python train.py --store squash176 --where cpu --final --blur 1 --lr 0.1 --warm 0.05 \
  --epochs 4 --res0 96 --res1 128 --eval_res 160 --name f4-s0       # the recipe of 2027
python train.py --recipe alexnet --final --epochs 90 --name alex90  # the recipe of 2012
python show.py
```

For a first look, use the [small notebook](https://arunprakash.ai/notebooks/imagenet-2027-small.ipynb): 95 kinds, one file, Colab’s free card.
