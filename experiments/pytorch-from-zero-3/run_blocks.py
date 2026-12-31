"""Runs every block in order, in one process, and keeps what each one prints.

    python run_blocks.py          # all of them, writes out.json and out.txt
    python run_blocks.py spell    # prints one (and runs those before it)

The digits are read from the folder in PYTORCH_DATA (or ./data), the names of
towns from this repository.
"""
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import torch

from blocks import B

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = os.environ.get("PYTORCH_DATA", str(HERE / "data"))
URL = ('("https://raw.githubusercontent.com/arunslb123/"\n'
       '        "arunprakashai/main/public/data/pytorch/")')


def local(source, pictures=DATA, files=REPO / "public/data/pytorch"):
    """The same lines, with the files of this folder instead of the web."""
    source = source.replace(URL, repr(f"{files}/"))
    source = source.replace('weights="DEFAULT"', "weights=None")     # 45 MB from the web: only the shapes here
    return source.replace('datasets.MNIST("data"', f"datasets.MNIST({pictures!r}")


def main(only):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    torch.set_printoptions(precision=3, sci_mode=False)
    torch.manual_seed(1)
    names, out, start = {}, {}, time.time()
    for name, b in B.items():
        said, t = io.StringIO(), time.time()
        for part in ("ready", "code", "after"):
            with contextlib.redirect_stdout(said):
                exec(compile(local(b[part]), f"{name}.{part}", "exec"), names)
        out[name] = said.getvalue().rstrip("\n")
        if not only or name in only:
            print(f"== {name} ({time.time() - t:.1f} s)\n{out[name]}\n", flush=True)
        if only and name == only[-1]:
            return
    (HERE / "out.json").write_text(json.dumps(out, indent=1) + "\n")
    (HERE / "out.txt").write_text("\n".join(f"== {n}\n{s}\n" for n, s in out.items()))
    print(f"all blocks: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
