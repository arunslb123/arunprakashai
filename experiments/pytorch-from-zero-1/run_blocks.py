"""Runs every block of blocks.py in order, in one process, and writes what each one printed.

python run_blocks.py            all blocks, into out.json and out.txt
python run_blocks.py guess loss the blocks up to the last one named, prints only the named ones
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import torch

from blocks import B, NOTEBOOK

HERE = Path(__file__).resolve().parent
DATA = os.environ.get('PYTORCH_DATA', str(HERE.parents[1] / 'public/data/pytorch')) + '/'


def run(until=None):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    names, out = {}, {}
    home = os.getcwd()
    with tempfile.TemporaryDirectory() as scratch:   # the saved model goes here
        os.chdir(scratch)
        for name, b in B.items():
            printed = {}
            for part in ('ready', 'code', 'after'):
                box = io.StringIO()
                with contextlib.redirect_stdout(box):
                    exec(compile(b[part], f'<{name}: {part}>', 'exec'), names)
                if part == 'ready' and 'HOME = ' in b[part]:
                    names['HOME'] = DATA             # our own copy instead of the one online
                printed[part] = box.getvalue().rstrip('\n')
            if name == 'value':                      # the notebook's check of the small autograd
                box = io.StringIO()
                with contextlib.redirect_stdout(box):
                    exec(NOTEBOOK['value_check'], dict(names))
                printed['check'] = box.getvalue().rstrip('\n')
            out[name] = printed
            if name == until:
                break
        os.chdir(home)
    return out


if __name__ == '__main__':
    only = sys.argv[1:]
    start = time.time()
    out = run(only[-1] if only else None)
    text = []
    for name, printed in out.items():
        if only and name not in only:
            continue
        text.append(f'== {name}')
        text += [p for p in printed.values() if p]
    text = '\n'.join(text) + '\n'
    print(text, end='')
    print(f'({time.time() - start:.1f} s)')
    if not only:
        (HERE / 'out.txt').write_text(text)
        (HERE / 'out.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
