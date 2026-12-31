"""What digits.py, towns.py and run.py share: folders, saving results, the training loop."""
import fcntl
import json
import os
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[1] / "public" / "data" / "pytorch"
MNIST_HOME = os.environ.get("PYTORCH_DATA", str(HERE / "data"))
CACHE = Path(os.environ.get("CACHE", HERE / "cache"))   # trained models and other large files
CACHE.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))


def save(name, what, examples, values, **more):
    """One entry of results.json. values: one number for each seed, or a dictionary of such lists."""
    def short(v):
        if isinstance(v, dict): return {str(k): short(w) for k, w in v.items()}
        v = [round(float(x), 5) for x in v]
        return dict(mean=round(sum(v) / len(v), 4), low=min(v), high=max(v), each=v)
    entry = dict(what=what, examples=examples, **more, result=short(values))
    with open(CACHE / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = HERE / "results.json"
        all_results = json.loads(path.read_text()) if path.exists() else {}
        all_results[name] = entry
        path.write_text(json.dumps(dict(sorted(all_results.items())), indent=1))
    print("saved", name, json.dumps(entry["result"])[:400], flush=True)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", path.name, path.stat().st_size, "bytes", flush=True)


def weights_of(model): return sum(p.numel() for p in model.parameters())


def cut(x, digits=4):
    """Numbers for a json file, rounded."""
    if isinstance(x, torch.Tensor): x = x.tolist()
    return [cut(v, digits) for v in x] if isinstance(x, (list, tuple)) else round(x, digits)


def step_on(model, optimizer, x, y):
    loss = nn.functional.cross_entropy(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
