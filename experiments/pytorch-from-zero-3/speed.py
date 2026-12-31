"""Does torch.compile help the small network of the post? On the normal chip, one hand of 64 digits at a time.

    python run.py compiled        # each number of threads in a process of its own, because the program is made for it
"""
import json
import os
import statistics
import subprocess
import sys
import time

import torch

from digits import cnn, load
from shared import HERE, save, step_on

THREADS, ROUNDS, HANDS = (1, 2), 5, 100


def once(threads):
    """Milliseconds for one hand: training (guess, loss, slopes, nudge) and use (only the guess)."""
    torch.set_num_threads(threads)
    x, y = load(True)
    models, out = {}, {"first hand of training, compiled": [], "training": {"as it is": [], "compiled": []}, "use": {"as it is": [], "compiled": []}}
    for how in ("as it is", "compiled"):
        torch.manual_seed(0)
        model = cnn()
        run = torch.compile(model) if how == "compiled" else model
        models[how] = model, run, torch.optim.Adam(model.parameters())

    def hands(how, use, n):
        model, run, optimizer = models[how]
        model.train(not use)
        times = []
        for i in range(n):
            rows = slice(64 * i, 64 * i + 64)
            start = time.perf_counter()
            if use:
                with torch.inference_mode(): run(x[rows])
            else: step_on(run, optimizer, x[rows], y[rows])
            times.append(1000 * (time.perf_counter() - start))
        return times

    for use in (False, True):
        for how in models:
            warm = hands(how, use, 5)
            if how == "compiled" and not use: out["first hand of training, compiled"] = [warm[0]]
        for _ in range(ROUNDS):                          # in turns, so that a busy moment of the computer hits both
            for how in models: out["use" if use else "training"][how].append(statistics.median(hands(how, use, HANDS)))
    return out


def compiled():
    for threads in THREADS:
        out = json.loads(subprocess.run([sys.executable, __file__, str(threads)], check=True, capture_output=True, text=True,
                                        env={**os.environ, "OMP_NUM_THREADS": str(threads)}, cwd=HERE).stdout.strip().split("\n")[-1])
        more = dict(seeds=ROUNDS, threads=threads, network="cnn, 20,490 weights", hands_in_each_round=HANDS)
        save(f"speed/compile/{threads} threads/training", "milliseconds for one training step with 64 digits, median of each round", 64, out["training"],
             first_hand=round(out["first hand of training, compiled"][0]), **more)
        save(f"speed/compile/{threads} threads/use", "milliseconds for the scores of 64 digits, median of each round", 64, out["use"], **more)


if __name__ == "__main__":
    print(json.dumps(once(int(sys.argv[1]))))
