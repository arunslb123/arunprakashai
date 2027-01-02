"""Turns the logs in out/ into the numbers that the post shows: python collect.py

Writes src/lib/figures/imagenet.json for the drawings and prints the tables."""
import json
from pathlib import Path

HERE = Path(__file__).parent
TARGET = HERE.parents[1] / 'src/lib/figures/imagenet.json'
PRICE = 9.59 * 9.99 / 100                      # Colab units per hour for an A100 with 40 GB, at $9.99 for 100 units

runs = {r['name']: r for r in map(json.loads, open(HERE / 'out/results.jsonl'))}
# the first final runs took the exam before its settings were settled, and took it again with check.py
checks = {c['name']: c for c in map(json.loads, open(HERE / 'out/checks.jsonl'))}


def exam(r):
    "The score on the 50,000 exam pictures. Modern runs: two looks. AlexNet: the ten looks of the paper."
    s, again = r['score'], checks.get(r['name'].replace('-', ''))
    if again and r['args']['recipe'] == 'modern':
        return again[f"val 256 at {r['args']['res1'] + 32}"]
    return s['val_ten'] if 'val_ten' in s else s['val_flip']


def row(r):
    t1, t5 = exam(r)
    return {'passes': r['args']['epochs'], 'seconds': round(r['train_s'], 1), 'wh': round(r['watts'] * r['train_s'] / 3600, 1),
            'flop': r['flop'], 'top1': round(t1, 2), 'top5': round(t5, 2)}


if __name__ == '__main__':
    for name, r in runs.items():
        s = ' '.join(f'{k} {v[0]:.2f}/{v[1]:.2f}' for k, v in r['score'].items())
        print(f"{name:16} {r['args']['epochs']:3} passes {r['train_s']:8.1f} s {PRICE * r['train_s'] / 3600:6.2f} $ "
              f"{r['watts']} W {r['flop']:.3g} | {s}")
    total = sum(r['train_s'] for r in runs.values())
    print(f'{len(runs)} trainings, {total / 3600:.2f} hours of training clock')
    old = [runs[n] for n in ('alex4', 'alex10', 'alex30', 'alex90') if n in runs]
    new = [runs[n] for n in ('f1-s0', 'f4-s2', 'f8-s0', 'f18-r50') if n in runs]
    data = json.loads(TARGET.read_text())
    data.update(price=round(PRICE, 3), old=[row(r) for r in old], new=[row(r) for r in new], match=row(runs['f4-s2']))
    data.pop('draft', None)
    print(json.dumps(data, indent=1))
