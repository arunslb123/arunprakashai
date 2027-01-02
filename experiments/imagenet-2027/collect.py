"""Turns the logs in out/ into the numbers that the post shows: python collect.py [--write]

Prints the last training of each name, the ladder and the whole bill (which counts all of them). With --write it also fills src/lib/figures/imagenet.json for the drawings."""
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent
TARGET = HERE.parents[1] / 'src/lib/figures/imagenet.json'
PRICE = 9.59 * 9.99 / 100                      # Colab units per hour for an A100 with 40 GB, at $9.99 for 100 units

every = [json.loads(line) for line in open(HERE / 'out/results.jsonl')]
runs = {r['name']: r for r in every}           # the last one of each name, so a repaired run takes the place of a broken one
# the first final runs took the exam before its settings were settled, and took it again with check.py
checks = {c['name']: c for c in map(json.loads, open(HERE / 'out/checks.jsonl'))}


def exam(r, looks='val_ten'):
    "The score on the 50,000 exam pictures. Modern runs: two looks. AlexNet: the ten looks of the paper, or two."
    s, again = r['score'], checks.get(r['name'].replace('-', ''))
    if again and r['args']['recipe'] == 'modern':
        return again[f"val 256 at {r['args']['res1'] + 32}"]
    return s[looks] if looks in s else s['val_flip']


def row(r):
    t1, t5 = exam(r)
    return {'passes': r['args']['epochs'], 'seconds': round(r['train_s'], 1), 'wh': round(r['watts'] * r['train_s'] / 3600, 1),
            'flop': r['flop'], 'top1': round(t1, 3), 'top5': round(t5, 3)}


def middle(names):
    "Of the same training with several seeds: the middle value of each number."
    rows = [row(runs[n]) for n in names]
    return {k: statistics.median(r[k] for r in rows) for k in rows[0]}


def bill():
    "All jobs of the card, also those that broke: seconds from runner.log."
    jobs = re.findall(r'^(\S+) (\S+) exit (-?\d+) (\d+)s$', (HERE / 'out/runner.log').read_text(), re.M)
    hours = sum(int(s) for *_, s in jobs) / 3600
    broken = sum(1 for *_, code, _ in jobs if code != '0')
    print(f'\n{len(jobs)} jobs, {broken} of them stopped or broke, {hours:.2f} hours, {9.59 * hours:.1f} units, {PRICE * hours:.2f} $')
    clock = sum(r['train_s'] for r in every) / 3600
    wh = sum(r['train_s'] * (r.get('watts') or 0) for r in every) / 3600
    print(f'{len(every)} trainings came to an end: {clock:.2f} hours on the training clock, {wh / 1000:.2f} kWh for the card')


if __name__ == '__main__':
    for name, r in runs.items():
        s = ' '.join(f'{k} {v[0]:.2f}/{v[1]:.2f}' for k, v in r['score'].items())
        print(f"{name:16} {r['args']['epochs']:3} passes {r['train_s']:8.1f} s {PRICE * r['train_s'] / 3600:6.2f} $ "
              f"{r['watts']} W {r['flop']:.3g} | {s}")
    print('\nThe ladder: four passes, two looks')
    for step, names in {'a': ['alex4'], 'b': ['fall-final'], 'c': ['step-c'], 'd': ['step-d-s0', 'step-d-s1'],
                        'e': ['step-e-s0', 'step-e-s1'], 'f': ['f4-s0', 'f4-s1', 'f4-s2']}.items():
        print(step, *(f"{n} {exam(runs[n], 'val_flip')[0]:.2f}/{exam(runs[n], 'val_flip')[1]:.2f} in {runs[n]['train_s']:.0f} s" for n in names if n in runs))
    bill()
    old = [runs[n] for n in ('alex4', 'alex10', 'alex30', 'alex90') if n in runs]
    match = middle(['f4-s0', 'f4-s1', 'f4-s2'])
    new = [row(runs['f1-s0']), match] + [row(runs[n]) for n in ('f8-s0', 'f16-s0') if n in runs]
    data = json.loads(TARGET.read_text())
    data.update(price=round(PRICE, 3), old=[row(r) for r in old], new=new, match=match)
    data['then']['flop'] = 3 * 1_448_813_632 * 1_281_167 * 90
    data.pop('draft', None)
    print('\n' + json.dumps(data, indent=1))
    if '--write' in sys.argv:
        TARGET.write_text(json.dumps(data, indent=1) + '\n')
