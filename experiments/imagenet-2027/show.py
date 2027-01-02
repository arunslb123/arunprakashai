"""One line per finished run: python show.py [part of a name]"""
import json, os, sys

OUT = os.environ.get('IMAGENET_OUT', '/content/out')
want = sys.argv[1] if len(sys.argv) > 1 else ''
for line in open(f'{OUT}/results.jsonl'):
    r = json.loads(line)
    if want not in r['name']:
        continue
    sc = ' '.join(f"{k.replace('dev_', '').replace('val_', 'V:')} {v[0]:.2f}/{v[1]:.2f}" for k, v in r['score'].items())
    speed = '/'.join(f"{e['img_s']}" for e in r['log'][:1] + r['log'][-1:])
    print(f"{r['name']}: {r['train_s']:.0f}s {speed}img/s {r['flop']:.2e} loss {r['log'][-1]['loss']:.2f} {r['watts']}W {r['peak_gb']}GB comp {r['compile_s']:.0f}s | {sc}")
