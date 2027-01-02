"""The exam once more for a saved network, with the pictures prepared in two ways and at several sizes.

python check.py f4s0 [r18] [blur 0/1] [width] [--dev]"""
import json, sys
import numpy as np
import torch
from train import DEV, DEV_N, OUT, ResNet, Store, evaluate

given = [a for a in sys.argv[1:] if a != '--dev']
name, arch, blur, width = given + ['r18', '1', '1.0'][len(given) - 1:]
net = ResNet(arch, 1000, float(width), 'deep', blur == '1').to(DEV, memory_format=torch.channels_last)
net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(f'{OUT}/{name}.pt', map_location=DEV).items()})
r = {'name': name}
for folder in ('squash176', 'squash256'):
    val = Store(folder, 'val', 'gpu')
    for res in (128, 160, 192):
        r[f'val {folder[6:]} at {res}'] = evaluate(net, val, torch.arange(val.n), res, 0.875, True)
    del val
if '--dev' in sys.argv:                                         # only for networks that never saw these pictures
    train = Store('squash176', 'train', 'cpu')
    dev = torch.from_numpy(np.random.default_rng(2027).permutation(train.n))[:DEV_N]
    for folder, store, idx in (('squash176', train, dev), ('squash256', Store('squash256', 'dev', 'gpu'), torch.arange(DEV_N))):
        for res in (128, 160, 192):
            r[f'dev {folder[6:]} at {res}'] = evaluate(net, store, idx, res, 0.875, True)
print(json.dumps(r))
open(f'{OUT}/checks.jsonl', 'a').write(json.dumps(r) + '\n')
