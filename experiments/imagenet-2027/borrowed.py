"""No training at all: a network that somebody else has trained takes the same exam.

python borrowed.py      DINOv2, the smallest one (ViT-S/14), with the last layer that Meta released for ImageNet"""
import json, time
import torch
from train import DEV, OUT, Power, Store, evaluate

t = time.time()
net = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14_lc', layers=1).to(DEV).eval()
load = time.time() - t
val = Store('squash256', 'val', 'gpu' if DEV == 'cuda' else 'cpu')
power = Power(); power.start()
everything = torch.arange(val.n)
evaluate(net, val, everything[:2000], 224, 0.875, False, bs=500)                   # warm up
t = time.time()
one = evaluate(net, val, everything, 224, 0.875, False, bs=500)
seconds = time.time() - t
two = evaluate(net, val, everything, 224, 0.875, True, bs=500)
power.on = False
r = {'name': 'borrowed-dinov2-vits14', 'params': sum(p.numel() for p in net.parameters()), 'load_s': round(load, 1),
     'exam_s': round(seconds, 1), 'centre': one, 'flip': two, 'watts': sum(power.watts) / max(1, len(power.watts))}
print(json.dumps(r))
open(f'{OUT}/borrowed.jsonl', 'a').write(json.dumps(r) + '\n')
