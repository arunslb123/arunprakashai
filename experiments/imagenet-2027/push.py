"""How uneven is a correction, and what does Muon make of it?

python push.py <saved network> [layer]      for example: python push.py out/new3-s0.pt body.14.f.0

Takes a trained network, works out one normal correction (gradient) on 1,024 pictures, and prints how strong it is in
each of its directions (its singular values), before and after Muon evens them out."""
import sys
import torch
import torch.nn.functional as F
from train import DEV, OUT, ResNet, Store, even_out, train_view
import argparse

path, layer = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'body.14.f.0'
net = ResNet('r18').to(DEV, memory_format=torch.channels_last)
net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(path, map_location=DEV).items()})
net.train()
store = Store('squash176', 'train', 'cpu')
pick = torch.randperm(store.n, generator=torch.Generator().manual_seed(0))[:1024]
x, y = train_view(store.take(pick), 128, store.S, argparse.Namespace(recipe='modern', min_area=0.35), torch.Generator(device=DEV).manual_seed(0))
F.cross_entropy(net(x), y, label_smoothing=0.1).backward()
for name, m in net.named_modules():
    if isinstance(m, torch.nn.Conv2d) and (name == layer or layer == 'all'):
        G = m.weight.grad.flatten(1).float()
        before, after = torch.linalg.svdvals(G), torch.linalg.svdvals(even_out(G[None])[0])
        b = before / before[0]
        print(name, tuple(m.weight.shape), 'strength before, as a share of the strongest:', [round(v, 4) for v in b[::max(1, len(b) // 16)].tolist()],
              'after:', [round(v, 2) for v in after[::max(1, len(after) // 16)].tolist()],
              'half of the push is in the first', int((before.cumsum(0) < before.sum() / 2).sum()) + 1, 'of', len(before), flush=True)
