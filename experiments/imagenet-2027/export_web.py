"""Pack a trained ResNet for the figure in the post: one byte per weight, batch norm folded into the filters.

python export_web.py out/web.pt public/data/imagenet/small.bin --arch r18 --width 0.5 --res 160 --classes classes.json"""
import argparse, json, struct
import numpy as np
import torch
import torch.nn as nn


def pack(model, res, classes, out):
    from train import Block
    blobs = []

    def table(w):                                               # one scale per row, then whole numbers from -127 to 127
        w = w.flatten(1).float()
        s = w.abs().amax(1).clamp(min=1e-9) / 127
        blobs.extend([s.numpy().astype('<f4').tobytes(), (w / s[:, None]).round().clamp(-127, 127).numpy().astype('i1').tobytes()])

    def layers(mods, last_bend=True):
        told, mods, i = [], list(mods), 0
        while i < len(mods):
            m = mods[i]
            if isinstance(m, nn.Conv2d):
                bn = mods[i + 1]
                assert isinstance(bn, nn.BatchNorm2d)
                k = bn.weight / (bn.running_var + bn.eps).sqrt()
                bend = i + 2 < len(mods) and isinstance(mods[i + 2], nn.ReLU)
                table(m.weight.detach() * k.detach()[:, None, None, None])
                blobs.append((bn.bias - bn.running_mean * k).detach().numpy().astype('<f4').tobytes())
                told.append({'kind': 'conv', 'in': m.in_channels, 'out': m.out_channels, 'size': m.kernel_size[0], 'step': m.stride[0], 'bend': bend})
                i += 3 if bend else 2
            else:
                told.append({'kind': {nn.MaxPool2d: 'max', nn.AvgPool2d: 'mean'}[type(m)]})
                i += 1
        return told

    model.eval()
    mods = list(model.body)
    first = next(i for i, m in enumerate(mods) if isinstance(m, Block))
    about = {'res': res, 'stem': layers(mods[:first]), 'blocks': [{'main': layers(b.f), 'short': layers(b.short)} for b in mods[first:]]}
    table(model.head.weight.detach())
    blobs.append(model.head.bias.detach().numpy().astype('<f4').tobytes())
    about['head'] = {'in': model.head.in_features, 'out': model.head.out_features}
    about['classes'] = classes
    text = json.dumps(about, separators=(',', ':'), ensure_ascii=False).encode()
    with open(out, 'wb') as f:
        f.write(struct.pack('<I', len(text)) + text + b''.join(blobs))


if __name__ == '__main__':
    from train import ResNet
    p = argparse.ArgumentParser()
    p.add_argument('weights'); p.add_argument('out')
    p.add_argument('--arch', default='r18'); p.add_argument('--width', type=float, default=0.5)
    p.add_argument('--res', type=int, default=160); p.add_argument('--classes', required=True)
    a = p.parse_args()
    m = ResNet(a.arch, 1000, a.width)
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(a.weights, map_location='cpu').items()})
    pack(m, a.res, json.load(open(a.classes)), a.out)
