"""The 96 first filters of AlexNet after each pass, as one picture: python filters.py alex90 out/filters.webp 0,1,2,3,5,8,12,18,24,26,30,40,50,52,60,70,80,90

Each row is one moment, each square one filter of 11 x 11 dots. Grey is a weight of zero. The scale of a filter stays
the same in all rows: its largest weight at the end is full colour."""
import os, sys
import numpy as np
from PIL import Image

OUT = os.environ.get('IMAGENET_OUT', '/content/out')
name, to, when = sys.argv[1], sys.argv[2], [int(k) for k in sys.argv[3].split(',')]
load = lambda k: np.load(f'{OUT}/{name}-filters-{k:02d}.npy').astype(np.float32)
top = np.abs(load(when[-1])).max((1, 2, 3), keepdims=True)
rows = [np.clip(128 + 127 * load(k) / top, 0, 255).astype(np.uint8) for k in when]        # 96, 3, 11, 11
sheet = np.concatenate([np.concatenate(list(r.transpose(0, 2, 3, 1)), 1) for r in rows])
Image.fromarray(sheet).save(to, lossless=True)
end = np.full((6 * 12 - 1, 16 * 12 - 1, 3), 255, np.uint8)                              # the last moment once more, as 6 rows of 16
for k, f in enumerate(rows[-1].transpose(0, 2, 3, 1)):
    y, x = k // 16 * 12, k % 16 * 12
    end[y:y + 11, x:x + 11] = f
Image.fromarray(end).save(to.replace('.webp', '-end.webp'), lossless=True)
print(sheet.shape, os.path.getsize(to), 'bytes')
