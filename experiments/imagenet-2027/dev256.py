"""The 20,000 set-aside training pictures once more at 256 x 256, so that the size of the exam pictures can be chosen on them."""
import json, os
from multiprocessing import Pool
import numpy as np
from prep import ROOT, encode

start, label = np.fromfile(f'{ROOT}/jpeg/train/start.bin', np.int64), np.fromfile(f'{ROOT}/jpeg/train/label.bin', np.int16)
blob = np.memmap(f'{ROOT}/jpeg/train/blob.bin', np.uint8, 'r')
other = np.fromfile(f'{ROOT}/squash176/train/label.bin', np.int16)
assert (label == other).all()                                   # both copies have the pictures in the same order
dev = np.random.default_rng(2027).permutation(len(label))[:20_000]
one = lambda i: blob[start[i]:start[i + 1]].tobytes()

if __name__ == '__main__':
    with Pool(os.cpu_count()) as p:
        done = p.map(encode, ((one(i), 'squash', 256) for i in dev), chunksize=64)
    out = f'{ROOT}/squash256/dev'
    os.makedirs(out, exist_ok=True)
    np.stack([d[0] for d in done]).tofile(f'{out}/Y.bin')
    np.stack([d[1] for d in done]).tofile(f'{out}/C.bin')
    label[dev].tofile(f'{out}/label.bin')
    np.array([d[2] for d in done], np.float32).tofile(f'{out}/aspect.bin')
    json.dump({'n': len(dev), 'size': 256, 'mode': 'squash', 'kinds': 1000}, open(f'{out}/meta.json', 'w'))
    print(len(dev), 'pictures')
