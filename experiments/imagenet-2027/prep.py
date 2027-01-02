"""Turn the ImageNet files into one big block of numbers that a graphics card can read from directly.

python prep.py squash --size 192     whole picture, squeezed into a square  (for the 2027 recipe)
python prep.py jpeg                  the JPEG files as they are, one after the other (for AlexNet; the card unpacks them)
python prep.py squash --shards 5     only the first 5 of 52 files: about 95 kinds, all of them animals
python prep.py fake   --size 64      made-up pictures, to test the code

Each picture is kept the way a JPEG keeps it: one brightness number per pixel (Y) and the two
colour numbers at half the width and height (C). That is 1.5 bytes per pixel instead of 3.
"""
import argparse, glob, io, json, os, time
from multiprocessing import Pool
import numpy as np

ROOT = os.environ.get('IMAGENET_ROOT', '/content/imagenet')
REPO = 'evanarlian/imagenet_1k_resized_256'
SHA = '8de107e08d1f61884d5a4ec2dea8740667264a60'


def encode(job):
    """JPEG bytes -> (Y, C, width/height)."""
    from PIL import Image
    raw, mode, S = job
    im = Image.open(io.BytesIO(raw))
    if im.mode != 'RGB':
        im = im.convert('RGB')
    w, h = im.size
    if mode == 'squash':
        im = im.resize((S, S), Image.BICUBIC)
    else:                                    # rescale the short side to S, then cut out the middle
        k = S / min(w, h)
        if k != 1:
            im = im.resize((max(S, round(w * k)), max(S, round(h * k))), Image.BICUBIC)
        x, y = (im.size[0] - S) // 2, (im.size[1] - S) // 2
        im = im.crop((x, y, x + S, y + S))
    ycc = np.asarray(im.convert('YCbCr'), dtype=np.uint8)
    c = ycc[:, :, 1:].astype(np.uint16)
    c = (c[0::2, 0::2] + c[1::2, 0::2] + c[0::2, 1::2] + c[1::2, 1::2] + 2) >> 2
    return ycc[:, :, 0], c.astype(np.uint8).transpose(2, 0, 1), w / h


def shard(task):
    """One parquet file -> its slice of the big arrays. Runs in its own process."""
    import pyarrow.parquet as pq
    path, start, out, mode, S, n, kinds = task
    Y = np.memmap(f'{out}/Y.bin', np.uint8, 'r+', shape=(n, S, S))
    C = np.memmap(f'{out}/C.bin', np.uint8, 'r+', shape=(n, 2, S // 2, S // 2))
    L = np.memmap(f'{out}/label.bin', np.int16, 'r+', shape=(n,))
    A = np.memmap(f'{out}/aspect.bin', np.float32, 'r+', shape=(n,))
    i = start
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
        if kinds:
            import pyarrow.compute as pc
            batch = batch.filter(pc.less(batch.column('label'), kinds))
        imgs, labs = batch.column('image'), batch.column('label').to_numpy()
        for k in range(len(batch)):
            Y[i], C[i], A[i] = encode((imgs[k]['bytes'].as_py(), mode, S))
            L[i] = labs[k]
            i += 1
    return i - start


def download(shards=0):
    from huggingface_hub import snapshot_download
    t = time.time()
    some = [f'data/train-{k:05d}-*' for k in range(shards)] if shards else ['data/train-*']
    d = snapshot_download(REPO, revision=SHA, repo_type='dataset', allow_patterns=[*some, 'data/val-*'],
                          local_dir=f'{ROOT}/parquet', max_workers=16)
    return d, time.time() - t


def labels(path):
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=['label']).column('label').to_numpy()


def build(split, mode, S, workers, shards=0):
    """With shards, only the kinds of picture that are complete in the first files. The files are sorted by kind."""
    files = sorted(glob.glob(f'{ROOT}/parquet/data/{split}-*.parquet'))
    kinds = int(labels(sorted(glob.glob(f'{ROOT}/parquet/data/train-*.parquet'))[shards - 1]).max()) if shards else 0
    files = files[:shards] if shards and split == 'train' else files
    rows = [int((labels(f) < (kinds or 1 << 30)).sum()) for f in files]
    n, starts = sum(rows), np.cumsum([0] + rows[:-1]).tolist()
    out = f'{ROOT}/{mode}{S}/{split}'
    os.makedirs(out, exist_ok=True)
    for name, size in (('Y', n * S * S), ('C', n * S * S // 2), ('label', n * 2), ('aspect', n * 4)):
        with open(f'{out}/{name}.bin', 'wb') as f:
            f.truncate(size)
    t = time.time()
    with Pool(workers) as p:
        done = 0
        for k in p.imap_unordered(shard, [(f, s, out, mode, S, n, kinds) for f, s in zip(files, starts)]):
            done += k
            print(f'{split} {done:,}/{n:,}  {time.time() - t:.0f}s', flush=True)
    assert done == n
    json.dump({'n': n, 'size': S, 'mode': mode, 'kinds': kinds or 1000}, open(f'{out}/meta.json', 'w'))
    return n, time.time() - t


def jpeg(split):
    """All JPEG files of a split in one long file, with the place where each one starts."""
    import pyarrow.parquet as pq
    files = sorted(glob.glob(f'{ROOT}/parquet/data/{split}-*.parquet'))
    out, t = f'{ROOT}/jpeg/{split}', time.time()
    os.makedirs(out, exist_ok=True)
    off, lab, at = [0], [], 0
    with open(f'{out}/blob.bin', 'wb') as f:
        for p in files:
            for batch in pq.ParquetFile(p).iter_batches(batch_size=1000):
                for b in batch.column('image').field('bytes'):
                    b = b.as_buffer()
                    f.write(b)
                    at += b.size
                    off.append(at)
                lab.append(batch.column('label').to_numpy().astype(np.int16))
    np.array(off, np.int64).tofile(f'{out}/start.bin')
    np.concatenate(lab).tofile(f'{out}/label.bin')
    return len(off) - 1, time.time() - t


def fake_jpeg(n_train=2048, n_val=256):
    from PIL import Image
    g = np.random.default_rng(0)
    for split, n in (('train', n_train), ('val', n_val)):
        out = f'{ROOT}/jpeg/{split}'
        os.makedirs(out, exist_ok=True)
        lab, off = g.integers(0, 10, n).astype(np.int16), [0]
        with open(f'{out}/blob.bin', 'wb') as f:
            for l in lab:
                x = 127 + 100 * np.sin(np.arange(300) * (int(l) + 1) * 6.28 / 256)
                im = np.stack([np.tile(x, (256, 1)), np.full((256, 300), 20.0 * l + 30), np.full((256, 300), 128.0)], -1)
                b = io.BytesIO()
                Image.fromarray(im.astype(np.uint8)).save(b, 'JPEG', quality=90)
                f.write(b.getvalue())
                off.append(off[-1] + len(b.getvalue()))
        np.array(off, np.int64).tofile(f'{out}/start.bin')
        lab.tofile(f'{out}/label.bin')


def fake(S, mode='squash', n_train=4096, n_val=512):
    """Coloured stripes: easy to learn, so a broken training loop shows at once."""
    g = np.random.default_rng(0)
    for split, n in (('train', n_train), ('val', n_val)):
        out = f'{ROOT}/{mode}{S}/{split}'
        os.makedirs(out, exist_ok=True)
        lab = g.integers(0, 10, n).astype(np.int16)
        x = np.arange(S)
        kinds = np.stack([127 + 100 * np.sin(x * (k + 1) * 6.28 / S)[None].repeat(S, 0) for k in range(10)]).astype(np.uint8)
        with open(f'{out}/Y.bin', 'wb') as fy, open(f'{out}/C.bin', 'wb') as fc:
            for l in lab:
                fy.write(kinds[l].tobytes())
                fc.write(bytes([int(l) * 20 + 30]) * (S * S // 2))
        lab.tofile(f'{out}/label.bin')
        np.full(n, 1.33, np.float32).tofile(f'{out}/aspect.bin')
        json.dump({'n': n, 'size': S, 'mode': mode}, open(f'{out}/meta.json', 'w'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['squash', 'centre', 'jpeg', 'fake', 'download'])
    p.add_argument('--size', type=int, default=192)
    p.add_argument('--fake_mode', default='squash')
    p.add_argument('--n', type=int, default=4096)
    p.add_argument('--split', default='val,train')
    p.add_argument('--shards', type=int, default=0)
    p.add_argument('--workers', type=int, default=os.cpu_count())
    a = p.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    if a.mode == 'fake' and a.fake_mode == 'jpeg':
        fake_jpeg(a.n)
    elif a.mode == 'fake':
        fake(a.size, a.fake_mode, a.n)
    else:
        log = {}
        _, log['download_s'] = download(a.shards)
        print(f'download {log["download_s"]:.0f}s', flush=True)
        if a.mode == 'jpeg':
            for split in a.split.split(','):
                log[split + '_n'], log[split + '_s'] = jpeg(split)
        elif a.mode != 'download':
            for split in a.split.split(','):
                log[split + '_n'], log[split + '_s'] = build(split, a.mode, a.size, a.workers, a.shards)
            json.dump(log, open(f'{ROOT}/{a.mode}{a.size}/log-{a.split}.json', 'w'))
        print(json.dumps(log))
