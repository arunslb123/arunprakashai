"""Keeps big files in main memory so that every run finds them there: python hold.py squash176/train jpeg/val ...

Colab's disk keeps each page it has read twice, so the normal file cache is full after 41 of its 83 GB.
Here each file is copied once into memory that belongs to no disk (memfd). Training opens it through
/proc/<this process>/fd/<number>. Stop this process to free the memory."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get('IMAGENET_ROOT', '/content/imagenet')
LIST = f'{ROOT}/held.json'


def copy(job):
    path, fd, a, b = job
    src = os.open(path, os.O_RDONLY)
    while a < b:
        buf = os.pread(src, min(16 << 20, b - a), a)
        os.pwrite(fd, buf, a)
        os.posix_fadvise(src, a, len(buf), os.POSIX_FADV_DONTNEED)
        a += len(buf)
    os.close(src)


if __name__ == '__main__':
    t, held, jobs = time.time(), {}, []
    for folder in sys.argv[1:]:
        for name in ('Y.bin', 'C.bin', 'blob.bin'):
            p = f'{ROOT}/{folder}/{name}'
            if os.path.exists(p):
                n = os.path.getsize(p)
                fd = os.memfd_create(name)
                os.ftruncate(fd, n)
                held[p] = f'/proc/{os.getpid()}/fd/{fd}'
                jobs += [(p, fd, a, min(a + (1 << 28), n)) for a in range(0, n, 1 << 28)]
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(copy, jobs))
    json.dump(held, open(LIST, 'w'))
    print(f'{len(held)} files in memory after {time.time() - t:.0f}s', flush=True)
    while True:
        time.sleep(3600)
