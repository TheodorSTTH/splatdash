"""CLIPGS_LOAD_SCALE=B (> 1): training images decoded straight to 1/B of the dataset resolution, in worker processes.

libjpeg can decode at 1/2, 1/4 or 1/8 scale in the DCT domain (Pillow's Image.draft), which skips most of the work
of a full decode and of any resize. The workers are plain subprocesses (`python -I jpeg_pool.py`, started once and
niced; not multiprocessing, whose spawn/forkserver children re-import the parent's main script) that write the
uint8 pixels into one shared-memory block per clip. So the training process's main thread competes with them neither
for the GIL nor for torch's CPU thread pool. A worker imports only Pillow and numpy.
"""
import os
import sys
import threading
import numpy as np
from multiprocessing import shared_memory


def _worker():
    """Worker loop: one job per stdin line 'shm offset w h path', one reply line 'ok' or 'err <message>'."""
    from PIL import Image
    try:
        os.nice(int(os.environ.get('CLIPGS_LOAD_NICE', '10')))
    except OSError:
        pass
    shms = {}
    for line in sys.stdin:
        try:
            name, off, w, h, path = line.rstrip('\n').split(' ', 4)
            off, w, h = int(off), int(w), int(h)
            if name not in shms:
                for s in shms.values():
                    s.close()
                shms = {name: shared_memory.SharedMemory(name=name)}
                from multiprocessing import resource_tracker      # Python 3.12 registers attached blocks too:
                resource_tracker.unregister(shms[name]._name, 'shared_memory')   # the parent owns and unlinks it
            im = Image.open(path)
            im.draft('RGB', (w, h))               # DCT scaling: the smallest 1/2^k decode that is still >= (w, h)
            im = im.convert('RGB')
            if im.size != (w, h):                 # not an exact 1/2^k of the file: finish with a Lanczos resize
                im = im.resize((w, h), Image.LANCZOS)
            np.ndarray((h, w, 3), np.uint8, buffer=shms[name].buf, offset=off)[...] = np.asarray(im)
            sys.stdout.write('ok\n')
        except Exception as e:
            sys.stdout.write(f'err {e!r}\n')
        sys.stdout.flush()


class _Pool:
    def __init__(self, n):
        import subprocess
        self.procs = [subprocess.Popen([sys.executable, '-I', os.path.abspath(__file__)], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, text=True, bufsize=1) for _ in range(n)]
        self.lock = threading.Lock()

    def run(self, jobs):
        """jobs: list of stdin lines; each worker takes the next job as soon as it is done with the last one."""
        it, errors, lk = iter(jobs), [], threading.Lock()

        def drive(p):
            while True:
                with lk:
                    job = next(it, None)
                if job is None:
                    return
                p.stdin.write(job + '\n')
                r = p.stdout.readline()
                if r != 'ok\n':
                    errors.append(r.strip() or 'worker died')
        with self.lock:
            ths = [threading.Thread(target=drive, args=(p,), daemon=True) for p in self.procs]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
        if errors:
            raise RuntimeError(f'jpeg_pool: {len(errors)} images failed, e.g. {errors[0]}')


_POOL = None


def pool():
    global _POOL
    if _POOL is None:
        _POOL = _Pool(int(os.environ.get('CLIPGS_LOAD_WORKERS', '16')))
    return _POOL


def load_scaled(jobs):
    """jobs: [(key, path, (W, H) dataset resolution, (w, h) target)] -> ({key: uint8 [h, w, 3] CPU tensor}, shm).
    The tensors are views of the returned SharedMemory block: keep it alive while they are used, then close+unlink."""
    import torch
    sizes = [w * h * 3 for _, _, _, (w, h) in jobs]
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    shm = shared_memory.SharedMemory(create=True, size=max(int(offs[-1]), 1))
    pool().run([f'{shm.name} {int(o)} {w} {h} {p}' for (_, p, _, (w, h)), o in zip(jobs, offs[:-1])])
    flat = torch.frombuffer(shm.buf, dtype=torch.uint8)
    out = {}
    for (k, _, _, (w, h)), o in zip(jobs, offs[:-1]):
        out[k] = flat[o:o + w * h * 3].view(h, w, 3)
    return out, shm


if __name__ == '__main__':
    _worker()
