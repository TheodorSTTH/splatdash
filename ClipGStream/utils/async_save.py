"""CLIPGS_ASYNC_SAVE=1: write a finished clip's large checkpoint files from a background thread while the next clip
trains. GPU tensors are snapshotted (cloned) on the training stream at submit time; the thread copies them to the
CPU on its own CUDA stream (the copy engine, not the training kernels' stream) and writes the file. wait() blocks
until every submitted write is done and re-raises the first error; lossspawn/stream_loop.py calls it at the end
(and atexit covers a crash).
"""
import atexit
import os
import queue
import threading

import torch

_Q = queue.Queue()
_ERR = []
_THREAD = None


def enabled():
    return os.environ.get('CLIPGS_ASYNC_SAVE', '0') == '1'


def _worker():
    stream = torch.cuda.Stream()
    while True:
        job = _Q.get()
        try:
            if job is not None:
                ev, fn = job
                with torch.cuda.stream(stream):
                    stream.wait_event(ev)
                    fn()
        except BaseException as e:      # reported by wait()
            _ERR.append(e)
        finally:
            _Q.task_done()


def submit(fn):
    """Run fn() in the writer thread after the GPU work queued so far on the current stream."""
    global _THREAD
    if _THREAD is None:
        _THREAD = threading.Thread(target=_worker, name='async-save', daemon=True)
        _THREAD.start()
    ev = torch.cuda.Event()
    ev.record()
    _Q.put((ev, fn))


def save_tensors(obj, path):
    """torch.save(obj, path) in the background; obj is a dict of tensors (GPU tensors are cloned now)."""
    snap = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in obj.items()}
    meta = getattr(obj, '_metadata', None)      # a state_dict's version metadata, kept as torch.save would

    def job():
        cpu = type(obj)((k, (v.to('cpu') if torch.is_tensor(v) else v)) for k, v in snap.items())
        if meta is not None:
            cpu._metadata = meta
        tmp = path + '.tmp'
        torch.save(cpu, tmp)
        os.replace(tmp, path)            # readers never see a partly written file
    submit(job)


def wait():
    if _THREAD is not None:
        _Q.join()
    if _ERR:
        e = _ERR[0]; _ERR.clear()
        raise RuntimeError('background checkpoint write failed') from e


atexit.register(lambda: _Q.join() if _THREAD is not None else None)
