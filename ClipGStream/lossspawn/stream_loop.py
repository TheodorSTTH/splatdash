"""Train source clips FIRST..LAST in ONE Python process: per clip, spawn.py then trainSourceClip.py.

Saves the per-clip process start-up (Python + torch/CUDA/tcnn imports and initialisation, about 4 s for each of
the two processes a clip used to start). Both scripts run unchanged via runpy, each with the argv it would get
on the command line, so they behave as in lossspawn/run_exp2.sh; their output goes to the same per-clip log
files ({model}/spawn_clip{k}.log, {model}/train_clip{k}.log).

Run it as the training script of the wrappers, so their class patches are installed once for all clips:
  python lossspawn/train_carry.py <curves_dir> lossspawn/stream_loop.py --first 1 --last 8 \
      --model <model dir> --ply_dir <plys dir> --common "<COMMON args>" --spawn "<spawn-only args>"

Between clips it undoes what a fresh process would not have: the stdout wrapper utils.general_utils.safe_state
installs, the logging handlers get_logger adds, autograd switched off globally (spawn.py), the curve harness' reference to the finished clip's training
frame (which keeps its model alive), and cached GPU memory. Per-clip wall times go to {model}/stream/clipKK.json.
"""
import argparse, gc, json, logging, os, runpy, shlex, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import phase_timer  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPAWN = os.path.join(REPO, 'lossspawn', 'spawn.py')
TRAIN = os.path.join(REPO, 'trainSourceClip.py')

p = argparse.ArgumentParser()
p.add_argument('--first', type=int, default=1)
p.add_argument('--last', type=int, required=True)
p.add_argument('--model', required=True)
p.add_argument('--ply_dir', required=True)
p.add_argument('--common', required=True)
p.add_argument('--spawn', default='')
p.add_argument('--clip_size', type=int, default=25)
a = p.parse_args()
COMMON = shlex.split(a.common)
os.environ['CLIPGS_STREAM_LAST'] = str(a.last)   # CLIPGS_PREFETCH: trainSourceClip loads clip k+1's images during clip k
os.makedirs(os.path.join(a.model, 'stream'), exist_ok=True)
REAL_OUT, REAL_ERR = sys.stdout, sys.stderr


def harness_state():
    """The curve harness' state dict (train_curves.py runs this file via runpy, so it is up the stack)."""
    f = sys._getframe()
    while f is not None:
        if 'hook_lr' in f.f_globals and isinstance(f.f_globals.get('st'), dict):
            return f.f_globals['st']
        f = f.f_back
    return None


def run(script, argv, log_path):
    """runpy one script with its own argv, stdout/stderr into log_path; restore the process state after."""
    root = logging.getLogger()
    handlers = list(root.handlers)
    grad = torch.is_grad_enabled()                        # spawn.py switches autograd off globally
    with open(log_path, 'w', buffering=1) as log:
        sys.stdout = sys.stderr = log
        sys.argv = [script] + argv
        try:
            runpy.run_path(script, run_name='__main__')
        except SystemExit as e:
            if e.code not in (None, 0):
                raise
        finally:
            sys.stdout, sys.stderr = REAL_OUT, REAL_ERR      # also drops safe_state's timestamping wrapper
            torch.set_grad_enabled(grad)
            for h in list(root.handlers):
                if h not in handlers:
                    root.removeHandler(h); h.close()


# CLIPGS_STREAM_LEAN=1: cheaper per-clip set-up / tear-down (gc.freeze after clip 1, no empty_cache, the code copy
# trainSourceClip.save_run_codes makes is done for the first clip only)
LEAN = os.environ.get('CLIPGS_STREAM_LEAN', '0') == '1'
PROF = os.environ.get('CLIPGS_STREAM_PROF')   # debug: cProfile of clips 2.. (everything after the first clip) -> this path
_prof = None
for k in range(a.first, a.last + 1):
    if PROF and k == a.first + 1:
        import cProfile
        _prof = cProfile.Profile(); _prof.enable()
    phase_timer.reset()
    t0 = time.perf_counter()
    print(f'[{time.strftime("%H:%M:%S", time.gmtime())}] spawn clip {k}', flush=True)
    run(SPAWN, COMMON + ['--ply_path', a.ply_dir, '--clip', str(k)] + shlex.split(a.spawn)
        + ['--out_ply', os.path.join(a.ply_dir, f'{a.clip_size * k // 10}.ply'), '--log_dir', os.path.join(a.model, 'spawn')],
        os.path.join(a.model, f'spawn_clip{k}.log'))
    torch.cuda.synchronize(); t1 = time.perf_counter()
    phase_timer.mark('spawn')
    print(f'[{time.strftime("%H:%M:%S", time.gmtime())}] source clip {k}', flush=True)
    run(TRAIN, COMMON + ['--ply_path', a.ply_dir, '--frames_start_end', str(a.clip_size * k), str(a.clip_size * (k + 1))],
        os.path.join(a.model, f'train_clip{k}.log'))
    torch.cuda.synchronize(); t2 = time.perf_counter()
    st = harness_state()
    if st is not None:                                    # close this clip's curve files, release its frame
        for key in ('train_f', 'test_f'):
            if st.get(key):
                st[key][0].close()
        st.update(clip=None, train_f=None, test_f=None, t_last=None, frame=None, views=None, last_eval=None)
    gc.collect()
    if LEAN and k == a.first:
        gc.freeze()          # survivors of clip 1 (imports, torch, cached modules) are never scanned again
    phase_timer.mark('gc')
    if not LEAN:             # LEAN: keep the allocator's cached blocks for the next clip (same sizes every clip)
        torch.cuda.empty_cache()
    t3 = time.perf_counter()
    phase_timer.mark('empty_cache')
    rec = dict(clip=k, spawn_s=round(t1 - t0, 3), train_script_s=round(t2 - t1, 3), cleanup_s=round(t3 - t2, 3),
               total_s=round(t3 - t0, 3), mem_after_cleanup_mb=round(torch.cuda.memory_allocated() / 2**20, 1),
               phases_s=phase_timer.phases())
    json.dump(rec, open(os.path.join(a.model, 'stream', f'clip{k:02d}.json'), 'w'), indent=1)
    print('[stream]', rec, flush=True)

if _prof is not None:
    _prof.disable(); _prof.dump_stats(PROF)
# CLIPGS_ASYNC_SAVE: the last clips' checkpoint files may still be being written in the background
from utils import async_save  # noqa: E402
t = time.perf_counter()
async_save.wait()
print(f'[stream] background checkpoint writes finished ({time.perf_counter() - t:.2f} s wait)', flush=True)
