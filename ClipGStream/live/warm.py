"""Start a training process early and let it wait: imports torch, tiny-cuda-nn and ClipGStream's modules and initialises
CUDA (several seconds), then waits for a go file and runs the script it names, in this process, so the start-up is
off the critical path. Used by live/pipeline.py for clip 0 (while SfM runs) and for the source-clip stream.

  python -m live.warm --go <file> [--parent <pid>]

The go file is JSON, written atomically by the pipeline: {"argv": [script, args...]}, run with runpy as __main__
(as `python script args...` would), or {"abort": "<reason>"}. Exits if the parent process goes away first.
"""
import argparse
import json
import os
import runpy
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--go', required=True)
p.add_argument('--parent', type=int, help='exit if this process ends while waiting')
a = p.parse_args()

t0 = time.perf_counter()
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import torch  # noqa: E402,F401
torch.zeros(1, device='cuda')
import tinycudann  # noqa: E402,F401
import scene  # noqa: E402,F401
import gaussian_renderer  # noqa: E402,F401
import lpipsPyTorch  # noqa: E402,F401
import utils.loss_utils  # noqa: E402,F401
import utils.gpu_views  # noqa: E402,F401
print(f'[warm] ready after {time.perf_counter() - t0:.1f} s, waiting for {a.go}', flush=True)

while not os.path.exists(a.go):
    if a.parent and not os.path.exists(f'/proc/{a.parent}'):
        sys.exit('[warm] parent process gone: exiting')
    time.sleep(0.02)
go = json.load(open(a.go))
if 'abort' in go:
    sys.exit(f'[warm] aborted: {go["abort"]}')
print(f'[warm] go: {" ".join(go["argv"])}', flush=True)
sys.argv = list(go['argv'])
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name='__main__')
