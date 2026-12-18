"""The whole live pipeline in one command: receive the camera stream, calibrate from clip 0, train clip 0, then train
every following clip as it arrives.

  cd ClipGStream && .venv/bin/python -m live.pipeline --run /dev/shm/clipgs_live/<name> --cams 10

  t = 0        live/server.py starts (port 5000, reached through the client's SSH tunnel), and two training processes
               start pre-warmed (live/warm.py: torch, CUDA and ClipGStream loaded, then waiting)
  clip 0 in    live/sfm.py: COLMAP SfM + fast dense cloud on one frame of clip 0 (about 13 s for 12 webcams), unless
               --calib gives a finished calibration
  then         clip 0: trainReferenceClip.py as in logs/ref_clip0.sh (800 iterations, about 8 s)
  then         clips 1, 2, ...: lossspawn/stream_loop.py --live as in logs/live_bench.sh (about 1 s each); each clip
               starts as soon as the server has it, so the delay behind the cameras stays what clip 0 took
Stop with Ctrl-C (or `touch <run>/STOP`): the trainer finishes its clip, then everything stops.

<run>/  frames and clips (live/server.py), sparse/ + plys/0.ply (the calibration), model/ (ClipGStream's model dir:
        history/, stream/clipKK.json per-clip timing incl. behind_s), logs/{server,sfm,clip0,stream}.log,
        pipeline.json (when each stage finished).
Training settings: the ~1 s per clip defaults of README_live.md (logs/live_bench.sh FAST=1, logs/ref_clip0.sh), with
the training resolution ending at the frame size / --train-scale (N3DV ended at 676 x 507; 640 x 480 webcams: 1).
"""
import argparse
import glob
import json
import os
import shlex
import signal
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(REPO, '.venv', 'bin', 'python')
COLMAP_DIR = '/data/gs/tools/colmap/bin'


def base_env():
    """data/n3dv_env.sh: the venv's runtime libraries and torch cache live next to the real .venv (a worktree links it)."""
    home = os.path.dirname(os.path.realpath(os.path.join(REPO, '.venv')))
    env = dict(os.environ)
    lib = os.path.join(home, 'cache', 'uv', 'runtime', 'usr', 'lib', 'x86_64-linux-gnu')
    env['LD_LIBRARY_PATH'] = lib + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    env['TORCH_HOME'] = os.path.join(home, 'cache', 'uv', 'torch')
    env['PATH'] = COLMAP_DIR + ':' + env.get('PATH', '')
    env['PYTHONUNBUFFERED'] = '1'
    return env


def ref_env(a):
    """logs/ref_clip0.sh."""
    s = a.train_scale
    return dict(CLIPGS_REF_FAST='1', CLIPGS_RASTERIZER='accel', CLIPGS_SSIM='fused', CLIPGS_RES=f'fixed:{2 * s}@0,{s}@100',
                CLIPGS_LOAD_SCALE=str(s), CLIPGS_MOTION_ALPHA='30', CLIPGS_FAST_MOTION='1', CLIPGS_L2='4',
                CLIPGS_CB_BETA='0.75', CURVES_ASYNC='1', EVAL_EVERY='0')


def stream_env(a):
    """logs/live_bench.sh (FAST=1, N3DV) and what lossspawn/run_exp2.sh exports from it."""
    s = a.train_scale
    return dict(
        CLIPGS_RASTERIZER='accel', CLIPGS_SSIM='fused', CLIPGS_ADAM='sparse', CLIPGS_RES=f'fixed:{2 * s}@0,{s}@37',
        EVAL_EVERY='0', CLIPGS_GPU_IMAGES='1', CLIPGS_FAST_NGS='1', CURVES_ASYNC='1', CLIPGS_MOTION_ALPHA='60',
        CLIPGS_CARRY_SCORE='1', CLIPGS_PREFETCH='1', CLIPGS_HASH_ADAM='1', CLIPGS_FAST_MOTION='1',
        CLIPGS_KEEP_MODEL='1', CLIPGS_ASYNC_SAVE='1', CLIPGS_TILE_MASK='0', CLIPGS_LOAD_SCALE=str(s),
        CLIPGS_MLP_PREC='bf16', PRUNE_MOTION='4', CLIPGS_CB_BETA='0.75', CLIPGS_L2='4', CURVES_NOMEM='1',
        CLIPGS_STREAM_LEAN='1', CLIPGS_BATCH_UPLOAD='1', CLIPGS_FUSED_DEC='1', CLIPGS_STATIC='0',
        CARRY_FEATURES='0', WARM_GRID='1', PRUNE_RES='0', PRUNE_TARGET=str(a.prune_target), REF_SUBSET='0',
        PRUNE_FROM='0', PRUNE_AT=str(a.prune_at))


def write_go(path, obj):
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f)
    os.replace(path + '.tmp', path)


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.run = os.path.abspath(a.run)
        self.model = os.path.join(self.run, 'model')
        self.logs = os.path.join(self.run, 'logs')
        if os.path.isdir(self.run) and glob.glob(os.path.join(self.run, 'frame*')):
            sys.exit(f'{self.run} already holds frames: give a new --run')
        for d in (self.logs, os.path.join(self.model, 'curves'), os.path.join(self.model, 'plys')):
            os.makedirs(d, exist_ok=True)
        self.env = base_env()
        self.procs = {}
        self.t0 = time.time()
        self.times = dict(started=self.t0)
        self.stopping = False

    def log(self, msg):
        print(f'{time.strftime("%H:%M:%S")} [pipeline] {msg}', flush=True)

    def spawn(self, name, argv, env=None, nice=0):
        f = open(os.path.join(self.logs, f'{name}.log'), 'w')
        e = dict(self.env, **(env or {}))
        pre = ['nice', '-n', str(nice)] if nice else []
        self.procs[name] = subprocess.Popen(pre + argv, cwd=REPO, env=e, stdout=f, stderr=subprocess.STDOUT,
                                            start_new_session=True)
        return self.procs[name]

    def mark(self, key):
        self.times[key] = time.time()
        json.dump({k: round(v - self.t0, 2) if k != 'started' else v for k, v in self.times.items()},
                  open(os.path.join(self.run, 'pipeline.json'), 'w'), indent=1)

    def check_children(self, allowed_done=()):
        for name, p in self.procs.items():
            if name in allowed_done or name == 'sfm':      # sfm is waited for where it runs
                continue
            rc = p.poll()
            if rc is not None and name == 'splats':        # the viewer stream is not worth stopping training for
                if not getattr(self, 'splats_warned', False):
                    self.log(f'WARNING: the splat viewer server exited ({rc}); training goes on. See logs/splats.log')
                    self.splats_warned = True
                continue
            if rc is not None:
                tail = open(os.path.join(self.logs, f'{name}.log')).read().splitlines()[-15:]
                raise RuntimeError(f'{name} exited ({rc}) unexpectedly; last lines of logs/{name}.log:\n  '
                                   + '\n  '.join(tail))

    def wait_for(self, what, cond, allowed_done=(), every=10):
        t = time.time()
        while not cond():
            if self.stopping:
                raise KeyboardInterrupt
            self.check_children(allowed_done)
            if every and time.time() - t > every:
                self.log(f'waiting for {what} ...')
                t = time.time()
            time.sleep(0.05)

    # ---------------------------------------------------------------------------------------------------- stages
    def start(self):
        a = self.a
        srv = [PY, '-m', 'live.server', '--run', self.run, '--cams', str(a.cams), '--fps', str(a.fps),
               '--clip-size', '25', '--port', str(a.port), '--keep-clips', str(a.keep_clips),
               '--max-ram-gb', str(a.max_ram_gb)]
        if a.calib:
            srv += ['--calib', a.calib]
        self.spawn('server', srv, nice=5)
        me = str(os.getpid())
        self.go_ref, self.go_stream = os.path.join(self.run, '.go_clip0'), os.path.join(self.run, '.go_stream')
        for g in (self.go_ref, self.go_stream):
            if os.path.exists(g):
                os.remove(g)
        self.spawn('clip0', [PY, '-m', 'live.warm', '--go', self.go_ref, '--parent', me], ref_env(a))
        self.spawn('stream', [PY, '-m', 'live.warm', '--go', self.go_stream, '--parent', me], stream_env(a))
        self.log(f'server on 127.0.0.1:{a.port} for {a.cams} cameras -> {self.run}; training processes warming up')
        if a.viewer_port:
            self.spawn('splats', [PY, '-m', 'live.splat_server', '--run', self.run, '--port', str(a.viewer_port),
                                  '--fps', str(a.viewer_fps)], nice=10)
            self.log(f'viewer on http://127.0.0.1:{a.viewer_port} (live/splat_server.py; log: logs/splats.log)')

    def calibrate(self):
        a = self.a
        man0 = os.path.join(self.run, 'clips', '0000.json')
        self.wait_for('clip 0 from the cameras', lambda: os.path.exists(man0), every=15)
        self.mark('clip0_received')
        self.log(f'clip 0 received ({self.times["clip0_received"] - self.t0:.1f} s after start)')
        if a.calib:
            src = os.path.join(os.path.abspath(a.calib), 'plys', '0.ply')
            if not os.path.exists(src):
                raise RuntimeError(f'--calib {a.calib} has no plys/0.ply (the dense cloud for clip 0)')
            os.makedirs(os.path.join(self.run, 'plys'), exist_ok=True)
            os.symlink(src, os.path.join(self.run, 'plys', '0.ply'))
            self.log(f'calibration from {a.calib}')
        else:
            argv = [PY, '-m', 'live.sfm', '--run', self.run, '--pm-iterations', str(a.pm_iterations),
                    '--max-points', str(a.ref_anchors), '--camera-model', a.camera_model] + \
                (['--lens', os.path.abspath(a.lens)] if a.lens else []) + \
                (['--per-camera-intrinsics'] if a.per_camera_intrinsics else [])
            p = self.spawn('sfm', argv)
            self.wait_for('SfM + dense cloud', lambda: p.poll() is not None, allowed_done=('sfm',), every=0)
            out = open(os.path.join(self.logs, 'sfm.log')).read()
            if p.returncode != 0:
                raise RuntimeError('calibration failed:\n' + out[-2000:])
            for line in out.splitlines():
                if line.startswith('[sfm]'):
                    self.log(line[6:])
        self.mark('calibrated')
        self.ready_ext = 'json'          # a clip is ready for training when clips/KKKK.<this> exists
        if os.path.exists(os.path.join(self.run, 'sparse', '0', 'undistort.json')):
            self.spawn('undistort', [PY, '-m', 'live.undistort', '--run', self.run, '--parent', str(os.getpid())],
                       nice=10)
            self.ready_ext = 'ready'
            self.log('lens distortion: frames are undistorted as they arrive (live/undistort.py, logs/undistort.log)')
        from plyfile import PlyData
        n = PlyData.read(os.path.join(self.run, 'plys', '0.ply'))['vertex'].count
        self.ratio = max(1, -(-n // a.ref_anchors))     # live/sfm.py already capped it; a --calib cloud may not be
        self.log(f'clip 0 anchors: {n} dense points, every {self.ratio}. -> {n // self.ratio}')
        os.symlink(os.path.join(self.run, 'plys', '0.ply'), os.path.join(self.model, 'plys', '0.ply'))

    def dataset_args(self):
        # live data: no test cameras (--llffhold 0), frames at their size (--downsample 1; the resolution schedule
        # and CLIPGS_LOAD_SCALE do any downscaling); project_total_frames only scales a saved time attribute
        return ['--clip_size', '25', '-s', self.run, '-m', self.model, '--project_total_frames', '300',
                '--downsample', '1', '--llffhold', '0']

    def train_clip0(self):
        a = self.a
        r0 = os.path.join(self.run, 'clips', f'0000.{self.ready_ext}')
        self.wait_for('clip 0 undistorted', lambda: os.path.exists(r0))
        argv = ['lossspawn/train_curves.py', os.path.join(self.model, 'curves'), 'trainReferenceClip.py',
                '--iterations', str(a.ref_it), *self.dataset_args(), '--configs', a.ref_config,
                '--ratio', str(self.ratio), '--ply_path', os.path.join(self.model, 'plys'),
                '--frames_start_end', '0', '25']
        write_go(self.go_ref, dict(argv=argv))
        p = self.procs['clip0']
        self.wait_for('clip 0 training', lambda: p.poll() is not None, allowed_done=('clip0',), every=0)
        if p.returncode != 0 or not os.path.exists(os.path.join(self.model, 'history', 'FDHash_0.pth')):
            tail = open(os.path.join(self.logs, 'clip0.log')).read()[-3000:]
            raise RuntimeError(f'clip 0 training failed ({p.returncode}):\n{tail}')
        self.mark('clip0_trained')
        self.log(f'clip 0 trained ({self.times["clip0_trained"] - self.times["calibrated"]:.1f} s); '
                 f'{self.times["clip0_trained"] - self.times["clip0_received"]:.1f} s after clip 0 arrived')

    def stream(self):
        a = self.a
        common = ['--iterations', str(a.it), *self.dataset_args(), '--configs', a.config, '--ratio', '5']
        spawn = f'--method track --N {a.n_spawn} --r 0.5 --floor 0.1'
        argv = ['lossspawn/train_carry.py', os.path.join(self.model, 'curves'), 'lossspawn/stream_loop.py',
                '--first', '1', '--live', self.run, '--model', self.model,
                '--ply_dir', os.path.join(self.model, 'plys'), '--common', shlex.join(common), '--spawn', spawn,
                '--keep_history', str(a.keep_history), '--idle_timeout', str(a.idle_timeout),
                '--live_ready', self.ready_ext]
        write_go(self.go_stream, dict(argv=argv))
        self.log('training clips 1, 2, ... as they arrive (status every 10 s; Ctrl-C to stop)')
        last_k, t_status = 0, time.time()
        p = self.procs['stream']
        while p.poll() is None:
            if self.stopping:
                raise KeyboardInterrupt
            self.check_children(allowed_done=('clip0', 'sfm', 'stream'))
            done = sorted(glob.glob(os.path.join(self.model, 'stream', 'clip*.json')))
            if done and last_k == 0:
                self.mark('clip1_trained')
                self.log(f'first source clip trained: {self.times["clip1_trained"] - self.times["clip0_received"]:.1f}'
                         ' s after clip 0 arrived')
            if done and time.time() - t_status > 10:
                recs = [json.load(open(f)) for f in done[-10:]]
                r = recs[-1]
                recv = sorted(glob.glob(os.path.join(self.run, 'clips', '[0-9]*.json')))
                newest = int(os.path.basename(recv[-1])[:4]) if recv else -1
                self.log(f'clip {r["clip"]} trained, {r["behind_s"]:.1f} s behind its arrival; '
                         f'{sum(x["total_s"] for x in recs) / len(recs):.2f} s per clip over the last {len(recs)}; '
                         f'server at clip {newest} ({newest - r["clip"]} waiting)')
                t_status = time.time()
            last_k = len(done)
            time.sleep(0.2)
        if p.returncode != 0:
            tail = open(os.path.join(self.logs, 'stream.log')).read()[-3000:]
            raise RuntimeError(f'stream training exited ({p.returncode}):\n{tail}')
        self.log('stream training finished')

    def shutdown(self):
        open(os.path.join(self.run, 'STOP'), 'w').close()
        for g in (self.go_ref, self.go_stream):
            if not os.path.exists(g):
                write_go(g, dict(abort='pipeline stopped'))
        st = self.procs.get('stream')
        if st is not None and st.poll() is None:      # the stream loop stops between clips (STOP file)
            try:
                st.wait(timeout=30)
            except subprocess.TimeoutExpired:
                st.send_signal(signal.SIGINT)
        for name, p in self.procs.items():
            if p.poll() is None:
                p.send_signal(signal.SIGINT if name == 'server' else signal.SIGTERM)
        for name, p in self.procs.items():
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
        self.mark('stopped')
        self.log(f'stopped; logs in {self.logs}')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True, help='new folder, on /dev/shm: /dev/shm/clipgs_live/<name>')
    p.add_argument('--cams', type=int, required=True)
    p.add_argument('--fps', type=float, default=25)
    p.add_argument('--port', type=int, default=5000)
    p.add_argument('--viewer-port', type=int, default=8765,
                   help='serve the trained splats to browsers here (live/splat_server.py); 0: no viewer')
    p.add_argument('--viewer-fps', type=float, default=10, help='frames per second sent to viewers')
    p.add_argument('--calib', help='finished calibration to use instead of SfM on clip 0: folder with sparse/0 and '
                                   'plys/0.ply, cameras in cam_id order, at N3DV scale (e.g. <earlier run>)')
    p.add_argument('--lens', help='SfM: known lens file, kept fixed (e.g. live/lenses/fit0892_640x480.txt)')
    p.add_argument('--camera-model', default='RADIAL', choices=('PINHOLE', 'SIMPLE_RADIAL', 'RADIAL', 'OPENCV'),
                   help='SfM lens model: RADIAL estimates each lens\'s distortion from the scene and the frames are '
                        'undistorted before training (live/undistort.py); PINHOLE: no distortion')
    p.add_argument('--per-camera-intrinsics', action='store_true',
                   help='SfM: a lens per camera (default: one lens shared by all cameras)')
    p.add_argument('--pm-iterations', type=int, default=3, help='dense cloud patch-match iterations (2: 2.6 s faster, '
                                                                '-0.4 dB on clip 0)')
    p.add_argument('--train-scale', type=int, default=1,
                   help='training ends at frame size / this (1 for 640x480; N3DV ended at 676x507)')
    p.add_argument('--it', type=int, default=110, help='iterations per source clip')
    p.add_argument('--ref-it', type=int, default=800, help='iterations for clip 0')
    p.add_argument('--ref-anchors', type=int, default=25000, help='clip 0 anchors at most (N3DV live clip 0: 25k)')
    p.add_argument('--n-spawn', type=int, default=15000, help='residual anchors spawned per clip')
    p.add_argument('--prune-target', type=int, default=35000)
    p.add_argument('--prune-at', type=int, default=18)
    p.add_argument('--keep-history', type=int, default=3, help='checkpoints of this many earlier clips kept (0: all)')
    p.add_argument('--keep-clips', type=int, default=10, help='trained clips whose frames the server keeps')
    p.add_argument('--max-ram-gb', type=float, default=8)
    p.add_argument('--idle-timeout', type=float, default=600, help='stop after this long without a new clip')
    a = p.parse_args()
    a.config = f'lossspawn/configs/sear_steak_{a.it}it.py'
    a.ref_config = f'lossspawn/configs/sear_steak_ref{a.ref_it}.py'
    for c in (a.config, a.ref_config):
        if not os.path.exists(os.path.join(REPO, c)):
            p.error(f'no config {c} for that iteration count')

    pl = Pipeline(a)

    def on_signal(*_):
        pl.stopping = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    rc = 0
    try:
        pl.start()
        pl.calibrate()
        pl.train_clip0()
        pl.stream()
    except KeyboardInterrupt:
        pl.log('stopping (Ctrl-C)')
    except Exception as e:      # noqa: BLE001 - report, then stop every process
        pl.log(f'FAILED: {e}')
        rc = 1
    finally:
        pl.shutdown()
    sys.exit(rc)


if __name__ == '__main__':
    main()
