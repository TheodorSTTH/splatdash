"""Stream the trained 4D Gaussians of a live run to browsers (splat-viewer, live mode).

  python -m live.splat_server --run /dev/shm/clipgs_live/<run>            # follow the live run (pipeline starts this)
  python -m live.splat_server --run /dev/shm/clipgs_live/<run> --replay   # loop over the clips already on disk

Serves on 127.0.0.1:<port> (default 8765), reached through SSH like the camera port:
  ssh -N -L 8765:127.0.0.1:8765 <gpu server>      then open http://localhost:8765
  GET /    the built viewer (splat-viewer/dist), if it was built
  GET /ws  the stream (websocket)

Pipeline: a worker thread waits for the newest trained clip (skipping clips if it falls behind: viewers want
the latest), decodes the frames sent at --fps (live/splats.py, ~2 ms GPU per frame), and delta-codes them
(Encoder). The event loop releases the frames at their media rate, one clip per second. Each viewer gets the
newest frame whenever its connection can take one (no queues): the frame's delta if it holds the frame before,
else one delta from the frame it holds (a slow link gets fewer frames, not a growing delay), or a FULL message
when it joins.

Messages (binary; little-endian):
  header (splats.HEADER, 40 bytes): magic 'CGSP', version, flags (1 FULL, 2 first frame of a clip), clip, frame
  (in the clip), frames per clip, shared rows, own rows, media time (s), body length, crc32 of the
  resulting buffer (all rows, 16 bytes each, in order)
  body: deflate (zlib) of a row mask and the byte planes of the masked rows (splats.Encoder.message). FULL:
  the masked rows' bytes, all other rows zero; otherwise each masked row's change, byte by byte, mod 256 (add
  it). A row is one spark packed splat. Rows past the client's buffer start at zero.
and one text message first: {"type": "hello", ...} with the rig cameras and the viewing frame (see hello()).
"""
import argparse
import asyncio
import concurrent.futures
import glob
import json
import os
import re
import sys
import threading
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIEWER_DIST = os.path.join(os.path.dirname(REPO), 'splat-viewer', 'dist')


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} [splats] {msg}', flush=True)


def hello(run, fps_frames, n_frames_per_clip):
    """Rig cameras and the viewing frame. COLMAP's world has no 'up'; the cameras' mean up vector (-y of each
    camera) becomes the viewer's +Y and their mean viewing direction its -Z. world_to_view (3x3, rows) maps
    world points to the viewer frame; cameras are given in the viewer frame."""
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat
    ext = read_extrinsics_text(os.path.join(run, 'sparse', '0', 'images.txt'))
    intr = read_intrinsics_text(os.path.join(run, 'sparse', '0', 'cameras.txt'))
    cams = []
    for e in sorted(ext, key=lambda e: e.name):
        R = qvec2rotmat(e.qvec)                  # world -> camera
        C = -R.T @ np.asarray(e.tvec)
        c = intr[e.camera_id]
        cams.append(dict(name=e.name, C=C, fwd=R.T @ [0, 0, 1], up=-(R.T @ [0, 1, 0]),
                         fovy=float(np.degrees(2 * np.arctan(c.height / 2 / c.params[1]))), aspect=c.width / c.height))
    up = np.mean([c['up'] for c in cams], 0)
    up /= np.linalg.norm(up)
    fwd = np.mean([c['fwd'] for c in cams], 0)
    fwd -= up * (fwd @ up)
    fwd /= np.linalg.norm(fwd)
    z = -fwd
    x = np.cross(up, z)
    M = np.stack([x, up, z])                     # rows: the viewer's axes in world coordinates
    out = []
    for c in cams:
        out.append(dict(name=os.path.splitext(c['name'])[0], position=(M @ c['C']).tolist(),
                        forward=(M @ c['fwd']).tolist(), up=(M @ c['up']).tolist(), fovy=c['fovy'], aspect=c['aspect']))
    center = np.mean([c['C'] for c in cams], 0)
    target = M @ (center + fwd * 17.46 * 0.5)    # sfm.py scales the scene to N3DV's median depth (17.46)
    return dict(type='hello', proto=1, frames_per_clip=n_frames_per_clip, clip_size=25, fps=fps_frames,
                world_to_view=M.tolist(), cameras=out, target=target.tolist())


class Producer(threading.Thread):
    """Decodes and encodes clips in order of availability; hands (clip, [(frame, msg, state)]) to the loop."""

    def __init__(self, a, loop, deliver):
        super().__init__(daemon=True, name='splat-producer')
        self.a, self.loop, self.deliver = a, loop, deliver
        self.stop = threading.Event()
        self.model = os.path.join(a.run, 'model')
        self.stats = dict(clips=0, skipped=0, last=-1, encode_s=0.0)

    def newest_ready(self, after):
        recs = glob.glob(os.path.join(self.model, 'stream', 'clip*.json'))
        ks = sorted((int(re.search(r'clip(\d+)\.json$', f).group(1)) for f in recs), reverse=True)
        for k in ks:
            if k <= after:
                break
            if self.D.L.ready(k):
                return k
        return None

    def wait_model(self):
        """The model's clip 0 (anchors, decoder, hash grid) and the calibration exist."""
        h = os.path.join(self.model, 'history')
        need = [os.path.join(h, 'point', '0.ply'), os.path.join(h, 'FDHash_0.pth'),
                os.path.join(h, 'decoder', 'mlp_color.pth'), os.path.join(self.a.run, 'sparse', '0', 'images.txt'),
                os.path.join(self.model, 'cfg_args')]
        said = False
        while not self.stop.is_set():
            if all(os.path.exists(f) for f in need):
                return True
            if not said:
                log('waiting for clip 0 to be trained ...')
                said = True
            time.sleep(0.2)
        return False

    def run(self):
        try:
            self._run()
        except Exception as e:              # reported, and the server stops: a silent dead producer is worse
            import traceback
            traceback.print_exc()
            log(f'producer failed: {e!r}')
            self.loop.call_soon_threadsafe(self.deliver, None)

    def _run(self):
        import torch
        from live import splats as S
        if not self.wait_model():
            return
        time.sleep(0.5)                      # clip 0's files are written by one process, in order; let it finish
        self.D = S.ClipDecoder(self.model)
        enc = S.Encoder(*self.a.tol, level=self.a.level)
        frames = S.clip_frames(self.a.fps)
        info = hello(self.a.run, self.a.fps, len(frames))
        self.loop.call_soon_threadsafe(self.deliver, ('hello', info))
        k, first = -1, True
        replay = None
        if self.a.replay:
            hist = os.path.join(self.model, 'history')
            replay = sorted(int(re.search(r'FDHash_(\d+)\.pth$', f).group(1)) for f in glob.glob(os.path.join(hist, 'FDHash_*.pth')))
            replay = [c for c in replay if self.D.L.ready(c) and os.path.exists(os.path.join(hist, 'point', f'{c}.ply'))]
            log(f'replay: {len(replay)} clips ({replay[0]} .. {replay[-1]})')
        ri = 0
        while not self.stop.is_set():
            if replay:
                if ri and ri % len(replay) == 0:      # loop back: rows start over (viewers get a FULL message)
                    enc = S.Encoder(*self.a.tol, level=self.a.level)
                    self.D = S.ClipDecoder(self.model)
                nk = replay[ri % len(replay)]
                ri += 1
            elif first:
                nk = 0
            else:
                nk = self.newest_ready(k)
                if nk is None:
                    time.sleep(0.05)
                    continue
                if nk > k + 1 and k >= 0:
                    self.stats['skipped'] += nk - k - 1
            if not self.wait_room():
                break
            t0 = time.perf_counter()
            try:
                self.D.load(nk)
            except (FileNotFoundError, OSError) as e:     # pruned meanwhile (keep_history): take the next one
                log(f'clip {nk}: {e}; skipping')
                k = max(k, nk)
                continue
            out = []
            for i in frames:
                packed, xyz = self.D.frame(i)
                msg, state = enc.step(nk, i, len(frames), packed, xyz, self.D.n_ref_rows)
                out.append((i, msg, state))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            self.stats['encode_s'] += dt
            self.stats['clips'] += 1
            self.stats['last'] = nk
            k, first = nk, False
            self.loop.call_soon_threadsafe(self.deliver, ('clip', nk, out, enc))

    def wait_room(self):
        """At most two clips encoded ahead of their release (the loop's queue): newer clips may be ready by then."""
        while not self.stop.is_set():
            if self.pending() < 2:
                return True
            time.sleep(0.02)
        return False

    pending = staticmethod(lambda: 0)       # set by Server


class Frame:
    """A released frame: its delta from the frame before it (msg) and the resulting buffer (state, GPU)."""
    __slots__ = ('seq', 'clip', 'frame', 'msg', 'state', 'enc', 'full')

    def __init__(self, seq, clip, frame, msg, state, enc):
        self.seq, self.clip, self.frame, self.msg, self.state, self.enc = seq, clip, frame, msg, state, enc
        self.full = None                      # FULL message, made when a viewer first needs it


class Viewer:
    """No queue: the viewer holds one buffer state (the frame it was sent last). When the connection can take
    more, it gets the newest frame: the precomputed delta if it holds the frame before, otherwise one delta
    from what it holds (a slow link simply gets fewer frames), or a FULL message if it holds nothing."""

    def __init__(self, ws):
        self.ws = ws
        self.wake = asyncio.Event()
        self.seq = None
        self.state = None
        self.sent = self.frames = self.skipped = self.catchups = 0


class Server:
    def __init__(self, a):
        self.a = a
        self.viewers = set()
        self.clips = asyncio.Queue()
        self.hello = None
        self.cur = None                       # the Frame released last
        self.seq = 0
        self.pool = concurrent.futures.ThreadPoolExecutor(2, thread_name_prefix='splat-msg')
        self.bytes_out = 0
        self.done = asyncio.Event()

    def deliver(self, item):
        if item is None:
            self.done.set()
        elif item[0] == 'hello':
            self.hello = item[1]
            log(f'{len(self.hello["cameras"])} rig cameras; sending {self.hello["frames_per_clip"]} frames per clip')
        else:
            self.clips.put_nowait(item[1:])

    async def release_loop(self):
        """Release the frames of each clip at their media times: one clip per second (faster if behind)."""
        t_next = None
        while True:
            k, frames, enc = await self.clips.get()
            now = time.monotonic()
            if t_next is None or t_next < now - 0.5:
                t_next = now
            n = len(frames)
            behind = not self.a.replay and self.clips.qsize() >= 2   # the producer is two clips ahead: catch up
            period = (0.5 if behind else 1.0) / n
            for i, msg, state in frames:
                await asyncio.sleep(max(0.0, t_next - time.monotonic()))
                t_next += period
                self.seq += 1
                self.cur = Frame(self.seq, k, i, msg, state, enc)
                for v in self.viewers:
                    v.wake.set()

    async def message_for(self, v, f):
        loop = asyncio.get_running_loop()
        fpc = self.hello['frames_per_clip']
        if v.seq is not None and v.seq == f.seq - 1:
            return f.msg
        if v.state is None or v.state.shape[0] > f.state.shape[0]:      # nothing held (or rows were reset)
            if f.full is None:
                f.full = loop.run_in_executor(self.pool, f.enc.full, f.state, f.clip, f.frame, fpc)
            return await f.full
        v.catchups += 1
        return await loop.run_in_executor(self.pool, f.enc.diff, f.state, v.state, f.clip, f.frame, fpc)

    async def sender(self, v):
        while True:
            await v.wake.wait()
            v.wake.clear()
            f = self.cur
            if f is None or f.seq == v.seq:
                continue
            if v.seq is not None:
                v.skipped += f.seq - v.seq - 1
            m = await self.message_for(v, f)
            await v.ws.send_bytes(m)          # waits while the connection's buffer is full: back-pressure
            v.seq, v.state = f.seq, f.state
            v.sent += len(m)
            v.frames += 1
            self.bytes_out += len(m)
            if self.cur is not f:             # newer frames came while sending
                v.wake.set()

    async def ws_handler(self, request):
        from aiohttp import web, WSMsgType
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
        await ws.prepare(request)
        v = Viewer(ws)
        while self.hello is None:
            await asyncio.sleep(0.2)
            if ws.closed:
                return ws
        await ws.send_str(json.dumps(self.hello))
        self.viewers.add(v)
        v.wake.set()
        log(f'viewer connected ({len(self.viewers)} now)')
        task = asyncio.create_task(self.sender(v))
        try:
            async for m in ws:               # nothing is expected from the viewer; read until it closes
                if m.type == WSMsgType.ERROR:
                    break
        finally:
            task.cancel()
            self.viewers.discard(v)
            log(f'viewer left: {v.frames} frames, {v.sent / 1e6:.0f} MB; skipped {v.skipped} frames '
                f'({v.catchups} catch-up deltas) ({len(self.viewers)} now)')
        return ws

    async def status_loop(self, producer):
        last_b, last_t = 0, time.monotonic()
        while True:
            await asyncio.sleep(self.a.stats_every)
            now = time.monotonic()
            rate = 8 * (self.bytes_out - last_b) / (now - last_t) / 1e6
            last_b, last_t = self.bytes_out, now
            st = producer.stats
            enc = st['encode_s'] / st['clips'] if st['clips'] else 0
            cur = f'clip {self.cur.clip}' if self.cur else 'nothing yet'
            log(f'showing {cur}; {st["clips"]} clips encoded ({1000 * enc:.0f} ms each), {st["skipped"]} skipped; '
                f'{len(self.viewers)} viewers, {rate:.1f} Mbit/s out')


async def main_async(a):
    from aiohttp import web
    loop = asyncio.get_running_loop()
    srv = Server(a)
    prod = Producer(a, loop, srv.deliver)
    prod.pending = srv.clips.qsize
    app = web.Application()
    app.router.add_get('/ws', srv.ws_handler)
    if a.viewer and os.path.exists(os.path.join(a.viewer, 'index.html')):
        index = os.path.join(a.viewer, 'index.html')
        async def root(r):
            if 'mode' not in r.query:          # the viewer starts in live mode when served from here
                raise web.HTTPFound('/?mode=live')
            return web.FileResponse(index)
        app.router.add_get('/', root)
        app.router.add_static('/', a.viewer)
        log(f'viewer page: {a.viewer}')
    else:
        log(f'no built viewer at {a.viewer}: serving the stream only (/ws); build it with npm run build in splat-viewer')
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, a.host, a.port).start()
    log(f'listening on http://{a.host}:{a.port} (ws path /ws) for {a.run}')
    prod.start()
    tasks = [asyncio.create_task(srv.release_loop()), asyncio.create_task(srv.status_loop(prod))]
    stop = asyncio.Event()
    import signal
    for s in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(s, stop.set)
    ended = asyncio.create_task(srv.done.wait())
    await asyncio.wait([asyncio.create_task(stop.wait()), ended], return_when=asyncio.FIRST_COMPLETED)
    prod.stop.set()
    for t in tasks:
        t.cancel()
    await runner.cleanup()
    srv.pool.shutdown(wait=False)
    log('stopped')
    return 1 if ended.done() and not stop.is_set() else 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--fps', type=float, default=10, help='frames per second sent (of the 25 trained)')
    p.add_argument('--tol', type=float, nargs=3, default=[24, 0.08, 12], metavar=('COLOUR', 'POS', 'SHAPE'),
                   help='a row field is resent only when it moved more than this: colour/opacity steps (of 255), '
                        'world distance (scene scaled to N3DV), scale/rotation steps')
    p.add_argument('--level', type=int, default=1, help='deflate level (6: about 5 % smaller, 4x the CPU time)')
    p.add_argument('--replay', action='store_true', help='loop over the clips on disk (a finished run)')
    p.add_argument('--viewer', default=VIEWER_DIST, help='built viewer to serve at /')
    p.add_argument('--stats-every', type=float, default=10)
    a = p.parse_args()
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    sys.exit(asyncio.run(main_async(a)))


if __name__ == '__main__':
    main()
