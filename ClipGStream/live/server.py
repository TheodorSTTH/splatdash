"""Live capture receiver: camera frames in over TCP (one connection per camera, through an SSH tunnel), 25-frame clips
out as JPEG files in the dataset layout ClipGStream trains from.

  cd ClipGStream && .venv/bin/python -m live.server --run /dev/shm/clipgs_live/<name> --cams 10 \
      --calib <dir with sparse/0 of the rig>

Three parts, all in one asyncio process (no image decoding: about 80 us of CPU per frame, 2-3 % of a core at
12 cameras x 25 fps):
  receiver      one connection per camera (live/protocol.py); each frame checked, missing Huffman tables inserted
                (live/jpeg.py), then put into the camera's buffer
  synchroniser  a fixed timeline at --fps on the client's clock; for each tick, every camera's frame nearest in time.
                The cameras have no hardware sync, so the offsets (normally within half a frame period) go into the
                clip manifest. A camera that lacks a frame (dropped, late, disconnected) gets its nearest one anyway,
                so one image serves two ticks: a repeat, also in the manifest. A tick is final once every camera has
                a frame at or after it, or once some camera is --max-wait-ms past it (a dead camera does not stall
                the others).
  clip writer   ticks are written to <run>/.staging/frameNNNNNN/images/camXX.jpg; when a clip's --clip-size ticks
                are in, their folders move into <run>/ and <run>/clips/KKKK.json appears (written last: it is the
                clip's ready signal). The consumer writes <run>/clips/KKKK.done when it has finished a clip; done
                clips older than the newest --keep-clips are deleted, and the oldest clips are deleted regardless
                once the run holds more than --max-ram-gb.

<run> layout (what scene/dataset_readers.readColmapSceneInfo reads, frames selected by the number in their name):
  sparse -> <calib>/sparse     run.json          server.log        clips.jsonl (one line per clip, kept)
  frame000000/images/cam00.jpg ...               clips/0000.json   clips/0000.done (from the consumer)
If every camera's frames stop (the client paused or restarted), the partly assembled clip is dropped and the timeline
starts again with that clip's number (clip numbers have no gaps); later manifests carry segment + 1. Clip 0 is never
deleted: it is the reference clip, whose frames training reads again for every clip.
"""
import argparse
import asyncio
import json
import logging
import os
import shutil
import signal
import struct
import sys
import time
from collections import deque

from live import jpeg
from live import protocol as P

log = logging.getLogger('live')


class Frame:
    __slots__ = ('ts', 'seq', 'data', 't_recv')

    def __init__(self, ts, seq, data, t_recv):
        self.ts, self.seq, self.data, self.t_recv = ts, seq, data, t_recv


class Cam:
    def __init__(self, cid):
        self.id = cid
        self.name = f'cam{cid:02d}'
        self.hello = None
        self.writer = None          # the current connection, None while disconnected
        self.frames = deque()       # Frame, increasing ts; the last picked frame stays as long as nothing newer is picked
        self.latest_ts = -1
        self.last_seq = None
        self.n = dict(frames=0, bytes=0, seq_gaps=0, bad=0, dht=0, out_of_order=0, repeats=0, connects=0)
        self.window = dict(frames=0, bytes=0, repeats=0, off_sum=0.0)   # since the last stats line
        self.last_pick = None       # the frame used for the previous tick
        self.t_connect = 0.0


def write_json(path, obj):
    tmp = f'{path}.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class Run:
    """Synchroniser and clip writer. Network-free: add_frame() takes frames, the rest happens inside."""

    def __init__(self, a):
        self.a = a
        self.dir = os.path.abspath(a.run)
        self.cams = [Cam(i) for i in range(a.cams)]
        self.period = round(1e9 / a.fps)
        self.keep_next = int(0.6 * self.period)   # see advance()
        self.gap = 2 * self.period    # no camera within this of a tick: the stream stopped
        self.max_wait = int(a.max_wait_ms * 1e6)
        self.clip_size = a.clip_size
        self.t0 = None              # client-clock time of the segment's first tick
        self.tick0 = 0              # global frame index of the segment's first tick
        self.i = 0                  # global frame index of the next tick to finalise
        self.segment = 0
        self.boot_id = None
        self.size = None            # (width, height) all cameras send
        self.clock_off = None       # min over frames of (server receive time - capture time): the fastest path seen
        self.on_disk = {}           # clip -> bytes, clips whose frames are in <run>/
        self.ticks = []             # per tick of the clip being assembled: (T, [(cam, seq, offset_ns, bytes, repeat)])
        self.written = 0
        self.t_start = time.time()

        os.makedirs(self.dir, exist_ok=True)
        if any(n.startswith('frame') for n in os.listdir(self.dir)):
            sys.exit(f'{self.dir} already holds frames: give a new --run')
        self.staging = os.path.join(self.dir, '.staging')
        shutil.rmtree(self.staging, ignore_errors=True)
        os.makedirs(self.staging)
        os.makedirs(os.path.join(self.dir, 'clips'), exist_ok=True)
        if a.calib:
            src = os.path.join(os.path.abspath(a.calib), 'sparse')
            if not os.path.isdir(os.path.join(src, '0')):
                sys.exit(f'--calib {a.calib}: no sparse/0 in it')
            link = os.path.join(self.dir, 'sparse')
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(src, link)
        self.clips_log = open(os.path.join(self.dir, 'clips.jsonl'), 'a', buffering=1)
        self.save_run_json()

    # ---------------------------------------------------------------------------------------------- connections
    def save_run_json(self):
        write_json(os.path.join(self.dir, 'run.json'), dict(
            proto=P.PROTO_VERSION, cams=len(self.cams), fps=self.a.fps, clip_size=self.clip_size,
            started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(self.t_start)), boot_id=self.boot_id,
            size=self.size, calib=os.path.realpath(os.path.join(self.dir, 'sparse')) if self.a.calib else None,
            hello={c.name: c.hello for c in self.cams if c.hello}))

    def accept(self, h):
        """The reason a camera's hello is refused, or None."""
        cid = h['cam_id']
        if not 0 <= cid < len(self.cams):
            return f'cam_id {cid} outside 0..{len(self.cams) - 1} (server started with --cams {len(self.cams)})'
        if abs(h['fps'] - self.a.fps) > 1e-6:
            return f'camera runs at {h["fps"]} fps, the server at {self.a.fps} (--fps)'
        if self.boot_id is not None and h['boot_id'] != self.boot_id:
            return 'client boot_id differs from the run\'s: its clock restarted, start a new run (--run)'
        if self.size is not None and (h['width'], h['height']) != tuple(self.size):
            return f'{h["width"]}x{h["height"]} differs from the run\'s {self.size[0]}x{self.size[1]}'
        c = self.cams[cid]
        old = (c.hello or {}).get('usb_path')
        if old is not None and h.get('usb_path') != old:
            return (f'cam_id {cid} was {old!r} in this run, now {h.get("usb_path")!r}: the camera-to-id mapping must '
                    'stay fixed (the calibration depends on it)')
        return None

    def connected(self, h, writer):
        c = self.cams[h['cam_id']]
        if c.writer is not None:            # the same camera again (client restarted before its old link closed)
            log.warning('%s: new connection replaces the old one', c.name)
            c.writer.close()
        self.boot_id = h['boot_id']
        self.size = [h['width'], h['height']]
        c.hello, c.writer = h, writer
        c.n['connects'] += 1
        c.t_connect = time.monotonic()
        c.last_seq = None
        self.save_run_json()

    def disconnected(self, cid, writer):
        c = self.cams[cid]
        if c.writer is writer:
            c.writer = None

    # ---------------------------------------------------------------------------------------------- frames
    def add_frame(self, cid, seq, ts, data, t_recv=None):
        c = self.cams[cid]
        t_recv = time.monotonic_ns() if t_recv is None else t_recv
        c.n['frames'] += 1
        c.window['frames'] += 1
        if c.last_seq is not None and seq > c.last_seq + 1:
            c.n['seq_gaps'] += seq - c.last_seq - 1
        c.last_seq = seq
        if ts <= c.latest_ts:
            c.n['out_of_order'] += 1
            return
        try:
            data, size, fixed = jpeg.fix_frame(data)
        except jpeg.BadFrame as e:
            c.n['bad'] += 1
            if c.n['bad'] <= 5 or c.n['bad'] % 100 == 0:
                log.warning('%s: frame %d dropped: %s (%d so far)', c.name, seq, e, c.n['bad'])
            return
        if size is not None and self.size is not None and list(size) != self.size:
            c.n['bad'] += 1
            log.warning('%s: frame %d is %dx%d, not %dx%d: dropped', c.name, seq, *size, *self.size)
            return
        c.n['dht'] += fixed
        c.n['bytes'] += len(data)
        c.window['bytes'] += len(data)
        c.latest_ts = ts
        c.frames.append(Frame(ts, seq, data, t_recv))
        off = t_recv - ts
        if self.clock_off is None or off < self.clock_off:
            self.clock_off = off
        self.advance()

    def advance(self):
        """Finalise every tick that can be."""
        if self.t0 is None:
            if not all(c.frames for c in self.cams):
                return
            self.t0 = max(c.frames[0].ts for c in self.cams)
            self.tick0 = self.i
            log.info('segment %d: all %d cameras sending, timeline starts at frame %d', self.segment, len(self.cams),
                     self.i)
        newest = max(c.latest_ts for c in self.cams)
        while True:
            T = self.t0 + (self.i - self.tick0) * self.period
            if newest < T + self.max_wait and any(c.latest_ts < T for c in self.cams):
                return
            picks = []
            for c in self.cams:
                fr = c.frames
                best = 0                                   # frames are in ts order: the nearest is where |dt| stops falling
                while best + 1 < len(fr) and abs(fr[best + 1].ts - T) <= abs(fr[best].ts - T):
                    best += 1
                # but keep each camera on its next frame while that is within 0.6 periods: a camera whose frames fall
                # about half a period from the ticks would otherwise flip between neighbours with the timestamp jitter
                # (one image used twice, the next skipped)
                if c.last_pick is not None and fr[0] is c.last_pick and len(fr) > 1 and best != 1 \
                        and abs(fr[1].ts - T) <= self.keep_next:
                    best = 1
                for _ in range(best):                      # older frames can never be the nearest again
                    fr.popleft()
                picks.append((c, fr[0], fr[0].ts - T))
            if all(abs(off) > self.gap for _, _, off in picks):
                self.restart_segment(T)
                if self.t0 is None:
                    return
                continue
            self.add_tick(T, picks)

    def restart_segment(self, T):
        """No camera has a frame near tick T: the stream stopped. Drop the partial clip and start a new timeline at
        the next clip boundary from the frames after T."""
        nxt = self.i // self.clip_size * self.clip_size   # the dropped partial clip's number is reused: clip numbers
        log.warning('segment %d: no camera has a frame near frame %d (stream stopped?); %d frames of a partial clip '
                    'dropped, timeline restarts at frame %d', self.segment, self.i, len(self.ticks), nxt)   # stay gapless
        for name in os.listdir(self.staging):
            shutil.rmtree(os.path.join(self.staging, name), ignore_errors=True)
        self.ticks = []
        self.i = nxt
        self.segment += 1
        self.t0 = None
        for c in self.cams:
            c.last_pick = None
            while c.frames and c.frames[0].ts < T:
                c.frames.popleft()
        if all(c.frames for c in self.cams):
            self.t0 = max(c.frames[0].ts for c in self.cams)
            self.tick0 = self.i

    def add_tick(self, T, picks):
        d = os.path.join(self.staging, f'frame{self.i:06d}', 'images')
        os.makedirs(d)
        rows = []
        for c, f, off in picks:
            with open(os.path.join(d, f'{c.name}.jpg'), 'wb') as fh:
                fh.write(f.data)
            rep = f is c.last_pick
            c.last_pick = f
            c.n['repeats'] += rep
            c.window['repeats'] += rep
            c.window['off_sum'] += abs(off)
            rows.append((c.id, f.seq, off, len(f.data), rep))
        self.ticks.append((T, rows))
        self.i += 1
        if self.i % self.clip_size == 0:
            self.finish_clip()

    def finish_clip(self):
        k = self.i // self.clip_size - 1
        first = k * self.clip_size
        nbytes = 0
        for j in range(first, self.i):
            name = f'frame{j:06d}'
            os.rename(os.path.join(self.staging, name), os.path.join(self.dir, name))
        per_cam = {}
        for c in self.cams:
            rows = [picks[c.id] for _, picks in self.ticks]
            nbytes += sum(r[3] for r in rows)
            offs = [r[2] / 1e6 for r in rows]
            per_cam[c.name] = dict(seq=[r[1] for r in rows], offset_ms=[round(o, 2) for o in offs],
                                   repeat=[int(r[4]) for r in rows], repeats=sum(r[4] for r in rows),
                                   connected=c.writer is not None)
        T_last = self.ticks[-1][0]
        lag = None
        if self.clock_off is not None:   # how much later than over the fastest path seen the clip is complete
            lag = round((time.monotonic_ns() - T_last - self.clock_off) / 1e6, 1)
        m = dict(clip=k, frames=[first, self.i], segment=self.segment, fps=self.a.fps, cams=len(self.cams),
                 t_ns=[t for t, _ in self.ticks], repeats=sum(v['repeats'] for v in per_cam.values()), bytes=nbytes,
                 lag_ms=lag, written=time.time(), per_cam=per_cam)
        write_json(os.path.join(self.dir, 'clips', f'{k:04d}.json'), m)
        self.clips_log.write(json.dumps({x: m[x] for x in ('clip', 'frames', 'segment', 'repeats', 'bytes', 'lag_ms',
                                                           'written')}) + '\n')
        self.ticks = []
        self.on_disk[k] = nbytes
        self.written += 1
        log.info('clip %d ready: frames %d-%d, %d repeated images, %.1f MB, %s ms behind the fastest path', k, first,
                 self.i - 1, m['repeats'], nbytes / 1e6, lag)
        self.cleanup(k)

    def cleanup(self, newest):
        clips = os.path.join(self.dir, 'clips')
        for k in sorted(self.on_disk):
            if k == 0:
                continue                    # clip 0, the reference clip: training reads its frames for every clip
            done = os.path.exists(os.path.join(clips, f'{k:04d}.done'))
            if k <= newest - self.a.keep_clips and done:
                self.delete_clip(k)
        cap = self.a.max_ram_gb * 1e9
        while len(self.on_disk) > 1 and sum(self.on_disk.values()) > cap:
            k = min(k for k in self.on_disk if k > 0)
            log.warning('clip %d deleted before it was done: the run holds more than --max-ram-gb %.1f (consumer '
                        'behind or not running)', k, self.a.max_ram_gb)
            self.delete_clip(k)

    def delete_clip(self, k):
        for name in (f'{k:04d}.json', f'{k:04d}.done'):
            p = os.path.join(self.dir, 'clips', name)
            if os.path.exists(p):
                os.remove(p)
        for j in range(k * self.clip_size, (k + 1) * self.clip_size):
            shutil.rmtree(os.path.join(self.dir, f'frame{j:06d}'), ignore_errors=True)
        del self.on_disk[k]

    # ---------------------------------------------------------------------------------------------- stats
    def stats_line(self, dt):
        n_on = sum(c.writer is not None for c in self.cams)
        if not any(c.n['connects'] for c in self.cams):
            return f'waiting for cameras (0/{len(self.cams)} connected)'
        off, slow, rep = [], [], []
        for c in self.cams:
            w = c.window
            fps = w['frames'] / dt
            if c.writer is not None and fps < 0.9 * self.a.fps and time.monotonic() - c.t_connect > dt:
                slow.append(f'{c.id}:{fps:.0f}')
            if w['repeats']:
                rep.append(f'{c.id}:{w["repeats"]}')
            off.append(w['off_sum'] / max(1, w['frames']))
        fps = sum(c.window['frames'] for c in self.cams) / dt / len(self.cams)
        mbit = sum(c.window['bytes'] for c in self.cams) * 8 / dt / 1e6
        for c in self.cams:
            c.window = dict(frames=0, bytes=0, repeats=0, off_sum=0.0)
        down = [str(c.id) for c in self.cams if c.writer is None]
        return (f'{n_on}/{len(self.cams)} cams, {fps:.1f} fps/cam, {mbit:.0f} Mbit/s, mean |offset| '
                f'{sum(off) / len(off) / 1e6:.1f} ms, frame {self.i}, {len(self.on_disk)} clips in RAM '
                f'({sum(self.on_disk.values()) / 1e9:.2f} GB)'
                + (f' | disconnected: {",".join(down)}' if down else '')
                + (f' | slow (cam:fps): {" ".join(slow)}' if slow else '')
                + (f' | repeated images (cam:n): {" ".join(rep)}' if rep else ''))

    def close(self):
        shutil.rmtree(self.staging, ignore_errors=True)
        self.clips_log.close()
        tot = {k: sum(c.n[k] for c in self.cams) for k in self.cams[0].n}
        log.info('stopped: %d clips written; totals %s', self.written, tot)
        for c in self.cams:
            log.info('  %s %s %s', c.name, (c.hello or {}).get('usb_path'), c.n)


async def handle(run, reader, writer):
    peer = writer.get_extra_info('peername')
    cid = None

    async def refuse(msg):
        log.warning('connection %s refused: %s', peer, msg)
        writer.write(P.pack_msg({'ok': False, 'error': msg}))
        await writer.drain()

    try:
        n, = struct.unpack('<I', await reader.readexactly(4))
        if n > P.MAX_HELLO_BYTES:
            return await refuse(f'hello of {n} bytes')
        try:
            h = json.loads(await reader.readexactly(n))
        except json.JSONDecodeError as e:
            return await refuse(f'hello is not JSON: {e}')
        err = P.check_hello(h) or run.accept(h)
        if err:
            return await refuse(err)
        cid = h['cam_id']
        run.connected(h, writer)
        writer.write(P.pack_msg({'ok': True, 'proto': P.PROTO_VERSION, 'run': os.path.basename(run.dir)}))
        await writer.drain()
        log.info('cam%02d connected from %s: %s', cid, peer, h)
        while True:
            hdr = await reader.readexactly(P.FRAME_HEADER.size)
            magic, fcid, _flags, seq, ts, ln, _ = P.FRAME_HEADER.unpack(hdr)
            if magic != P.FRAME_MAGIC or fcid != cid or ln > P.MAX_FRAME_BYTES:
                log.warning('cam%02d: bad frame header (magic %r, cam_id %d, %d bytes): connection closed', cid, magic,
                            fcid, ln)
                return
            run.add_frame(cid, seq, ts, await reader.readexactly(ln))
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        if cid is not None:
            run.disconnected(cid, writer)
            log.info('cam%02d disconnected', cid)
        writer.close()


async def main(a):
    run = Run(a)
    srv = await asyncio.start_server(lambda r, w: handle(run, r, w), a.host, a.port, limit=1 << 20)
    log.info('listening on %s:%d for %d cameras at %g fps, %d-frame clips -> %s', a.host, a.port, a.cams, a.fps,
             a.clip_size, run.dir)
    stop = asyncio.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(s, stop.set)
    t = time.monotonic()
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), a.stats_every)
        except asyncio.TimeoutError:
            now = time.monotonic()
            log.info('%s', run.stats_line(now - t))
            t = now
    srv.close()
    for c in run.cams:
        if c.writer is not None:
            c.writer.close()
    run.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True, help='output folder, best on /dev/shm (RAM): /dev/shm/clipgs_live/<name>')
    p.add_argument('--cams', type=int, required=True, help='number of cameras; the clients send cam_id 0..cams-1')
    p.add_argument('--calib', help='folder holding sparse/0 (COLMAP model of the rig, cameras in cam_id order)')
    p.add_argument('--fps', type=float, default=25)
    p.add_argument('--clip-size', type=int, default=25)
    p.add_argument('--host', default='127.0.0.1', help='127.0.0.1: reachable only through the SSH tunnel')
    p.add_argument('--port', type=int, default=P.DEFAULT_PORT)
    p.add_argument('--max-wait-ms', type=float, default=250,
                   help='a tick is final once some camera is this far past it, even if others have not caught up')
    p.add_argument('--keep-clips', type=int, default=10, help='done clips kept behind the newest one')
    p.add_argument('--max-ram-gb', type=float, default=8, help='oldest clips deleted, done or not, above this')
    p.add_argument('--stats-every', type=float, default=5, help='seconds between status lines')
    return p.parse_args(argv)


if __name__ == '__main__':
    a = parse_args()
    os.makedirs(a.run, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S',
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(a.run, 'server.log'))])
    asyncio.run(main(a))
