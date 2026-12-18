"""Stand-in for the capture client, to test live/server.py without cameras: replays a recorded multi-view dataset
(<src>/frameNNNNNN/images/camXX.jpg) as unsynchronised webcams would send it.

  .venv/bin/python -m live.fake_client --src data/n3dv_sear_steak --cams 10 --seconds 20

Each camera is one thread with its own TCP connection (as the real client), starting at a random phase within a frame
period, its timestamps taken from CLOCK_MONOTONIC with some jitter. Frames are re-encoded to --size and their Huffman
tables removed, like UVC MJPEG. Faults to test with: --drop (lost frames), --kill cam:at:for (a camera disconnects),
--pause at:for (every camera stops, as when the client restarts capture).
"""
import argparse
import io
import os
import random
import socket
import struct
import threading
import time

from live import protocol as P


def strip_dht(data: bytes) -> bytes:
    out, i = [data[:2]], 2
    while True:
        m = data[i + 1]
        if m == 0xDA:
            out.append(data[i:])
            return b''.join(out)
        L = struct.unpack_from('>H', data, i + 2)[0]
        if m != 0xC4:
            out.append(data[i:i + 2 + L])
        i += 2 + L


def distortion_map(size, k1, k2, focal_frac=0.54, zoom=1.15):
    """Synthetic barrel lens for --distort: for every pixel of the distorted image, where it comes from in the
    dataset's (pinhole) image. The dataset camera's focal is focal_frac * width (N3DV at 640 px: about 347); the
    simulated lens has zoom x that focal, so the distorted view shows the same scene without blank corners."""
    import cv2
    import numpy as np
    w, h = size
    K = np.array([[focal_frac * w, 0, w / 2], [0, focal_frac * w, h / 2], [0, 0, 1]])
    Kd = K.copy()
    Kd[0, 0] *= zoom
    Kd[1, 1] *= zoom
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), Kd, np.array([k1, k2, 0, 0]))
    pts = pts.reshape(-1, 2)
    mx = (pts[:, 0] * K[0, 0] + K[0, 2]).reshape(h, w).astype(np.float32)
    my = (pts[:, 1] * K[1, 1] + K[1, 2]).reshape(h, w).astype(np.float32)
    return mx, my


def load_frames(src, cams, n_frames, size, quality, cache=None, distort=None):
    """frames[cam][k]: the stream's MJPEG frames (re-encoded at size, Huffman tables removed). With cache, the encoded
    frames are kept in <cache>/<src name>-<w>x<h>-q<quality>[-d<k1>_<k2>]/camXX/NNNNNN.jpg for the next run.
    distort (k1, k2): pass the frames through a synthetic barrel lens (distortion_map), to test calibration."""
    from PIL import Image
    cdir = None
    dmap = distortion_map(size, *distort) if distort else None
    if cache:
        cdir = os.path.join(cache, f'{os.path.basename(os.path.normpath(src))}-{size[0]}x{size[1]}-q{quality}'
                            + (f'-d{distort[0]:g}_{distort[1]:g}' if distort else ''))
    frames = [[] for _ in range(cams)]
    for f in range(n_frames):
        d = os.path.join(src, f'frame{f:06d}', 'images')
        names = sorted(os.listdir(d))[:cams]
        for c, name in enumerate(names):
            cp = os.path.join(cdir, f'cam{c:02d}', f'{f:06d}.jpg') if cdir else None
            if cp and os.path.exists(cp):
                frames[c].append(open(cp, 'rb').read())
                continue
            im = Image.open(os.path.join(d, name))
            im.draft('RGB', size)                 # DCT-domain downscale first: fast
            b = io.BytesIO()
            im = im.convert('RGB').resize(size)
            if dmap is not None:
                import cv2
                import numpy as np
                im = Image.fromarray(cv2.remap(np.asarray(im), *dmap, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            im.save(b, 'JPEG', quality=quality)
            frames[c].append(strip_dht(b.getvalue()))
            if cp:
                os.makedirs(os.path.dirname(cp), exist_ok=True)
                with open(cp + '.tmp', 'wb') as fh:
                    fh.write(frames[c][-1])
                os.replace(cp + '.tmp', cp)
    return frames


def recv_msg(s):
    hdr = b''
    while len(hdr) < 4:
        chunk = s.recv(4 - len(hdr))
        if not chunk:
            raise ConnectionError('server closed the connection')
        hdr += chunk
    n, = struct.unpack('<I', hdr)
    body = b''
    while len(body) < n:
        body += s.recv(n - len(body))
    import json
    return json.loads(body)


def camera(a, cid, frames, t_start, stop, stats):
    rnd = random.Random(cid)
    period = 1e9 / a.fps
    phase = rnd.uniform(0, period)
    boot_id = open('/proc/sys/kernel/random/boot_id').read().strip()
    kills = [(at, dur) for c, at, dur in a.kill if c == cid]
    k = 0
    while not stop.is_set():
        s = socket.create_connection((a.host, a.port))
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.sendall(P.pack_msg(dict(proto=P.PROTO_VERSION, cam_id=cid, fmt='MJPG', width=a.size[0], height=a.size[1],
                                  fps=a.fps, clock='CLOCK_MONOTONIC', boot_id=boot_id, usb_path=f'fake-{cid}',
                                  client='live.fake_client')))
        r = recv_msg(s)
        if not r.get('ok'):
            print(f'cam{cid:02d} refused: {r.get("error")}', flush=True)
            return
        reconnect = False
        while not stop.is_set() and not reconnect:
            t_cap = t_start + phase + k * period            # this frame's capture time
            el = (t_cap - t_start) / 1e9
            if any(at <= el < at + dur for at, dur in a.pause):
                k += 1
                continue
            for at, dur in kills:
                if at <= el < at + dur:                     # disconnect, wait, reconnect
                    s.close()
                    time.sleep(max(0, (t_start + (at + dur) * 1e9 - time.monotonic_ns()) / 1e9))
                    k = int(((at + dur) * 1e9 - phase) / period) + 1
                    kills.remove((at, dur))
                    reconnect = True
                    break
            if reconnect:
                break
            wait = (t_cap - time.monotonic_ns()) / 1e9
            if wait > 0:
                time.sleep(wait)
            if el >= a.seconds:
                stop.set()
                break
            if rnd.random() >= a.drop:
                ts = int(t_cap + rnd.gauss(0, a.jitter_ms * 1e6))
                s.sendall(P.pack_frame(cid, k, ts, frames[k % len(frames)]))
                stats[cid] += 1
            k += 1
        if not reconnect:
            s.close()


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--src', required=True, help='dataset with frameNNNNNN/images/camXX.jpg')
    p.add_argument('--cams', type=int, default=10)
    p.add_argument('--frames', type=int, default=100, help='dataset frames to replay (looped)')
    p.add_argument('--size', type=lambda s: tuple(map(int, s.split('x'))), default=(640, 480))
    p.add_argument('--quality', type=int, default=85)
    p.add_argument('--cache', default='/dev/shm/clipgs_live/fake_cache', help='encoded frames kept here ("" = none)')
    p.add_argument('--fps', type=float, default=25)
    p.add_argument('--seconds', type=float, default=10)
    p.add_argument('--jitter-ms', type=float, default=1.0)
    p.add_argument('--drop', type=float, default=0.0, help='probability a frame is lost')
    p.add_argument('--kill', action='append', default=[], type=lambda s: tuple(float(x) for x in s.split(':')),
                   help='cam:at:for (seconds): the camera disconnects at `at` for `for` seconds; repeatable')
    p.add_argument('--pause', action='append', default=[], type=lambda s: tuple(float(x) for x in s.split(':')),
                   help='at:for (seconds): every camera stops sending; repeatable')
    p.add_argument('--distort', type=lambda s: tuple(float(x) for x in s.split(':')), metavar='K1:K2',
                   help='simulate barrel lenses (e.g. -0.25:0.05) to test the calibration of distortion')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=P.DEFAULT_PORT)
    a = p.parse_args()
    a.kill = [(int(c), at, dur) for c, at, dur in a.kill]
    t = time.time()
    frames = load_frames(a.src, a.cams, a.frames, a.size, a.quality, a.cache, a.distort)
    kb = sum(map(len, frames[0])) / len(frames[0]) / 1e3
    print(f'{a.cams} cams x {a.frames} frames loaded in {time.time() - t:.1f} s, {kb:.0f} kB/frame '
          f'({a.cams * a.fps * kb * 8 / 1e3:.0f} Mbit/s)', flush=True)
    stop, stats = threading.Event(), [0] * a.cams
    t_start = time.monotonic_ns() + int(0.5e9)
    th = [threading.Thread(target=camera, args=(a, c, frames[c], t_start, stop, stats), daemon=True)
          for c in range(a.cams)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    print(f'sent {sum(stats)} frames: {stats}', flush=True)


if __name__ == '__main__':
    main()
