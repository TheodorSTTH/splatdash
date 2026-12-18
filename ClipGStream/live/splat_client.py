"""Reference client for the splat stream (live/splat_server.py): rebuilds the buffer the browser renders and checks
every frame against the server's crc32. For tests and to measure a link.

  python -m live.splat_client [--url ws://127.0.0.1:8765/ws] [--seconds 20] [--slow 0.5]
"""
import argparse
import asyncio
import json
import time
import zlib

import numpy as np

from live.splats import HEADER, MAGIC, FLAG_FULL


class StreamState:
    """The viewer's buffer: rows x 16 bytes (spark packed splats)."""

    def __init__(self):
        self.buf = np.zeros((0, 16), np.uint8)
        self.synced = False
        self.frames = self.fulls = self.bad = 0

    def apply(self, data):
        """One binary message -> header fields (dict). Raises ValueError on a malformed message."""
        if len(data) < HEADER.size:
            raise ValueError('short message')
        magic, ver, flags, clip, frame, fpc, n_ref, n_own, t, blen, crc = HEADER.unpack_from(data)
        if magic != MAGIC or ver != 1 or len(data) != HEADER.size + blen:
            raise ValueError(f'bad header {magic} {ver} {len(data)} {blen}')
        rows = n_ref + n_own
        body = np.frombuffer(zlib.decompress(data[HEADER.size:]), np.uint8)
        nm = (rows + 7) // 8
        sel = np.unpackbits(body[:nm], bitorder='little')[:rows].astype(bool)
        n = int(sel.sum())
        if body.size != nm + 16 * n:
            raise ValueError(f'body has {body.size} bytes for {n} of {rows} rows')
        d = body[nm:].reshape(16, n).T
        if flags & FLAG_FULL:
            self.buf = np.zeros((rows, 16), np.uint8)
            self.buf[sel] = d
            self.synced = True
            self.fulls += 1
        elif not self.synced:
            return None                                   # deltas before the first FULL: cannot happen
        else:
            if rows > self.buf.shape[0]:
                self.buf = np.concatenate([self.buf, np.zeros((rows - self.buf.shape[0], 16), np.uint8)])
            self.buf[:rows][sel] += d                    # uint8: wraps mod 256
        self.frames += 1
        ok = zlib.crc32(self.buf[:rows].tobytes()) == crc
        if not ok:
            self.bad += 1
        return dict(flags=flags, clip=clip, frame=frame, rows=rows, t=t, bytes=len(data), ok=ok)


async def run(url, seconds, slow=0.0, quiet=False):
    import aiohttp
    st = StreamState()
    hello, info = None, []
    t0 = time.monotonic()
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(url, max_msg_size=0) as ws:
            while time.monotonic() - t0 < seconds:
                try:
                    m = await asyncio.wait_for(ws.receive(), timeout=max(0.1, seconds - (time.monotonic() - t0)))
                except asyncio.TimeoutError:
                    break
                if m.type == aiohttp.WSMsgType.TEXT:
                    hello = json.loads(m.data)
                    continue
                if m.type != aiohttp.WSMsgType.BINARY:
                    break
                r = st.apply(m.data)
                if r is None:
                    continue
                r['at'] = time.monotonic() - t0
                info.append(r)
                if not quiet:
                    print(f'{r["at"]:6.2f} s  clip {r["clip"]:4d} frame {r["frame"]:2d}  {"FULL " if r["flags"] & FLAG_FULL else ""}'
                          f'{r["bytes"] / 1e6:5.2f} MB  rows {r["rows"]}  {"ok" if r["ok"] else "CRC MISMATCH"}', flush=True)
                if slow:
                    await asyncio.sleep(slow)
    return hello, info, st


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='ws://127.0.0.1:8765/ws')
    p.add_argument('--seconds', type=float, default=20)
    p.add_argument('--slow', type=float, default=0, help='sleep this long after each message (a slow link)')
    p.add_argument('--quiet', action='store_true')
    a = p.parse_args()
    hello, info, st = asyncio.run(run(a.url, a.seconds, a.slow, a.quiet))
    if not info:
        raise SystemExit('no frames')
    span = info[-1]['at'] - info[0]['at'] or 1
    mb = sum(r['bytes'] for r in info) / 1e6
    print(f'hello: {len(hello["cameras"])} cameras, {hello["frames_per_clip"]} frames per clip' if hello else 'no hello')
    print(f'{st.frames} frames ({st.fulls} FULL), {st.bad} crc mismatches, {mb:.1f} MB in {span:.1f} s = '
          f'{8 * mb / span:.1f} Mbit/s, {len(info) / span:.1f} frames/s, clips {info[0]["clip"]}..{info[-1]["clip"]}')
    raise SystemExit(1 if st.bad else 0)


if __name__ == '__main__':
    main()
