"""Tests of the splat stream codec (live/splats.py, live/splat_client.py). Needs the GPU, not a trained model.

  .venv/bin/python -m live.test_splats
"""
import math

import numpy as np
import torch

from live import splats as S
from live.splat_client import StreamState


def random_gaussians(n, g):
    xyz = (torch.rand(n, 3, generator=g, device='cuda') - 0.5) * 40
    rgb = torch.rand(n, 3, generator=g, device='cuda')
    op = torch.rand(n, generator=g, device='cuda')
    scale = torch.exp(torch.rand(n, 3, generator=g, device='cuda') * 6 - 7)
    q = torch.randn(n, 4, generator=g, device='cuda')
    return xyz, rgb, op, scale, q / q.norm(dim=1, keepdim=True)


def test_pack_roundtrip():
    """pack -> unpack (spark's decoding) is within the format's quantisation."""
    g = torch.Generator(device='cuda').manual_seed(0)
    xyz, rgb, op, scale, q = random_gaussians(100000, g)
    x2, c2, o2, s2, q2 = S.unpack(S.pack(xyz, rgb, op, scale, q))
    assert (x2 - xyz).abs().max() <= 0.008 + 1e-6, (x2 - xyz).abs().max()          # fp16 at |x| <= 20
    assert (c2 - rgb).abs().max() <= 0.5 / 255 + 1e-6
    assert (o2 - op).abs().max() <= 0.5 / 255 + 1e-6
    step = (S.LN_MAX - S.LN_MIN) / 254
    assert (torch.log(s2) - torch.log(scale)).abs().max() <= step / 2 + 1e-4
    # rotation: compare the rotated basis (q and -q are the same rotation)
    dot = (q2 * q).sum(1).abs().clamp(max=1)
    ang = 2 * torch.acos(dot)
    assert float(torch.quantile(ang, 0.99)) < math.radians(3), math.degrees(float(torch.quantile(ang, 0.99)))


def test_stream_roundtrip():
    """Encoder messages rebuild exactly the encoder's state in the reference client: deltas, buffer growth,
    rows appearing / disappearing, catch-up deltas over skipped frames, FULL messages."""
    g = torch.Generator(device='cuda').manual_seed(1)
    enc = S.Encoder()
    n_ref = 5000
    rows = 8000
    base = random_gaussians(rows, g)
    live = StreamState()           # gets every frame
    late = StreamState()           # joins later (FULL), then skips frames (catch-up deltas)
    held = None
    for f in range(30):
        if f in (10, 20):
            rows += 1500           # OwnRows grew
            base = tuple(torch.cat([t, u]) for t, u in zip(base, random_gaussians(1500, g)))
        xyz, rgb, op, sc, q = base
        jitter = 0.05 * torch.randn(xyz.shape, generator=g, device='cuda') * (f % 3)
        op = torch.where(torch.rand(rows, generator=g, device='cuda') < 0.05, 0.0, op)   # some rows vanish
        p = S.pack(xyz + jitter, rgb, op, sc, q)
        vis = ((p[:, 0] >> 24) & 255) >= 5
        p = torch.where(vis[:, None], p, 0)
        x = torch.where(vis[:, None], xyz + jitter, 0)
        msg, state = enc.step(f // 10, f % 10, 10, p, x, n_ref)
        r = live.apply(msg)
        assert r['ok'], f'frame {f}: crc mismatch'
        assert np.array_equal(live.buf[:r['rows']], state.cpu().numpy().view(np.uint8).reshape(-1, 16))
        if f == 5:
            r = late.apply(enc.full(state, 0, 5, 10))
            assert r['ok'] and r['flags'] & S.FLAG_FULL
            held = state
        elif f in (9, 17, 29):     # skipped frames in between
            r = late.apply(enc.diff(state, held, f // 10, f % 10, 10))
            assert r['ok'], f'catch-up at {f}: crc mismatch'
            held = state
    assert live.bad == 0 and late.bad == 0


def test_tolerance_bounds_error():
    """Rows the dead zone does not update stay within the tolerance of the exact value."""
    g = torch.Generator(device='cuda').manual_seed(2)
    enc = S.Encoder(tol_color=24, tol_pos=0.08, tol_shape=12)
    xyz, rgb, op, sc, q = random_gaussians(20000, g)
    op = op * 0.5 + 0.5
    for f in range(20):
        x = xyz + 0.01 * f
        c = (rgb + 0.004 * f).clamp(0, 1)
        p = S.pack(x, c, op, sc, q)
        _, state = enc.step(0, f, 25, p, x, 0)
        u = S.unpack(state)
        assert (u[0] - x).norm(dim=1).max() <= 0.08 + 0.02         # tolerance + fp16 rounding
        assert (u[1] - c).abs().max() <= (24 + 1) / 255


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print('ok', t.__name__, flush=True)
    print(f'{len(tests)} tests passed')


if __name__ == '__main__':
    main()
