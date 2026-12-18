"""Tests of the live server's JPEG handling and synchroniser (no network). Run from ClipGStream/:
  .venv/bin/python -m live.test_live          (or pytest live/test_live.py)
"""
import io
import json
import os
import tempfile

from live import jpeg
from live.fake_client import strip_dht
from live.server import Run, parse_args

P_NS = 40_000_000   # 25 fps


def small_jpeg(color=(100, 150, 200), size=(32, 24)):
    from PIL import Image
    b = io.BytesIO()
    Image.new('RGB', size, color).save(b, 'JPEG', quality=90)
    return b.getvalue()


def make_run(tmp, cams=3, clip=5, **kw):
    argv = ['--run', tmp, '--cams', str(cams), '--clip-size', str(clip)]
    for k, v in kw.items():
        argv += [f'--{k.replace("_", "-")}', str(v)]
    return Run(parse_args(argv))


def feed(run, n, phases, start=10**12, skip=(), until=None, jitter_ns=0):
    """Frames 0..n-1 of every camera c at start + phases[c] + k * P (+ uniform jitter), interleaved in time order (as
    they would arrive); skip: (cam, k) pairs not sent."""
    import random
    rnd = random.Random(0)
    data = strip_dht(small_jpeg())
    ev = sorted((start + phases[c] + k * P_NS + rnd.randint(-jitter_ns, jitter_ns), c, k)
                for c in range(len(phases)) for k in range(n)
                if (c, k) not in skip and (until is None or k < until.get(c, n)))
    for ts, c, k in ev:
        run.add_frame(c, k, ts, data, t_recv=ts + 5_000_000)


def manifest(tmp, k):
    return json.load(open(os.path.join(tmp, 'clips', f'{k:04d}.json')))


def test_jpeg_fix():
    from PIL import Image
    full = small_jpeg()
    bare = strip_dht(full)
    assert b'\xff\xc4' not in bare[:bare.index(b'\xff\xda')]
    fixed, size, inserted = jpeg.fix_frame(bare)
    assert inserted and size == (32, 24)
    a = Image.open(io.BytesIO(full)).convert('RGB').tobytes()
    b = Image.open(io.BytesIO(fixed)).convert('RGB').tobytes()
    assert a == b
    same, _, inserted = jpeg.fix_frame(full)
    assert same == full and not inserted
    assert jpeg.fix_frame(full + b'\0' * 30)[0] == full         # padding after EOI cut
    for bad in (full[:len(full) // 2], b'\x00' * 100, full[:20]):
        try:
            jpeg.fix_frame(bad)
            assert False, 'BadFrame expected'
        except jpeg.BadFrame:
            pass


def test_sync_clean():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        feed(run, 30, [0, 13_000_000, 31_000_000])
        # timeline starts at the latest first frame (cam 2); 30 frames -> ticks 0..28 final -> 5 clips
        assert sorted(run.on_disk) == [0, 1, 2, 3, 4]
        m = manifest(tmp, 2)
        assert m['frames'] == [10, 15] and m['repeats'] == 0 and m['segment'] == 0
        # ticks at start + 31 + 40 i ms: cam 0's nearest frame is 9 ms later, cam 1's 18 ms earlier
        for c, off in (('cam00', 9.0), ('cam01', -18.0), ('cam02', 0.0)):
            assert m['per_cam'][c]['offset_ms'] == [off] * 5
        imgs = sorted(os.listdir(os.path.join(tmp, 'frame000012', 'images')))
        assert imgs == ['cam00.jpg', 'cam01.jpg', 'cam02.jpg']
        from PIL import Image
        Image.open(os.path.join(tmp, 'frame000012', 'images', 'cam01.jpg')).load()   # decodable (tables inserted)
        assert len(os.listdir(os.path.join(tmp, '.staging'))) == 4        # ticks 25..28 of clip 5
        run.close()


def test_drop_gives_repeat():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        feed(run, 30, [0, 5_000_000, 10_000_000], skip={(1, 7)})
        m = manifest(tmp, 1)                    # ticks 5..9; cam 1's frame 7 lost
        assert m['repeats'] == 1 and m['per_cam']['cam01']['repeats'] == 1
        assert sum(manifest(tmp, k)['repeats'] for k in run.on_disk) == 1
        run.close()


def test_half_period_phase_with_jitter_does_not_repeat():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        feed(run, 60, [20_000_000, 0, 40_000_000], jitter_ns=1_000_000)   # cam 0 half a period off the ticks
        assert len(run.on_disk) >= 10
        assert sum(manifest(tmp, k)['repeats'] for k in run.on_disk) == 0
        seqs = [s for k in sorted(run.on_disk) for s in manifest(tmp, k)['per_cam']['cam00']['seq']]
        assert all(b == a + 1 for a, b in zip(seqs, seqs[1:]))          # every frame used once, in order
        run.close()


def test_dead_camera_does_not_stall():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp, max_wait_ms=200)
        feed(run, 40, [0, 5_000_000, 10_000_000], until={2: 12})   # cam 2 stops after frame 11
        # the others keep going: ticks are finalised once they are 200 ms ahead, cam 2 filled with its last frame
        assert max(run.on_disk) >= 5
        m = manifest(tmp, 5)
        assert m['per_cam']['cam02']['repeats'] == 5 and m['per_cam']['cam00']['repeats'] == 0
        assert m['per_cam']['cam02']['seq'] == [11] * 5
        run.close()


def test_pause_restarts_at_clip_boundary():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        ph = [0, 5_000_000, 10_000_000]
        feed(run, 16, ph)                                  # ticks 0..14 final: clips 0..2
        feed(run, 20, ph, start=10**12 + 10**10)           # 10 s later
        # ticks 15..17 still find frames within 2 periods (15 clean, 16-17 repeat the last images); tick 18 none: the
        # partial clip 3 is dropped and segment 1 starts at frame 15, so clip numbers have no gap
        assert run.segment == 1
        assert sorted(run.on_disk)[:5] == [0, 1, 2, 3, 4]
        m = manifest(tmp, 3)
        assert m['frames'] == [15, 20] and m['segment'] == 1 and m['repeats'] == 0
        assert manifest(tmp, 2)['segment'] == 0
        run.close()


def test_cleanup_done_and_ram_cap():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp, keep_clips=2)
        ph = [0, 5_000_000, 10_000_000]
        feed(run, 16, ph)                                  # clips 0, 1, 2
        open(os.path.join(tmp, 'clips', '0000.done'), 'w').close()
        open(os.path.join(tmp, 'clips', '0002.done'), 'w').close()
        feed(run, 30, ph, start=10**12 + 16 * P_NS)        # clips 3.. -> clip 2 done and 3+ behind: deleted
        assert 2 not in run.on_disk and 1 in run.on_disk   # clip 1 not done: kept
        assert 0 in run.on_disk                            # clip 0 (reference) never deleted
        assert not os.path.exists(os.path.join(tmp, 'frame000010'))
        assert not os.path.exists(os.path.join(tmp, 'clips', '0002.json'))
        run.a.max_ram_gb = 1e-9 * 3 * sum(run.on_disk.values()) / len(run.on_disk) / 1  # room for ~3 clips
        run.cleanup(max(run.on_disk))
        assert len(run.on_disk) <= 3 and max(run.on_disk) in run.on_disk and 0 in run.on_disk
        run.close()


def test_refusals():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        h = dict(proto=1, cam_id=1, fmt='MJPG', width=640, height=480, fps=25, clock='CLOCK_MONOTONIC',
                 boot_id='b1', usb_path='1-2.1')
        assert run.accept(h) is None
        run.connected(h, writer=None)
        assert 'outside' in run.accept(dict(h, cam_id=3))
        assert 'fps' in run.accept(dict(h, fps=30))
        assert 'boot_id' in run.accept(dict(h, boot_id='b2'))
        assert 'differs' in run.accept(dict(h, width=1280))
        assert 'mapping' in run.accept(dict(h, usb_path='1-2.2'))
        assert json.load(open(os.path.join(tmp, 'run.json')))['hello']['cam01']['usb_path'] == '1-2.1'
        run.close()


if __name__ == '__main__':
    import sys
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    for n, f in tests:
        f()
        print('ok', n)
    print(f'{len(tests)} tests passed')
    sys.exit(0)
