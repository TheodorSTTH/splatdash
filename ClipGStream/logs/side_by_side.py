"""Ground truth | without motion loss | with motion loss, one MP4 per test camera.
usage: side_by_side.py <out_dir> <run_a> <run_b> [scale]   env LABELS="a|b", FRAMES=n (first n frames)"""
import sys, os, glob, numpy as np, imageio
from PIL import Image, ImageDraw, ImageFont
out, a, b = sys.argv[1:4]; scale = float(sys.argv[4]) if len(sys.argv) > 4 else 2 / 3
os.makedirs(out, exist_ok=True)
labels = ['Ground truth'] + os.environ.get('LABELS', 'Without motion loss|With motion loss (alpha 30)').split('|')
NF = int(os.environ.get('FRAMES', 10**9))
try:
    font = ImageFont.truetype('DejaVuSans-Bold.ttf', 24)
except OSError:
    font = ImageFont.load_default(size=24)
for v in range(4):
    va = sorted(glob.glob(f'{a}/test/ours_300/videos/{v}/0_*.mp4'))[-1]
    vb = sorted(glob.glob(f'{b}/test/ours_300/videos/{v}/0_*.mp4'))[-1]
    gt = sorted(glob.glob(f'{b}/test/ours_300/videos/{v}/gt_0_*.mp4') + glob.glob(f'{a}/test/ours_300/videos/{v}/gt_0_*.mp4'))[0]
    readers = [imageio.get_reader(p) for p in (gt, va, vb)]
    w = imageio.get_writer(f'{out}/view{v}.mp4', fps=25, quality=8, macro_block_size=16)
    for t, frames in enumerate(zip(*readers)):
        if t >= NF:
            break
        tiles = []
        for lab, f in zip(labels, frames):
            im = Image.fromarray(f)
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
            d = ImageDraw.Draw(im); d.rectangle((0, 0, im.width, 36), fill=(0, 0, 0)); d.text((10, 5), lab, fill=(255, 255, 255), font=font)
            tiles.append(np.asarray(im))
        row = np.concatenate([np.pad(x, ((0, 0), (0, 4), (0, 0))) for x in tiles[:-1]] + [tiles[-1]], axis=1)
        im = Image.fromarray(row); d = ImageDraw.Draw(im)
        d.text((10, im.height - 34), f'clip {t // 25}   frame {t}   {t / 25:.1f} s', fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        w.append_data(np.asarray(im))
    w.close(); print(f'{out}/view{v}.mp4: {min(t + 1, NF)} frames, {im.width}x{im.height}')
