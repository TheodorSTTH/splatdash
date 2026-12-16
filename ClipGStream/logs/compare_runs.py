"""Comparison of live runs on the same sequence: side-by-side test videos, a metrics table and a per-clip chart.
usage: compare_runs.py <out_dir> <label>=<run_dir> [<label>=<run_dir> ...]
  the first run is the baseline; the LAST run is the one shown next to it in the videos (ground truth | first | last).
  env CLIP0="<label>=<seconds>|..." clip-0 training seconds per run (clip 0 is trained outside the stream).
-> <out_dir>/view{0..3}.mp4, summary.md, summary.csv, per_clip.csv, per_clip.png"""
import csv, glob, json, os, sys
import numpy as np


def od(run):   # the run's test output folder (ours_<iterations>)
    return sorted(glob.glob(f'{run}/test/ours_*'))[-1]

out = sys.argv[1]
runs = [a.split('=', 1) for a in sys.argv[2:]]
os.makedirs(out, exist_ok=True)
CLIP = 25
clip0 = dict(x.split('=') for x in os.environ.get('CLIP0', '').split('|') if '=' in x)


def frames(run, v):
    rows = [r for r in csv.reader(open(f'{od(run)}/{v}.csv')) if r and r[0].isdigit()]
    m = {int(r['frame']): r for r in csv.DictReader(open(f'{od(run)}/{v}_motion.csv')) if r['frame'].isdigit()}
    return [(int(r[0]), float(r[1]), float(r[2]), float(r[4]), float(m[int(r[0])]['psnr_motion'])) for r in rows]


def stats(run):
    per = [frames(run, v) for v in range(4)]
    a = np.array([[f[1:] for f in p] for p in per])   # view, frame, (psnr, dssim, lpips, psnr_moving)
    st = sorted(glob.glob(f'{run}/stream/clip*.json'))
    js = [json.load(open(f)) for f in st]
    train = {int(j['clip']): j['total_s'] for j in js}
    iters = {int(j['clip']): j['phases_s']['iterations'] for j in js}
    return a, train, iters


res = {lab: stats(run) for lab, run in runs}
nf = min(r[0].shape[1] for r in res.values())
nclips = nf // CLIP
rows = []
for lab, (a, train, iters) in res.items():
    a = a[:, :nf]
    mov = a[..., 3]
    steady = [train[c] for c in sorted(train) if c >= 2]
    rows.append(dict(run=lab,
                     psnr=a[..., 0].mean(), psnr_moving=np.nanmean(mov), dssim=a[..., 1].mean(), lpips=a[..., 2].mean(),
                     psnr_clip0=a[:, :CLIP, 0].mean(), psnr_clips1=a[:, CLIP:, 0].mean(),
                     clip0_s=float(clip0[lab]) if lab in clip0 else float('nan'),
                     s_per_clip=np.mean(steady), iter_s_per_clip=np.mean([iters[c] for c in sorted(iters) if c >= 2]),
                     total_s=(float(clip0.get(lab, 'nan')) + sum(train.values()))))
keys = list(rows[0])
with open(f'{out}/summary.csv', 'w') as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
per_clip = {lab: [res[lab][0][:, c * CLIP:(c + 1) * CLIP, 0].mean() for c in range(nclips)] for lab, _ in runs}
with open(f'{out}/per_clip.csv', 'w') as f:
    w = csv.writer(f); w.writerow(['clip'] + [f'psnr {l}' for l, _ in runs] + [f'train_s {l}' for l, _ in runs])
    for c in range(nclips):
        w.writerow([c] + [f'{per_clip[l][c]:.3f}' for l, _ in runs] + [f"{res[l][1].get(c, float(clip0.get(l, 'nan')) if c == 0 else float('nan')):.2f}" for l, _ in runs])

md = [f'# Live pipeline comparison: {nclips} clips ({nf} frames), 4 test cameras\n',
      '| Run | Clip 0 train (s) | Clips 2+ (s/clip) | Total (s) | PSNR | PSNR clip 0 | PSNR clips 1+ | Moving PSNR | D-SSIM | LPIPS |',
      '|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    md.append(f"| {r['run']} | {r['clip0_s']:.1f} | {r['s_per_clip']:.2f} | {r['total_s']:.1f} | {r['psnr']:.3f} | {r['psnr_clip0']:.3f} | "
              f"{r['psnr_clips1']:.3f} | {r['psnr_moving']:.3f} | {r['dssim']:.4f} | {r['lpips']:.4f} |")
md += ['', 'Runs:'] + [f'- {lab}: `{run}`' for lab, run in runs]
md += ['', f'Videos: view0-3.mp4 = ground truth | {runs[0][0]} | {runs[-1][0]}. Per-clip numbers: per_clip.csv, per_clip.png.']
open(f'{out}/summary.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))

# chart: per-clip PSNR (left) and per-clip training time (right); one measure per panel, shared colours per run
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), dpi=130)
x = np.arange(nclips)
for i, (lab, _) in enumerate(runs):
    ax[0].plot(x, per_clip[lab], color=COL[i], lw=2, marker='o', ms=4, label=lab)
    t = [res[lab][1].get(c, np.nan) for c in x[1:]]
    ax[1].plot(x[1:], t, color=COL[i], lw=2, marker='o', ms=4, label=lab)
ax[0].set_title('Test PSNR per clip (dB)', loc='left', fontsize=11)
ax[1].set_title('Training time per clip (s, clip 0 excluded)', loc='left', fontsize=11)
for a in ax:
    a.set_xlabel('clip'); a.set_xticks(x if a is ax[0] else x[1:])
    a.grid(axis='y', color='#e4e4e4', lw=0.8); a.set_axisbelow(True)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    a.spines['left'].set_color('#bbbbbb'); a.spines['bottom'].set_color('#bbbbbb')
    a.tick_params(colors='#555555')
ax[1].set_ylim(bottom=0)
ax[0].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(f'{out}/per_clip.png'); print(f'{out}/per_clip.png')

# videos: ground truth | first run | last run
if os.environ.get('VIDEOS', '1') == '1':
    import imageio
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', 24)
    except OSError:
        font = ImageFont.load_default(size=24)
    show = [runs[0], runs[-1]]
    for v in range(4):
        src = [sorted(glob.glob(f'{od(show[0][1])}/videos/{v}/gt_0_*.mp4'))[-1]] + \
              [sorted(glob.glob(f'{od(r)}/videos/{v}/0_*.mp4'))[-1] for _, r in show]
        labels = ['Ground truth'] + [l for l, _ in show]
        readers = [imageio.get_reader(p) for p in src]
        w = imageio.get_writer(f'{out}/view{v}.mp4', fps=25, quality=8, macro_block_size=16)
        for t, fr in enumerate(zip(*readers)):
            tiles = []
            for lab, f in zip(labels, fr):
                im = Image.fromarray(f)
                im = im.resize((round(im.width * 2 / 3), round(im.height * 2 / 3)), Image.LANCZOS)
                d = ImageDraw.Draw(im); d.rectangle((0, 0, im.width, 36), fill=(0, 0, 0)); d.text((10, 5), lab, fill=(255, 255, 255), font=font)
                tiles.append(np.asarray(im))
            row = np.concatenate([np.pad(x, ((0, 0), (0, 4), (0, 0))) for x in tiles[:-1]] + [tiles[-1]], axis=1)
            im = Image.fromarray(row); d = ImageDraw.Draw(im)
            d.text((10, im.height - 34), f'clip {t // CLIP}   frame {t}   {t / 25:.1f} s', fill=(255, 255, 255), font=font,
                   stroke_width=2, stroke_fill=(0, 0, 0))
            w.append_data(np.asarray(im))
        w.close(); print(f'{out}/view{v}.mp4: {t + 1} frames, {im.width}x{im.height}')
