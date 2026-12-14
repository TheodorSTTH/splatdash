"""Compare residual-anchor methods on N3DV sear_steak (source clips 1-11; clip 0 is shared).

  python lossspawn/compare.py          (from the ClipGStream repo root)
writes lossspawn/comparison/{comparison.md, per_clip.csv, curves_mean.png, per_clip.png}
"""
import csv, glob, json, os, re
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plyfile import PlyData

OUT = 'lossspawn/comparison'
os.makedirs(OUT, exist_ok=True)
RUNS = [  # label, model dir, run log, colour (categorical slots 1-4 in fixed order)
    ('COLMAP residuals', 'output/n3dv_sear_steak-10s-12clips', None, '#257de0'),
    ('Loss-guided, r=0.5', 'output/n3dv_ls-loss-N120000-r0.5', 'logs/ls_loss.log', '#f47230'),
    ('Random placement, r=0.5', 'output/n3dv_ls-random-N120000-r0.5', 'logs/ls_random.log', '#00b894'),
    ('No new anchors', 'output/n3dv_ls-none-N120000-r0.5', 'logs/ls_none.log', '#f2a600'),
    ('Loss-guided, r=0.25', 'output/n3dv_ls-loss-N120000-r0.25', 'logs/ls_loss_r025.log', '#ee7fac'),
]
CLIPS = range(1, 12)
# COLMAP per-clip prep = patch-match stereo + fusion (from the step-5 logs) + step-6 downsample and
# geometry-aware dedup for that clip (re-timed separately on the same clouds: seconds below).
STEP6_S = {1: 3.19, 2: 3.45, 3: 3.39, 4: 3.02, 5: 3.44, 6: 3.19, 7: 2.76, 8: 3.15, 9: 3.14, 10: 3.13, 11: 2.56}


def colmap_prep_s(k):
    txt = open(f'logs/n3dv_step5_f{25 * k}.log').read()
    mins = [float(x) for x in re.findall(r'Elapsed time: ([0-9.]+) \[minutes\]', txt)]
    return sum(mins) * 60 + STEP6_S[k]


def spawn_wall_s(log, k):
    ts = {}
    for line in open(log):
        m = re.match(r'\[(\d\d:\d\d:\d\d)\] (spawn|source) clip (\d+)', line)
        if m:
            ts[(m.group(2), int(m.group(3)))] = datetime.strptime(m.group(1), '%H:%M:%S')
    if ('spawn', k) in ts and ('source', k) in ts:
        return (ts[('source', k)] - ts[('spawn', k)]).total_seconds()
    return np.nan


def last_test(d, k):
    p = f'{d}/curves/clip{k:02d}_test.csv'
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    if not rows or float(rows[-1]['iteration']) < 1000:     # clip still training
        return None
    return {c: np.array([float(r[c]) for r in rows]) for c in rows[0]}


rows, curves, full = [], {}, {}
for label, d, log, _ in RUNS:
    curves[label] = {}
    for k in CLIPS:
        t = last_test(d, k)
        ply = f'{d}/history/point/{k}.ply'
        if t is None or not os.path.exists(ply):
            continue
        curves[label][k] = t
        sp = json.load(open(f'{d}/spawn/spawn_clip{k:02d}.json')) if os.path.exists(f'{d}/spawn/spawn_clip{k:02d}.json') else {}
        rows.append(dict(method=label, clip=k,
                         prep_s=round(colmap_prep_s(k) if log is None else spawn_wall_s(log, k), 1),
                         prep_in_script_s=sp.get('timings', {}).get('total', ''),
                         residual_anchors=PlyData.read(ply)['vertex'].count,
                         residual_MB=round(os.path.getsize(ply) / 2**20, 1),
                         carried=sp.get('n_carried', ''), new=sp.get('n_new', ''),
                         psnr=round(t['psnr'][-1], 3), dssim=round(t['dssim'][-1], 4),
                         ms_dssim=round(t['ms_dssim'][-1], 4), lpips=round(t['lpips'][-1], 4),
                         psnr_it0=round(t['psnr'][0], 3),
                         **{f'{m}_{i}': round(float(t[m][t['iteration'] == i][0]), 4)
                            for i in (400, 500) for m in ('psnr', 'ms_dssim', 'lpips')}))
    vals = []
    for v in range(4):
        p = f'{d}/test/ours_1000/{v}.csv'
        if os.path.exists(p):
            for r in csv.reader(open(p)):
                if r and r[0] == 'avg':
                    vals.append([float(x) for x in r[1:5]])
    if len(vals) == 4:
        full[label] = np.mean(vals, 0)

with open(f'{OUT}/per_clip.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------------------------------ summary table
md = ['| Method | Prep per source clip | Residual anchors per clip | Residual MB per clip | '
      'Test PSNR | D-SSIM | MS-DSSIM | LPIPS-VGG | Full-video PSNR / MS-DSSIM / LPIPS (metrics.py) |',
      '|---|---|---|---|---|---|---|---|---|']
for label, *_ in RUNS:
    R = [r for r in rows if r['method'] == label]
    if not R:
        continue
    f = lambda key: np.mean([r[key] for r in R])
    fv = full.get(label)
    md.append(f"| {label} ({len(R)} clips) | {f('prep_s'):.0f} s | {f('residual_anchors'):,.0f} | {f('residual_MB'):.1f} | "
              f"{f('psnr'):.2f} | {f('dssim'):.4f} | {f('ms_dssim'):.4f} | {f('lpips'):.4f} | "
              + (f"{fv[0]:.2f} / {fv[2]:.4f} / {fv[3]:.4f} |" if fv is not None else "pending |"))
md += ['', '**At iteration 400 and 500 (mean over source clips), and at the end (1000):**', '',
       '| Method | PSNR @400 / @500 / @1000 | MS-DSSIM @400 / @500 / @1000 | LPIPS @400 / @500 / @1000 |', '|---|---|---|---|']
for label, *_ in RUNS:
    R = [r for r in rows if r['method'] == label]
    if R:
        f = lambda key: np.mean([r[key] for r in R])
        md.append(f"| {label} | {f('psnr_400'):.2f} / {f('psnr_500'):.2f} / {f('psnr'):.2f} | "
                  f"{f('ms_dssim_400'):.4f} / {f('ms_dssim_500'):.4f} / {f('ms_dssim'):.4f} | "
                  f"{f('lpips_400'):.4f} / {f('lpips_500'):.4f} / {f('lpips'):.4f} |")
open(f'{OUT}/comparison.md', 'w').write(
    '# Residual-anchor methods, N3DV sear_steak, source clips 1-11 (clip 0 identical for all)\n\n'
    'Test metrics: 12 held-out images per clip after 1000 iterations, averaged over clips.\n'
    'Full-video: official metrics.py over all 300 frames x 4 test cameras (incl. clip 0).\n\n' + '\n'.join(md) + '\n')
print('\n'.join(md))

# ------------------------------------------------------------------------------------------ figures
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.edgecolor': AXIS, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6})
metrics = [('ms_dssim', 'Test MS-DSSIM (lower is better)'), ('dssim', 'Test D-SSIM (lower is better)'),
           ('psnr', 'Test PSNR, dB (higher is better)'), ('lpips', 'Test LPIPS-VGG (lower is better)')]
fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), constrained_layout=True)
for ax, (key, title) in zip(axes, metrics):
    for label, _, _, col in RUNS:
        cs = curves[label]
        if not cs:
            continue
        n = min(len(c['iteration']) for c in cs.values())
        it = list(cs.values())[0]['iteration'][:n]
        ax.plot(it, np.mean([c[key][:n] for c in cs.values()], 0), color=col, lw=2, label=f'{label} ({len(cs)} clips)')
    ax.set_title(title, loc='left', fontsize=11); ax.set_xlabel('iteration within clip')
    if key != 'psnr':
        ax.set_yscale('log')
axes[0].legend(frameon=False, labelcolor=INK2)
fig.suptitle('Mean over source clips of the held-out test metrics during training', x=0.01, ha='left', fontsize=12)
fig.savefig(f'{OUT}/curves_mean.png', dpi=120, facecolor='white')

fig, axes = plt.subplots(1, 4, figsize=(18, 4), constrained_layout=True)
for ax, (key, title) in zip(axes, [('prep_s', 'Prep time per clip, s (log)'), ('residual_MB', 'Residual anchors file, MB'),
                                   ('psnr', 'Final test PSNR, dB'), ('lpips', 'Final test LPIPS-VGG')]):
    for label, _, _, col in RUNS:
        R = [r for r in rows if r['method'] == label]
        if R:
            ax.plot([r['clip'] for r in R], [r[key] for r in R], color=col, lw=2, marker='o', ms=6, label=label)
    ax.set_title(title, loc='left', fontsize=11); ax.set_xlabel('clip'); ax.set_xticks(list(CLIPS))
    if key == 'prep_s':
        ax.set_yscale('log')
axes[0].legend(frameon=False, labelcolor=INK2)
fig.savefig(f'{OUT}/per_clip.png', dpi=120, facecolor='white')
print(f'wrote {OUT}/')
