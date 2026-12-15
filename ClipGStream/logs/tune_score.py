"""Mean final test metrics (eval at the last iteration, 12 held-out views per clip) of tuning runs over clips 1..LAST."""
import csv, glob, os, statistics as S, sys
LAST = int(os.environ.get('LAST', 4))
rows = []
for d in sorted(glob.glob('output/n3dv_ls-random-N30000-r0.5-warmgrid-it300-tune-*')):
    name = d.split('-tune-', 1)[1]
    fin = []
    for c in range(1, LAST + 1):
        f = f'{d}/curves/clip{c:02d}_test.csv'
        if not os.path.exists(f): break
        te = list(csv.DictReader(open(f)))
        if not te or int(te[-1]['iteration']) < 300: break
        fin.append([float(te[-1][k]) for k in ('psnr', 'ms_dssim', 'lpips')])
    if len(fin) < LAST: rows.append((name, None)); continue
    rows.append((name, [S.mean(x) for x in zip(*fin)] + [[x[0] for x in fin]]))
ok = [r for r in rows if r[1]]
for name, m in sorted(ok, key=lambda r: r[1][2]) + [r for r in rows if not r[1]]:
    if m is None: print(f'{name:28s} (incomplete)'); continue
    print(f'{name:28s} PSNR {m[0]:.3f}  MS-DSSIM {m[1]:.4f}  LPIPS {m[2]:.4f}   per clip PSNR ' + ' '.join(f'{x:.2f}' for x in m[3]))
