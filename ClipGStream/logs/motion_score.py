# clips 1..LAST final eval (curves) + render metrics restricted to source-clip frames (>= 25): global and inside/outside the GT motion mask
import csv, sys, glob, statistics as S, numpy as np
for name in sys.argv[1:]:
    E = f'output/n3dv_ls-random-N30000-r0.5-warmgrid-it300-tune-{name}'
    te = sorted(glob.glob(f'{E}/curves/clip*_test.csv')); te = [t for t in te if not t.endswith('clip00_test.csv')]
    fin = [[float(list(csv.DictReader(open(t)))[-1][k]) for k in ('psnr', 'ms_dssim', 'lpips')] for t in te]
    m = [S.mean(x) for x in zip(*fin)]
    mo = []; gl = []
    for v in range(4):
        rows = [r for r in csv.reader(open(f'{E}/test/ours_300/{v}_motion.csv')) if r[0] not in ('frame', 'avg') and int(r[0]) >= 25]
        mo.append(np.nanmean(np.array([[float(r[2]), float(r[3])] for r in rows]), 0))
        g = [r for r in csv.reader(open(f'{E}/test/ours_300/{v}.csv')) if r[0] != 'avg' and int(r[0]) >= 25]
        gl.append(np.mean(np.array([[float(r[1]), float(r[4])] for r in g]), 0))
    mo = np.mean(mo, 0); gl = np.mean(gl, 0)
    print(f"{name:12s} clips {len(te)} | eval PSNR {m[0]:.3f} MS-DSSIM {m[1]:.4f} LPIPS {m[2]:.4f} | render PSNR {gl[0]:.3f} LPIPS {gl[1]:.4f} | moving PSNR {mo[0]:.3f} static {mo[1]:.3f}")
