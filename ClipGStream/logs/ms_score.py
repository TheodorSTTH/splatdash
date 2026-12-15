# render metrics over frames [lo, hi) (source clips only): global PSNR / LPIPS and PSNR inside / outside the GT motion mask
import csv, sys, numpy as np
lo, hi = int(sys.argv[1]), int(sys.argv[2])
for E in sys.argv[3:]:
    gl, mo = [], []
    for v in range(4):
        g = [r for r in csv.reader(open(f'{E}/test/ours_300/{v}.csv')) if r[0] != 'avg' and lo <= int(r[0]) < hi]
        m = [r for r in csv.reader(open(f'{E}/test/ours_300/{v}_motion.csv')) if r[0] not in ('frame', 'avg') and lo <= int(r[0]) < hi]
        gl.append(np.mean([[float(r[1]), float(r[3]), float(r[4])] for r in g], 0))
        mo.append(np.nanmean([[float(r[2]), float(r[3])] for r in m], 0))
    gl, mo = np.mean(gl, 0), np.mean(mo, 0)
    print(f"{E.split('/')[-1][:60]:60s} PSNR {gl[0]:.3f} MS-DSSIM {gl[1]:.4f} LPIPS {gl[2]:.4f} | moving {mo[0]:.3f} static {mo[1]:.3f}")
