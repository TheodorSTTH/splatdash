# Residual-anchor methods, N3DV sear_steak, source clips 1-11 (clip 0 identical for all)

Test metrics: 12 held-out images per clip after 1000 iterations, averaged over clips.
Full-video: official metrics.py over all 300 frames x 4 test cameras (incl. clip 0).

| Method | Prep per source clip | Residual anchors per clip | Residual MB per clip | Test PSNR | D-SSIM | MS-DSSIM | LPIPS-VGG | Full-video PSNR / MS-DSSIM / LPIPS (metrics.py) |
|---|---|---|---|---|---|---|---|---|
| COLMAP residuals (11 clips) | 455 s | 119,969 | 51.3 | 29.81 | 0.0318 | 0.0201 | 0.1406 | 29.74 / 0.0204 / 0.1419 |
| Loss-guided (11 clips) | 25 s | 120,000 | 51.3 | 29.62 | 0.0369 | 0.0255 | 0.1556 | 29.56 / 0.0255 / 0.1556 |

**At iteration 400 and 500 (mean over source clips), and at the end (1000):**

| Method | PSNR @400 / @500 / @1000 | MS-DSSIM @400 / @500 / @1000 | LPIPS @400 / @500 / @1000 |
|---|---|---|---|
| COLMAP residuals | 29.24 / 29.37 / 29.81 | 0.0226 / 0.0225 / 0.0201 | 0.1479 / 0.1461 / 0.1406 |
| Loss-guided | 28.66 / 28.87 / 29.62 | 0.0313 / 0.0295 / 0.0255 | 0.1682 / 0.1640 / 0.1556 |
