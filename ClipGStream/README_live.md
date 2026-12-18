# ClipGStream live pipeline: about 1 s per clip

For camera input, browser streaming and delay measurements, see the
[live pipeline guide](live/README.md). The benchmarks below measure training time.

The SplatDash implementation speeds up ClipGStream's per-clip training for live use. On the N3DV `sear_steak` (cooking) scene, a
25-frame source clip now trains in **0.97 s** on one RTX PRO 4500 (Blackwell), down from 2.69 s with the previous
300-iteration defaults. Rendering quality on the test cameras is 27.8 dB PSNR, against 28.2 dB before.

Everything below runs from the `ClipGStream/` folder with the project's own virtual environment (`.venv`).

To train from cameras as they record (stream over SSH, calibration from the first clip, then clip after clip),
see [live/README.md](live/README.md).

## Quick start

```bash
# whole 10 s cooking sequence: clip 0, then clips 1-11, then test videos + metrics
TAG=mytest DS=n3dv LAST=11 RENDER=1 bash logs/live_bench.sh
# -> output/n3dv_live-track-N15000-r0.5-warmgrid-it110-mytest/
#      stream/clipKK.json            per-clip timing, split into phases
#      test/ours_110/{0..3}.csv      per-frame PSNR / D-SSIM / MS-DSSIM / LPIPS per test camera
#      test/ours_110/{0..3}_motion.csv  PSNR on moving vs static pixels
#      test/ours_110/videos/<cam>/   rendered and ground-truth MP4s
```

- `LAST=k` trains clips 1..k. `RENDER=0` skips the test videos and metrics, giving timing only.
- Clip 0 (the reference clip) is built automatically the first time, into `output/n3dv_ref800-r7`. This takes about 15 s;
  you can also build it yourself with `bash logs/ref_clip0.sh`.
- Each run takes about 0.5 GB of checkpoints under `history/`. Delete them once the test videos exist if disk is tight.

To compare finished runs as side-by-side videos plus a metrics table and a per-clip chart:

```bash
.venv/bin/python logs/compare_runs.py output/my_comparison "baseline=<run dir>" "new=<run dir>"
```

The videos show ground truth | the first run | the last run.

## What the defaults are

`logs/live_bench.sh` holds the defaults. Every one can be overridden with the environment variable shown.

| Setting | Default (sear_steak) | Variable |
|---|---|---|
| Iterations per source clip | 110 | `IT` |
| Training resolution | 1/4 until iteration 37, then 1/2 | `RES` |
| Residual anchors spawned per clip | 15,000 | `N` |
| Joint prune of reference + residual anchors | to 35,000 at iteration 18 | `PRUNE_TARGET`, `PRUNE_AT` |
| Motion weight in the L1 loss | 60 | `MA` |
| Clip 0 | 800 iterations, 25k reference anchors (`output/n3dv_ref800-r7`) | `REF` |
| Lean per-clip set-up (no progress bar, no memory polling, no image decode for camera set-up) | on | `LEAN` |
| Image loading / decoder precision | 1/2-res JPEG decode, bf16 decoder MLPs | `LOAD_SCALE`, `MLP_PREC` |

- `FAST=0` restores the previous 300-iteration setup: 1/2 resolution from iteration 100, prune at 50 to 45k anchors,
  25k spawned, motion weight 30.
- The GZ dataset (`DS=gz`) still uses the 300-iteration setup and its old clip 0. The 1 s settings have not been tested
  there.

## Results

Whole cooking sequence: 12 clips, 300 frames, 4 test cameras. Timing is the mean of clips 2-11; clip 1 includes
warm-up. Full comparison with side-by-side videos: `output/compare_1s_per_clip/`.

| Setup | s per clip | 10 s video, incl. clip 0 | PSNR, clips 1-11 | Moving-pixel PSNR | LPIPS |
|---|---|---|---|---|---|
| 300 iterations (previous default) | 2.69 | 39 s | 28.21 | 20.70 | 0.216 |
| 150 iterations | 1.51 | 26 s | 27.98 | 20.04 | 0.222 |
| 100 iterations | 1.01 | 20 s | 27.78 | 19.28 | 0.225 |
| **1 s default** (110 iterations, 15k → 35k anchors, motion weight 60) | **0.97** | **20 s** | 27.80 | 19.55 | 0.226 |

Clip 0 takes 7.3 s of training. Run-to-run noise is about ±0.03 dB.

The quality cost of fewer iterations falls mostly on moving content: hands and pan are softer than at 300 iterations.

Where a 1 s clip goes:

| Phase | s |
|---|---|
| Training, 110 iterations, about 7 ms each | 0.76 |
| Scene set-up (COLMAP cameras, spawned anchors) | 0.06 |
| Spawning the clip's residual anchors | 0.05 |
| Uploading the clip's prefetched images to the GPU | 0.05 |
| Everything else | 0.05 |

## What helped and what did not

All results are on the cooking scene.

| Change | Effect |
|---|---|
| Fewer iterations (300 → 110) | Almost all of the speed-up: time is linear in iterations. Costs 0.4 dB overall and 1.2 dB on moving pixels |
| Earlier resolution switch and prune (scaled with iterations) | No quality cost, about 0.1 s faster |
| Fewer anchors (25k → 45k becomes 15k → 35k) | About 0.1 s faster, -0.02 dB; pays for the 10 extra iterations |
| Motion weight 30 → 60 | +0.1 to 0.2 dB on moving pixels, free |
| Lean set-up | 0.1 s faster, identical quality |
| Learning rates × 2 | -0.18 dB: worse |
| 1/4 instead of 1/2 resolution | Little saving: an iteration's cost is mostly per-Gaussian work, not pixels |
| Static-background caching (`STATIC=0.7`, `utils/static_cache.py`) | 4-29 % faster but 0.4-2.4 dB worse in every variant (see below); off |
| Clip 0 in 300 iterations | -2.5 dB on clip 0, and the loss carries into later clips; 800 iterations was chosen |
| Lazy hash-grid Adam, AdamW-GS | No gain; off (`CLIPGS_HASH_LAZY`, `CLIPGS_ADAMWGS`) |

### Static-background caching (DSD-GS-style, off by default)

The idea was to freeze the least-moving anchors after the prune and reuse them. Those anchors get a time-independent
motion feature, their decoded Gaussians are cached, and in `layer` mode their rasterisation is cached once per camera.
The fast rasteriser gained a per-pixel background image for this.

On the full sequence, all variants cost quality:

| Variant | s per clip | PSNR, clips 1-11 |
|---|---|---|
| Without cache | 2.69 | 28.21 |
| Layer, 70 % of anchors | 1.92 | 25.77 |
| Layer + depth test | 2.00 | 26.10 |
| Exact, 70 % of anchors | 2.47 | 27.21 |
| Exact, reference anchors only | 2.58 | 27.83 |

Two causes:
- Compositing the moving Gaussians over a cached image puts content that is really behind the background in front of
  it.
- Freezing the "static" anchors loses real per-clip variation, such as lighting.

A one-off probe on a single clip (`CLIPGS_STATIC_PROBE=1`) had predicted only -0.1 dB. The code stays for reference:
`STATIC=0.7`, `CLIPGS_STATIC_MODE=layer|splats`, `CLIPGS_STATIC_REF=0|1`.

## Files

| File | What it is |
|---|---|
| `logs/live_bench.sh` | The live run: defaults, then `lossspawn/run_exp2.sh` (one process for all clips via `lossspawn/stream_loop.py`) |
| `logs/ref_clip0.sh` | Builds clip 0 with the live pipeline (`trainReferenceClip.py`, `CLIPGS_REF_FAST=1`) |
| `logs/compare_runs.py` | Side-by-side videos + metrics table + per-clip chart for finished runs |
| `logs/fast1s_queue*.sh` | The experiments behind the 1 s default |
| `lossspawn/configs/sear_steak_<N>it.py` | Source-clip configs per iteration count; learning rates are flat within a clip |
| `lossspawn/train_curves.py` | Training-curve harness (copy of the one in `output/n3dv_sear_steak-10s-12clips/curves/`, + `CURVES_NOMEM`) |
| `utils/static_cache.py`, `utils/static_probe.py` | Static-background caching and its probe (off) |
| `submodules/diff-gaussian-rasterization-accel` | Fast rasteriser; now accepts a (3, H, W) background image as well as a colour |

The rasteriser change needs a rebuild of that package. The containers have no system compiler; use the GCC 15 at
`/data/gs/tools/gcc15` and the venv's nvcc:

```bash
V=$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13
cd submodules/diff-gaussian-rasterization-accel
PATH=/data/gs/tools/gcc15/compiler/bin:$V/bin:$PATH CUDA_HOME=$V TORCH_CUDA_ARCH_LIST=12.0 CC=gcc CXX=g++ \
  python setup.py bdist_wheel -d dist
cd ../.. && uv pip install --python .venv/bin/python --reinstall --no-deps \
  submodules/diff-gaussian-rasterization-accel/dist/diff_gaussian_rasterization_accel-0.0.0-cp312-cp312-linux_x86_64.whl
```

Built wheels are also kept in `cache/uv/wheels/`.
