# splatdash

3D Gaussian splatting from posed photos. Runs on CUDA through [gsplat](https://github.com/nerfstudio-project/gsplat)'s kernels, or on any CPU through a pure-PyTorch renderer (`torch-gsplat/`).

## Quick start

```bash
uv run splatdash train                    # poster scene, defaults picked for your device
uv run splatdash train --steps 3000       # longer CPU run
uv run splatdash train --device cuda      # on a machine with an NVIDIA GPU
```

The first run downloads the scene from the [nerfstudio datasets](https://huggingface.co/datasets/nerfstudioteam/datasets) on Hugging Face into `data/`, fetching only the image size you train on.

Each run writes to `runs/<scene>-<timestamp>/`:

| File | What |
|---|---|
| `point_cloud.ply` | the trained model in the standard 3DGS format; drag it into [SuperSplat](https://superspl.at/editor) to fly around |
| `renders/*.png` | held-out photos: model render (left) next to the photo (right) |
| `metrics.json` | PSNR / SSIM on held-out photos, number of Gaussians, seconds per step |
| `checkpoint.pt` | raw parameters, reload with `splatdash.io.load_checkpoint` |
| `config.json` | the settings used |

## Options

| Flag | Default | |
|---|---|---|
| `--scene` | `poster` | scene name in the Hugging Face dataset (must be pinhole with a `sparse_pc.ply`: `dozer` and `redwoods2` are fisheye without a point cloud, so they're rejected) |
| `--device` | `auto` | `cuda` if available, else `cpu` |
| `--steps` | 30000 CUDA / 1000 CPU | densification and SH schedules scale with this |
| `--downscale` | 2 CUDA / 8 CPU | image size: 1 = full, 2/4/8 = smaller |
| `--max-gaussians` | 2M CUDA / 30k CPU | hard cap; bounds memory and time per step |
| `--sh-degree` | 3 | 0 = no view-dependent colour |
| `--no-densify` | | keep the initial Gaussians (no clone/split/prune) |
| `--data-dir`, `--output-dir`, `--seed` | | |

## How it works

| Module | |
|---|---|
| `data.py` | download + load nerfstudio scenes; OpenGL poses → OpenCV world-to-camera; hold out every 8th photo |
| `model.py` | `GaussianModel`: means, quaternions, log-scales, opacity logits, SH coefficients, initialised from the point cloud |
| `sh.py` | spherical harmonics colours (same convention as gsplat, verified by tests) |
| `render.py` | `render()`: gsplat CUDA kernels on GPU, `gsplat_pytorch` on CPU; same inputs and outputs |
| `losses.py` | the 3DGS loss `0.8·L1 + 0.2·(1 − SSIM)`, PSNR |
| `train.py` | Adam per parameter, decaying position learning rate, SH degrees unlocked over time, densification (gsplat's `DefaultStrategy` with a Gaussian budget) |
| `io.py` | `.ply` export/import, checkpoints |

Defaults follow the 3DGS paper. Two deliberate differences:

- **Gaussian budget.** Short runs scale the densification schedule down (refine every ~10 steps instead of 100), and growth becomes exponential. The budget lets only the Gaussians with the largest gradients grow once it gets tight.
- **Opacity reset.** gsplat 1.5.3's `DefaultStrategy` never resets opacities (`step % reset_every == 0 & step > 0` is always `False`), so the trainer does it.

## Browser viewer

```bash
cd splat-viewer && npm install && npm run dev                # http://localhost:5173 (tests: npm test)
uv run python splat-viewer/backend/stream_server.py          # mock live server (stick figure)
uv run python splat-viewer/backend/stream_server.py --ply runs/<run>/point_cloud.ply
```

Modes: **Static 3DGS** loads a `.ply`/`.spz` by URL (put files in `splat-viewer/public/`), **Live 3DGS** connects
to `ws://<host>:8765` and applies Gaussian updates as they arrive. URL options: `?ws=ws://host:port`, `?up=y`
(default `z`, like our captured scenes).

Live updates are binary messages, one per batch of changes: a 24-byte header, optional `u32` indices, then one
`float32` block per field that changed (position, scale, rotation `xyzw`, opacity, RGB colour). A message can update
some fields of some Gaussians in place, add Gaussians (indices at or past the current count) or reset the scene;
to remove one, set its opacity to 0. The format and the Python encoder are in `src/splatdash/stream.py`
(`encode_update`, plus `render_values` to convert a trained `GaussianModel`); the browser decoder is
`splat-viewer/src/networking/protocol.js`. The mock server shows all three kinds of update: a hue shift of every
colour, a bump that moves/rotates/brightens a subset, and new Gaussians appended every frame.

## Development

```bash
uv run pytest                 # ~40 s on CPU; the CUDA test is skipped without a GPU
uv run pytest -m "not slow"   # skip the end-to-end training test
```

The marimo notebooks in `notebooks/` are the learning path that led here; they don't depend on the package.
