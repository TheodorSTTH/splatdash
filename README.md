# splatdash

3D Gaussian splatting from posed photos. Runs on CUDA through [gsplat](https://github.com/nerfstudio-project/gsplat)'s kernels, or on any CPU through a pure-PyTorch renderer (`torch-gsplat/`).

The browser can also receive [live updates](#live-facial-and-dynamic-scene-streaming)
from a local replay server or the separate ClipGStream GPU pipeline.

## Run the web renderer

With Node.js 22.12+ and npm installed, run these commands from the repository root.

```sh
cd splat-viewer
npm ci
npm run dev
```

Open http://localhost:5173/. See the [viewer README](splat-viewer/README.md) for controls and tests.

## Train a model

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
| `--scene-dir` | | train on a local nerfstudio folder instead (e.g. our captures from `capture/make_scene.py`) |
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
| `dynamic.py` | 4D: a moving object over a frozen background, fitted frame by frame (see below) |
| `sequence.py` | packs per-frame `.ply` files into one `.gsq` playback file for the viewer |

Defaults follow the 3DGS paper. Two deliberate differences:

- **Gaussian budget.** Short runs scale the densification schedule down (refine every ~10 steps instead of 100), and growth becomes exponential. The budget lets only the Gaussians with the largest gradients grow once it gets tight.
- **Opacity reset.** gsplat 1.5.3's `DefaultStrategy` never resets opacities (`step % reset_every == 0 & step > 0` is always `False`), so the trainer does it.

## 4D: our own takes

A CPU-friendly 4D pipeline for the Vizlab footage (the simple approach of *Dynamic 3D Gaussians* / *3DGStream*,
not ClipGStream): the static scene is trained once and frozen; the moving object starts as the visual hull of the
take's masks, is fitted to the first frame, then moves as one rigid body (rotation + translation) per frame.
Gaussians keep their index for the whole sequence, so the browser only gets per-frame position/rotation updates.

```bash
# 1. static background (phone photos + empty-table Blackfly frames), ~1 h on a laptop CPU at 1/8 resolution
uv run splatdash train --scene-dir data/20261213/scenes/static --downscale 8 --steps 2000 --sh-degree 0 \
    --max-gaussians 50000 --output-dir runs/20261213_static_d8

# 2. the bottle in take_02, ticks 85-235 every 2nd frame, ~40 s per frame on CPU; also writes sequence.gsq
uv run splatdash train4d --take-dir data/20261213/scenes/take_02 \
    --background runs/20261213_static_d8/point_cloud.ply --ticks 85:236:2 --output-dir runs/take_02_4d_d8
    
# 3. (re)pack frames for the viewer, e.g. after dropping frames: runs/<run>/frames/*.ply (+ background.ply)
uv run splatdash pack runs/take_02_4d_d8
```

On a GPU add `--device cuda` and use `--downscale 2` (and `--ticks 85:226:1`) for a sharper result. Any other 4D
method can use the viewer by writing `frames/frame_<n>.ply` (standard 3DGS layout) and running `pack`.

Result on take_02 (1/8 resolution, CPU): the bottle rolls ~45 cm across the table and is tracked to tick 225
(19-25 dB PSNR per camera); after that it reaches the backdrop and tracking is lost.
`splat-viewer/public/sequence.gsq` holds ticks 85-225 and `public/scene.ply` the static scene.
Free per-Gaussian motion (`--motion free`) drifts apart within ~10 frames with 4 cameras on one side.

## Live facial and dynamic scene streaming

| Goal | Viewer mode | Input |
| --- | --- | --- |
| Test WebSocket updates on a laptop | [Live 3DGS](splat-viewer/README.md#live-3dgs) | Mock animation or recorded bottle sequence |
| View a participant while the scene is being reconstructed | [Live 4DGS](splat-viewer/README.md#live-4dgs-clipgstream) | Choose **Connect ClipGStream** to receive updates from the GPU server |

### Try Live 3DGS locally

Keep Vite running. From the repository root or `splat-viewer/`, run one command
in a second terminal with uv installed.

```sh
# Generated stick figure
npm run live3d

# Alternatively, replay the recorded bottle
npm run live3d -- --sequence public/sequence.gsq
```

Select **Live 3DGS** at http://localhost:5173/ and click **Reconnect** if needed.
The [Python server](splat-viewer/backend/stream_server.py) generates the stick
figure to test WebSocket updates. Stop it with Ctrl+C before switching servers.

### Where is the person shown in the report?

The [facial demonstration](report/README.md#facial-streaming-demonstration)
ran on ReLU's GPU server using ClipGStream. The repository includes stills from
that demonstration. To explore the person interactively, connect **Live 4DGS**
to the GPU server running the capture or replaying its saved checkpoints.
A video of the screen cannot supply the 3D scene data.

### Stream a changing scene with ClipGStream

The capture computer sends timestamped JPEGs to the GPU host. The receiver aligns
the cameras and groups frames into one-second clips at 25 fps. The GPU fits a
reference scene, then trains successive clips. Each browser receives the full
scene on connection and compressed Gaussian updates afterwards.

Follow the [GPU setup](ClipGStream/live/README.md#run-it) and
[capture protocol](ClipGStream/live/PROTOCOL.md) for a camera rig. To try the
pipeline without cameras, use the [N3DV replay client](ClipGStream/live/fake_client.py)
with the prepared cooking dataset. See the [facial demonstration](report/README.md#facial-streaming-demonstration)
for examples of reconstructed head motion.

In the [12-camera N3DV replay](ClipGStream/live/README.md#how-far-behind-the-cameras-it-runs),
later clips took about 0.98 seconds to train per second of input. Initial calibration
and training left a backlog of about 25 seconds, or 12.4 seconds with reused calibration.
These measurements apply to the replay. Camera-to-display delay for the participant
was not measured.

## Tests and reconstruction results

Run from the repository root after installing the viewer dependencies above.

```bash
uv run pytest                 # ~40 s on CPU; the CUDA test is skipped without a GPU
uv run pytest -m "not slow"   # skip the end-to-end training test
npm --prefix splat-viewer test
```

| Test suite | Local result | Coverage |
| --- | --- | --- |
| Python (CPU) | 49 passed, 1 CUDA check skipped | Data loading, rendering, training, motion, export and stream messages |
| [Viewer test results](splat-viewer/README.md#tests) (`npm test`) | 9 passed, 0 failed, 0 skipped in 194.339 ms | Sequence parsing, seeking, looping and Gaussian state updates |
| [ClipGStream receiver](ClipGStream/live/test_live.py) | 8 passed | JPEG decoding, alignment, dropped frames, disconnections, pauses, cleanup and invalid inputs |

Run `python -m live.test_live` from `ClipGStream/` in its configured environment.
For a connected GPU server, see the [stream checks](splat-viewer/README.md#stream-checks).

For a visual check in **Live 4DGS**, pause the recording and step backwards. The bottle should return to
its earlier pose while the table stays fixed. The automated viewer tests exercise data
and playback logic, so they cannot verify what appears on screen.

The [recorded CPU run](report/poster-config.json) trained on `poster` for 1,000 steps at
1/8 resolution. Across 13 held-out views it averaged **24.71 dB PSNR** and **0.867 SSIM**,
with 29,905 Gaussians and 2.19 seconds per training step. See the [metrics](report/poster-metrics.json)
and [render versus photograph](report/report_picture/poster-comparison.png). These figures describe the static
scene, independently of the Vizlab tracking results above.

The marimo notebooks in `notebooks/` are the learning path that led here; they don't depend on the package.
