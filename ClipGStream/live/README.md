# Live capture and training

The capture PC streams MJPEG frames from its cameras to the GPU session over SSH. One command then does the rest:
1. receives the frames and lines up the unsynchronised cameras in time;
2. cuts the stream into 25-frame clips (1 s at 25 fps);
3. calibrates the rig from clip 0 (COLMAP SfM with lens distortion, and a dense point cloud), then undistorts every
   frame as it arrives;
4. trains clip 0, then every following clip as soon as it arrives;
5. streams the trained Gaussians to browsers, where you can walk around in the scene while it trains.

- The protocol, for whoever writes the client: [PROTOCOL.md](PROTOCOL.md).
- Everything runs from `ClipGStream/`.

```
capture PC                                    GPU session (only SSH reachable)
 camera threads ─► 1 TCP conn per camera ─► ssh -L 5000 tunnel ─► live/server.py (127.0.0.1:5000)
                                                                     │ line up cameras, write 25-frame clips
                                                                     ▼
                                          /dev/shm/clipgs_live/<run>/frameNNNNNN/images/camXX.jpg, clips/KKKK.json
                                                                     ▼
                                          clip 0: live/sfm.py (SfM + dense cloud) → trainReferenceClip.py
                                          clips 1, 2, …: lossspawn/stream_loop.py --live (spawn.py + trainSourceClip.py)
                                                                     ▼ model/history/ (each trained clip)
 browser (splat-viewer) ◄── ssh -L 8765 tunnel ◄── live/splat_server.py (127.0.0.1:8765): decode, delta-code, send
```

## Run it

Run it in the GPU session itself: `/dev/shm` belongs to the container.

```bash
cd ClipGStream    # use the ClipGStream GPU environment
tmux new -d -s live ".venv/bin/python -m live.pipeline --run /dev/shm/clipgs_live/take1 --cams 10 2>&1 \
    | tee /dev/shm/clipgs_live/take1.log"
tail -f /dev/shm/clipgs_live/take1.log
```

Then, on the capture PC, open the tunnel and start the client (see [PROTOCOL.md](PROTOCOL.md#transport)). To watch,
see [Watching the splats](#watching-the-splats).

To stop: Ctrl-C in the tmux session, or `touch /dev/shm/clipgs_live/take1/STOP`. The trainer finishes the clip it is
on, then everything stops (about 1 s).

Each run needs a new `--run` folder. Example output:

```
[pipeline] clip 0 received
[pipeline] all 12 cameras registered (0.5 + 0.5 + 1.4 s)
[pipeline] dense cloud (0.3 + 8.8 + 1.2 s)
[pipeline] done in 13.1 s: scale x1.005, 31347 fused -> 24028 points after voxel 0.1075; camera spread 6.46 (N3DV 6.03)
[pipeline] clip 0 trained (10.8 s); 24.4 s after clip 0 arrived
[pipeline] first source clip trained: 27.0 s after clip 0 arrived
[pipeline] clip 29 trained, 25.4 s behind its arrival; 0.96 s per clip over the last 10; server at clip 54 (25 waiting)
```

### How far behind the cameras it runs

Measured with the fake client: 12 cameras, 640×480, 25 fps, the N3DV cooking scene, on the RTX PRO 4500.

| Stage | Calibrating from clip 0 | `--calib <earlier run>` |
|---|---|---|
| Clip 0 complete on the server | 1 s of video after the cameras start | the same |
| SfM: features, matching, mapper | 2.4 s | — |
| Dense cloud: undistort, patch-match, fusion | 10.3 s | — |
| Clip 0 training (800 iterations) | 10.8 s | 10.8 s |
| First source clip trained | 27 s after clip 0 arrived | 13.4 s |
| Later clips | 0.98 s per 1 s clip: the delay stays at about 25 s and shrinks slowly | about 12.4 s behind |

- **The delay stays constant.** Clips arrive while clip 0 is being made. Each later clip takes a little under its own
  1 s of video, so the backlog never grows; it shrinks by about 0.02 s per clip.
- **With a fixed rig, calibrate once and reuse it.** Any earlier run of the same rig works with `--calib`. It needs
  `sparse/0` and `plys/0.ply` already at N3DV scale, which an earlier run has. This halves the delay.
- **Training processes start at once and wait.** Torch, CUDA and ClipGStream's modules load during that time
  (`live/warm.py`), so the start-up seconds don't add to the delay.

### Options of `live/pipeline.py`

| Option | Default | |
|---|---|---|
| `--run` | required | New output folder on `/dev/shm` (RAM) |
| `--cams` | required | Number of cameras; the clients send `cam_id` 0 .. cams-1 |
| `--calib` | | An earlier run (or any folder with `sparse/0` + `plys/0.ply` at N3DV scale) instead of SfM |
| `--camera-model` | RADIAL | Lens model SfM estimates. RADIAL: focal, centre and 2 distortion terms per camera; frames are undistorted before training. PINHOLE: no distortion, frames used as they arrive |
| `--lens` | | A known lens file, kept fixed: only the camera poses are solved. For the FIT0892 webcams: `live/lenses/fit0892_640x480.txt` |
| `--per-camera-intrinsics` | off | SfM with a lens per camera (default: one lens shared by all cameras) |
| `--pm-iterations` | 3 | Dense-cloud patch-match iterations; 2 is 2.6 s faster, −0.4 dB on clip 0 |
| `--ref-anchors` | 25000 | Clip 0 anchors at most. More slows every later clip |
| `--train-scale` | 1 | Training ends at frame size / this. N3DV ended at 676×507; use 2 for 1280×720 |
| `--it`, `--ref-it` | 110, 800 | Iterations per source clip, and for clip 0 (needs `lossspawn/configs/sear_steak_<it>it.py`, `..._ref<it>.py`) |
| `--n-spawn`, `--prune-target`, `--prune-at` | 15000, 35000, 18 | The ~1 s per clip defaults of README_live.md |
| `--keep-history` | 3 | Checkpoints of this many earlier clips kept; 0 keeps all (about 36 MB a clip) |
| `--keep-clips`, `--max-ram-gb` | 10, 8 | Frames the server keeps of trained clips; RAM cap for frames |
| `--port`, `--fps` | 5000, 25 | |
| `--idle-timeout` | 600 | The trainer stops after this long without a new clip |
| `--viewer-port` | 8765 | Port of the splat viewer server (`live/splat_server.py`); 0: no viewer |
| `--viewer-fps` | 10 | Frames per second sent to viewers, of the 25 trained |

Training settings are those of `logs/live_bench.sh` (`FAST=1`) and `logs/ref_clip0.sh`, with these differences for
live data:
- Every camera is trained on: `--llffhold 0` means no test cameras.
- Frames are used at their own size: `--downsample 1`, `CLIPGS_LOAD_SCALE=1`, resolution schedule `fixed:2@0,1@37`.
  N3DV used `fixed:4@0,2@37` on 2× downsampled images, which ends at about the same size.

## Watching the splats

The pipeline starts `live/splat_server.py`, which sends the trained 4D Gaussians to browsers. You walk around in the
scene freely while it trains, about one clip behind training.

**Once, in the GPU session: build the viewer.** The server serves `splat-viewer/dist` itself, so your PC needs only a
browser. Node is in `/data/gs/tools/node` (the container lacks `libatomic`; `env.sh` supplies it):

```bash
source /data/gs/tools/node/env.sh
cd splat-viewer && npm ci && npm run build      # splat-viewer/ next to ClipGStream/ in the same checkout
```

**On your PC:**

```bash
ssh -N -L 8765:127.0.0.1:8765 <gpu server>      # the same SSH host as the camera tunnel; or add -L to that one
```

Then open <http://localhost:8765>. It opens the viewer in live mode.

| Input | Action |
|---|---|
| Drag | Look around |
| W A S D | Move |
| Q / E (or C / Space) | Down / up |
| Shift | 4× faster |
| Wheel | Movement speed |
| 1–9, 0 | Jump to rig camera 1–10 (all cameras: the camera menu) |
| R | Back to the start view |

- **Developing the viewer instead:** run `npm run dev` on your PC, with the same tunnel. Vite forwards `/ws` to it
  (`vite.config.js`).
- **Testing a link without a browser:** `npm run check-stream` (Node ≥ 22). It decodes the stream with the viewer's
  own code, checks every frame against the server's checksum, and prints the rate.
- **Watching a finished run again:**
  `python -m live.splat_server --run /dev/shm/clipgs_live/<run> --replay`. It loops over the clips still on disk; use
  `--keep-history 0` for a run you want to keep whole.

### What is sent

- **No approximation is needed.** ClipGStream turns anchors into Gaussians with small MLPs (`decoder/`) and a motion
  hash grid per clip (`FDHash_k.pth`). Colour does not depend on the view direction, so the decoded Gaussians are
  exact for any camera.
- **Decoding** runs per frame for all anchors, with the training renderer's own code (`utils/fast_ngs.py`), and takes
  about 2 ms of GPU per frame (`live/splats.py`).
- **Packing:** each Gaussian goes into Spark's 16-byte packed splat:
  - fp16 centre;
  - 8-bit colour, opacity and log-scale;
  - 24-bit rotation.

  Rendered at the rig cameras, the packed Gaussians match the exact ones at 56 dB PSNR (indistinguishable). Splats
  under 2 % opacity are dropped, which costs 0.02 dB.
- **Fixed rows.** Every Gaussian keeps its row in the browser's buffer.
  - Clip 0's anchors keep their rows across clips.
  - A clip's own anchors that were carried over unchanged from the previous clip (about 45 %) keep theirs too.
  - So the start of a clip is a delta like any other frame.
- **Dead zone.** A row's colour/opacity, position, or shape is resent only when it has moved more than a tolerance:
  24 colour steps, 0.08 scene units, 12 shape steps.
  - The server tracks exactly what the browser holds, so the error never builds up.
  - At the rig cameras, the result is 45 dB against the exact Gaussians (min 43 dB). The trained model itself is
    about 30 dB against the camera images.
- **Message format.** A message holds the changed rows' bytes as byte planes, deflated (layout in
  `live/splat_server.py`). It also carries a checksum of the resulting buffer, which the tests check.
- **No queues.** Each viewer gets the newest frame whenever its connection can take one. A slow link gets fewer
  frames, each one delta from what it holds, never a growing delay. A viewer that joins gets the full state once.

Measured on the N3DV run (about 380k rows, about 330k visible splats):

| `--viewer-fps` | Rate | |
|---|---|---|
| 5 | ~36 Mbit/s | about 2.1 MB at each clip start, 0.6 MB per other frame |
| 10 (default) | ~45 Mbit/s | |
| 25 | ~120 Mbit/s | |

- **Effect on training:** 0.978 s per clip with a viewer connected, against 0.967 s without (54 clips each). Training
  still keeps pace with real time.
- **Cost of the splat server:** about 0.2 s of CPU per clip at 10 fps, at `nice 10`. With 1–3 viewers, the GPU work
  does not grow with the number of viewers.
- **Quality and rate** can be measured on a finished run:
  - `python -m live.splat_quality --run <run> --clip <k>` renders at the rig cameras (exact, packed, pruned);
  - `python -m live.splats --model <run>/model --clips a b` gives the rate per `--fps`.

## Calibration from clip 0 (`live/sfm.py`)

- **Frame used:** the frame of clip 0 with the fewest repeated images, or the middle one.
- **SfM:** COLMAP features, exhaustive matching and mapper with the RADIAL camera model: per camera a focal length, a
  principal point and two radial distortion terms, estimated from the scene. No checkerboard is needed.
  - One lens is shared by all cameras, and SIFT is denser than COLMAP's default (peak threshold 0.002, 16k features,
    ratio 0.9, guided matching): with a lens per camera and default SIFT, real 640×480 webcam frames (about 16 KB
    each) gave too few matches or absurd lenses (focal lengths of 400 to 120,000 px).
  - Estimating the lens from one frame is still fragile: with a person in a patterned sweater in view, COLMAP
    registered every camera but with a wrong lens (k1 −0.06 against −0.36; the dense cloud had 6 points). So for the
    FIT0892 webcams, pass `--lens live/lenses/fit0892_640x480.txt`: the lens measured on an empty, well-textured
    scene (same result for 3 random seeds), kept fixed while the poses are solved.
  - Every camera must register. Otherwise the run stops and names the missing cameras.
- **Undistortion** (`live/undistort.py`). Each camera gets an ideal pinhole camera of the same size, cropped so that no
  pixel is blank (`sparse/0/undistort.json`). From clip 0 on, every clip's frames are remapped and re-encoded in place
  (JPEG quality 95), and then `clips/KKKK.ready` is written. The trainer waits for that file instead of the server's
  `clips/KKKK.json`.
  - Cost: 0.21 s per clip of 12 cameras (4 threads, nice 10).
  - With `--calib <earlier run>`, the earlier run's lenses are reused.
  - Tested with the fake client's synthetic barrel lenses (`--distort=-0.15:0.03`, 12 cameras):

    | | Recovered k1 (true −0.15) | Camera spread (N3DV 6.03) | Training PSNR, clips ≥ 5 | Time per clip |
    |---|---|---|---|---|
    | RADIAL + undistortion | −0.142 … −0.181 | 6.19–6.22 | 31.5 dB | 0.98 s |
    | PINHOLE (as before) | — | 7.69 (wrong geometry) | 30.7 dB | 1.00 s |
- **Dense cloud:** photometric patch-match at a window step of 2. This is 9 s instead of 21 s, and gave a better clip 0
  (the table is in `live/sfm.py`'s docstring).
- **Scale:** COLMAP's scale is arbitrary, but ClipGStream's lengths were tuned on N3DV. The model is therefore scaled
  so the median scene depth matches N3DV `sear_steak` (17.46).
  - Check: on 12 N3DV cameras, the camera spread comes out at 6.2–6.5 against N3DV's 6.0.
  - Accuracy: SfM's focal length is within 1.4 % of the true one, and camera positions are within 0.4 % of the rig's
    size.
- **Anchors:** the cloud is voxel-downsampled and capped at 25k points (coarser voxels above that), giving clip 0's
  anchors.
- **Outputs:** `<run>/sparse/0/{cameras,images}.txt` (the undistorted cameras), `sparse/0/undistort.json`,
  `<run>/plys/0.ply`, and the COLMAP workspace with `report.json` in `<run>/sfm/`.

Clip 0's quality, held-out camera 0, 800 iterations, 12 N3DV cameras at 640×480:

| Clip 0 starting cloud | PSNR | LPIPS |
|---|---|---|
| Default | 31.4 dB | 0.103 |
| Old "fast" dense settings | 30.8 dB | 0.106 |
| SfM points only (no dense cloud) | 27.9 dB | 0.296 |

## How the server lines the cameras up (`live/server.py`)

The webcams have no hardware sync, so the server matches frames by their kernel timestamps from the capture PC.

- **Timeline.** A fixed 25 Hz timeline runs on the client's clock. It starts once every camera has sent a frame.
- **Choosing a frame.** For each tick, each camera contributes its next frame (the one after the frame it used for
  the previous tick), as long as that frame is within 0.6 of a frame period. Otherwise it contributes the nearest one.
  - Why prefer the next frame: plain nearest-frame matching is thrown off when a camera's frames fall about half a
    period from the ticks. Timestamp jitter then flips the choice, so one image is used twice and the next skipped.
- **Offsets.** How far each camera's frame is from the tick, normally up to ±20 ms. They are recorded per frame.
- **Repeated images.** A camera that lacks a frame (dropped, late, disconnected) gets its previous image again. This
  is counted per camera. Every camera has an image in every frame, because the loader assigns images to calibrated
  cameras by their position in the sorted listing.
- **When a tick is final.** Once every camera has a frame at or after it, or once some camera is `--max-wait-ms`
  (250) past it. A dead camera delays clips by at most 250 ms.
- **Stream stops.** If every camera stops, the partial clip is dropped. The timeline restarts with that clip's number,
  so clip numbers have no gaps, and `segment` goes up by 1.
- **Frame clean-up.** Clip 0 is never deleted, because training reads its frames for every clip. Other clips are
  deleted once the trainer has marked them done and they are more than `--keep-clips` behind, or when the run holds
  more than `--max-ram-gb`.
- **Cost:** about 80 µs of CPU per frame (3 % of a core at 12 cameras). No image is decoded; missing JPEG Huffman
  tables are inserted with a byte copy.

The server can also run alone (`python -m live.server --run … --cams …`), for example to record without training.

## Output: `<run>/`

| Path | |
|---|---|
| `frameNNNNNN/images/camXX.jpg` | Frames, numbered from 0; clip k is frames 25k .. 25k+24 |
| `clips/KKKK.json` | Written last, so it is clip K's ready signal: per camera `seq`, `offset_ms`, `repeat` per frame; `t_ns`, `segment`, `lag_ms` |
| `clips/KKKK.ready` | Written by `live/undistort.py` once clip K's frames are undistorted: the trainer's ready signal |
| `clips/KKKK.done` | Written by the trainer once clip K's frames are no longer needed |
| `sparse/0`, `plys/0.ply`, `sfm/` | The calibration (see above) |
| `model/` | ClipGStream's model folder: `history/` (clip 0 and the last `--keep-history` clips), `stream/clipKK.json` (per-clip timing, `behind_s`), `curves/` |
| `logs/` | `server.log`, `sfm.log`, `undistort.log`, `clip0.log`, `stream.log`, `splats.log` |
| `pipeline.json` | Seconds from start until each stage finished |
| `run.json`, `clips.jsonl`, `server.log` | Server settings and camera hellos; one line per clip; server log |

## Changes to ClipGStream on this branch

| File | Change |
|---|---|
| `scene/colmap_dataset.py` | Frames are selected by the number in their folder name, not their position in the listing, so deleting old clips shifts nothing. Identical results on complete datasets (checked on N3DV) |
| `scene/dataset_readers.py` | `--llffhold 0` (or less): no test cameras. Before, camera 0 was always a test camera |
| `lossspawn/stream_loop.py` | `--live <run>`: waits for each clip (`--live_ready ready`: for `clips/KKKK.ready`); prefetches the next clip only if it is complete; marks clips done; deletes old checkpoints. Without `--live` it is unchanged |
| `../splat-viewer` | Live mode: `src/networking/LiveSplatStream.js` (stream client), `src/renderers/LiveSplatRenderer.js` (free camera); `vite.config.js` (dev proxy); `scripts/check-stream.mjs`. `Splat3DRenderer.js`: `NewSparkRenderer` → `SparkRenderer`, the name in Spark 2.4 (it did not build before) |

## Tests

```bash
.venv/bin/python -m live.test_live        # synchroniser and JPEG handling, no network, about 1 s
.venv/bin/python -m live.test_splats      # splat stream codec: packing, deltas, catch-up, FULL (GPU, no model)
.venv/bin/python -m live.splat_client     # against a running splat server: rebuilds every frame, checks it
# end to end without cameras: the pipeline, then the fake client replaying N3DV as unsynchronised 640x480 webcams
.venv/bin/python -m live.pipeline --run /dev/shm/clipgs_live/test --cams 12 &
.venv/bin/python -m live.fake_client --src data/n3dv_sear_steak --cams 12 --frames 300 --seconds 60 \
    [--drop 0.01] [--kill 3:6:3] [--pause 13:2]
```

The fake client caches its re-encoded frames in `/dev/shm/clipgs_live/fake_cache` (about 280 MB for 21 cameras ×
300 frames).

Server tests with the fake client:

| Run | Result |
|---|---|
| 12 cameras × 25 fps, 30 s | 9,000 frames, 0 repeated images; clips complete about 44 ms after their last frame arrives |
| 21 cameras, 1 % dropped frames, a camera disconnected 3 s, all cameras paused 2 s | About 5 repeated images per clip from the drops; the disconnected camera's images repeat while clips keep coming; a new segment after the pause; all images decode |

## Validation and remaining limitations

- **Real webcams.** The repeatable timing tests used N3DV frames re-encoded as 640×480 MJPEG. The things to check with
  the real rig:
  - whether SfM registers every camera (it needs overlap and texture);
  - whether the distortion estimated from the scene is good enough for these lenses (a checkerboard calibration
    would be more accurate; it is not implemented);
  - the effect of rolling shutter and unsynchronised capture on fast motion.
- **Quality of the source clips** on live data. No camera is held out live, and only training-view PSNR is logged,
  about 30 dB.
- **The viewer in a real browser.** The stream decoding was tested with the viewer's own code under Node: every frame
  matched the server's checksum, including the live pipeline (clips 0–58), replay wrap-around and slow clients. The
  [participant demonstration](../../report/README.md#facial-streaming-demonstration) shows browser rendering.
  The checksum test does not assess facial detail, controls or camera-to-display latency.
- **Lower rates.** Most of the rate is the start of each clip, when a clip's new anchors bring new Gaussians.
  Matching those to the previous clip's rows by position, rather than by anchor, would make that a delta too.
- **Rendering videos afterwards.** `render.py` needs every clip's checkpoints, so use `--keep-history 0` for a run you
  want to render afterwards.
