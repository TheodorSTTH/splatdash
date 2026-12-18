# Live capture and training

The capture PC streams MJPEG frames from its cameras to the GPU session over SSH. One command then does the rest:
1. receives the frames and lines up the unsynchronised cameras in time;
2. cuts the stream into 25-frame clips (1 s at 25 fps);
3. calibrates the rig from clip 0 (COLMAP SfM and a dense point cloud);
4. trains clip 0, then every following clip as soon as it arrives.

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
```

## Run it

Run it in the GPU session itself: `/dev/shm` belongs to the container.

```bash
cd ClipGStream    # of a checkout with this branch (cgs-live), with the .venv
tmux new -d -s live ".venv/bin/python -m live.pipeline --run /dev/shm/clipgs_live/take1 --cams 10 2>&1 \
    | tee /dev/shm/clipgs_live/take1.log"
tail -f /dev/shm/clipgs_live/take1.log
```

Then, on the capture PC, open the tunnel and start the client (see [PROTOCOL.md](PROTOCOL.md#transport)).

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
| `--shared-intrinsics` | off | SfM with one focal length for all cameras (per camera was 2× more accurate on N3DV) |
| `--pm-iterations` | 3 | Dense-cloud patch-match iterations; 2 is 2.6 s faster, −0.4 dB on clip 0 |
| `--ref-anchors` | 25000 | Clip 0 anchors at most. More slows every later clip |
| `--train-scale` | 1 | Training ends at frame size / this. N3DV ended at 676×507; use 2 for 1280×720 |
| `--it`, `--ref-it` | 110, 800 | Iterations per source clip, and for clip 0 (needs `lossspawn/configs/sear_steak_<it>it.py`, `..._ref<it>.py`) |
| `--n-spawn`, `--prune-target`, `--prune-at` | 15000, 35000, 18 | The ~1 s per clip defaults of README_live.md |
| `--keep-history` | 3 | Checkpoints of this many earlier clips kept; 0 keeps all (about 36 MB a clip) |
| `--keep-clips`, `--max-ram-gb` | 10, 8 | Frames the server keeps of trained clips; RAM cap for frames |
| `--port`, `--fps` | 5000, 25 | |
| `--idle-timeout` | 600 | The trainer stops after this long without a new clip |

Training settings are those of `logs/live_bench.sh` (`FAST=1`) and `logs/ref_clip0.sh`, with these differences for
live data:
- Every camera is trained on: `--llffhold 0` means no test cameras.
- Frames are used at their own size: `--downsample 1`, `CLIPGS_LOAD_SCALE=1`, resolution schedule `fixed:2@0,1@37`.
  N3DV used `fixed:4@0,2@37` on 2× downsampled images, which ends at about the same size.

## Calibration from clip 0 (`live/sfm.py`)

- **Frame used:** the frame of clip 0 with the fewest repeated images, or the middle one.
- **SfM:** COLMAP features, exhaustive matching and mapper with a PINHOLE camera model.
  - Every camera must register. Otherwise the run stops and names the missing cameras.
  - PINHOLE means the frames are trained as they arrive, with no undistortion. Lenses with strong distortion would
    need undistorting on the way in, which is not done.
- **Dense cloud:** photometric patch-match at a window step of 2. This is 9 s instead of 21 s, and gave a better clip 0
  (the table is in `live/sfm.py`'s docstring).
- **Scale:** COLMAP's scale is arbitrary, but ClipGStream's lengths were tuned on N3DV. The model is therefore scaled
  so the median scene depth matches N3DV `sear_steak` (17.46).
  - Check: on 12 N3DV cameras, the camera spread comes out at 6.2–6.5 against N3DV's 6.0.
  - Accuracy: SfM's focal length is within 1.4 % of the true one, and camera positions are within 0.4 % of the rig's
    size.
- **Anchors:** the cloud is voxel-downsampled and capped at 25k points (coarser voxels above that), giving clip 0's
  anchors.
- **Outputs:** `<run>/sparse/0/{cameras,images}.txt`, `<run>/plys/0.ply`, and the COLMAP workspace with
  `report.json` in `<run>/sfm/`.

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
| `clips/KKKK.done` | Written by the trainer once clip K's frames are no longer needed |
| `sparse/0`, `plys/0.ply`, `sfm/` | The calibration (see above) |
| `model/` | ClipGStream's model folder: `history/` (clip 0 and the last `--keep-history` clips), `stream/clipKK.json` (per-clip timing, `behind_s`), `curves/` |
| `logs/` | `server.log`, `sfm.log`, `clip0.log`, `stream.log` |
| `pipeline.json` | Seconds from start until each stage finished |
| `run.json`, `clips.jsonl`, `server.log` | Server settings and camera hellos; one line per clip; server log |

## Changes to ClipGStream on this branch

| File | Change |
|---|---|
| `scene/colmap_dataset.py` | Frames are selected by the number in their folder name, not their position in the listing, so deleting old clips shifts nothing. Identical results on complete datasets (checked on N3DV) |
| `scene/dataset_readers.py` | `--llffhold 0` (or less): no test cameras. Before, camera 0 was always a test camera |
| `lossspawn/stream_loop.py` | `--live <run>`: waits for each clip; prefetches the next clip only if it is complete; marks clips done; deletes old checkpoints. Without `--live` it is unchanged |

## Tests

```bash
.venv/bin/python -m live.test_live        # synchroniser and JPEG handling, no network, about 1 s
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

## Not done

- **Real webcams.** Everything here is tested with N3DV frames re-encoded as 640×480 MJPEG. The things to check with
  the real rig:
  - whether SfM registers every camera (it needs overlap and texture);
  - the lens distortion, since PINHOLE assumes none;
  - the effect of rolling shutter and unsynchronised capture on fast motion.
- **Quality of the source clips** on live data. No camera is held out live, and only training-view PSNR is logged,
  about 30 dB.
- **Viewing or exporting the model while it trains.** `render.py` needs every clip's checkpoints, so use
  `--keep-history 0` for a run you want to render afterwards.
