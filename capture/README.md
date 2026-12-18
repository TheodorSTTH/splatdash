# capture

Scripts that run the 4 Blackfly S cameras on the recording machine (macOS or Windows). This folder is separate
from the `uv` project because PySpin only supports certain Python versions.

| File | What |
|---|---|
| `settings.json` | camera settings applied to all cameras on startup, using SpinView's feature names. Also per-camera white balance and the serial number → `cam0..3` mapping |
| `spin.py` | `Rig`: opens all cameras, applies `settings.json`, grabs debayered frames, releases the cameras on exit |
| `match.py` | live 2×2 view for matching brightness and colour between the cameras |
| `record.py` | records a software-triggered, synchronised take from all cameras as raw Bayer + `meta.json` |
| `debayer.py` | converts a recorded take to `cam0..3/frame_XXXXX.png` |
| `preview.py` | live 2×2 window for `record.py --preview`: ChArUco detection + per-camera board coverage |
| `calibrate_charuco.py` | intrinsics + camera poses (table-board frame, metres) from `charuco` + `calib_start` → `calibration.json` |
| `charuco.json` | the VisLab A4 ChArUco board, in OpenCV terms |
| `colmap_session.py` | final calibration: COLMAP on phone photos + frame 0 of every take, Blackfly intrinsics fixed, aligned to the table board (metres, z up) |
| `make_scene.py` | undistorted nerfstudio scenes for training: `static` (background) or one take (+ motion masks) |

## Setup on macOS (Apple Silicon, macOS 14+)

1. Install the Homebrew dependencies. Spinnaker needs ffmpeg **6** specifically:
   ```sh
   brew install pkg-config libomp libusb ffmpeg@6
   ```
2. Open `Spinnaker-4.4.0.246.dmg` and run the `.pkg` installer. It installs to `/Applications/Spinnaker`
   and puts the libraries in `/usr/local/lib`. If macOS later says a Spinnaker library "cannot be verified":
   ```sh
   sudo xattr -r -d com.apple.quarantine /usr/local/lib/
   ```
3. In this folder, make a Python 3.12 venv and install PySpin from the tarball the installer left behind.
   Python 3.12 is the newest version PySpin supports, and with 3.12 it needs numpy 2.x, which `requirements.txt` installs.
   ```sh
   uv venv --python 3.12 .venv
   source .venv/bin/activate
   mkdir -p /tmp/pyspin && tar xzf /Applications/Spinnaker/PySpin/spinnaker_python-*-cp312-*.tar.gz -C /tmp/pyspin
   uv pip install /tmp/pyspin/spinnaker_python-*.whl -r requirements.txt
   python -c "import PySpin; s = PySpin.System.GetInstance(); l = s.GetCameras(); print(l.GetSize(), 'cameras'); l.Clear(); s.ReleaseInstance()"
   ```
   The last line should print `4 cameras`. Then run `python match.py`.

The installer README also covers GigE network tuning (jumbo packets, `gev_nettweak`). That doesn't apply
to these USB cameras.

## Setup on Windows (once per PC)

1. Install the **Spinnaker SDK** from Teledyne FLIR (the full install includes the USB driver).
2. From the same download page, get the **Spinnaker Python** package for the *same SDK version*. It
   comes as one zip per Python version, e.g. `spinnaker_python-4.x.x.x-cp310-cp310-win_amd64.zip`.
   Pick one, and install that Python version if it isn't installed already.
3. In this folder (`cp310` = Python 3.10 here, so use your version):
   ```bat
   py -3.10 -m venv .venv
   .venv\Scripts\activate
   pip install C:\path\to\spinnaker_python-...-win_amd64.whl
   pip install -r requirements.txt
   ```
   If the Spinnaker Python README pins a numpy version, install that version before running `requirements.txt`.

Close SpinView before running a script. Only one program can open a camera at a time.

## Matching the cameras

```bat
.venv\Scripts\activate
python match.py
```

1. Set up the final lighting and put a white or grey sheet of paper where every camera sees it. Click on the
   sheet in each tile to move that camera's yellow measuring box onto it.
2. Use `+`/`-` (exposure) until the sheet is bright but nothing shows `CLIPPED`. Keep exposure ≤ 10 000 µs
   to avoid motion blur, and use more light or `]` (gain) if it's too dark.
3. Turn the aperture rings until every camera's `vs avg` is within a few %, then tighten the lock screws.
4. Press `w` 2–3 times until R, G and B are roughly equal on every camera.
5. Press `c` to write the result to `settings.json`, then commit that file so every take uses it.
6. Press `s` to save a snapshot (PNGs + the settings read back from each camera) for the session log.

On the first `c` the cameras get fixed indices (sorted by serial number). Label each camera with its
index and keep the same camera in the same place.

All keys: `+`/`-` exposure, `]`/`[` gain, `w` white balance, `s` snapshot, `c` commit, `q`/Esc quit.

## Recording

```sh
python record.py --note "subject A, slow arm wave"     # 5 s countdown beeps, then a 10 s take
python debayer.py ../data/<session>/take_01             # raw Bayer -> cam0..3/frame_XXXXX.png
```

`record.py` puts the cameras in **software-trigger** mode and fires all 4 back to back each frame, so
they expose ~0.2 ms apart (median, measured 2026-12-10; the triggers are sent from parallel threads, which was 20× tighter than sending them one by one). Without GPIO cables (the Micro-B USB cable doesn't
carry trigger signals) this is the best sync available. Frames are saved as raw Bayer, which keeps the
loop fast. After each take it prints:

- **complete frame sets** and **dropped per cam**: should be 300/300 and `[0, 0, 0, 0]` for 10 s at 30 fps.
- **exposure spread**: how far apart the 4 cameras' exposures started, from the cameras' own timestamps
  mapped onto one clock. This is the sync error to quote in the report. It is only as accurate as the
  **latch round trips** printed below it.
- **trigger call spread**: host-side time to send all 4 triggers, a rough upper bound on the sync error.

Takes go to `../data/<session>/take_NN/` (`--session` defaults to today's date, `--name` overrides
`take_NN`). Each take has `cam<i>.bayer` (frames back to back) and `meta.json` (settings read back from
every camera, per-frame timestamps, sync stats, `--note`). `debayer.py` only writes moments where all 4
cameras got a frame, so `frame_00042.png` is the same moment in every `cam` folder.

Useful variants:

```sh
python record.py --seconds 2 --name calib_start         # empty scene, for COLMAP (also calib_end at the end)
python record.py --fps 5 --seconds 90 --name charuco --preview --countdown 10
    # hold a ChArUco board up to each camera; the --preview window shows detected corners and colours
    # each part of each image red -> yellow -> green as it gets enough board views (aim for all green)
```

## Calibration board

`charuco.json` describes the VisLab A4 ChArUco board (printed label: 7x5, checker 40 mm, marker 30 mm,
DICT_4X4). In OpenCV it is `CharucoBoard((5, 7), 0.040, 0.030, DICT_4X4_50)`; the `(7, 5)` order
finds the markers but no corners. The small 2×2 "Varjo RM01" sheet is not ArUco, so it's only useful as
static texture.

## Calibrating from ChArUco takes

```sh
python calibrate_charuco.py ../data/<session> --intrinsics-from ../data/<older>/charuco   # extra takes optional
```

Needs `<session>/charuco` (handheld board, ideally recorded with `--preview` until every cell is green) and
`<session>/calib_start` (the board lying on the table, which defines the world frame). It prints per-camera
reprojection error, camera positions, and how well the table-board poses agree with the handheld views, then
writes `<session>/calibration.json`. Adding handheld takes from an earlier session (lenses untouched)
steadies the intrinsics; on 2026-12-13 it cut the disagreement from up to 1.9° to about 1°.

## Final calibration and training scenes

```sh
python colmap_session.py ../data/20261213 --static calib_check   # ~10 min; --reuse redoes only the alignment
python make_scene.py ../data/20261213 static                     # background scene
python make_scene.py ../data/20261213 take_02 --ticks 50:200     # one take (all ticks if --ticks is left out)
```

`colmap_session.py` runs COLMAP on the phone photos plus frame 0 of every take, with the Blackfly intrinsics
held at the ChArUco values (`calibration.json`). Each take gets its own Blackfly poses. The model is scaled and
oriented with the ChArUco board on the table in the `--static` take: **world = metres, origin at the board's
first inner corner, z up**. Pick a `--static` take recorded with the board where it lay for the phone photos and
takes. It prints how far each camera moved between takes and compares baselines with the ChArUco calibration,
then writes `colmap/sparse/metric/` and `colmap/poses.json`.

`make_scene.py` writes `<session>/scenes/<name>/` in the nerfstudio format `load_nerfstudio` reads: undistorted
1280×1024 images (PINHOLE, JPEG q95, plus `images_2/4/8`), `transforms.json` and `sparse_pc.ply`.
- `static`: the phone photos (undistorted, cropped 4:3 → 5:4, resized) + the empty-table Blackfly frames. Every
  image shows the same empty table, so this trains the background.
- a take: every complete tick from all 4 cameras, named `frame_<tick>_cam<i>`, with `"time"` (tick) and
  `"camera"` per frame, and `masks/` marking what differs from the empty table (the moving object, its shadow,
  the stick). `load_nerfstudio` loads every frame of the file, so 4D code should read `transforms.json` itself
  and pick one tick at a time.
