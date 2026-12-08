// Capture guide: how to set up and use the camera scripts in capture/.
// Build with: typst compile capture/guide.typ

#set document(title: "splatdash capture guide")
#set page(paper: "a4", margin: 2.2cm, numbering: "1")
#set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
#set par(justify: true)
#set heading(numbering: "1.")
#show raw.where(block: true): block.with(fill: luma(245), inset: 8pt, radius: 3pt, width: 100%)
#show link: underline

#align(center)[
  #text(size: 18pt, weight: "bold")[splatdash capture guide]
  #v(-4pt)
  How to set up and use the camera software in `capture/`
]

= Overview

We record a scene with 4 *FLIR Blackfly S BFS-U3-13Y3C* cameras (1280×1024, global shutter) with 6 mm
Fujinon lenses. The scripts in `capture/` talk to the cameras through *PySpin*, the Python API of
Teledyne's Spinnaker SDK. They replace SpinView for everything that has to be the same on all 4 cameras.

#table(
  columns: (auto, 1fr),
  stroke: 0.5pt + luma(180),
  inset: 6pt,
  table.header([*File*], [*What it does*]),
  [`settings.json`], [Camera settings applied to all cameras on startup (SpinView feature names), the white balance per camera, and which serial number is `cam0`–`cam3`.],
  [`spin.py`], [`Rig` class: opens all cameras, applies `settings.json`, grabs frames and releases the cameras on exit.],
  [`match.py`], [Live 2×2 view for matching brightness and colour between the cameras.],
)

`capture/` has its own Python environment, separate from the main `uv` project: PySpin only exists
for Python 3.8–3.12, and the main project needs 3.13.

= Hardware

Plug each camera into a *powered* USB 3 hub (4 cameras draw about 12 W, more than a laptop port
gives), and the hub into the computer. Every link must be USB 3:

- *macOS:* System Information → USB. Each "Blackfly S" should show *Up to 5 Gb/s*.
- If a camera shows 480 Mb/s, a cable, the hub or the dock is USB 2.

Camera indices (fixed in `settings.json`; label the cameras):

#table(
  columns: 4,
  stroke: 0.5pt + luma(180),
  inset: 6pt,
  [*cam0*], [*cam1*], [*cam2*], [*cam3*],
  [SN 17513899], [SN 17514063], [SN 17514072], [SN 17514136],
)

= Setup (once per computer)

== macOS (Apple Silicon, macOS 14 or newer)

+ Install the dependencies. Spinnaker needs ffmpeg version *6*; newer versions fail.
  ```sh
  brew install pkg-config libomp libusb ffmpeg@6
  ```
+ Download *Spinnaker for macOS* from Teledyne, open the `.dmg` and run the `.pkg` installer. It
  installs to `/Applications/Spinnaker`.
+ In `capture/`, create the environment and install PySpin from the archive the installer left behind:
  ```sh
  uv venv --python 3.12 .venv
  source .venv/bin/activate
  mkdir -p /tmp/pyspin
  tar xzf /Applications/Spinnaker/PySpin/spinnaker_python-*-cp312-*.tar.gz -C /tmp/pyspin
  uv pip install /tmp/pyspin/spinnaker_python-*.whl -r requirements.txt
  ```
+ Check that all cameras are found. This should print `4 cameras`:
  ```sh
  python -c "import PySpin; s = PySpin.System.GetInstance(); l = s.GetCameras(); print(l.GetSize(), 'cameras'); l.Clear(); s.ReleaseInstance()"
  ```

== Windows

Install the Spinnaker SDK and the matching *Spinnaker Python* wheel for your Python version, then
create a venv in `capture/` and install the wheel and `requirements.txt`. See `capture/README.md`.

= Matching the cameras

Do this once per recording session, after the cameras are placed and the lighting is final. The goal
is that a white surface looks the same in every camera, which makes the Gaussian splats more consistent.

#block(fill: rgb("#fff4e0"), inset: 8pt, radius: 3pt, width: 100%)[
  *Close SpinView first.* Only one program can use a camera at a time.
]

```sh
cd capture
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python match.py
```

+ Put a sheet of white paper (blank side up) where all 4 cameras can see it.
+ *Click on the paper* in each tile to move that camera's yellow measuring box onto it.
+ Press `-` / `+` until no tile shows *CLIPPED*. Keep exposure at or below 10 000 µs to avoid motion
  blur. Add light, or gain with `]`, if the image is too dark.
+ Turn the *aperture ring* on each lens until every tile's "vs avg" brightness is within a few percent.
+ Press `w` 2–3 times until R, G and B are about equal in every tile (removes colour casts).
+ Set *focus* on where the subject will stand, then *tighten the lock screws* on focus and aperture.
+ Press `c` to save the settings to `settings.json`, then `s` to save a snapshot for the session log.
+ Press `q` to quit.

#table(
  columns: (auto, 1fr),
  stroke: 0.5pt + luma(180),
  inset: 6pt,
  table.header([*Key*], [*Action*]),
  [click], [move that camera's measuring box],
  [`+` / `-`], [exposure up / down on all cameras (×1.25)],
  [`]` / `[`], [gain up / down on all cameras (1 dB)],
  [`w`], [white-balance each camera on its measuring box],
  [`c`], [save exposure, gain, white balance and camera indices to `settings.json`],
  [`s`], [save full-resolution PNGs + the settings read back from each camera to `capture/snapshots/<time>/`],
  [`q` / Esc], [quit],
)

After matching, *don't touch the lenses or move the tripods*. If a camera is moved, the calibration has to be redone.

= Recording

The recording script is not written yet. It will record all 4 cameras in sync to
`data/<seq>/cam0`…`cam3/` using the settings in `settings.json`.

= Troubleshooting

#table(
  columns: (auto, 1fr),
  stroke: 0.5pt + luma(180),
  inset: 6pt,
  table.header([*Problem*], [*Fix*]),
  [`0 cameras` / "no cameras found"], [SpinView or another script still has the cameras open, or the hub is unplugged. Check System Information → USB.],
  [A tile says "no frame"], [Frames are being dropped. Check the USB 3 speed, or lower `AcquisitionFrameRate` in `settings.json`.],
  [macOS: library "cannot be verified"], [`sudo xattr -r -d com.apple.quarantine /usr/local/lib/`],
  [Setting `X` failed on startup], [The camera doesn't have that setting. Check the name in SpinView's Features panel and fix or remove it in `settings.json`.],
  [Everything looks pink or green], [White balance isn't set for this camera. Run `match.py` and press `w`.],
)
