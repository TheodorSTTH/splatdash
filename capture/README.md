# capture

Scripts that run the 4 Blackfly S cameras on the recording machine (macOS or Windows). This folder is separate
from the `uv` project because PySpin only supports certain Python versions.

| File | What |
|---|---|
| `settings.json` | camera settings applied to all cameras on startup, using SpinView's feature names. Also per-camera white balance and the serial number → `cam0..3` mapping |
| `spin.py` | `Rig`: opens all cameras, applies `settings.json`, grabs debayered frames, releases the cameras on exit |
| `match.py` | live 2×2 view for matching brightness and colour between the cameras |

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
