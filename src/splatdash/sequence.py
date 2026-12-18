"""Pack a sequence of per-frame 3DGS .ply files into one file the browser viewer plays back.

Input: a folder with `frames/frame_<n>.ply` (standard 3DGS layout) and optionally `background.ply`
(Gaussians that never move, sent once). This is what `dynamic.py` writes; any other 4D method only needs
to write the same files.

Output (`.gsq`, little-endian):

    magic b"GSQ1", u32 fps, u32 message count, then per message: u32 byte length + one `stream.py` message

Message 0 resets the scene to background + first frame. Every later frame is one update: when its Gaussian
count matches the previous frame, only the fields that changed, for the Gaussians that changed (indexed when
that is under half of them); otherwise a full reset. The same messages can be sent over the WebSocket.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

from splatdash.stream import FIELDS, encode_update, render_values

MAGIC = b"GSQ1"
_FRAME = re.compile(r"frame_(\d+)\.ply$")


def frame_files(run_dir: Path | str) -> list[tuple[int, Path]]:
    folder = Path(run_dir) / "frames"
    found = [(int(m[1]), p) for p in folder.glob("frame_*.ply") if (m := _FRAME.search(p.name))]
    if not found:
        raise FileNotFoundError(f"no frame_<n>.ply in {folder}")
    return sorted(found)


def sequence_messages(run_dir: Path | str, tolerance: float = 1e-5) -> list[bytes]:
    run_dir = Path(run_dir)
    # Reading a packed recording does not require PyTorch or the PLY loader.
    from splatdash.io import load_ply

    bg_path = run_dir / "background.ply"
    background = render_values(load_ply(bg_path)) if bg_path.exists() else None
    n_bg = len(background["position"]) if background else 0

    messages, prev = [], None
    for frame, path in frame_files(run_dir):
        cur = render_values(load_ply(path))
        if prev is None or len(cur["position"]) != len(prev["position"]):
            full = {k: np.concatenate([background[k], cur[k]]) if background else cur[k] for k in FIELDS}
            messages.append(encode_update(frame, full, reset=True))
        else:
            changed = {k: np.abs(cur[k] - prev[k]).reshape(len(cur[k]), -1).max(1) > tolerance for k in FIELDS}
            fields = [k for k in FIELDS if changed[k].any()]
            rows = np.flatnonzero(np.any([changed[k] for k in fields], axis=0)) if fields else np.array([], int)
            values = {k: cur[k][rows] for k in fields}
            if len(rows) < len(cur["position"]) // 2:
                messages.append(encode_update(frame, values, indices=rows + n_bg))
            else:
                messages.append(encode_update(frame, {k: cur[k] for k in fields}, start=n_bg))
        prev = cur
    return messages


def write_sequence(path: Path | str, messages: list[bytes], fps: int = 15) -> None:
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<II", fps, len(messages)))
        for m in messages:
            f.write(struct.pack("<I", len(m)))
            f.write(m)


def read_sequence(path: Path | str) -> tuple[int, list[bytes]]:
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"{path}: not a GSQ1 file")
    fps, count = struct.unpack_from("<II", data, 4)
    offset, messages = 12, []
    for _ in range(count):
        (length,) = struct.unpack_from("<I", data, offset)
        messages.append(data[offset + 4 : offset + 4 + length])
        offset += 4 + length
    return fps, messages
