"""Binary messages that update Gaussians in the browser viewer (`splat-viewer`, live mode).

One message changes some fields of some Gaussians. All values are little-endian.

    offset  type          meaning
    0       4 bytes       magic b"GSU1"
    4       u32           frame number (informational)
    8       u32           flags: 1 = RESET (drop every Gaussian first), 2 = INDEXED
    12      u32           field mask, see FIELDS (bit 0 = position, 1 = scale, ...)
    16      u32           count: number of Gaussians in this message
    20      u32           start: first index when not INDEXED (Gaussians start .. start+count-1)
    24      u32[count]    indices, only when INDEXED
    ...     f32[count*d]  one block per field in the mask, in FIELDS order, row-major (count, d)

Values are in render form, not the trainer's raw parameters: positions in world units,
scales as standard deviations (not log), quaternions as (x, y, z, w), opacity in 0..1 and
colour as RGB in 0..1. `render_values` converts a `GaussianModel` to this form.

An index at or past the current number of Gaussians adds a new Gaussian; fields the message
leaves out get defaults in the viewer (white, opaque, scale 0.01, no rotation). To remove a
Gaussian, set its opacity to 0.
"""

from __future__ import annotations

import struct

import numpy as np

MAGIC = b"GSU1"
RESET = 1
INDEXED = 2
FIELDS = {"position": 3, "scale": 3, "rotation": 4, "opacity": 1, "color": 3}
_HEADER = struct.Struct("<4sIIIII")
SH_C0 = 0.28209479177387814


def encode_update(
    frame: int,
    fields: dict[str, np.ndarray],
    *,
    indices: np.ndarray | None = None,
    start: int = 0,
    reset: bool = False,
) -> bytes:
    """Pack per-Gaussian values into one message.

    `fields` maps names from FIELDS to arrays of shape (count, d) (or (count,) for opacity).
    With `indices`, row i updates Gaussian `indices[i]`; otherwise rows update `start`, `start+1`, ...
    """
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    count = None
    mask = 0
    blocks = []
    for bit, (name, dims) in enumerate(FIELDS.items()):
        if name not in fields:
            continue
        values = np.asarray(fields[name], dtype="<f4").reshape(-1, dims)
        if count is None:
            count = len(values)
        elif len(values) != count:
            raise ValueError(f"{name} has {len(values)} rows, expected {count}")
        mask |= 1 << bit
        blocks.append(np.ascontiguousarray(values).tobytes())
    if indices is not None:
        indices = np.asarray(indices, dtype="<u4").reshape(-1)
        if count is None:
            count = len(indices)
        elif len(indices) != count:
            raise ValueError(f"{len(indices)} indices for {count} rows")
    count = count or 0
    flags = (RESET if reset else 0) | (INDEXED if indices is not None else 0)
    header = _HEADER.pack(MAGIC, frame, flags, mask, count, start)
    return b"".join([header, indices.tobytes() if indices is not None else b"", *blocks])


def decode_update(data: bytes) -> dict:
    """Inverse of `encode_update` (the viewer has its own copy in `protocol.js`)."""
    magic, frame, flags, mask, count, start = _HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}")
    offset = _HEADER.size
    indices = None
    if flags & INDEXED:
        indices = np.frombuffer(data, "<u4", count, offset)
        offset += 4 * count
    fields = {}
    for bit, (name, dims) in enumerate(FIELDS.items()):
        if mask & (1 << bit):
            fields[name] = np.frombuffer(data, "<f4", count * dims, offset).reshape(count, dims)
            offset += 4 * count * dims
    if offset != len(data):
        raise ValueError(f"message is {len(data)} bytes, header describes {offset}")
    return {"frame": frame, "reset": bool(flags & RESET), "indices": indices, "start": start, "fields": fields}


def render_values(model) -> dict[str, np.ndarray]:
    """A `GaussianModel` in the viewer's form. Uses only the view-independent colour (SH degree 0)."""
    p = {name: t.detach().cpu().float().numpy() for name, t in model.raw_state().items()}
    wxyz = p["quats"] / np.linalg.norm(p["quats"], axis=1, keepdims=True)
    return {
        "position": p["means"],
        "scale": np.exp(p["scales"]),
        "rotation": wxyz[:, [1, 2, 3, 0]],
        "opacity": 1 / (1 + np.exp(-p["opacities"])),
        "color": np.clip(0.5 + SH_C0 * p["sh0"].reshape(-1, 3), 0, 1),
    }
