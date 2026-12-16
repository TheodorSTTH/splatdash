"""Mock live server for the viewer's "Live 3DGS" mode (issue #8).

Sends binary Gaussian updates (format: src/splatdash/stream.py) over a WebSocket:

1. on connect, the whole scene (RESET + every field),
2. every frame, a hue shift of every Gaussian's colour (dense update, colour only),
3. every frame, a "bump" that lifts, spins and brightens the Gaussians near a point that
   sweeps across the scene (indexed update: position, rotation and opacity of a subset),
4. every frame, a few new Gaussians on a rising spiral (appended past the current count).
   Once `--max-new` have been added the scene resets and the cycle starts again.

    uv run python splat-viewer/backend/stream_server.py                       # stick figure
    uv run python splat-viewer/backend/stream_server.py --ply runs/x/model.ply
    uv run python splat-viewer/backend/stream_server.py --ply data/20261213/scenes/static/sparse_pc.ply

With `--sequence`, it instead replays a recorded 4D sequence (`uv run splatdash pack`, .gsq) in a loop,
which is what a live 4D server would send:

    uv run python splat-viewer/backend/stream_server.py --sequence runs/take_02_4d/sequence.gsq

`--ply` takes a trained 3DGS .ply or a plain xyz+rgb point cloud (e.g. COLMAP's sparse_pc.ply).
Scenes are treated as z-up, like our captured data.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import time
from pathlib import Path

import numpy as np
from websockets.asyncio.server import serve

from splatdash.sequence import read_sequence
from splatdash.stream import encode_update

UP = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- scenes


def stick_figure() -> dict[str, np.ndarray]:
    """A standing stick figure (z-up) made of Gaussians stretched along its bones."""
    joints = {
        "hip": (0, 0, 1.0), "chest": (0, 0, 1.55), "head": (0, 0, 1.9),
        "l_shoulder": (-0.3, 0, 1.5), "r_shoulder": (0.3, 0, 1.5),
        "l_hand": (-0.65, 0, 1.1), "r_hand": (0.65, 0, 1.1),
        "l_knee": (-0.18, 0, 0.55), "r_knee": (0.18, 0, 0.55),
        "l_foot": (-0.2, 0, 0.1), "r_foot": (0.2, 0, 0.1),
    }
    bones = [
        ("hip", "chest"), ("chest", "head"), ("chest", "l_shoulder"), ("l_shoulder", "l_hand"),
        ("chest", "r_shoulder"), ("r_shoulder", "r_hand"), ("hip", "l_knee"), ("l_knee", "l_foot"),
        ("hip", "r_knee"), ("r_knee", "r_foot"),
    ]
    positions, rotations = [], []
    for b, (start, end) in enumerate(bones):
        a, e = np.array(joints[start], float), np.array(joints[end], float)
        rot = _quat_between(np.array([1.0, 0, 0]), e - a)  # long axis (x) along the bone
        for i in range(24):
            u = i / 23
            angle = i * 2.39996 + b
            offset = 0.03 * np.array([math.cos(angle), math.sin(angle), 0])
            positions.append(a + u * (e - a) + offset)
            rotations.append(rot)
    n = len(positions)
    return {
        "position": np.array(positions),
        "scale": np.tile([0.05, 0.015, 0.015], (n, 1)),
        "rotation": np.array(rotations),
        "opacity": np.full(n, 0.9),
        "color": np.tile([0.25, 0.7, 1.0], (n, 1)),
    }


def load_scene(path: Path) -> dict[str, np.ndarray]:
    names, table = _read_ply(path)
    if "f_dc_0" in names:  # trained 3DGS model
        from splatdash.io import load_ply
        from splatdash.stream import render_values

        return render_values(load_ply(path))

    # Plain point cloud: one small round Gaussian per point.
    import torch

    from splatdash.model import knn_mean_distance

    xyz = np.stack([table[k] for k in ("x", "y", "z")], axis=1).astype(np.float32)
    rgb = np.stack([table[k] for k in ("red", "green", "blue")], axis=1) / 255.0
    spacing = knn_mean_distance(torch.from_numpy(xyz)).numpy()
    n = len(xyz)
    return {
        "position": xyz,
        "scale": np.repeat(np.clip(0.4 * spacing, 1e-4, None)[:, None], 3, axis=1),
        "rotation": np.tile([0.0, 0, 0, 1], (n, 1)),
        "opacity": np.full(n, 0.95),
        "color": rgb,
    }


def _read_ply(path: Path) -> tuple[list[str], np.ndarray]:
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: expected a binary little-endian .ply")
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}
    n = next(int(line.split()[-1]) for line in header if line.startswith("element vertex"))
    props = [line.split()[1:] for line in header if line.startswith("property")]
    dtype = np.dtype([(name, types[t]) for t, name in props])
    return [name for _, name in props], np.frombuffer(raw, dtype, n, end)


# ---------------------------------------------------------------- animation helpers


def _quat_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion (x, y, z, w) rotating direction a onto direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    q = np.array([*np.cross(a, b), 1.0 + a @ b])
    if q[3] < 1e-6:  # opposite directions
        q = np.array([0.0, 0, 1, 0])
    return q / np.linalg.norm(q)


def _quat_mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product of (..., 4) xyzw quaternions."""
    px, py, pz, pw = np.moveaxis(p, -1, 0)
    qx, qy, qz, qw = np.moveaxis(q, -1, 0)
    return np.stack([
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
        pw * qw - px * qx - py * qy - pz * qz,
    ], axis=-1)


def _hue_shift(rgb: np.ndarray, angle: float) -> np.ndarray:
    """Rotate colours around the grey axis (Rodrigues), which shifts the hue."""
    k = np.full(3, 1 / math.sqrt(3))
    c, s = math.cos(angle), math.sin(angle)
    out = rgb * c + np.cross(k, rgb) * s + np.outer(rgb @ k, k) * (1 - c)
    return np.clip(out, 0, 1)


def _extent(positions: np.ndarray) -> tuple[np.ndarray, float]:
    lo, hi = np.percentile(positions, [2, 98], axis=0)
    return (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2)


# ---------------------------------------------------------------- streaming


class Animation:
    def __init__(self, scene: dict[str, np.ndarray], max_new: int, fps: float):
        self.base = {k: np.asarray(v, np.float32) for k, v in scene.items()}
        self.n = len(self.base["position"])
        self.center, self.radius = _extent(self.base["position"])
        lo, hi = np.percentile(self.base["position"], [2, 98], axis=0)
        self.sweep = np.array([1.0, 0, 0]) if hi[0] - lo[0] >= hi[1] - lo[1] else np.array([0, 1.0, 0])
        self.max_new = max_new
        self.new_per_frame = max(1, round(max_new / (8 * fps)))  # fill in ~8 s
        self.added = 0
        self.bumped = np.zeros(0, np.int64)

    def reset_message(self, frame: int) -> bytes:
        self.added = 0
        self.bumped = np.zeros(0, np.int64)
        return encode_update(frame, self.base, reset=True)

    def frame_messages(self, frame: int, t: float) -> list[bytes]:
        if self.added >= self.max_new:
            return [self.reset_message(frame)]
        return [self._colours(frame, t), self._bump(frame, t), self._grow(frame)]

    def _colours(self, frame: int, t: float) -> bytes:
        return encode_update(frame, {"color": _hue_shift(self.base["color"], 0.8 * t)})

    def _bump(self, frame: int, t: float) -> bytes:
        r = self.radius
        spot = self.center + 0.6 * r * math.sin(0.7 * t) * self.sweep
        d = np.linalg.norm((self.base["position"] - spot)[:, :2], axis=1)  # horizontal distance
        near = np.flatnonzero(d < 0.25 * r)
        # Also send the ones that just left the bump, so they return to rest.
        idx = np.union1d(near, self.bumped)
        self.bumped = near

        w = np.clip(1 - d[idx] / (0.25 * r), 0, 1) ** 2
        position = self.base["position"][idx] + np.outer(0.15 * r * w, UP)
        half = 0.5 * (3 * t) * w
        spin = np.stack([np.zeros_like(half), np.zeros_like(half), np.sin(half), np.cos(half)], axis=1)
        rotation = _quat_mul(spin, self.base["rotation"][idx])
        opacity = np.maximum(self.base["opacity"][idx], w)
        return encode_update(
            frame, {"position": position, "rotation": rotation, "opacity": opacity}, indices=idx
        )

    def _grow(self, frame: int) -> bytes:
        k = np.arange(self.added, self.added + self.new_per_frame)
        u = k / self.max_new
        angle = k * 0.35
        r = self.radius
        position = (
            self.center
            + 0.35 * r * np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=1)
            + np.outer((u - 0.3) * 1.2 * r, UP)
        )
        hue = 2 * math.pi * u
        color = np.stack([0.5 + 0.5 * np.cos(hue), 0.5 + 0.5 * np.cos(hue - 2.1), 0.5 + 0.5 * np.cos(hue + 2.1)], axis=1)
        msg = encode_update(
            frame,
            {"position": position, "scale": np.full((len(k), 3), 0.015 * r), "color": color},
            start=self.n + self.added,
        )
        self.added += len(k)
        return msg


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ply", type=Path, help="3DGS .ply or xyz+rgb point cloud (default: stick figure)")
    parser.add_argument("--sequence", type=Path, help="replay a recorded .gsq sequence instead of the mock animation")
    parser.add_argument("--fps", type=float, default=None, help="default: 30, or the sequence's own rate")
    parser.add_argument("--max-new", type=int, default=3000, help="Gaussians to add before resetting")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.sequence:
        seq_fps, messages = read_sequence(args.sequence)
        fps = args.fps or seq_fps
        print(f"Sequence: {len(messages)} frames at {fps} fps ({args.sequence})")

        async def replay(websocket):
            print("Browser connected")
            start, sent = time.perf_counter(), 0
            try:
                while True:  # message 0 resets the scene, so every loop starts clean
                    for message in messages:
                        await asyncio.sleep(max(0.0, start + sent / fps - time.perf_counter()))
                        await websocket.send(message)
                        sent += 1
            except Exception as error:  # noqa: BLE001 - a closed tab is the normal way out
                print(f"Browser disconnected: {error}")

        async with serve(replay, args.host, args.port, max_size=None):
            print(f"WebSocket server: ws://{args.host}:{args.port}")
            await asyncio.Future()
        return

    args.fps = args.fps or 30
    scene = load_scene(args.ply) if args.ply else stick_figure()
    print(f"Scene: {len(scene['position']):,} Gaussians ({args.ply or 'stick figure'})")

    async def handler(websocket):
        print("Browser connected")
        anim = Animation(scene, args.max_new, args.fps)
        frame = 0
        start = time.perf_counter()
        try:
            await websocket.send(anim.reset_message(frame))
            while True:
                frame += 1
                next_time = start + frame / args.fps
                await asyncio.sleep(max(0.0, next_time - time.perf_counter()))
                for message in anim.frame_messages(frame, time.perf_counter() - start):
                    await websocket.send(message)
        except Exception as error:  # noqa: BLE001 - a closed tab is the normal way out
            print(f"Browser disconnected: {error}")

    async with serve(handler, args.host, args.port, max_size=None):
        print(f"WebSocket server: ws://{args.host}:{args.port}")
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
