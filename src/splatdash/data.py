"""Scenes in nerfstudio format (transforms.json + images + sparse_pc.ply), from Hugging Face."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from torch import Tensor

HF_REPO = "nerfstudioteam/datasets"
DOWNSCALES = (1, 2, 4, 8)
# Camera models we can render: pinhole. OPENCV adds small lens distortion, which we ignore.
PINHOLE_MODELS = {"OPENCV", "PINHOLE", "SIMPLE_PINHOLE"}


@dataclass
class Scene:
    """Posed photos plus the sparse point cloud used to initialise the Gaussians."""

    images: Tensor  # (N, H, W, 3) uint8
    viewmats: Tensor  # (N, 4, 4) world-to-camera, OpenCV convention
    Ks: Tensor  # (N, 3, 3) intrinsics matching `images`
    points: Tensor  # (P, 3)
    colors: Tensor  # (P, 3) float in [0, 1]
    names: list[str]

    def __len__(self) -> int:
        return len(self.images)

    @property
    def height(self) -> int:
        return self.images.shape[1]

    @property
    def width(self) -> int:
        return self.images.shape[2]

    def camera_centers(self) -> Tensor:
        """World position of every camera, (N, 3): c = -R^T t."""
        R, t = self.viewmats[:, :3, :3], self.viewmats[:, :3, 3]
        return -(R.transpose(1, 2) @ t[..., None])[..., 0]

    def scene_scale(self) -> float:
        """Rough size of the scene: how far the cameras spread around their centre (×1.1)."""
        centers = self.camera_centers()
        return 1.1 * float((centers - centers.mean(dim=0)).norm(dim=-1).max())

    def subset(self, indices) -> Scene:
        idx = torch.as_tensor(indices, dtype=torch.long)
        return replace(
            self,
            images=self.images[idx],
            viewmats=self.viewmats[idx],
            Ks=self.Ks[idx],
            names=[self.names[i] for i in idx.tolist()],
        )

    def split(self, test_every: int = 8) -> tuple[Scene, Scene]:
        """Every `test_every`-th photo is held out for evaluation (the usual 3DGS protocol)."""
        all_idx = np.arange(len(self))
        test = all_idx[all_idx % test_every == 0]
        train = all_idx[all_idx % test_every != 0]
        return self.subset(train), self.subset(test)

    def to(self, device) -> Scene:
        return replace(
            self,
            images=self.images.to(device),
            viewmats=self.viewmats.to(device),
            Ks=self.Ks.to(device),
            points=self.points.to(device),
            colors=self.colors.to(device),
        )


def image_folder(downscale: int) -> str:
    if downscale not in DOWNSCALES:
        raise ValueError(f"downscale must be one of {DOWNSCALES}, got {downscale}")
    return "images" if downscale == 1 else f"images_{downscale}"


def download_scene(name: str, data_dir: Path | str = "data", downscale: int = 8) -> Path:
    """Download one scene (only the requested image size) from Hugging Face, reusing files already there."""
    from huggingface_hub import snapshot_download

    data_dir = Path(data_dir)
    snapshot_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        allow_patterns=[f"{name}/{image_folder(downscale)}/*", f"{name}/transforms.json", f"{name}/sparse_pc.ply"],
        local_dir=data_dir,
    )
    scene_dir = data_dir / name
    if not (scene_dir / "transforms.json").exists():
        raise FileNotFoundError(f"scene {name!r} not found in the {HF_REPO} dataset")
    return scene_dir


def load_scene(name: str, data_dir: Path | str = "data", downscale: int = 8) -> Scene:
    """Download (if needed) and load a scene, e.g. `load_scene("poster")`."""
    return load_nerfstudio(download_scene(name, data_dir, downscale), downscale)


def load_nerfstudio(scene_dir: Path | str, downscale: int = 8) -> Scene:
    """Load a nerfstudio-format folder; poses are converted to OpenCV world-to-camera."""
    scene_dir = Path(scene_dir)
    meta = json.loads((scene_dir / "transforms.json").read_text())

    camera_model = meta.get("camera_model", "OPENCV")
    if camera_model not in PINHOLE_MODELS:
        raise ValueError(f"{scene_dir.name}: camera model {camera_model} is not supported (pinhole only)")
    if "ply_file_path" not in meta:
        raise ValueError(f"{scene_dir.name}: no point cloud (ply_file_path) to initialise the Gaussians from")

    folder = scene_dir / image_folder(downscale)
    images, c2ws, intrinsics, names = [], [], [], []
    for frame in meta["frames"]:
        # file_path points at the full-size "images/" folder; read the requested size instead.
        name = Path(frame["file_path"]).name
        path = folder / name
        if not path.exists():  # e.g. only 100 of poster's 226 frames are on Hugging Face
            continue
        images.append(_read_rgb(path))
        c2ws.append(frame["transform_matrix"])
        # nerfstudio allows per-frame intrinsics that override the global ones
        intrinsics.append([frame.get(k, meta.get(k)) for k in ("fl_x", "fl_y", "cx", "cy", "w", "h")])
        names.append(name)
    if not images:
        raise FileNotFoundError(f"no images from transforms.json found in {folder}")
    shapes = {img.shape for img in images}
    if len(shapes) != 1:
        raise ValueError(f"images in {folder} have different sizes: {sorted(shapes)}")

    images = torch.from_numpy(np.stack(images))  # (N, H, W, 3) uint8
    height, width = images.shape[1:3]

    # nerfstudio poses are OpenGL-style camera-to-world (camera looks down -z, y up).
    # Flip the camera's y and z axes to get OpenCV (looks down +z, y down), then invert.
    c2w = torch.tensor(c2ws, dtype=torch.float32)
    c2w[:, :3, 1:3] *= -1
    viewmats = torch.linalg.inv(c2w)

    # Intrinsics are stored for the full-size images: rescale them to the size we loaded.
    fx, fy, cx, cy, w, h = torch.tensor(intrinsics, dtype=torch.float32).unbind(-1)
    sx, sy = width / w, height / h
    Ks = torch.zeros(len(images), 3, 3)
    Ks[:, 0, 0], Ks[:, 1, 1] = fx * sx, fy * sy
    Ks[:, 0, 2], Ks[:, 1, 2] = cx * sx, cy * sy
    Ks[:, 2, 2] = 1.0

    points, colors = read_ply_points(scene_dir / meta["ply_file_path"])
    return Scene(images, viewmats, Ks, points, colors, names)


def _read_rgb(path: Path) -> np.ndarray:
    img = iio.imread(path)
    if img.ndim == 2:  # greyscale
        img = np.repeat(img[..., None], 3, axis=-1)
    return np.ascontiguousarray(img[..., :3])  # drop alpha


_PLY_TYPES = {
    "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
    "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
    "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8",
}


def read_ply_points(path: Path | str) -> tuple[Tensor, Tensor]:
    """Read x, y, z and (if present) red, green, blue from an ASCII or binary point-cloud PLY."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end = raw.index(b"\n", end) + 1
    header = raw[:end].decode("ascii").splitlines()

    fmt, count, props, in_vertex = None, 0, [], False
    for line in header:
        parts = line.split()
        if parts[:1] == ["format"]:
            fmt = parts[1]
        elif parts[:1] == ["element"]:
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                count = int(parts[2])
        elif parts[:1] == ["property"] and in_vertex:
            if parts[1] == "list":
                raise ValueError(f"{path}: list properties on vertices are not supported")
            props.append((parts[2], _PLY_TYPES[parts[1]]))

    if fmt == "ascii":
        table = np.loadtxt(raw[end:].decode("ascii").splitlines()[:count], dtype=np.float64, ndmin=2)
        cols = {name: table[:, i] for i, (name, _) in enumerate(props)}
    elif fmt in ("binary_little_endian", "binary_big_endian"):
        order = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([(name, order + t) for name, t in props])
        table = np.frombuffer(raw, dtype=dtype, count=count, offset=end)
        cols = {name: table[name].astype(np.float64) for name, _ in props}
    else:
        raise ValueError(f"{path}: unsupported PLY format {fmt!r}")

    points = torch.tensor(np.stack([cols["x"], cols["y"], cols["z"]], axis=-1), dtype=torch.float32)
    if all(c in cols for c in ("red", "green", "blue")):
        colors = torch.tensor(np.stack([cols["red"], cols["green"], cols["blue"]], axis=-1) / 255.0, dtype=torch.float32)
    else:
        colors = torch.full_like(points, 0.5)
    return points, colors
