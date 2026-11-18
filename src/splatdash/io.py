"""Saving and loading trained models: standard 3DGS .ply files and training checkpoints."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from splatdash.model import GaussianModel


def save_ply(path: Path | str, model: GaussianModel) -> None:
    """Write the standard 3DGS .ply layout that splat viewers (e.g. SuperSplat) read.

    Stores the raw parameters (log scales, opacity logits, SH coefficients); viewers apply
    exp / sigmoid / SH themselves.
    """
    p = model.raw_state()
    n = len(model)
    f_dc = p["sh0"].reshape(n, 3)
    # (N, K-1, 3) -> (N, 3*(K-1)), channel-major: all red coefficients, then green, then blue
    f_rest = p["shN"].transpose(1, 2).reshape(n, -1)
    quats = torch.nn.functional.normalize(p["quats"], dim=-1)
    data = torch.cat(
        [p["means"], torch.zeros(n, 3, device=p["means"].device), f_dc, f_rest, p["opacities"][:, None], p["scales"], quats],
        dim=1,
    )
    names = _ply_property_names(f_rest.shape[1])
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
        + "".join(f"property float {name}\n" for name in names)
        + "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.cpu().float().numpy().astype("<f4").tobytes())


def load_ply(path: Path | str) -> GaussianModel:
    """Read a .ply written by `save_ply` (or the reference 3DGS code) back into a model."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: expected a binary little-endian 3DGS .ply")
    names = [line.split()[-1] for line in header if line.startswith("property float")]
    n = next(int(line.split()[-1]) for line in header if line.startswith("element vertex"))
    table = np.frombuffer(raw, dtype="<f4", count=n * len(names), offset=end).reshape(n, len(names))

    def cols(*keys):
        return torch.from_numpy(table[:, [names.index(k) for k in keys]].copy())

    n_rest = sum(name.startswith("f_rest_") for name in names)
    sh_degree = math.isqrt(n_rest // 3 + 1) - 1
    f_rest = cols(*[f"f_rest_{i}" for i in range(n_rest)])
    params = {
        "means": cols("x", "y", "z"),
        "quats": cols("rot_0", "rot_1", "rot_2", "rot_3"),
        "scales": cols("scale_0", "scale_1", "scale_2"),
        "opacities": cols("opacity")[:, 0],
        "sh0": cols("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :],
        "shN": f_rest.reshape(n, 3, -1).transpose(1, 2).contiguous(),
    }
    return GaussianModel(params, sh_degree)


def _ply_property_names(n_rest: int) -> list[str]:
    return (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(n_rest)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )


def save_checkpoint(path: Path | str, model: GaussianModel, step: int, config: dict | None = None) -> None:
    torch.save(
        {"params": model.raw_state(), "sh_degree": model.sh_degree, "step": step, "config": config or {}},
        path,
    )


def load_checkpoint(path: Path | str, device: str | torch.device = "cpu") -> tuple[GaussianModel, dict]:
    """Returns the model and the rest of the checkpoint (step, config).

    The number of Gaussians changes during training, so the model is rebuilt from the
    saved tensors rather than loaded into a model of a fixed size.
    """
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GaussianModel(ckpt.pop("params"), ckpt["sh_degree"])
    return model, ckpt
