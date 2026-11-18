"""Render Gaussians from cameras, on CUDA (gsplat kernels) or CPU (pure PyTorch).

Both backends take the same inputs and return the same `info` dict, so training code
and gsplat's densification strategy don't need to know which one ran.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn.functional as F
from gsplat_pytorch import project_gaussians, rasterize_gaussians
from torch import Tensor

from splatdash.model import GaussianModel
from splatdash.sh import eval_sh

Backend = Literal["auto", "gsplat", "torch"]


def render(
    model: GaussianModel,
    viewmats: Tensor,
    Ks: Tensor,
    width: int,
    height: int,
    sh_degree: int | None = None,
    background: Tensor | None = None,
    backend: Backend = "auto",
) -> tuple[Tensor, dict[str, Any]]:
    """Render `model` from C cameras.

    viewmats (C, 4, 4) world-to-camera (OpenCV: x right, y down, z forward),
    Ks (C, 3, 3) pinhole intrinsics. sh_degree defaults to the model's maximum and may be
    lower (training activates degrees one by one).

    Returns images (C, height, width, 3) and an info dict with at least
    means2d (C, N, 2, gradient used for densification), radii (C, N, 2), width, height,
    n_cameras and gaussian_ids (None: unpacked layout).
    """
    if sh_degree is None:
        sh_degree = model.sh_degree
    if background is None:
        background = torch.zeros(3, device=model.means.device)
    if backend == "auto":
        backend = "gsplat" if model.means.is_cuda else "torch"

    args = (model.means, model.quats, model.scales, model.opacities, model.sh, viewmats, Ks, width, height, sh_degree)
    if backend == "gsplat":
        return _render_gsplat(*args, background)
    if backend == "torch":
        return _render_torch(*args, background)
    raise ValueError(f"unknown backend {backend!r}")


def _render_gsplat(means, quats, scales, opacities, sh, viewmats, Ks, width, height, sh_degree, background):
    from gsplat import rasterization  # imported lazily: compiles CUDA kernels on first use

    images, _alphas, info = rasterization(
        means, quats, scales, opacities, sh, viewmats, Ks, width, height,
        sh_degree=sh_degree,
        backgrounds=background.expand(len(viewmats), 3),
        packed=False,
    )
    return images, info


def _render_torch(means, quats, scales, opacities, sh, viewmats, Ks, width, height, sh_degree, background, tile_size=16):
    n_cameras = len(viewmats)
    projected = []
    for c in range(n_cameras):
        K = Ks[c]
        xys, depths, radii, conics, _, _ = project_gaussians(
            means, scales, 1.0, quats, viewmats[c],
            float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), height, width,
        )
        projected.append((xys, depths, radii.to(means.dtype), conics))

    # Stack the 2D means into one tensor and rasterize from slices of it, so its .grad
    # (read by the densification strategy) collects the gradient of every camera.
    means2d = torch.stack([p[0] for p in projected])  # (C, N, 2)
    radii = torch.stack([p[2] for p in projected])  # (C, N)

    # The rasterizer needs a size that's a multiple of the tile size: render a canvas padded
    # on the right/bottom (pixel coordinates unchanged) and crop afterwards.
    pad_h = math.ceil(height / tile_size) * tile_size
    pad_w = math.ceil(width / tile_size) * tile_size

    images = []
    for c in range(n_cameras):
        xys, (_, depths, r, conics) = means2d[c], projected[c]
        # Keep Gaussians the projection accepted (radius 0 = behind the camera or degenerate;
        # gsplat_pytorch leaves those at pixel (0, 0), where they'd be painted) and that
        # overlap the image at all.
        keep = (
            (r > 0)
            & (xys[:, 0] + r > 0)
            & (xys[:, 0] - r < width)
            & (xys[:, 1] + r > 0)
            & (xys[:, 1] - r < height)
        )
        cam_center = -viewmats[c, :3, :3].T @ viewmats[c, :3, 3]  # c = -R^T t
        dirs = F.normalize(means[keep] - cam_center, dim=-1)  # camera -> Gaussian
        colors = (eval_sh(sh_degree, dirs, sh[keep]) + 0.5).clamp_min(0)
        image = rasterize_gaussians(
            xys[keep], depths[keep], r[keep], conics[keep], colors, opacities[keep],
            pad_h, pad_w, tile_size, background,
        )
        images.append(image[:height, :width])

    info = {
        "means2d": means2d,
        "radii": radii[..., None].expand(-1, -1, 2),  # gsplat reports x and y radii separately
        "width": width,
        "height": height,
        "n_cameras": n_cameras,
        "gaussian_ids": None,
    }
    return torch.stack(images), info
