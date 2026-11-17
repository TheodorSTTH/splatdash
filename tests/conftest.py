"""Shared helpers: OpenCV look-at cameras and a tiny synthetic scene (no downloads needed)."""

import math

import pytest
import torch

from splatdash.data import Scene
from splatdash.model import GaussianModel
from splatdash.render import render


def look_at(cam_pos, target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)) -> torch.Tensor:
    """World-to-camera viewmat (OpenCV: x right, y down, z forward) for a camera looking at target."""
    cam_pos, target, up = (torch.as_tensor(v, dtype=torch.float32) for v in (cam_pos, target, up))
    forward = torch.nn.functional.normalize(target - cam_pos, dim=0)
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, up), dim=0)
    down = torch.linalg.cross(forward, right)
    R = torch.stack([right, down, forward])
    viewmat = torch.eye(4)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = -R @ cam_pos
    return viewmat


def intrinsics(f: float, width: int, height: int) -> torch.Tensor:
    return torch.tensor([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])


def make_synthetic_scene(n_cameras=9, width=32, height=24, n_gaussians=30, seed=0) -> tuple[Scene, GaussianModel]:
    """Opaque coloured blobs seen from a ring of cameras. Returns the scene (photos rendered from
    the ground truth, init points = noisy truth with grey colours) and the ground-truth model."""
    g = torch.Generator().manual_seed(seed)
    means = (torch.rand(n_gaussians, 3, generator=g) - 0.5) * 1.5
    truth = GaussianModel.from_point_cloud(means, torch.rand(n_gaussians, 3, generator=g), sh_degree=0)
    with torch.no_grad():
        truth.params["scales"].fill_(math.log(0.15))
        truth.params["opacities"].fill_(math.log(0.9 / 0.1))  # logit(0.9)

    angles = torch.arange(n_cameras) * 2 * math.pi / n_cameras
    positions = torch.stack([4 * angles.cos(), 4 * angles.sin(), torch.full_like(angles, 1.5)], dim=-1)
    viewmats = torch.stack([look_at(p) for p in positions])
    Ks = intrinsics(30.0, width, height).expand(n_cameras, 3, 3).clone()
    with torch.no_grad():
        images, _ = render(truth, viewmats, Ks, width, height)
    images = (images.clamp(0, 1) * 255).round().to(torch.uint8)

    points = means + 0.05 * torch.randn(n_gaussians, 3, generator=g)
    scene = Scene(images, viewmats, Ks, points, torch.full((n_gaussians, 3), 0.5), [f"{i:03d}.png" for i in range(n_cameras)])
    return scene, truth


@pytest.fixture(scope="session")
def synthetic():
    return make_synthetic_scene()
