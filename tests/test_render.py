import math

import pytest
import torch
from conftest import intrinsics, look_at

from splatdash.model import GaussianModel
from splatdash.render import render
from splatdash.sh import C1, rgb_to_sh


def single_gaussian(position, rgb=(1.0, 0.0, 0.0), scale=0.05, opacity=0.99, sh_degree=0) -> GaussianModel:
    model = GaussianModel.from_point_cloud(
        torch.tensor([position, [0, 0, 100], [0, 100, 0], [100, 0, 0]], dtype=torch.float32),
        torch.tensor([rgb] * 4),
        sh_degree=sh_degree,
    )
    with torch.no_grad():  # keep only the first Gaussian visible
        model.params["scales"].fill_(math.log(scale))
        model.params["opacities"].copy_(torch.logit(torch.tensor([opacity, 1e-4, 1e-4, 1e-4])))
    return model


def test_gaussian_lands_on_projected_pixel():
    # Identity camera: x right, y down, z forward. (0.5, -0.25, 4) projects to
    # u = f·x/z + cx = 100·0.125 + 40 = 52.5, v = 100·(-0.0625) + 30 = 23.75
    model = single_gaussian((0.5, -0.25, 4.0))
    image, _ = render(model, torch.eye(4)[None], intrinsics(100.0, 80, 60)[None], 80, 60)
    brightness = image[0].sum(-1)
    v, u = divmod(int(brightness.argmax()), 80)
    assert abs(u - 52.5) <= 1 and abs(v - 23.75) <= 1
    assert torch.allclose(image[0, v, u], torch.tensor([1.0, 0.0, 0.0]), atol=0.1)


def test_odd_image_size():
    model = single_gaussian((0.0, 0.0, 4.0))
    image, _ = render(model, torch.eye(4)[None], intrinsics(50.0, 37, 23)[None], 37, 23)
    assert image.shape == (1, 23, 37, 3)


def test_gaussian_behind_camera_is_not_drawn():
    # Regression: gsplat_pytorch leaves culled Gaussians at pixel (0, 0) with radius 0,
    # which the tiled rasterizer used to paint fully opaque into the top-left tile.
    model = single_gaussian((0.0, 0.0, -4.0), scale=0.5)
    image, _ = render(model, torch.eye(4)[None], intrinsics(50.0, 40, 40)[None], 40, 40)
    assert image.abs().max() < 0.01  # the bug painted ~1.0; the tiny rest is the 1e-4-opacity helpers


def test_view_dependent_colour():
    # Degree-1 coefficient on Y_3 = -C1·x: red when looked at along -x (camera on the +x side),
    # blue along +x (camera on the -x side).
    model = single_gaussian((0.0, 0.0, 0.0), rgb=(0.5, 0.5, 0.5), scale=0.3, sh_degree=1)
    with torch.no_grad():
        model.params["shN"][:, 2] = torch.tensor([0.5 / C1, 0.0, -0.5 / C1])
    viewmats = torch.stack([look_at((4.0, 0.0, 0.0)), look_at((-4.0, 0.0, 0.0))])
    Ks = intrinsics(40.0, 32, 32).expand(2, 3, 3)
    images, _ = render(model, viewmats, Ks, 32, 32)
    from_plus_x, from_minus_x = images[:, 16, 16]
    assert from_plus_x[0] > 0.9 and from_plus_x[2] < 0.1
    assert from_minus_x[2] > 0.9 and from_minus_x[0] < 0.1
    # with SH degree 0 forced, both sides see the same grey
    grey, _ = render(model, viewmats, Ks, 32, 32, sh_degree=0)
    assert torch.allclose(grey[0, 16, 16], grey[1, 16, 16])


def test_gradients_and_densification_info(synthetic):
    scene, _ = synthetic
    model = GaussianModel.from_point_cloud(scene.points, scene.colors, sh_degree=1)
    images, info = render(model, scene.viewmats[:2], scene.Ks[:2], scene.width, scene.height)

    n = len(model)
    assert images.shape == (2, scene.height, scene.width, 3)
    assert info["means2d"].shape == (2, n, 2) and info["radii"].shape == (2, n, 2)
    assert (info["width"], info["height"], info["n_cameras"]) == (scene.width, scene.height, 2)
    assert "gaussian_ids" in info

    info["means2d"].retain_grad()  # what gsplat's strategy does before backward
    (images - scene.images[:2] / 255).abs().mean().backward()
    assert info["means2d"].grad is not None and info["means2d"].grad.abs().sum() > 0
    for name, p in model.params.items():
        if name != "shN":  # degree-1 coefficients start at 0 but still get gradients
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.params["shN"].grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_backend_matches_cpu(synthetic):
    scene, truth = synthetic
    cpu, _ = render(truth, scene.viewmats, scene.Ks, scene.width, scene.height, backend="torch")
    gpu_model = truth.to("cuda")
    gpu, _ = render(gpu_model, scene.viewmats.cuda(), scene.Ks.cuda(), scene.width, scene.height, backend="gsplat")
    assert (gpu.cpu() - cpu).abs().mean() < 0.02
