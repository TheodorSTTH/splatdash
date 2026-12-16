import pytest
import torch
from gsplat.strategy import DefaultStrategy

from splatdash.model import GaussianModel, knn_mean_distance
from splatdash.sh import sh_to_rgb


def grid_points(n=5, spacing=1.0):
    r = torch.arange(n, dtype=torch.float32) * spacing
    return torch.stack(torch.meshgrid(r, r, r, indexing="ij"), dim=-1).reshape(-1, 3)


def test_from_point_cloud():
    points = grid_points(spacing=0.5)
    colors = torch.rand(len(points), 3)
    model = GaussianModel.from_point_cloud(points, colors, sh_degree=2)

    assert len(model) == len(points)
    assert torch.equal(model.means, points)
    assert model.params["shN"].shape == (len(points), 8, 3) and model.params["shN"].abs().sum() == 0
    assert torch.allclose(sh_to_rgb(model.params["sh0"][:, 0]), colors, atol=1e-6)
    assert torch.allclose(model.opacities, torch.full((len(points),), 0.1))
    assert torch.allclose(model.quats, torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(len(points), 4))
    # every grid point has at least 3 neighbours at exactly the grid spacing
    assert torch.allclose(model.scales, torch.full((len(points), 3), 0.5))
    # the model must not alias the caller's tensors
    with torch.no_grad():
        model.params["means"] += 1
    assert torch.equal(points, grid_points(spacing=0.5))


def test_knn_mean_distance_chunking_agrees():
    points = torch.randn(300, 3)
    assert torch.allclose(knn_mean_distance(points, chunk=7), knn_mean_distance(points, chunk=1000))
    with pytest.raises(ValueError):
        knn_mean_distance(points[:3], k=3)


def test_parameters_follow_gsplat_strategy_convention():
    model = GaussianModel.from_point_cloud(torch.randn(10, 3), torch.rand(10, 3))
    optimizers = {name: torch.optim.Adam([p]) for name, p in model.params.items()}
    DefaultStrategy().check_sanity(model.params, optimizers)  # raises if names/layout are wrong


def test_rejects_inconsistent_sh():
    model = GaussianModel.from_point_cloud(torch.randn(10, 3), torch.rand(10, 3), sh_degree=1)
    with pytest.raises(ValueError):
        GaussianModel(model.raw_state(), sh_degree=3)


def test_drop_nonfinite_removes_broken_gaussians():
    from splatdash.model import drop_nonfinite

    model = GaussianModel.from_point_cloud(torch.randn(5, 3), torch.rand(5, 3), sh_degree=0)
    with torch.no_grad():
        model.params["means"][1, 0] = float("nan")
        model.params["scales"][3, 2] = float("inf")
    clean = drop_nonfinite(model)
    assert len(clean) == 3
    assert torch.equal(clean.means, model.means[[0, 2, 4]])
