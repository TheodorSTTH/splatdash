import math

import pytest
import torch
from gsplat.cuda._torch_impl import _spherical_harmonics

from splatdash.sh import eval_sh, num_sh_bases, rgb_to_sh, sh_basis, sh_to_rgb


def random_dirs(n, seed=0):
    return torch.nn.functional.normalize(torch.randn(n, 3, generator=torch.Generator().manual_seed(seed)), dim=-1)


def test_num_sh_bases():
    assert [num_sh_bases(d) for d in range(4)] == [1, 4, 9, 16]


def test_basis_is_orthonormal():
    # 4π · average of Y_i Y_j over the sphere ≈ the integral, which is 1 if i == j else 0
    dirs = random_dirs(400_000)
    Phi = sh_basis(dirs, 3)
    gram = 4 * math.pi * Phi.T @ Phi / len(dirs)
    assert torch.allclose(gram, torch.eye(16), atol=0.03)


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_matches_gsplat(degree):
    # Same convention as gsplat's CUDA kernels => a model renders the same on both backends.
    dirs = random_dirs(500, seed=degree)
    coeffs = torch.randn(500, 16, 3, generator=torch.Generator().manual_seed(10 + degree))
    assert torch.allclose(eval_sh(degree, dirs, coeffs), _spherical_harmonics(degree, dirs, coeffs), atol=1e-5)


def test_inactive_degrees_are_ignored():
    dirs = random_dirs(10)
    coeffs = torch.randn(10, 16, 3)
    changed = coeffs.clone()
    changed[:, 4:] += 100.0  # degrees 2-3
    assert torch.allclose(eval_sh(1, dirs, coeffs), eval_sh(1, dirs, changed))


def test_rgb_round_trip_and_constant_colour():
    rgb = torch.tensor([[0.2, 0.7, 1.0]])
    assert torch.allclose(sh_to_rgb(rgb_to_sh(rgb)), rgb)
    coeffs = torch.zeros(1, 16, 3)
    coeffs[:, 0] = rgb_to_sh(rgb)
    for d in random_dirs(5):
        assert torch.allclose(eval_sh(3, d[None], coeffs) + 0.5, rgb, atol=1e-6)


def test_bad_degree_raises():
    with pytest.raises(ValueError):
        sh_basis(random_dirs(2), 4)
    with pytest.raises(ValueError):
        eval_sh(2, random_dirs(2), torch.zeros(2, 4, 3))
