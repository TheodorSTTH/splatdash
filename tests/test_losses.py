import pytest
import torch

from splatdash.losses import psnr, splat_loss, ssim


def test_identical_images():
    img = torch.rand(2, 20, 24, 3)
    assert ssim(img, img).item() == pytest.approx(1.0, abs=1e-5)
    assert splat_loss(img, img).item() == pytest.approx(0.0, abs=1e-5)


def test_ssim_of_constant_images_matches_formula():
    # No variance, so SSIM reduces to its luminance term (2ab + c1) / (a² + b² + c1).
    a, b, c1 = 0.3, 0.6, 0.01**2
    x, y = torch.full((1, 16, 16, 3), a), torch.full((1, 16, 16, 3), b)
    assert ssim(x, y).item() == pytest.approx((2 * a * b + c1) / (a * a + b * b + c1), rel=1e-5)


def test_noise_lowers_ssim():
    img = torch.rand(1, 32, 32, 3, generator=torch.Generator().manual_seed(0))
    noisy = (img + 0.2 * torch.randn(img.shape, generator=torch.Generator().manual_seed(1))).clamp(0, 1)
    assert ssim(img, noisy) < 0.9
    assert ssim(img, noisy) == pytest.approx(ssim(noisy, img).item())  # symmetric


def test_psnr():
    x = torch.zeros(1, 4, 4, 3)
    assert psnr(x + 0.1, x).item() == pytest.approx(20.0, rel=1e-5)  # mse 0.01 -> 20 dB
