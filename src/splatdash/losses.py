"""Image losses and metrics. All images are (N, H, W, 3) in [0, 1]."""

import torch
import torch.nn.functional as F
from torch import Tensor


def _gaussian_kernel(size: int, sigma: float, device, dtype) -> Tensor:
    x = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    return g / g.sum()


def ssim(pred: Tensor, target: Tensor, window_size: int = 11, sigma: float = 1.5) -> Tensor:
    """Mean structural similarity (1 = identical), Gaussian window, no padding."""
    x, y = pred.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2)  # (N, C, H, W)
    channels = x.shape[1]
    g = _gaussian_kernel(window_size, sigma, x.device, x.dtype)

    def blur(img):  # separable Gaussian filter, one channel at a time
        img = F.conv2d(img, g.view(1, 1, 1, -1).expand(channels, 1, 1, -1), groups=channels)
        return F.conv2d(img, g.view(1, 1, -1, 1).expand(channels, 1, -1, 1), groups=channels)

    c1, c2 = 0.01**2, 0.03**2  # stabilisers for a data range of 1
    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x**2
    var_y = blur(y * y) - mu_y**2
    cov = blur(x * y) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2))
    return ssim_map.mean()


def splat_loss(pred: Tensor, target: Tensor, ssim_lambda: float = 0.2) -> Tensor:
    """The 3DGS training loss: (1 - λ)·L1 + λ·(1 - SSIM)."""
    l1 = (pred - target).abs().mean()
    return (1 - ssim_lambda) * l1 + ssim_lambda * (1 - ssim(pred, target))


def psnr(pred: Tensor, target: Tensor) -> Tensor:
    """Peak signal-to-noise ratio in dB (higher is better)."""
    mse = ((pred - target) ** 2).mean()
    return -10 * torch.log10(mse)
