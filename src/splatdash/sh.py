"""Spherical harmonics colours, degrees 0-3.

Same constants, basis order and signs as the reference 3DGS code and gsplat, so
coefficients trained on the CPU backend render identically on the CUDA backend.
"""

import torch
from torch import Tensor

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)

MAX_DEGREE = 3


def num_sh_bases(degree: int) -> int:
    """Number of coefficients per colour channel up to and including `degree`."""
    return (degree + 1) ** 2


def sh_basis(dirs: Tensor, degree: int) -> Tensor:
    """Evaluate the basis functions Y_k at unit directions: (..., 3) -> (..., (degree+1)**2)."""
    if not 0 <= degree <= MAX_DEGREE:
        raise ValueError(f"SH degree must be in [0, {MAX_DEGREE}], got {degree}")
    x, y, z = dirs.unbind(-1)
    feats = [torch.full_like(x, C0)]
    if degree >= 1:
        feats += [-C1 * y, C1 * z, -C1 * x]
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        feats += [
            C2[0] * x * y,
            C2[1] * y * z,
            C2[2] * (2 * zz - xx - yy),
            C2[3] * x * z,
            C2[4] * (xx - yy),
        ]
    if degree >= 3:
        feats += [
            C3[0] * y * (3 * xx - yy),
            C3[1] * x * y * z,
            C3[2] * y * (4 * zz - xx - yy),
            C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
            C3[4] * x * (4 * zz - xx - yy),
            C3[5] * z * (xx - yy),
            C3[6] * x * (xx - 3 * yy),
        ]
    return torch.stack(feats, dim=-1)


def eval_sh(degree: int, dirs: Tensor, coeffs: Tensor) -> Tensor:
    """Raw SH colour (before the +0.5 offset) using the first (degree+1)**2 coefficients.

    dirs: (..., 3) unit vectors, coeffs: (..., K, 3) with K >= (degree+1)**2 -> (..., 3).
    Using fewer coefficients than stored is how training activates degrees gradually.
    """
    k = num_sh_bases(degree)
    if coeffs.shape[-2] < k:
        raise ValueError(f"degree {degree} needs {k} coefficients, got {coeffs.shape[-2]}")
    basis = sh_basis(dirs, degree)  # (..., k)
    return (basis[..., None] * coeffs[..., :k, :]).sum(dim=-2)


def rgb_to_sh(rgb: Tensor) -> Tensor:
    """Degree-0 coefficient that gives a constant colour `rgb` from every direction."""
    return (rgb - 0.5) / C0


def sh_to_rgb(sh0: Tensor) -> Tensor:
    """Inverse of `rgb_to_sh`: the view-independent colour of a degree-0 coefficient."""
    return sh0 * C0 + 0.5
