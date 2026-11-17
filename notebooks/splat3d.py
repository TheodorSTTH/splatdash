"""3D Gaussian splatting renderer: SH colours -> projection -> rasterization.

On CPU this uses gsplat_pytorch (pure PyTorch: slow, but runs anywhere).
On CUDA it hands everything to the real gsplat kernels, which use the same
conventions (quats wxyz, OpenCV world-to-camera viewmats, SH + 0.5 then clamp).
"""

import math

import torch
import torch.nn.functional as F
from gsplat_pytorch import project_gaussians, rasterize_gaussians

# Spherical harmonics constants (graphdeco / gsplat convention, see learning-sh).
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
C3 = [
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
]


def sh_basis(dirs, degree):
    """dirs (N, 3) unit vectors -> (N, (degree+1)**2) SH features Y_k(d)."""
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


def sh_to_rgb(sh, dirs):
    """Per-Gaussian colour. sh (N, K, 3) coefficients, dirs (N, 3) -> rgb (N, 3)."""
    degree = math.isqrt(sh.shape[1]) - 1
    basis = sh_basis(dirs, degree)  # (N, K)
    return (torch.einsum("nk,nkc->nc", basis, sh) + 0.5).clamp_min(0)


def fly_camera(viewmat, forward=0.0, right=0.0, up=0.0, yaw_deg=0.0, pitch_deg=0.0):
    """Move and turn a camera in its own frame. Returns a new world-to-camera viewmat.

    Distances are in world units, along the camera's own axes (OpenCV: x right, y down,
    z forward). yaw > 0 turns right, pitch > 0 looks up.
    """
    c2w = torch.linalg.inv(viewmat)  # camera-to-world: columns are the camera axes + position
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    yaw = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])  # about camera y
    pitch = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])  # about camera x
    local = torch.eye(4)
    local[:3, :3] = yaw @ pitch
    local[:3, 3] = torch.tensor([right, -up, forward])  # y points down, so "up" is -y
    return torch.linalg.inv(c2w @ local)


def save_ply(path, means, quats, log_scales, opacity_logits, sh_dc, sh_rest):
    """Write the standard 3DGS .ply (graphdeco layout) that splat viewers such as SuperSplat read.

    Stores the raw parameters (log scales, opacity logits, SH coefficients); viewers apply
    exp / sigmoid / SH themselves.
    """
    n = len(means)
    f_dc = sh_dc.reshape(n, 3)
    # (N, K-1, 3) -> (N, 3*(K-1)) ordered channel-major: all red coeffs, then green, then blue
    f_rest = sh_rest.transpose(1, 2).reshape(n, -1)
    data = torch.cat(
        [means, torch.zeros(n, 3), f_dc, f_rest, opacity_logits[:, None], log_scales, F.normalize(quats, dim=-1)],
        dim=1,
    )
    names = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
        + "".join(f"property float {name}\n" for name in names)
        + "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(data.detach().cpu().float().numpy().astype("<f4").tobytes())


def render_3d(means, quats, scales, opacities, sh, viewmat, K, width, height, background=None, tile_size=16):
    """Render the Gaussians from one camera.

    means      (N, 3)     world positions
    quats      (N, 4)     rotations as quaternions (w, x, y, z); don't need to be normalised
    scales     (N, 3)     standard deviations along the Gaussian's own axes (NOT log)
    opacities  (N,)       in [0, 1]
    sh         (N, K, 3)  SH coefficients per colour channel, K = (degree+1)**2
    viewmat    (4, 4)     world-to-camera, OpenCV convention (like `viewmats[i]`)
    K          (3, 3)     intrinsics (like `Ks[i]`)
    returns    (height, width, 3)
    """
    if background is None:
        background = torch.zeros(3, device=means.device)

    if means.is_cuda:
        # Real gsplat does the SH evaluation, projection and rasterization in fused kernels.
        from gsplat import rasterization

        img, _, _ = rasterization(
            means, quats, scales, opacities, sh, viewmat[None], K[None], width, height,
            sh_degree=math.isqrt(sh.shape[1]) - 1, backgrounds=background[None],
        )
        return img[0]

    # 1. Colour of each Gaussian as seen from this camera (view-dependent via SH).
    cam_center = -viewmat[:3, :3].T @ viewmat[:3, 3]  # c = -R^T t
    dirs = F.normalize(means - cam_center, dim=-1)  # camera -> Gaussian
    colors = sh_to_rgb(sh, dirs)

    # 2. Project the 3D Gaussians to 2D ellipses on the image.
    xys, depths, radii, conics, _, _ = project_gaussians(
        means, scales, 1.0, quats, viewmat,
        float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), height, width,
    )

    # 3. Drop Gaussians the projection rejected (behind the camera / degenerate).
    #    gsplat_pytorch marks them with radius 0 but leaves them at pixel (0, 0), and
    #    the tiled rasterizer would then paint them, fully opaque, into the top-left tile.
    keep = radii > 0

    # 4. Sort front-to-back and alpha-composite, tile by tile.
    #    gsplat_pytorch's tiled rasterizer crashes unless the size is a multiple of tile_size,
    #    so render a canvas padded on the right/bottom (pixel coords unchanged) and crop.
    pad_h = math.ceil(height / tile_size) * tile_size
    pad_w = math.ceil(width / tile_size) * tile_size
    img = rasterize_gaussians(
        xys[keep], depths[keep], radii[keep], conics[keep], colors[keep], opacities[keep],
        pad_h, pad_w, tile_size, background,
    )
    return img[:height, :width]
