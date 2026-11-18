"""Helpers for learning-sh.py / learning-sh-solutions.py.

Plotting, answer checking, cameras and rendering. None of this is part of the
exercises, so there is no need to read it (but feel free to).
"""

import math

import marimo as mo
import numpy as np
import plotly.graph_objects as go
import torch
from gsplat_pytorch import project_gaussians, rasterize_gaussians_vectorized

# ---------------------------------------------------------------------------
# Degree-3 spherical harmonics (graphdeco convention). Given, because typing
# seven cubic polynomials teaches nothing new after you have done degree 2.
# ---------------------------------------------------------------------------
C3 = [
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
]


def sh_deg3_terms(x, y, z):
    """The 7 degree-3 basis functions (k = 9..15) as a list of tensors."""
    xx, yy, zz = x * x, y * y, z * z
    return [
        C3[0] * y * (3 * xx - yy),
        C3[1] * x * y * z,
        C3[2] * y * (4 * zz - xx - yy),
        C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
        C3[4] * x * (4 * zz - xx - yy),
        C3[5] * z * (xx - yy),
        C3[6] * x * (xx - 3 * yy),
    ]


SH_LABELS = [
    "k=0 · ℓ=0 · C0",
    "k=1 · ℓ=1 · −C1·y",
    "k=2 · ℓ=1 · C1·z",
    "k=3 · ℓ=1 · −C1·x",
    "k=4 · ℓ=2 · C2[0]·xy",
    "k=5 · ℓ=2 · C2[1]·yz",
    "k=6 · ℓ=2 · C2[2]·(2z²−x²−y²)",
    "k=7 · ℓ=2 · C2[3]·xz",
    "k=8 · ℓ=2 · C2[4]·(x²−y²)",
    "k=9 · ℓ=3 · C3[0]·y(3x²−y²)",
    "k=10 · ℓ=3 · C3[1]·xyz",
    "k=11 · ℓ=3 · C3[2]·y(4z²−x²−y²)",
    "k=12 · ℓ=3 · C3[3]·z(2z²−3x²−3y²)",
    "k=13 · ℓ=3 · C3[4]·x(4z²−x²−y²)",
    "k=14 · ℓ=3 · C3[5]·z(x²−y²)",
    "k=15 · ℓ=3 · C3[6]·x(x²−3y²)",
]


# ---------------------------------------------------------------------------
# Checking answers
# ---------------------------------------------------------------------------
def check(test, name):
    """Run `test()` and show a coloured box with the result."""
    try:
        test()
    except NotImplementedError:
        return mo.callout(mo.md(f"**{name}**: not done yet"), kind="neutral")
    except AssertionError as e:
        return mo.callout(mo.md(f"**{name}**: ❌ {e}"), kind="danger")
    except Exception as e:  # noqa: BLE001 - show any crash to the learner
        return mo.callout(
            mo.md(f"**{name}**: ❌ crashed with `{type(e).__name__}: {e}`"),
            kind="danger",
        )
    return mo.callout(mo.md(f"**{name}**: ✅ passed"), kind="success")


def ready(fn, *args, **kwargs):
    """True if fn(*args) runs without raising (used to unlock the 🎛️ cells)."""
    try:
        fn(*args, **kwargs)
    except Exception:  # noqa: BLE001
        return False
    return True


def locked(task):
    return mo.callout(mo.md(f"🔒 Finish **{task}** to unlock this cell."), kind="warn")


# ---------------------------------------------------------------------------
# Plotting on the sphere
# ---------------------------------------------------------------------------
def _sphere_grid(res):
    theta = torch.linspace(0, math.pi, res)
    phi = torch.linspace(0, 2 * math.pi, 2 * res)
    t, p = torch.meshgrid(theta, phi, indexing="ij")
    return torch.stack([t.sin() * p.cos(), t.sin() * p.sin(), t.cos()], dim=-1)


def _axis_traces(length=1.6):
    traces = []
    for i, name in enumerate("xyz"):
        end = [0.0, 0.0, 0.0]
        end[i] = length
        traces.append(
            go.Scatter3d(
                x=[0, end[0]],
                y=[0, end[1]],
                z=[0, end[2]],
                mode="lines+text",
                text=["", f"+{name}"],
                line=dict(color="gray", width=4),
                textfont=dict(color="gray", size=14),
                hoverinfo="skip",
            )
        )
    return traces


def _marker_traces(markers):
    """markers: list of (xyz, label, colour)."""
    traces = []
    for pos, label, colour in markers or []:
        p = torch.as_tensor(pos, dtype=torch.float32).tolist()
        traces.append(
            go.Scatter3d(
                x=[p[0]],
                y=[p[1]],
                z=[p[2]],
                mode="markers+text",
                text=[label],
                textposition="top center",
                marker=dict(size=7, color=colour, line=dict(color="black", width=2)),
                textfont=dict(size=13),
            )
        )
    return traces


def _line_traces(lines):
    """lines: list of (start_xyz, end_xyz, colour)."""
    traces = []
    for a, b, colour in lines or []:
        a = torch.as_tensor(a, dtype=torch.float32).tolist()
        b = torch.as_tensor(b, dtype=torch.float32).tolist()
        traces.append(
            go.Scatter3d(
                x=[a[0], b[0]],
                y=[a[1], b[1]],
                z=[a[2], b[2]],
                mode="lines",
                line=dict(color=colour, width=5, dash="dash"),
                hoverinfo="skip",
            )
        )
    return traces


def _finish(fig, title, size, extent=1.8):
    axis = dict(range=[-extent, extent], visible=False)
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=14)),
        width=size,
        height=size,
        margin=dict(l=0, r=0, t=36, b=0),
        showlegend=False,
        scene=dict(
            xaxis=axis,
            yaxis=axis,
            zaxis=axis,
            aspectmode="cube",
            camera=dict(eye=dict(x=1.3, y=1.0, z=0.8)),
        ),
    )
    return fig


@torch.no_grad()
def plot_sphere_scalar(fn, title="", lobes=False, vrange=None, markers=None, size=380, res=48):
    """Colour the sphere by fn(dirs) -> (N,). Red = positive, blue = negative.

    lobes=True draws the classic SH picture: radius = |value|.
    vrange=(lo, hi) fixes the colour scale (use it to compare two plots).
    """
    dirs = _sphere_grid(res)
    v = fn(dirs.reshape(-1, 3)).reshape(dirs.shape[:2]).float()
    pts = dirs * (v.abs() / v.abs().max().clamp_min(1e-9))[..., None] if lobes else dirs
    if vrange is None:
        lim = float(v.abs().max().clamp_min(1e-6))
        vrange = (-lim, lim)
    fig = go.Figure(
        [
            go.Surface(
                x=pts[..., 0].numpy(),
                y=pts[..., 1].numpy(),
                z=pts[..., 2].numpy(),
                surfacecolor=v.numpy(),
                colorscale="RdBu_r",
                cmin=vrange[0],
                cmax=vrange[1],
                colorbar=dict(len=0.6, thickness=12),
            ),
            *_axis_traces(),
            *_marker_traces(markers),
        ]
    )
    return _finish(fig, title, size)


@torch.no_grad()
def plot_sphere_rgb(fn, title="", markers=None, lines=None, size=380, res=40):
    """Paint the sphere with fn(dirs) -> (N, 3) RGB (values are clamped to [0, 1])."""
    dirs = _sphere_grid(res)
    rows, cols = dirs.shape[:2]
    rgb = fn(dirs.reshape(-1, 3)).clamp(0, 1).numpy()
    colours = [f"rgb({r * 255:.0f},{g * 255:.0f},{b * 255:.0f})" for r, g, b in rgb]
    idx = np.arange(rows * cols).reshape(rows, cols)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    i, j, k = np.concatenate([a, b]), np.concatenate([b, d]), np.concatenate([c, c])
    p = dirs.reshape(-1, 3).numpy()
    fig = go.Figure(
        [
            go.Mesh3d(
                x=p[:, 0], y=p[:, 1], z=p[:, 2], i=i, j=j, k=k,
                vertexcolor=colours, flatshading=False, hoverinfo="skip",
            ),
            *_axis_traces(),
            *_line_traces(lines),
            *_marker_traces(markers),
        ]
    )
    return _finish(fig, title, size, extent=2.0)


def plot_points(dirs, title="", size=380):
    """Scatter (N, 3) points (e.g. directions)."""
    p = dirs.numpy()
    fig = go.Figure(
        [
            go.Scatter3d(
                x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers",
                marker=dict(size=2, color=p[:, 2], colorscale="Viridis"),
            ),
            *_axis_traces(),
        ]
    )
    return _finish(fig, title, size)


# ---------------------------------------------------------------------------
# Cameras (OpenCV convention, like gsplat: x right, y down, z forward)
# ---------------------------------------------------------------------------
def orbit_position(azimuth_deg, elevation_deg, radius=4.0):
    """A point on a sphere of `radius` around the origin. Azimuth 0 = +x, elevation 90 = +z."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return torch.tensor(
        [radius * math.cos(el) * math.cos(az), radius * math.cos(el) * math.sin(az), radius * math.sin(el)]
    )


def look_at(cam_pos, target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)):
    """World-to-camera 4x4 viewmat for a camera at cam_pos looking at target (world up = +z)."""
    cam_pos = torch.as_tensor(cam_pos, dtype=torch.float32)
    target = torch.as_tensor(target, dtype=torch.float32)
    up = torch.as_tensor(up, dtype=torch.float32)
    forward = torch.nn.functional.normalize(target - cam_pos, dim=0)  # camera +z
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, up), dim=0)  # camera +x
    down = torch.linalg.cross(forward, right)  # camera +y
    R = torch.stack([right, down, forward])  # rows = camera axes in world coords
    viewmat = torch.eye(4)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = -R @ cam_pos
    return viewmat


# ---------------------------------------------------------------------------
# Rendering one Gaussian at the origin with gsplat_pytorch
# ---------------------------------------------------------------------------
@torch.no_grad()
def render_gaussian(rgb, viewmat, size=128, scales=(1.0, 0.35, 0.35), background=(0.12, 0.12, 0.12)):
    """Render a single Gaussian at the origin (stretched along x) with colour `rgb`."""
    f = 0.9 * size
    xys, depths, radii, conics, _, _ = project_gaussians(
        torch.zeros(1, 3),
        torch.tensor([scales]),
        1.0,
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        viewmat,
        f, f, size / 2, size / 2, size, size,
    )
    img = rasterize_gaussians_vectorized(
        xys, depths, radii, conics,
        torch.as_tensor(rgb, dtype=torch.float32).reshape(1, 3).clamp(0, 1),
        torch.ones(1),
        size, size, 16,
        torch.tensor(background),
    )
    return img.clamp(0, 1).numpy()
