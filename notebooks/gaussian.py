import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import torch
    from gsplat_pytorch import project_gaussians, rasterize_gaussians

    return mo, project_gaussians, rasterize_gaussians, torch


@app.cell
def _(torch):
    device = "cpu"
    torch.set_default_device(device)
    mean = torch.tensor([[0., 0., 3.], [0.5, 0., 4.]])   # in front of the camera, at different depths
    quat = torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 1.]])
    color = torch.rand((2, 3))
    opacity = torch.ones((2,))
    scale = torch.rand((2, 3))
    view = torch.eye(4)
    fx, fy = 200.0, 200.0
    size = 240
    cx, cy = 240/2, 240/2  # principal point AKA center of camera
    return color, cx, cy, fx, fy, mean, opacity, quat, scale, size, view


@app.cell
def _(
    color,
    cx,
    cy,
    fx,
    fy,
    mean,
    opacity,
    project_gaussians,
    quat,
    rasterize_gaussians,
    scale,
    size,
    torch,
    view,
):
    xys, depths, radii, conics, _, _ = project_gaussians(
        mean, scale, 1.0, quat, view, fx, fy, cx, cy, size, size
    )
    rgb_image = rasterize_gaussians(
        xys, depths, radii, conics, color, opacity, size, size, 16, torch.zeros(3)
    )
    return (rgb_image,)


@app.cell
def _(mo, rgb_image):
    mo.image(rgb_image.clamp(0, 1).numpy())
    return


if __name__ == "__main__":
    app.run()
