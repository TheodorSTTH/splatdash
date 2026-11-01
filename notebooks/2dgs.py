import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import torch
    from torch import nn
    from gsplat_pytorch import project_gaussians, rasterize_gaussians, rasterize_gaussians_simple_loop

    return (torch,)


@app.cell
def _(torch):
    device = "cpu"
    torch.set_default_device(device)
    return


@app.cell
def _():
    image_size = 240
    return


@app.cell
def _(torch):
    number_of_splats_on_side = 5
    total_splats = number_of_splats_on_side**2
    coords = torch.linspace(0, 1, number_of_splats_on_side)
    ys, xs = torch.meshgrid(coords, coords, indexing="ij")
    means = torch.stack([xs, ys], dim=-1)
    means
    return (total_splats,)


@app.cell
def _(torch, total_splats):
    quat = torch.tensor([[[1., 0., 0.]]*total_splats])
    quat
    return


@app.cell
def _(torch, total_splats):
    color = torch.rand((total_splats, 2))
    opacity = torch.ones((total_splats,))
    scale = torch.rand((total_splats, 2))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
