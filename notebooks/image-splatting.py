import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import torch
    from torch import nn
    import torchvision
    from gsplat_pytorch import project_gaussians, rasterize_gaussians, rasterize_gaussians_simple_loop

    return mo, nn, torch, torchvision


@app.cell
def _(torch):
    device = "cpu"
    torch.set_default_device(device)
    return (device,)


@app.cell
def _():
    image_size = 256
    return (image_size,)


@app.cell
def _(image_size, torch):
    number_of_splats_on_side = 10
    total_splats = number_of_splats_on_side**2
    coords = torch.linspace(0, 1, number_of_splats_on_side)
    ys, xs = torch.meshgrid(coords, coords, indexing="ij")
    means = torch.stack([xs, ys], dim=-1)*image_size
    means = means.reshape(-1, 2)
    means.shape
    return means, number_of_splats_on_side, total_splats


@app.cell
def _(torch, total_splats):
    theta = torch.zeros(total_splats)
    theta.shape
    return (theta,)


@app.cell
def _(image_size, number_of_splats_on_side, torch, total_splats):
    colors = torch.randn((total_splats, 3))
    opacities = torch.ones((total_splats,))
    scales = torch.rand((total_splats, 2))*(1/2)*image_size/number_of_splats_on_side
    return colors, opacities, scales


@app.cell
def _(colors, means, opacities, scales, theta, torch):
    torch.flatten(means).__len__() + torch.flatten(colors).__len__() + torch.flatten(opacities).__len__() + torch.flatten(scales).__len__() + torch.flatten(theta).__len__()
    return


@app.cell
def _(torch):
    ### AI GENERATED

    from gsplat_pytorch import rasterize_gaussians_vectorized

    def render_2d(xy, log_scale, theta, color, opacity, H, W, background):
        # covariance = R S S^T R^T, built from a rotation angle and two axis lengths
        c, s = torch.cos(theta), torch.sin(theta)
        R = torch.stack([c, -s, s, c], dim=-1).reshape(-1, 2, 2)
        M = R @ torch.diag_embed(torch.exp(log_scale))
        inv = torch.linalg.inv(M @ M.mT)
        conics = torch.stack([inv[:, 0, 0], inv[:, 0, 1], inv[:, 1, 1]], dim=-1)

        depths = torch.zeros(len(xy))                 # no depth in 2D; draw order doesn't matter much
        radii = 3 * torch.exp(log_scale).amax(-1)     # 3 sigma, only used by the tiled version
        return rasterize_gaussians_vectorized(
            xy, depths, radii, conics,
            torch.sigmoid(color), torch.sigmoid(opacity), H, W, 16, background,
        )


    return (render_2d,)


@app.cell
def _(nn, torchvision):
    pool = nn.MaxPool2d(4)
    image = torchvision.io.read_image("./image.png")[:3]
    image = pool(image)
    image.shape
    return


@app.cell
def _(
    colors,
    image_size,
    means,
    mo,
    opacities,
    render_2d,
    scales,
    theta,
    torch,
):
    img_2ds = render_2d(means, torch.log(scales), theta, colors, opacities, image_size, image_size, torch.zeros(3))
    mo.image(img_2ds)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We try the 2d image fitter
    """)
    return


@app.cell
def _(device, torch):
    from image_fitter import Model
    model = Model().to(device)
    model.load_state_dict(torch.load("../notebooks/model.pth", weights_only=True))
    return (model,)


@app.cell
def _(mo, model):
    img_splatted = model()
    mo.image(img_splatted.detach().numpy())
    # img_splatted
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
