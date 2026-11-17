import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Static scene 3DGS
    In this notebook we will be using 3DGS on a set of images of a scene in order to create a 3d reconstruction from it. We will use an initial point cloud
    """)
    return


@app.cell
def _():
    import json
    import time

    import imageio.v3 as iio
    import marimo as mo
    import numpy as np
    import torch
    from torch import nn
    from huggingface_hub import snapshot_download

    from splat3d import C0, fly_camera, render_3d, save_ply  # notebooks/splat3d.py
    from ssim import ssim  # notebooks/ssim.py (vendored pytorch_msssim)

    return (
        C0,
        fly_camera,
        iio,
        json,
        mo,
        nn,
        np,
        render_3d,
        save_ply,
        snapshot_download,
        ssim,
        time,
        torch,
    )


@app.cell
def _(mo, snapshot_download):
    # Resolve relative to this notebook, not the kernel's cwd
    data_root = mo.notebook_dir() / "data"
    snapshot_download(
        repo_id="nerfstudioteam/datasets",
        repo_type="dataset",
        allow_patterns=[
            "poster/images_8/*",
            "poster/transforms.json",
            "poster/sparse_pc.ply",
        ],
        local_dir=data_root,
    )
    scene_dir = data_root / "poster"
    return (scene_dir,)


@app.cell
def _(iio, json, np, scene_dir, torch):
    def load_nerfstudio_scene(scene_dir, image_folder="images_8"):
        meta = json.loads((scene_dir / "transforms.json").read_text())

        images, c2ws = [], []
        for frame in meta["frames"]:
            # transforms.json points at full-res "./images/", swap in the downscaled folder.
            # Only 100 of the 226 frames exist in images_8 on HF, so skip missing ones.
            path = scene_dir / image_folder / frame["file_path"].split("/")[-1]
            if not path.exists():
                continue
            images.append(iio.imread(path)[..., :3])
            c2ws.append(frame["transform_matrix"])

        images = torch.from_numpy(np.stack(images)).float() / 255.0  # (N, H, W, 3)
        c2w = torch.tensor(c2ws, dtype=torch.float32)  # (N, 4, 4)

        # nerfstudio poses are OpenGL-style (camera looks down -z, y up).
        # gsplat expects OpenCV (looks down +z, y down) world-to-camera matrices.
        c2w[:, :3, 1:3] *= -1
        viewmats = torch.linalg.inv(c2w)

        # Intrinsics are given for full resolution, so rescale to the image size we loaded.
        H, W = images.shape[1:3]
        sx, sy = W / meta["w"], H / meta["h"]
        K = torch.tensor(
            [
                [meta["fl_x"] * sx, 0.0, meta["cx"] * sx],
                [0.0, meta["fl_y"] * sy, meta["cy"] * sy],
                [0.0, 0.0, 1.0],
            ]
        )
        Ks = K.expand(len(images), 3, 3).clone()

        # sparse_pc.ply is ASCII: x y z r g b, already in the same world frame as the poses
        ply_lines = (scene_dir / meta["ply_file_path"]).read_text().splitlines()
        header_end = ply_lines.index("end_header")
        pc = np.loadtxt(ply_lines[header_end + 1 :], dtype=np.float32)
        points = torch.from_numpy(pc[:, :3])  # (P, 3)
        colors = torch.from_numpy(pc[:, 3:6]) / 255.0  # (P, 3)

        return images, viewmats, Ks, points, colors

    images, viewmats, Ks, points, colors = load_nerfstudio_scene(scene_dir)
    {
        "images": tuple(images.shape), # The images 240 high, 135 wide with 3 channels and 100 images
        "viewmats": tuple(viewmats.shape), # world-to-camera matrix, turning [X, Y, Z, 1] from real world pos into a pixel position
        "Ks": tuple(Ks.shape), # The camera intrinsic matrix for each picture (ie. focal length & principal point)
        "points": tuple(points.shape), # The position of the points
        "colors": tuple(colors.shape), # The colors of the points
    }
    return Ks, colors, images, points, viewmats


@app.cell
def _(images, mo):
    mo.image(images[0].numpy(), caption="frame 0", width=200)
    return


@app.cell
def _(images):
    h, w = images[0].shape[:2]
    print(h, w)
    return h, w


@app.cell
def _(ssim, torch):
    def loss_fn(pred, target, lam=0.2):
        """3DGS loss from the paper: (1-λ)·L1 + λ·(1-SSIM).

        pred, target: (N, H, W, 3) in [0, 1].
        """
        l1 = torch.abs(pred - target).mean()
        # ssim.py wants channels first (N, C, H, W), and data_range=1.0 because
        # our pixels are in [0, 1] (its default of 255 makes every pair look ~identical).
        ssim_val = ssim(
            pred.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2), data_range=1.0
        )
        # SSIM is a similarity (1 = identical); turn it into something to minimise.
        return (1 - lam) * l1 + lam * (1 - ssim_val)

    return (loss_fn,)


@app.cell
def _(points):
    print(points.size())
    return


@app.cell
def _(C0, nn, render_3d, torch):
    def knn_distance(points, k=3, chunk=2048):
        """Mean distance from each point to its k nearest neighbours (chunked to save memory)."""
        out = []
        for i in range(0, len(points), chunk):
            d = torch.cdist(points[i : i + chunk], points)  # (chunk, P)
            # k+1 smallest because the closest "neighbour" is the point itself (distance 0)
            out.append(d.topk(k + 1, largest=False).values[:, 1:].mean(-1))
        return torch.cat(out)

    class GsModel(nn.Module):
        def __init__(self, points, colors, width, height, sh_degree=2):
            super().__init__()
            n = len(points)  # one Gaussian per point in sparse_pc.ply
            self.width, self.height = width, height
            self.sh_degree = sh_degree  # L
            num_sh = (sh_degree + 1) ** 2  # K, the number of a's per colour channel

            # Position: start exactly at the point cloud.
            self.means = nn.Parameter(points.clone())

            # Rotation as a quaternion (w, x, y, z). (1, 0, 0, 0) = no rotation.
            self.quats = nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1))

            # log(σx, σy, σz): stored as log so exp() keeps scales positive.
            # Start as round blobs sized to the gap to the nearest neighbours,
            # so the cloud roughly covers surfaces without huge overlaps.
            dist = knn_distance(points).clamp_min(1e-7)
            self.log_scales = nn.Parameter(torch.log(dist)[:, None].repeat(1, 3))
            # we use knn dist for each gaussian to find a good initial scale for each one

            # Stored as logits so sigmoid() keeps opacity in (0, 1). Start mostly transparent (0.1).
            self.opacity_logits = nn.Parameter(torch.logit(torch.full((n,), 0.1)))

            # SH coefficients (the a's), split so the view-dependent part can get a smaller learning rate.
            # sh_dc = degree 0: the point's colour, the same from every side (rgb_to_sh_dc from learning-sh).
            # sh_rest = degrees 1..L: start at 0, so no view-dependence until training adds it.
            self.sh_dc = nn.Parameter(((colors - 0.5) / C0)[:, None, :])  # (N, 1, 3)
            self.sh_rest = nn.Parameter(torch.zeros(n, num_sh - 1, 3))  # (N, K-1, 3)

        def forward(self, viewmat, K):
            """Render this model from one camera -> (height, width, 3)."""
            return render_3d(
                self.means,
                self.quats,
                torch.exp(self.log_scales),
                torch.sigmoid(self.opacity_logits), # We use sigmoid on the logits to keep opacity in [0, 1]
                torch.cat([self.sh_dc, self.sh_rest], dim=1),  # (N, K, 3)
                viewmat, # world-to-camera matrix
                K, # Camera matrix for each photo
                self.width,
                self.height,
            )

    return (GsModel,)


@app.cell
def _(GsModel, colors, h, points, w):
    gs_model = GsModel(points, colors, w, h, 2)
    return (gs_model,)


@app.cell
def _(GsModel, Ks, colors, h, images, loss_fn, mo, points, time, viewmats, w):
    # Sanity check that rendering + backward run. The untrained render is a muddy blur, and that's
    # expected: ~13k overlapping blobs at 10% opacity average into mud, and stray points close to
    # the camera become huge. Training fixes it (~200 CPU steps already show the chair and poster).
    model = GsModel(points, colors, w, h)

    _t0 = time.perf_counter()
    _pred = model(viewmats[0], Ks[0])
    _t1 = time.perf_counter()
    _loss = loss_fn(_pred[None], images[0][None])
    _loss.backward()
    _t2 = time.perf_counter()
    model.zero_grad()

    mo.vstack(
        [
            mo.hstack(
                [
                    mo.image(_pred.detach().clamp(0, 1).numpy(), width=200, caption="untrained model"),
                    mo.image(images[0].numpy(), width=200, caption="photo (frame 0)"),
                ],
                justify="start",
            ),
            mo.md(
                f"{len(points)} Gaussians · loss {_loss.item():.3f} · "
                f"forward {_t1 - _t0:.2f}s · backward {_t2 - _t1:.2f}s"
            ),
        ]
    )
    return


@app.cell
def _(gs_model, torch):
    optimizer = torch.optim.Adam([
        {
            "params": [gs_model.means],
            "lr": 1e-3
        },
        {
            "params": [gs_model.log_scales, gs_model.sh_dc, gs_model.sh_rest, gs_model.opacity_logits, gs_model.quats],
            "lr": 1e-4
        }
    ])
    return (optimizer,)


@app.function
def train(model, loss_fn, optimizer, viewmat, K, y_images):
    model.train()
    gs_images = model(viewmat, K)[None] # (H, W, 3) -> (1, H, W, 3)
    loss = loss_fn(gs_images, y_images)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    print(f"loss: {loss:>7f}")


@app.cell
def _():
    print("Hello from static scene splatting")
    return


@app.cell
def _(Ks, colors, images, points, viewmats):
    {
        "images": tuple(images.shape), # The images 240 high, 135 wide with 3 channels and 100 images
        "viewmats": tuple(viewmats.shape), # world-to-camera matrix, turning [X, Y, Z, 1] from real world pos into a pixel position
        "Ks": tuple(Ks.shape), # The camera intrinsic matrix for each picture (ie. focal length & principal point)
        "points": tuple(points.shape), # The position of the points
        "colors": tuple(colors.shape), # The colors of the points
    }
    return


@app.cell
def _():
    from torch.utils.data import Dataset, DataLoader
    # from torchvision import datasets
    # from torchvision.transforms import v2
    return DataLoader, Dataset


@app.cell
def _(viewmats):
    viewmats[:80].size()
    return


@app.cell
def _(DataLoader, Dataset, Ks, images, viewmats):
    class CustomChairImageDataset(Dataset):
        def __init__(self, viewmats, ks, images):
            self.viewmats = viewmats
            self.ks = ks
            self.images = images
        def __len__(self):
            return len(self.viewmats)
        def __getitem__(self, idx):
            return self.viewmats[idx], self.ks[idx], self.images[idx]

    training_data = CustomChairImageDataset(viewmats, Ks, images)
    # val_data = CustomChairImageDataset(viewmats[80:], Ks[80:], images[80:])

    train_batchsize = 1
    val_batchsize = 1000
    train_dataloader = DataLoader(training_data, batch_size=train_batchsize, shuffle=True)
    # val_dataloader = DataLoader(val_data, batch_size=val_batchsize)
    return (train_dataloader,)


@app.cell
def _(gs_model, loss_fn, optimizer, train_dataloader):
    epochs = 4
    for epoch in range(epochs):
        for batch, (_viewmats, ks, y_images) in enumerate(train_dataloader):
            train(gs_model, loss_fn, optimizer, _viewmats[0], ks[0], y_images)
    return


@app.cell
def _():
    # device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    # # loaded_gs_model = GsModel().to(device)
    # loaded_gs_model.load_state_dict(torch.load("gs_model.pth", weights_only=True))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Look around in the model

    Pick a training camera to start from, then move and turn away from it. With every offset at 0 you should see roughly the photo next to it. After training, move any slider to refresh the render.
    """)
    return


@app.cell
def _(mo, viewmats):
    view_ui = mo.ui.dictionary(
        {
            "camera": mo.ui.slider(0, len(viewmats) - 1, value=0, label="start camera", debounce=True),
            "forward": mo.ui.slider(-3, 3, step=0.05, value=0, label="back / forward", debounce=True),
            "right": mo.ui.slider(-3, 3, step=0.05, value=0, label="left / right", debounce=True),
            "up": mo.ui.slider(-3, 3, step=0.05, value=0, label="down / up", debounce=True),
            "yaw": mo.ui.slider(-90, 90, step=2, value=0, label="turn left / right°", debounce=True),
            "pitch": mo.ui.slider(-60, 60, step=2, value=0, label="look down / up°", debounce=True),
            "res": mo.ui.dropdown({"1× (fast)": 1, "2×": 2, "3× (slow)": 3}, value="1× (fast)", label="resolution"),
        }
    )
    return (view_ui,)


@app.cell
def _(
    Ks,
    fly_camera,
    gs_model,
    h,
    images,
    mo,
    render_3d,
    time,
    torch,
    view_ui,
    viewmats,
    w,
):
    _v = view_ui.value
    _scale = _v["res"]
    _viewmat = fly_camera(
        viewmats[_v["camera"]],
        forward=_v["forward"], right=_v["right"], up=_v["up"],
        yaw_deg=_v["yaw"], pitch_deg=_v["pitch"],
    )
    # Higher resolution = same camera, more pixels: scale fx, fy, cx, cy by the same factor.
    _K = Ks[_v["camera"]].clone()
    _K[:2] *= _scale

    _t0 = time.perf_counter()
    with torch.no_grad():  # no gradients needed just to look, which makes it faster
        _img = render_3d(
            gs_model.means,
            gs_model.quats,
            torch.exp(gs_model.log_scales),
            torch.sigmoid(gs_model.opacity_logits),
            torch.cat([gs_model.sh_dc, gs_model.sh_rest], dim=1),
            _viewmat,
            _K,
            w * _scale,
            h * _scale,
        )
    _dt = time.perf_counter() - _t0

    mo.hstack(
        [
            mo.vstack([view_ui[_k] for _k in ["camera", "forward", "right", "up", "yaw", "pitch", "res"]]),
            mo.image(_img.clamp(0, 1).numpy(), width=270, caption=f"model ({_dt:.2f}s)"),
            mo.image(images[_v["camera"]].numpy(), width=270, caption=f"photo {_v['camera']}"),
        ],
        justify="start",
    )
    return


@app.cell
def _(mo):
    export_button = mo.ui.run_button(label="Export gs_model.ply")
    mo.vstack(
        [
            export_button,
            mo.md(
                "For smooth real-time flying, export the model and drag the file into "
                "[SuperSplat](https://superspl.at/editor), or any 3DGS viewer that reads the standard `.ply` format."
            ),
        ]
    )
    return (export_button,)


@app.cell
def _(export_button, gs_model, mo, save_ply):
    mo.stop(not export_button.value)
    _path = mo.notebook_dir() / "gs_model.ply"
    save_ply(
        _path,
        gs_model.means,
        gs_model.quats,
        gs_model.log_scales,
        gs_model.opacity_logits,
        gs_model.sh_dc,
        gs_model.sh_rest,
    )
    mo.md(f"Saved `{_path}` ({_path.stat().st_size / 1e6:.1f} MB)")
    return


if __name__ == "__main__":
    app.run()
