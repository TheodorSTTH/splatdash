import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import pycolmap
    import imageio.v3 as iio

    return iio, pycolmap


@app.cell
def _(pycolmap):
    print(pycolmap.__version__)
    return


@app.cell
def _(iio):
    im = iio.imread("./images/image.png")
    im.shape
    return (im,)


@app.cell
def _(im, pycolmap):
    # Create a camera
    h, w = im.shape[:2]

    camera = pycolmap.Camera(
        model="SIMPLE_RADIAL",
        width=w,
        height=h,
        params=[1500.0, w / 2, h / 2, 0.0],
        camera_id=1
    )
    print(camera)
    return


@app.cell
def _(pycolmap):
    # Structure from Motion on ./images
    from pathlib import Path

    image_dir = Path("./images")
    output_dir = Path("./colmap_out")
    sparse_dir = output_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "database.db"
    database_path.unlink(missing_ok=True)

    # 1. Detect SIFT features (all images share one camera)
    pycolmap.extract_features(
        database_path, image_dir, camera_mode=pycolmap.CameraMode.SINGLE
    )

    # 2. Match features between every pair of images
    pycolmap.match_exhaustive(database_path)

    # 3. Incremental mapping. Thresholds are relaxed because we only have
    # 5 images with wide baselines between them.
    _opts = pycolmap.IncrementalPipelineOptions()
    _opts.min_num_matches = 10
    _opts.mapper.init_min_num_inliers = 30
    _opts.mapper.abs_pose_min_num_inliers = 10
    _opts.mapper.init_min_tri_angle = 4
    maps = pycolmap.incremental_mapping(
        database_path, image_dir, sparse_dir, options=_opts
    )
    return (maps,)


@app.cell
def _(maps):
    rec = maps[0]
    print(rec.summary())
    for _img in sorted(rec.images.values(), key=lambda i: i.name):
        print(_img.name, _img.projection_center())
    return (rec,)


@app.cell
def _(rec):
    # Interactive 3D plot of the sparse points and camera positions
    import numpy as np
    import plotly.graph_objects as go

    _pts = rec.points3D.values()
    xyz = np.array([p.xyz for p in _pts])
    rgb = np.array([p.color for p in _pts])
    _imgs = sorted(rec.images.values(), key=lambda i: i.name)
    cam_centers = np.array([i.projection_center() for i in _imgs])

    fig = go.Figure([
        go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
            mode="markers",
            marker=dict(size=3, color=[f"rgb({r},{g},{b})" for r, g, b in rgb]),
            name="points",
        ),
        go.Scatter3d(
            x=cam_centers[:, 0], y=cam_centers[:, 1], z=cam_centers[:, 2],
            mode="markers+text",
            marker=dict(size=6, color="red", symbol="diamond"),
            text=[i.name for i in _imgs],
            name="cameras",
        ),
    ])
    fig.update_layout(scene=dict(aspectmode="data"), height=600)
    fig
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
