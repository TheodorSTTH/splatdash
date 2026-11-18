import json

import imageio.v3 as iio
import numpy as np
import pytest
import torch

from splatdash import data
from splatdash.data import load_nerfstudio, read_ply_points

POINTS = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, 0.5, 0.25]], dtype=np.float32)
COLORS = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)


def write_ascii_ply(path):
    lines = ["ply", "format ascii 1.0", f"element vertex {len(POINTS)}"]
    lines += [f"property float {c}" for c in "xyz"] + [f"property uint8 {c}" for c in ("red", "green", "blue")]
    lines += ["end_header"] + [" ".join(map(str, [*p, *c])) for p, c in zip(POINTS.tolist(), COLORS.tolist())]
    path.write_text("\n".join(lines) + "\n")


def write_binary_ply(path):
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    table = np.zeros(len(POINTS), dtype=dtype)
    for i, c in enumerate("xyz"):
        table[c] = POINTS[:, i]
    for i, c in enumerate(("red", "green", "blue")):
        table[c] = COLORS[:, i]
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(POINTS)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    path.write_bytes(header.encode() + table.tobytes())


@pytest.fixture
def nerfstudio_dir(tmp_path):
    """3 frames in transforms.json (full size 80x40), only 2 present in images_8 (10x5)."""
    # OpenGL camera-to-world: camera at (0, 0, 5) looking down -z, i.e. at the origin.
    c2w = np.eye(4)
    c2w[2, 3] = 5.0
    frames = [{"file_path": f"./images/frame_{i}.png", "transform_matrix": c2w.tolist()} for i in range(3)]
    meta = {"fl_x": 80.0, "fl_y": 80.0, "cx": 40.0, "cy": 20.0, "w": 80, "h": 40, "frames": frames, "ply_file_path": "sparse_pc.ply"}
    (tmp_path / "transforms.json").write_text(json.dumps(meta))
    (tmp_path / "images_8").mkdir()
    for i in (0, 2):  # frame_1 is missing on purpose
        iio.imwrite(tmp_path / "images_8" / f"frame_{i}.png", np.full((5, 10, 4), 100 + i, dtype=np.uint8))
    write_ascii_ply(tmp_path / "sparse_pc.ply")
    return tmp_path


def test_load_nerfstudio(nerfstudio_dir):
    scene = load_nerfstudio(nerfstudio_dir, downscale=8)
    assert scene.names == ["frame_0.png", "frame_2.png"]  # missing frame skipped
    assert scene.images.shape == (2, 5, 10, 3) and scene.images.dtype == torch.uint8  # alpha dropped
    assert (scene.width, scene.height) == (10, 5)
    # intrinsics rescaled from 80x40 to 10x5
    assert torch.allclose(scene.Ks[0], torch.tensor([[10.0, 0.0, 5.0], [0.0, 10.0, 2.5], [0.0, 0.0, 1.0]]))
    assert torch.allclose(scene.points, torch.from_numpy(POINTS))
    assert torch.allclose(scene.colors, torch.from_numpy(COLORS / 255.0).float())


def test_opengl_poses_become_opencv(nerfstudio_dir):
    scene = load_nerfstudio(nerfstudio_dir, downscale=8)
    assert torch.allclose(scene.camera_centers()[0], torch.tensor([0.0, 0.0, 5.0]))
    # The camera looks at the origin, so the origin must be in front (+z in OpenCV) and project
    # onto the principal point; a world point higher up (+y, OpenGL up) must appear above it (smaller v).
    origin = scene.viewmats[0] @ torch.tensor([0.0, 0.0, 0.0, 1.0])
    above = scene.viewmats[0] @ torch.tensor([0.0, 1.0, 0.0, 1.0])
    assert origin[2] == pytest.approx(5.0)
    assert torch.allclose(origin[:2], torch.zeros(2))
    assert above[1] < 0  # y points down in OpenCV


def test_read_binary_ply(tmp_path):
    write_binary_ply(tmp_path / "pc.ply")
    points, colors = read_ply_points(tmp_path / "pc.ply")
    assert torch.allclose(points, torch.from_numpy(POINTS))
    assert torch.allclose(colors, torch.from_numpy(COLORS / 255.0).float())


def test_rejects_unsupported_scenes(nerfstudio_dir):
    meta = json.loads((nerfstudio_dir / "transforms.json").read_text())
    (nerfstudio_dir / "transforms.json").write_text(json.dumps({**meta, "camera_model": "OPENCV_FISHEYE"}))
    with pytest.raises(ValueError, match="not supported"):
        load_nerfstudio(nerfstudio_dir)
    del meta["ply_file_path"]
    (nerfstudio_dir / "transforms.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="point cloud"):
        load_nerfstudio(nerfstudio_dir)
    with pytest.raises(ValueError):
        load_nerfstudio(nerfstudio_dir, downscale=3)


def test_split_and_scene_scale(synthetic):
    scene, _ = synthetic  # 9 cameras on a circle of radius 4
    train, test = scene.split(test_every=8)
    assert test.names == ["000.png", "008.png"] and len(train) == 7
    assert set(train.names).isdisjoint(test.names)
    assert scene.scene_scale() == pytest.approx(1.1 * 4.0, rel=1e-4)


def test_download_scene_requests_only_needed_files(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        (kwargs["local_dir"] / "poster").mkdir(parents=True)
        (kwargs["local_dir"] / "poster" / "transforms.json").write_text("{}")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    scene_dir = data.download_scene("poster", tmp_path, downscale=4)
    assert scene_dir == tmp_path / "poster"
    assert calls[0]["repo_id"] == data.HF_REPO
    assert calls[0]["allow_patterns"] == ["poster/images_4/*", "poster/transforms.json", "poster/sparse_pc.ply"]
