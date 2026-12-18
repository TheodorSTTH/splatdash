import math

import numpy as np
import torch

from splatdash.dynamic import parse_ticks, project, visual_hull
from splatdash.io import save_ply
from splatdash.model import GaussianModel
from splatdash.sequence import read_sequence, sequence_messages, write_sequence
from splatdash.stream import decode_update

from conftest import intrinsics, look_at


def test_parse_ticks():
    assert parse_ticks("85:91:2") == (85, 87, 89)
    assert parse_ticks("3,1,7") == (3, 1, 7)


def test_visual_hull_carves_a_box():
    # a 0.2 m cube at the origin, seen by 4 cameras around it; masks = its exact silhouettes
    w = h = 64
    cams = [look_at((2 * math.cos(a), 2 * math.sin(a), 1.0)) for a in np.linspace(0, 2 * math.pi, 4, endpoint=False)]
    viewmats = torch.stack(cams)
    Ks = intrinsics(60.0, w, h).expand(4, 3, 3).clone()
    cube = torch.stack(torch.meshgrid(*[torch.linspace(-0.1, 0.1, 41)] * 3, indexing="ij"), -1).reshape(-1, 3)
    uv, _ = project(cube, viewmats, Ks)
    masks = torch.zeros(4, h, w, dtype=torch.bool)
    for c in range(4):
        u, v = uv[c, :, 0].round().long().clamp(0, w - 1), uv[c, :, 1].round().long().clamp(0, h - 1)
        masks[c, v, u] = True
    images = torch.full((4, h, w, 3), 200, dtype=torch.uint8)

    points, colors = visual_hull(masks, images, viewmats, Ks, torch.tensor([[-0.5] * 3, [0.5] * 3]), 0.02)
    assert len(points) > 50
    assert points.abs().max() < 0.2  # nothing far outside the cube (a hull is a bit bigger than the object)
    assert torch.allclose(colors, torch.full_like(colors, 200 / 255), atol=1e-4)


def _model(means: torch.Tensor) -> GaussianModel:
    return GaussianModel.from_point_cloud(means, torch.full((len(means), 3), 0.5), sh_degree=0)


def test_sequence_sends_background_once_then_only_changes(tmp_path):
    torch.manual_seed(0)
    (tmp_path / "frames").mkdir()
    save_ply(tmp_path / "background.ply", _model(torch.randn(20, 3)))
    obj = _model(torch.randn(10, 3))
    save_ply(tmp_path / "frames" / "frame_00004.ply", obj)
    with torch.no_grad():
        obj.params["means"][:3] += 0.1  # 3 of 10 Gaussians move
    save_ply(tmp_path / "frames" / "frame_00006.ply", obj)

    messages = sequence_messages(tmp_path)
    write_sequence(tmp_path / "s.gsq", messages, fps=12)
    fps, read = read_sequence(tmp_path / "s.gsq")
    assert fps == 12 and read == messages

    first, second = (decode_update(m) for m in messages)
    assert first["reset"] and len(first["fields"]["position"]) == 30
    assert second["frame"] == 6 and not second["reset"]
    assert list(second["fields"]) == ["position"]
    assert second["indices"].tolist() == [20, 21, 22]  # offset by the background
    np.testing.assert_allclose(second["fields"]["position"], obj.means[:3].detach().numpy(), atol=1e-6)


def test_rigid_pose_moves_means_and_rotations_together():
    from splatdash.dynamic import _Posed, quat_to_matrix, rotvec_to_quat

    q = rotvec_to_quat(torch.tensor([0.0, 0.0, math.pi / 2]))  # 90° about z
    torch.testing.assert_close(quat_to_matrix(q) @ torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0]))

    base = _model(torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    posed = _Posed(base, torch.zeros(3), torch.tensor([0.0, 0.0, math.pi / 2]), torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(posed.means[0], torch.tensor([0.0, 1.0, 1.0]))
    # a Gaussian's own rotation turns with the body: identity becomes the pose's rotation
    torch.testing.assert_close(posed.quats[0], q)
    assert torch.allclose(rotvec_to_quat(torch.zeros(3)), torch.tensor([1.0, 0, 0, 0]))
