import torch

from splatdash.io import load_checkpoint, load_ply, save_checkpoint, save_ply
from splatdash.model import GaussianModel


def random_model(n=50, sh_degree=2, seed=0) -> GaussianModel:
    g = torch.Generator().manual_seed(seed)
    model = GaussianModel.from_point_cloud(torch.randn(n, 3, generator=g), torch.rand(n, 3, generator=g), sh_degree)
    with torch.no_grad():
        for p in model.params.values():
            p.copy_(torch.randn(p.shape, generator=g))
    return model


def test_ply_round_trip(tmp_path):
    model = random_model()
    save_ply(tmp_path / "m.ply", model)
    loaded = load_ply(tmp_path / "m.ply")
    assert loaded.sh_degree == 2 and len(loaded) == len(model)
    for name in ("means", "scales", "opacities", "sh0", "shN"):
        assert torch.allclose(loaded.params[name], model.params[name]), name
    assert torch.allclose(loaded.quats, model.quats, atol=1e-6)  # stored normalised


def test_ply_layout_matches_reference_3dgs(tmp_path):
    # Viewers expect f_rest channel-major: f_rest_0..7 = red for Y_1..Y_8, f_rest_8.. = green.
    model = random_model(sh_degree=2)
    save_ply(tmp_path / "m.ply", model)
    raw = (tmp_path / "m.ply").read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    names = [line.split()[-1] for line in raw[:end].decode().splitlines() if line.startswith("property")]
    table = torch.frombuffer(bytearray(raw[end:]), dtype=torch.float32).reshape(len(model), len(names))
    shN = model.params["shN"].detach()
    assert torch.equal(table[:, names.index("f_rest_0")], shN[:, 0, 0])
    assert torch.equal(table[:, names.index("f_rest_8")], shN[:, 0, 1])
    assert names[:9] == ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    assert names[-8:] == ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def test_checkpoint_round_trip(tmp_path):
    model = random_model(n=77, sh_degree=3)  # any N: rebuilt from the saved tensors
    save_checkpoint(tmp_path / "c.pt", model, step=123, config={"scene": "x"})
    loaded, meta = load_checkpoint(tmp_path / "c.pt")
    assert meta["step"] == 123 and meta["config"] == {"scene": "x"}
    assert len(loaded) == 77 and loaded.sh_degree == 3
    for name, p in model.params.items():
        assert torch.equal(loaded.params[name], p.detach()), name
