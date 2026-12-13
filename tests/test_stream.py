import numpy as np
import pytest
import torch

from splatdash.model import GaussianModel
from splatdash.stream import FIELDS, decode_update, encode_update, render_values


def test_dense_round_trip():
    rng = np.random.default_rng(0)
    fields = {name: rng.random((5, d), dtype=np.float32) for name, d in FIELDS.items()}
    msg = decode_update(encode_update(7, fields, start=3, reset=True))
    assert msg["frame"] == 7 and msg["reset"] and msg["start"] == 3 and msg["indices"] is None
    for name, values in fields.items():
        np.testing.assert_array_equal(msg["fields"][name], values)


def test_indexed_subset_of_fields():
    data = encode_update(1, {"opacity": [0.5, 0.25], "color": [[1, 0, 0], [0, 1, 0]]}, indices=[9, 2])
    assert len(data) == 24 + 2 * 4 + 2 * 4 + 2 * 3 * 4
    msg = decode_update(data)
    assert list(msg["indices"]) == [9, 2] and not msg["reset"]
    assert set(msg["fields"]) == {"opacity", "color"}
    np.testing.assert_array_equal(msg["fields"]["opacity"][:, 0], [0.5, 0.25])


def test_mismatched_rows_rejected():
    with pytest.raises(ValueError):
        encode_update(0, {"opacity": [1.0], "color": [[1, 1, 1], [0, 0, 0]]})


def test_render_values_conventions():
    sh0 = (torch.tensor([1.0, 0.5, 0.0]) - 0.5) / 0.28209479177387814
    params = {
        "means": torch.zeros(1, 3),
        "quats": torch.tensor([[2.0, 0, 0, 0]]),  # unnormalised identity, wxyz
        "scales": torch.full((1, 3), float(np.log(0.02))),
        "opacities": torch.zeros(1),
        "sh0": sh0.view(1, 1, 3),
        "shN": torch.zeros(1, 3, 3),
    }
    v = render_values(GaussianModel(params, sh_degree=1))
    np.testing.assert_allclose(v["rotation"], [[0, 0, 0, 1]])  # xyzw
    np.testing.assert_allclose(v["scale"], 0.02, rtol=1e-6)
    np.testing.assert_allclose(v["opacity"], 0.5)
    np.testing.assert_allclose(v["color"], [[1.0, 0.5, 0.0]], atol=1e-5)
