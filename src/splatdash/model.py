"""The trainable set of 3D Gaussians."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from splatdash.sh import num_sh_bases, rgb_to_sh

PARAM_NAMES = ("means", "quats", "scales", "opacities", "sh0", "shN")


class GaussianModel(nn.Module):
    """3D Gaussians stored as raw, unconstrained parameters.

    Names and storage follow gsplat's convention, so its densification strategy can
    clone, split and prune entries of `self.params` in place:

    - means      (N, 3)     world positions
    - quats      (N, 4)     rotation quaternions (w, x, y, z), normalised when used
    - scales     (N, 3)     log of the standard deviations; exp() keeps them positive
    - opacities  (N,)       logits; sigmoid() keeps them in (0, 1)
    - sh0        (N, 1, 3)  degree-0 SH coefficient: the view-independent colour
    - shN        (N, K-1, 3) higher SH degrees: the view-dependent colour

    The number of Gaussians N changes during training, so never keep references to
    individual parameters: always read them through `self.params[name]`.
    """

    def __init__(self, params: dict[str, Tensor], sh_degree: int):
        super().__init__()
        missing = set(PARAM_NAMES) - set(params)
        if missing:
            raise ValueError(f"missing parameters: {sorted(missing)}")
        expected_k = num_sh_bases(sh_degree) - 1
        if params["shN"].shape[1] != expected_k:
            raise ValueError(f"shN has {params['shN'].shape[1]} coefficients, degree {sh_degree} needs {expected_k}")
        self.sh_degree = sh_degree
        self.params = nn.ParameterDict({name: nn.Parameter(params[name]) for name in PARAM_NAMES})

    @classmethod
    def from_point_cloud(
        cls,
        points: Tensor,
        colors: Tensor,
        sh_degree: int = 3,
        init_opacity: float = 0.1,
        init_scale: float = 1.0,
    ) -> GaussianModel:
        """One Gaussian per point: coloured like the point, sized to its neighbours, mostly transparent."""
        n = len(points)
        dist = knn_mean_distance(points, k=3).clamp_min(1e-7) * init_scale
        params = {
            "means": points.clone(),
            "quats": torch.tensor([1.0, 0.0, 0.0, 0.0], device=points.device).repeat(n, 1),
            "scales": torch.log(dist)[:, None].repeat(1, 3),
            "opacities": torch.logit(torch.full((n,), init_opacity, device=points.device)),
            "sh0": rgb_to_sh(colors)[:, None, :],
            "shN": torch.zeros(n, num_sh_bases(sh_degree) - 1, 3, device=points.device),
        }
        return cls(params, sh_degree)

    def __len__(self) -> int:
        return self.params["means"].shape[0]

    # Activated values: what the renderer uses.
    @property
    def means(self) -> Tensor:
        return self.params["means"]

    @property
    def quats(self) -> Tensor:
        return F.normalize(self.params["quats"], dim=-1)

    @property
    def scales(self) -> Tensor:
        return torch.exp(self.params["scales"])

    @property
    def opacities(self) -> Tensor:
        return torch.sigmoid(self.params["opacities"])

    @property
    def sh(self) -> Tensor:
        """All SH coefficients, (N, K, 3)."""
        return torch.cat([self.params["sh0"], self.params["shN"]], dim=1)

    def raw_state(self) -> dict[str, Tensor]:
        """Detached copies of the raw parameters (for checkpoints and export)."""
        return {name: p.detach().clone() for name, p in self.params.items()}


def drop_nonfinite(model: GaussianModel) -> GaussianModel:
    """A copy without Gaussians that have NaN/inf parameters (rare, but one breaks bounds and viewers)."""
    p = model.raw_state()
    ok = torch.ones(len(model), dtype=torch.bool, device=p["means"].device)
    for v in p.values():
        ok &= torch.isfinite(v.reshape(len(v), -1)).all(dim=1)
    return GaussianModel({k: v[ok] for k, v in p.items()}, model.sh_degree)


def knn_mean_distance(points: Tensor, k: int = 3, chunk: int = 4096) -> Tensor:
    """Mean distance from each point to its k nearest other points, computed in chunks."""
    if len(points) <= k:
        raise ValueError(f"need more than {k} points, got {len(points)}")
    out = []
    for start in range(0, len(points), chunk):
        d = torch.cdist(points[start : start + chunk], points)  # (chunk, N)
        # k+1 smallest: the nearest "neighbour" is the point itself at distance 0
        out.append(d.topk(k + 1, largest=False).values[:, 1:].mean(dim=-1))
    return torch.cat(out)
