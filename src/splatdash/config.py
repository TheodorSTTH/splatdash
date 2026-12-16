"""Training settings. Defaults follow the 3DGS paper / gsplat's reference trainer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

PAPER_STEPS = 30_000  # schedules below are given for a run of this length and scaled to `steps`


@dataclass(frozen=True)
class TrainConfig:
    scene: str = "poster"
    data_dir: Path = Path("data")
    scene_dir: Path | None = None  # a local nerfstudio folder; overrides `scene` (no download)
    output_dir: Path | None = None  # default: runs/<scene>-<timestamp>
    device: str = "auto"  # "auto", "cpu" or "cuda"
    downscale: int | None = None  # 1, 2, 4 or 8; default 2 on CUDA, 8 on CPU
    steps: int | None = None  # default 30_000 on CUDA, 1_000 on CPU
    seed: int = 0
    test_every: int = 8  # every 8th photo is held out for evaluation

    sh_degree: int = 3
    sh_degree_interval: int = 1000  # activate one more SH degree every this many (paper) steps
    ssim_lambda: float = 0.2
    densify: bool = True
    # Hard cap on the number of Gaussians (bounds memory and time per step);
    # default 2_000_000 on CUDA, 30_000 on CPU.
    max_gaussians: int | None = None

    # Learning rates. lr_means is multiplied by the scene scale and decays to
    # lr_means * lr_means_final_ratio by the end of training.
    lr_means: float = 1.6e-4
    lr_means_final_ratio: float = 0.01
    lr_quats: float = 1e-3
    lr_scales: float = 5e-3
    lr_opacities: float = 5e-2
    lr_sh0: float = 2.5e-3
    lr_shN: float = 2.5e-3 / 20

    def resolve(self, device: torch.device) -> TrainConfig:
        """Fill in the device-dependent defaults."""
        on_cuda = device.type == "cuda"
        return replace(
            self,
            downscale=self.downscale if self.downscale is not None else (2 if on_cuda else 8),
            steps=self.steps if self.steps is not None else (PAPER_STEPS if on_cuda else 1_000),
            max_gaussians=self.max_gaussians if self.max_gaussians is not None else (2_000_000 if on_cuda else 30_000),
        )

    @property
    def steps_scaler(self) -> float:
        """How long this run is compared to the paper's, for scaling schedules."""
        return self.steps / PAPER_STEPS

    def to_dict(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but no CUDA GPU is available")
    return device
