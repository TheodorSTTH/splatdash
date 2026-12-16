"""Training loop: optimise Gaussians to reproduce the training photos."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import reset_opa
from tqdm import tqdm

from splatdash.config import TrainConfig, resolve_device
from splatdash.data import Scene, load_nerfstudio, load_scene
from splatdash.io import save_checkpoint, save_ply
from splatdash.losses import psnr, splat_loss, ssim
from splatdash.model import GaussianModel, drop_nonfinite
from splatdash.render import render


@dataclass
class BudgetedStrategy(DefaultStrategy):
    """gsplat's DefaultStrategy with a hard cap on the number of Gaussians.

    Without a cap, growth is exponential on short runs (the scaled schedule refines every
    few steps and almost everything clones), which can exhaust memory. Once only `room`
    more Gaussians fit, only the `room` with the largest gradients may grow; each grows by
    at most one (a clone adds a copy, a split turns one into two). Pruning is unaffected.
    """

    max_gaussians: int | None = None

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step):
        if self.max_gaussians is None:
            return super()._grow_gs(params, optimizers, state, step)
        room = self.max_gaussians - len(params["means"])
        if room <= 0:
            return 0, 0
        grads = state["grad2d"] / state["count"].clamp_min(1)  # same statistic gsplat uses
        if int((grads > self.grow_grad2d).sum()) <= room:
            return super()._grow_gs(params, optimizers, state, step)
        # Too many candidates: raise the gradient threshold so that fewer than `room` pass.
        original = self.grow_grad2d
        self.grow_grad2d = max(original, float(grads.topk(room).values[-1]))
        try:
            return super()._grow_gs(params, optimizers, state, step)
        finally:
            self.grow_grad2d = original


class Trainer:
    def __init__(self, cfg: TrainConfig, scene: Scene | None = None):
        self.device = resolve_device(cfg.device)
        self.cfg = cfg = cfg.resolve(self.device)
        torch.manual_seed(cfg.seed)

        if scene is None and cfg.scene_dir is not None:
            scene = load_nerfstudio(cfg.scene_dir, cfg.downscale)
        elif scene is None:
            scene = load_scene(cfg.scene, cfg.data_dir, cfg.downscale)
        self.scene_scale = scene.scene_scale()
        train_set, test_set = scene.split(cfg.test_every)
        self.train_set, self.test_set = train_set.to(self.device), test_set.to(self.device)

        self.model = GaussianModel.from_point_cloud(
            scene.points.to(self.device), scene.colors.to(self.device), cfg.sh_degree
        )
        self.optimizers = self._make_optimizers()
        # Positions take big steps early and fine steps late (exponential decay).
        self.means_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizers["means"], gamma=cfg.lr_means_final_ratio ** (1.0 / cfg.steps)
        )

        self.strategy = self.strategy_state = None
        if cfg.densify:
            s = cfg.steps_scaler
            self.strategy = BudgetedStrategy(
                refine_start_iter=int(500 * s),
                refine_stop_iter=int(15_000 * s),
                reset_every=max(int(3_000 * s), 1),
                refine_every=max(int(100 * s), 10),  # too few steps between refinements = noisy stats
                max_gaussians=cfg.max_gaussians,
            )
            self.strategy.check_sanity(self.model.params, self.optimizers)
            self.strategy_state = self.strategy.initialize_state(scene_scale=self.scene_scale)

        self.step = 0
        self.seconds_per_step = float("nan")

    def _make_optimizers(self) -> dict[str, torch.optim.Optimizer]:
        """One Adam per parameter (gsplat's densification edits them one by one)."""
        cfg = self.cfg
        lrs = {
            "means": cfg.lr_means * self.scene_scale,
            "quats": cfg.lr_quats,
            "scales": cfg.lr_scales,
            "opacities": cfg.lr_opacities,
            "sh0": cfg.lr_sh0,
            "shN": cfg.lr_shN,
        }
        return {
            name: torch.optim.Adam([{"params": [self.model.params[name]], "lr": lr, "name": name}], eps=1e-15)
            for name, lr in lrs.items()
        }

    def active_sh_degree(self, step: int) -> int:
        interval = max(int(self.cfg.sh_degree_interval * self.cfg.steps_scaler), 1)
        return min(step // interval, self.cfg.sh_degree)

    def train(self, log_every: int = 50) -> None:
        cfg, data = self.cfg, self.train_set
        generator = torch.Generator().manual_seed(cfg.seed)
        order: list[int] = []
        first_step, start = self.step, time.perf_counter()
        progress = tqdm(range(self.step, cfg.steps), desc=f"training {cfg.scene}", unit="step")
        for step in progress:
            if not order:  # visit every training photo once per epoch, in random order
                order = torch.randperm(len(data), generator=generator).tolist()
            i = order.pop()

            target = data.images[i : i + 1].float() / 255.0
            renders, info = render(
                self.model, data.viewmats[i : i + 1], data.Ks[i : i + 1], data.width, data.height,
                sh_degree=self.active_sh_degree(step),
            )
            loss = splat_loss(renders, target, cfg.ssim_lambda)

            if self.strategy:
                self.strategy.step_pre_backward(self.model.params, self.optimizers, self.strategy_state, step, info)
            loss.backward()
            for opt in self.optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
            self.means_scheduler.step()
            if self.strategy:
                self.strategy.step_post_backward(
                    self.model.params, self.optimizers, self.strategy_state, step, info, packed=False
                )
                self._reset_opacities_if_due(step)

            if step % log_every == 0:  # .item() waits for the GPU, so don't do it every step
                progress.set_postfix(loss=f"{loss.item():.4f}", gaussians=len(self.model))
            self.step = step + 1
        self.seconds_per_step = (time.perf_counter() - start) / max(cfg.steps - first_step, 1)

    def _reset_opacities_if_due(self, step: int) -> None:
        # Periodically make every Gaussian nearly transparent so the useless ones fade
        # out and get pruned. gsplat 1.5.3's DefaultStrategy is meant to do this, but its
        # condition `step % reset_every == 0 & step > 0` is always False (`&` binds
        # before `==`), so we do it here.
        s = self.strategy
        if 0 < step < s.refine_stop_iter and step % s.reset_every == 0:
            reset_opa(self.model.params, self.optimizers, self.strategy_state, value=s.prune_opa * 2.0)

    @torch.no_grad()
    def evaluate(self, render_dir: Path | None = None) -> dict:
        """PSNR / SSIM on the held-out photos; optionally save model|photo side-by-sides."""
        data = self.test_set
        if render_dir is not None:
            render_dir.mkdir(parents=True, exist_ok=True)
        psnrs, ssims = [], []
        for i in range(len(data)):
            target = data.images[i : i + 1].float() / 255.0
            pred, _ = render(self.model, data.viewmats[i : i + 1], data.Ks[i : i + 1], data.width, data.height)
            pred = pred.clamp(0, 1)
            psnrs.append(psnr(pred, target).item())
            ssims.append(ssim(pred, target).item())
            if render_dir is not None:
                side_by_side = torch.cat([pred[0], target[0]], dim=1)
                iio.imwrite(render_dir / data.names[i], (side_by_side.cpu().numpy() * 255).astype(np.uint8))
        return {
            "psnr": float(np.mean(psnrs)),
            "ssim": float(np.mean(ssims)),
            "num_gaussians": len(self.model),
            "num_test_images": len(data),
        }


def run(cfg: TrainConfig, scene: Scene | None = None) -> tuple[Path, dict]:
    """Train, evaluate and write everything to the output folder. Returns (folder, metrics)."""
    trainer = Trainer(cfg, scene)
    cfg = trainer.cfg
    out = cfg.output_dir or Path("runs") / f"{cfg.scene}-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    trainer.train()
    metrics = trainer.evaluate(out / "renders")
    metrics["seconds_per_step"] = trainer.seconds_per_step
    metrics["device"] = str(trainer.device)

    save_ply(out / "point_cloud.ply", drop_nonfinite(trainer.model))
    save_checkpoint(out / "checkpoint.pt", trainer.model, trainer.step, cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return out, metrics
