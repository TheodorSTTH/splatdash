import json

import pytest
import torch

from splatdash.cli import build_parser
from splatdash.config import TrainConfig
from splatdash.io import load_ply
from splatdash.train import Trainer, run


def cpu_config(**overrides) -> TrainConfig:
    # A small Gaussian budget keeps these tests fast (unbounded, the tiny scene grows to ~8k).
    return TrainConfig(scene="synthetic", device="cpu", **{"max_gaussians": 400, **overrides})


@pytest.mark.slow
def test_training_improves_held_out_views(synthetic):
    scene, _ = synthetic
    trainer = Trainer(cpu_config(steps=400, sh_degree=1), scene)
    before = trainer.evaluate()
    trainer.train()
    after = trainer.evaluate()
    assert after["psnr"] > before["psnr"] + 3, (before, after)
    assert after["ssim"] > before["ssim"]


def test_densification_changes_the_model(synthetic):
    scene, _ = synthetic
    trainer = Trainer(cpu_config(steps=300), scene)
    n_before = len(trainer.model)
    trainer.train()
    assert len(trainer.model) != n_before  # cloned / split / pruned
    # optimizer state follows the edited parameters
    for name, opt in trainer.optimizers.items():
        assert opt.param_groups[0]["params"][0] is trainer.model.params[name]


def test_gaussian_budget_is_never_exceeded(synthetic, monkeypatch):
    scene, _ = synthetic
    trainer = Trainer(cpu_config(steps=200, max_gaussians=100), scene)
    sizes = []
    original = trainer.strategy.step_post_backward

    def record(*args, **kwargs):
        original(*args, **kwargs)
        sizes.append(len(trainer.model))

    monkeypatch.setattr(trainer.strategy, "step_post_backward", record)
    trainer.train()
    assert max(sizes) <= 100
    assert max(sizes) > 90  # the budget gets used, not ignored


def test_no_densify_keeps_gaussians(synthetic):
    scene, _ = synthetic
    trainer = Trainer(cpu_config(steps=30, densify=False), scene)
    n = len(trainer.model)
    trainer.train()
    assert len(trainer.model) == n


def test_opacity_reset(synthetic):
    scene, _ = synthetic
    trainer = Trainer(cpu_config(steps=3000), scene)  # reset_every = 300 at this length
    assert trainer.strategy.reset_every == 300
    with torch.no_grad():
        trainer.model.params["opacities"].fill_(3.0)  # sigmoid ≈ 0.95
    trainer._reset_opacities_if_due(299)
    assert trainer.model.opacities.min() > 0.9
    trainer._reset_opacities_if_due(300)
    assert trainer.model.opacities.max() <= trainer.strategy.prune_opa * 2 + 1e-6


def test_sh_degree_schedule(synthetic):
    scene, _ = synthetic
    trainer = Trainer(cpu_config(steps=3000, sh_degree=2), scene)  # one degree per 100 steps
    assert [trainer.active_sh_degree(s) for s in (0, 99, 100, 250, 2999)] == [0, 0, 1, 2, 2]


def test_run_writes_outputs(synthetic, tmp_path):
    scene, _ = synthetic
    out, metrics = run(cpu_config(steps=20, output_dir=tmp_path / "run"), scene)
    assert out == tmp_path / "run"
    for name in ("point_cloud.ply", "checkpoint.pt", "metrics.json", "config.json"):
        assert (out / name).exists(), name
    assert sorted(p.name for p in (out / "renders").iterdir()) == ["000.png", "008.png"]
    assert json.loads((out / "metrics.json").read_text())["num_gaussians"] == len(load_ply(out / "point_cloud.ply"))
    assert metrics["device"] == "cpu" and metrics["psnr"] > 0


def test_device_defaults():
    cfg = TrainConfig().resolve(torch.device("cpu"))
    assert (cfg.steps, cfg.downscale, cfg.max_gaussians) == (1_000, 8, 30_000)
    cfg = TrainConfig().resolve(torch.device("cuda"))
    assert (cfg.steps, cfg.downscale, cfg.max_gaussians) == (30_000, 2, 2_000_000)
    assert TrainConfig(steps=5, downscale=4).resolve(torch.device("cuda")).steps == 5


def test_cli_arguments():
    args = build_parser().parse_args(["train", "--steps", "50", "--no-densify", "--downscale", "4"])
    assert (args.steps, args.densify, args.downscale, args.scene) == (50, False, 4, "poster")
