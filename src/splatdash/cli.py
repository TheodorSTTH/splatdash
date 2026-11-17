"""Command line: `uv run splatdash train --scene poster`."""

from __future__ import annotations

import argparse
from pathlib import Path

from splatdash.config import TrainConfig


def build_parser() -> argparse.ArgumentParser:
    d = TrainConfig()
    parser = argparse.ArgumentParser(prog="splatdash", description="3D Gaussian splatting from posed photos.")
    commands = parser.add_subparsers(dest="command", required=True)

    t = commands.add_parser("train", help="train on a scene, then evaluate and export a .ply")
    t.add_argument("--scene", default=d.scene, help="nerfstudio dataset scene on Hugging Face (default: %(default)s)")
    t.add_argument("--data-dir", type=Path, default=d.data_dir, help="where scenes are downloaded (default: %(default)s)")
    t.add_argument("--output-dir", type=Path, default=None, help="default: runs/<scene>-<timestamp>")
    t.add_argument("--device", default=d.device, choices=["auto", "cpu", "cuda"], help="default: %(default)s")
    t.add_argument("--downscale", type=int, choices=[1, 2, 4, 8], default=None, help="image downscale factor (default: 2 on CUDA, 8 on CPU)")
    t.add_argument("--steps", type=int, default=None, help="training steps (default: 30000 on CUDA, 1000 on CPU)")
    t.add_argument("--sh-degree", type=int, choices=[0, 1, 2, 3], default=d.sh_degree, help="default: %(default)s")
    t.add_argument("--no-densify", dest="densify", action="store_false", help="keep the initial Gaussians (no clone/split/prune)")
    t.add_argument("--max-gaussians", type=int, default=None, help="hard cap on Gaussians (default: 2000000 on CUDA, 30000 on CPU)")
    t.add_argument("--seed", type=int, default=d.seed)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        from splatdash.train import run  # heavy imports only when actually training

        cfg = TrainConfig(
            scene=args.scene,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            device=args.device,
            downscale=args.downscale,
            steps=args.steps,
            sh_degree=args.sh_degree,
            densify=args.densify,
            max_gaussians=args.max_gaussians,
            seed=args.seed,
        )
        out, metrics = run(cfg)
        print(
            f"\nTest PSNR {metrics['psnr']:.2f} dB · SSIM {metrics['ssim']:.3f} · "
            f"{metrics['num_gaussians']} Gaussians · {metrics['seconds_per_step']:.3f} s/step"
        )
        print(f"Saved to {out}/ (point_cloud.ply opens in https://superspl.at/editor)")
