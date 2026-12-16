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
    t.add_argument("--scene-dir", type=Path, default=None, help="train on a local nerfstudio folder instead of --scene")
    t.add_argument("--data-dir", type=Path, default=d.data_dir, help="where scenes are downloaded (default: %(default)s)")
    t.add_argument("--output-dir", type=Path, default=None, help="default: runs/<scene>-<timestamp>")
    t.add_argument("--device", default=d.device, choices=["auto", "cpu", "cuda"], help="default: %(default)s")
    t.add_argument("--downscale", type=int, choices=[1, 2, 4, 8], default=None, help="image downscale factor (default: 2 on CUDA, 8 on CPU)")
    t.add_argument("--steps", type=int, default=None, help="training steps (default: 30000 on CUDA, 1000 on CPU)")
    t.add_argument("--sh-degree", type=int, choices=[0, 1, 2, 3], default=d.sh_degree, help="default: %(default)s")
    t.add_argument("--no-densify", dest="densify", action="store_false", help="keep the initial Gaussians (no clone/split/prune)")
    t.add_argument("--max-gaussians", type=int, default=None, help="hard cap on Gaussians (default: 2000000 on CUDA, 30000 on CPU)")
    t.add_argument("--seed", type=int, default=d.seed)

    dyn = commands.add_parser("train4d", help="moving object over a frozen background, frame by frame (see dynamic.py)")
    dyn.add_argument("--take-dir", type=Path, required=True, help="take scene from capture/make_scene.py (images + masks)")
    dyn.add_argument("--background", type=Path, required=True, help=".ply of the static scene (from `train --scene-dir`)")
    dyn.add_argument("--ticks", required=True, help="frames, start:stop:step (e.g. 85:236:2) or a comma list")
    dyn.add_argument("--output-dir", type=Path, required=True)
    dyn.add_argument("--downscale", type=int, choices=[1, 2, 4, 8], default=8)
    dyn.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="default: %(default)s")
    dyn.add_argument("--first-steps", type=int, default=600, help="steps on the first frame (default: %(default)s)")
    dyn.add_argument("--frame-steps", type=int, default=40, help="steps per later frame (default: %(default)s)")
    dyn.add_argument("--motion", choices=["rigid", "free"], default="rigid",
                     help="rigid: one rotation + translation per frame (default); free: every Gaussian moves")
    dyn.add_argument("--reuse-first-frame", action="store_true",
                     help="keep <output-dir>/frames/frame_<first tick>.ply from an earlier run instead of refitting it")
    dyn.add_argument("--fps", type=int, default=15, help="playback rate written to sequence.gsq (default: %(default)s)")

    pk = commands.add_parser("pack", help="pack <run>/frames/*.ply (+ background.ply) into a .gsq for the viewer")
    pk.add_argument("run_dir", type=Path)
    pk.add_argument("--out", type=Path, default=None, help="default: <run_dir>/sequence.gsq")
    pk.add_argument("--fps", type=int, default=15)
    return parser


def _pack(run_dir: Path, out: Path | None, fps: int) -> None:
    from splatdash.sequence import sequence_messages, write_sequence

    out = out or run_dir / "sequence.gsq"
    messages = sequence_messages(run_dir)
    write_sequence(out, messages, fps)
    print(f"{out}: {len(messages)} frames, {out.stat().st_size / 1e6:.1f} MB")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        from splatdash.train import run  # heavy imports only when actually training

        cfg = TrainConfig(
            scene=args.scene_dir.name if args.scene_dir else args.scene,
            scene_dir=args.scene_dir,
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
    elif args.command == "train4d":
        from splatdash.dynamic import DynamicConfig, parse_ticks, run as run4d

        cfg = DynamicConfig(
            take_dir=args.take_dir, background=args.background, output_dir=args.output_dir,
            ticks=parse_ticks(args.ticks), downscale=args.downscale, device=args.device,
            first_steps=args.first_steps, frame_steps=args.frame_steps,
            motion=args.motion, reuse_first_frame=args.reuse_first_frame,
        )
        out = run4d(cfg)
        _pack(out, None, args.fps)
    elif args.command == "pack":
        _pack(args.run_dir, args.out, args.fps)
