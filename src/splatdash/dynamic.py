"""4D (dynamic) Gaussians from a few synced cameras: a frozen background plus a moving object.

The simple approach from *Dynamic 3D Gaussians* (Luiten et al. 2024) / *3DGStream*, cut down to run on a laptop CPU:

1. The background is a static 3DGS model trained beforehand (`splatdash train --scene-dir <static scene>`).
   It stays frozen.
2. The object is initialised at the first frame from the visual hull of the take's masks (the sparse COLMAP
   cloud has almost no points on it), then fitted to that frame's images.
3. Every later frame starts from the previous one and is fitted in a few dozen steps. No densification, so a
   Gaussian keeps its index for the whole sequence and the browser only needs per-frame updates.
   - `motion="rigid"` (default): the object moves as one rigid body, so a frame is 6 numbers (rotation +
     translation of the first frame's Gaussians), started from the previous pose plus its velocity. Stable
     with only 4 cameras on one side of the scene.
   - `motion="free"`: every Gaussian moves on its own (positions, rotations, small colour/opacity changes),
     with a local-rigidity loss (distances to each Gaussian's nearest neighbours at the first frame stay
     the same). For non-rigid objects; with our 4 cameras it drifts within a few frames.

Losses per frame: the photometric 3DGS loss on the 4 views and a mask loss (the object may not cover pixels
outside the take's masks).

Output (`<out>/`): `background.ply` and `frames/frame_<tick>.ply` (object only, same Gaussians in the same
order every frame), standard 3DGS layout; `sequence.py` packs them for the browser.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from splatdash.data import load_nerfstudio
from splatdash.io import load_ply, save_ply
from splatdash.losses import splat_loss
from splatdash.model import GaussianModel, drop_nonfinite
from splatdash.render import render
from splatdash.sh import rgb_to_sh

_NAME = re.compile(r"frame_(\d+)_cam(\d+)")


@dataclass(frozen=True)
class DynamicConfig:
    take_dir: Path
    background: Path  # .ply of the static scene
    output_dir: Path
    ticks: tuple[int, ...]  # frames to reconstruct; the first one initialises the object
    downscale: int = 8
    device: str = "cpu"
    seed: int = 0

    # visual hull
    voxel: float = 0.004  # metres
    hull_z: tuple[float, float] = (0.004, 0.10)  # object height range above the table (world z up)
    min_views: int = 2  # a voxel must project into at least this many images
    max_object_gaussians: int = 12_000

    motion: str = "rigid"  # "rigid" or "free", see the module docstring

    # first frame
    first_steps: int = 600
    # every later frame
    frame_steps: int = 40
    lr_rotation: float = 0.01  # rigid: radians per step (Adam), decayed to 10 % within a frame
    lr_translation: float = 0.002  # rigid: metres per step
    lr_means: float = 5e-4  # free: metres per step (Adam), roughly
    lr_quats: float = 2e-3
    lr_colors: float = 5e-4
    lr_opacities: float = 5e-3
    rigidity_weight: float = 2.0
    rigidity_k: int = 8
    mask_weight: float = 0.2

    reuse_first_frame: bool = False  # take <output>/frames/frame_<first tick>.ply from an earlier run

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


@dataclass
class Take:
    """The take's frames, grouped by tick: images (T, 4, H, W, 3) uint8, masks (T, 4, H, W) bool."""

    ticks: list[int]
    images: Tensor
    masks: Tensor
    viewmats: Tensor  # (4, 4, 4)
    Ks: Tensor  # (4, 3, 3)

    @property
    def height(self) -> int:
        return self.images.shape[2]

    @property
    def width(self) -> int:
        return self.images.shape[3]


def load_take(take_dir: Path | str, ticks, downscale: int = 8) -> Take:
    """Load the 4 camera images + masks of each tick (a scene written by capture/make_scene.py)."""
    take_dir = Path(take_dir)
    scene = load_nerfstudio(take_dir, downscale)
    index = {}
    for i, name in enumerate(scene.names):
        m = _NAME.match(name)
        if m:
            index[int(m[1]), int(m[2])] = i
    cams = sorted({c for _, c in index})
    missing = [(t, c) for t in ticks for c in cams if (t, c) not in index]
    if missing:
        raise ValueError(f"{take_dir.name}: no image for (tick, camera) {missing[:5]}")
    rows = torch.tensor([[index[t, c] for c in cams] for t in ticks])
    images = scene.images[rows]
    h, w = scene.height, scene.width
    masks = torch.zeros(len(ticks), len(cams), h, w, dtype=torch.bool)
    for ti, t in enumerate(ticks):
        for ci, c in enumerate(cams):
            m = torch.from_numpy(iio.imread(take_dir / "masks" / f"frame_{t:05d}_cam{c}.png")).float()
            masks[ti, ci] = F.interpolate(m[None, None], size=(h, w), mode="area")[0, 0] > 127
    first = rows[0]
    return Take(list(ticks), images, masks, scene.viewmats[first], scene.Ks[first])


def project(points: Tensor, viewmats: Tensor, Ks: Tensor) -> tuple[Tensor, Tensor]:
    """Pixel coordinates (C, N, 2) and depths (C, N) of world points in each camera."""
    cam = points @ viewmats[:, :3, :3].transpose(1, 2) + viewmats[:, None, :3, 3]
    z = cam[..., 2]
    uv = cam[..., :2] / z.clamp_min(1e-6)[..., None]
    uv = uv * torch.stack([Ks[:, 0, 0], Ks[:, 1, 1]], -1)[:, None] + Ks[:, None, :2, 2]
    return uv, z


def visual_hull(masks: Tensor, images: Tensor, viewmats: Tensor, Ks: Tensor, bounds: Tensor, voxel: float,
                min_views: int = 2) -> tuple[Tensor, Tensor]:
    """Surface voxels of the visual hull and their mean colour over the views that see them.

    masks (C, H, W) bool, images (C, H, W, 3) uint8, bounds (2, 3) min/max corner in world units.
    A voxel is kept when it lies inside the mask of every camera it projects into, and projects into at
    least `min_views` cameras (parts of the object can be out of frame in some cameras).
    """
    n = ((bounds[1] - bounds[0]) / voxel).ceil().long()
    axes = [bounds[0, i] + voxel * (torch.arange(int(n[i])) + 0.5) for i in range(3)]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    h, w = masks.shape[1:]
    uv, z = project(grid, viewmats, Ks)
    u, v = uv[..., 0].round().long(), uv[..., 1].round().long()
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    hit = torch.zeros_like(inside)
    for c in range(len(masks)):
        hit[c, inside[c]] = masks[c, v[c, inside[c]], u[c, inside[c]]]
    occupied = (hit | ~inside).all(0) & (inside.sum(0) >= min_views) & hit.any(0)

    occ = occupied.reshape(*n.tolist()).float()[None, None]
    # surface = occupied with at least one empty 6-neighbour
    neighbours = F.conv3d(F.pad(occ, (1,) * 6), _six_neighbour_kernel())
    surface = (occ > 0) & (neighbours < 6)
    keep = surface.reshape(-1)
    points = grid[keep]

    colors = torch.zeros(len(points), 3)
    counts = torch.zeros(len(points), 1)
    for c in range(len(masks)):
        ok = inside[c, keep] & hit[c, keep]
        colors[ok] += images[c, v[c, keep][ok], u[c, keep][ok]].float() / 255
        counts[ok] += 1
    return points, colors / counts.clamp_min(1)


def _six_neighbour_kernel() -> Tensor:
    k = torch.zeros(1, 1, 3, 3, 3)
    for d in ((0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)):
        k[(0, 0, *d)] = 1
    return k


class Combined:
    """Background + object, in the attribute form `render` reads. The background is detached."""

    def __init__(self, background: GaussianModel, obj: GaussianModel):
        self.bg = {k: getattr(background, k).detach() for k in ("means", "quats", "scales", "opacities", "sh")}
        self.obj = obj
        self.sh_degree = 0

    def __getattr__(self, name):
        if name in ("means", "quats", "scales", "opacities", "sh"):
            return torch.cat([self.bg[name], getattr(self.obj, name)])
        raise AttributeError(name)


class DynamicTrainer:
    def __init__(self, cfg: DynamicConfig, take: Take, background: GaussianModel):
        torch.manual_seed(cfg.seed)
        self.cfg, self.take = cfg, take
        dev = torch.device(cfg.device)
        self.dev = dev
        self.viewmats, self.Ks = take.viewmats.to(dev), take.Ks.to(dev)
        self.background = _sh0_only(background).to(dev)
        self.obj: GaussianModel | None = None
        self.log: list[dict] = []

    # --- first frame ------------------------------------------------------------------------------------------

    def init_object(self) -> None:
        cfg, take = self.cfg, self.take
        bounds = self._hull_bounds()
        points, colors = visual_hull(take.masks[0], take.images[0], take.viewmats, take.Ks, bounds, cfg.voxel,
                                     cfg.min_views)
        if len(points) < 10:
            raise RuntimeError(f"visual hull at tick {take.ticks[0]} has only {len(points)} voxels")
        if len(points) > cfg.max_object_gaussians:
            pick = torch.randperm(len(points))[: cfg.max_object_gaussians]
            points, colors = points[pick], colors[pick]
        self.obj = GaussianModel.from_point_cloud(points.to(self.dev), colors.to(self.dev), sh_degree=0,
                                                  init_opacity=0.5)
        self.hull_size = len(points)

    def _hull_bounds(self) -> Tensor:
        """Where the object can be: inside the background's central 96 % (x, y), at table height (z)."""
        means = self.background.means.detach().cpu()
        lo, hi = torch.quantile(means[:, :2], 0.02, dim=0), torch.quantile(means[:, :2], 0.98, dim=0)
        z0, z1 = self.cfg.hull_z
        return torch.tensor([[lo[0], lo[1], z0], [hi[0], hi[1], z1]])

    def fit_first_frame(self, fitted: GaussianModel | None = None) -> None:
        """Fit the object to the first frame, or take an already fitted one (e.g. from an earlier run)."""
        cfg = self.cfg
        if fitted is not None:
            self.obj = fitted.to(self.dev)
        else:
            opt = self._optimizer(all_params=True)
            self._fit(0, cfg.first_steps, opt, rigidity=False)
        self._prune(min_opacity=0.02)
        self._rigidity_setup()
        self.center = self.obj.means.detach().mean(0)
        self.rotvec = torch.zeros(3, device=self.dev, requires_grad=True)
        self.trans = torch.zeros(3, device=self.dev, requires_grad=True)
        self.poses = [(self.rotvec.detach().clone(), self.trans.detach().clone())]

    # --- later frames -----------------------------------------------------------------------------------------

    def fit_frame(self, ti: int) -> None:
        if self.cfg.motion == "free":
            self._fit(ti, self.cfg.frame_steps, self.frame_opt, rigidity=True)
            return
        with torch.no_grad():  # constant-velocity guess from the last two poses
            if len(self.poses) >= 2:
                (r1, t1), (r0, t0) = self.poses[-1], self.poses[-2]
                self.rotvec += r1 - r0
                self.trans += t1 - t0
        opt = torch.optim.Adam([{"params": [self.rotvec], "lr": self.cfg.lr_rotation},
                                {"params": [self.trans], "lr": self.cfg.lr_translation}])
        steps = self.cfg.frame_steps
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1 - 0.9 * k / max(steps - 1, 1))
        self._fit(ti, steps, opt, rigidity=False, scheduler=sched)
        self.poses.append((self.rotvec.detach().clone(), self.trans.detach().clone()))

    def current(self) -> GaussianModel:
        """The object at the current frame, as a plain (detached) model."""
        obj = self._object()
        params = {k: v.detach().clone() for k, v in self.obj.params.items()}
        params["means"], params["quats"] = obj.means.detach().clone(), obj.quats.detach().clone()
        return GaussianModel(params, 0)

    def _object(self):
        if self.cfg.motion == "rigid" and hasattr(self, "rotvec"):
            return _Posed(self.obj, self.center, self.rotvec, self.trans)
        return self.obj

    # --- shared -----------------------------------------------------------------------------------------------

    def _optimizer(self, all_params: bool) -> torch.optim.Optimizer:
        cfg, p = self.cfg, self.obj.params
        groups = [
            {"params": [p["means"]], "lr": cfg.lr_means},
            {"params": [p["quats"]], "lr": cfg.lr_quats},
            {"params": [p["sh0"]], "lr": cfg.lr_colors * (5 if all_params else 1)},
            {"params": [p["opacities"]], "lr": cfg.lr_opacities * (10 if all_params else 1)},
        ]
        if all_params:
            groups.append({"params": [p["scales"]], "lr": 5e-3})
        return torch.optim.Adam(groups, eps=1e-15)

    def _fit(self, ti: int, steps: int, opt: torch.optim.Optimizer, rigidity: bool, scheduler=None) -> dict:
        cfg = self.cfg
        images = self.take.images[ti].to(self.dev).float() / 255
        masks = self.take.masks[ti].to(self.dev).float()
        n_cams = len(images)
        white = rgb_to_sh(torch.ones(1, 3, device=self.dev))[:, None, :]
        start = time.perf_counter()
        for step in range(steps):
            c = step % n_cams
            obj = self._object()
            model = Combined(self.background, obj)
            pred, _ = render(model, self.viewmats[c : c + 1], self.Ks[c : c + 1], self.take.width, self.take.height)
            loss = splat_loss(pred, images[c : c + 1])
            photo = loss.detach()
            if cfg.mask_weight > 0:  # the object may not cover pixels outside the mask
                alpha, _ = render(_Silhouette(obj, white), self.viewmats[c : c + 1], self.Ks[c : c + 1],
                                  self.take.width, self.take.height)
                loss = loss + cfg.mask_weight * (alpha[0, ..., 0] * (1 - masks[c])).mean()
            if rigidity:
                loss = loss + cfg.rigidity_weight * self._rigidity_loss()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
            if steps >= 200 and (step + 1) % 100 == 0:  # long fits (the first frame): show progress
                print(f"    step {step + 1}/{steps}: photo loss {float(photo):.4f}, "
                      f"{(time.perf_counter() - start) / (step + 1):.2f} s/step", flush=True)
        entry = {"tick": self.take.ticks[ti], "steps": steps, "photo_loss": float(photo),
                 "seconds": time.perf_counter() - start, "gaussians": len(self.obj)}
        self.log.append(entry)
        return entry

    def _prune(self, min_opacity: float) -> None:
        keep = self.obj.opacities.detach() > min_opacity
        params = {k: v.detach()[keep].clone() for k, v in self.obj.params.items()}
        self.obj = GaussianModel(params, 0)

    def _rigidity_setup(self) -> None:
        means = self.obj.means.detach()
        k = min(self.cfg.rigidity_k, len(means) - 1)
        nn = []
        for start in range(0, len(means), 4096):
            d = torch.cdist(means[start : start + 4096], means)
            nn.append(d.topk(k + 1, largest=False).indices[:, 1:])
        self.nn = torch.cat(nn)
        self.nn_dist = (means[:, None] - means[self.nn]).norm(dim=-1)
        self.frame_opt = self._optimizer(all_params=False)

    def _rigidity_loss(self) -> Tensor:
        means = self.obj.means
        d = (means[:, None] - means[self.nn]).norm(dim=-1)
        return ((d - self.nn_dist).abs() / self.nn_dist.mean()).mean()


class _Silhouette:
    """The object alone, painted white on black: the rendered image is its alpha."""

    def __init__(self, obj: GaussianModel, white_sh: Tensor):
        self.obj, self.white, self.sh_degree = obj, white_sh, 0

    def __getattr__(self, name):
        if name == "sh":
            return self.white.expand(len(self.obj.means), 1, 3)
        return getattr(self.obj, name)


class _Posed:
    """The first frame's object Gaussians moved by one rigid transform (rotation vector + translation)."""

    def __init__(self, base: GaussianModel, center: Tensor, rotvec: Tensor, trans: Tensor):
        self.base, self.sh_degree = base, 0
        q = rotvec_to_quat(rotvec)
        self.means = (base.means - center) @ quat_to_matrix(q).T + center + trans
        self.quats = quat_multiply(q.expand(len(base), 4), base.quats)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __len__(self) -> int:
        return len(self.base)


def rotvec_to_quat(r: Tensor) -> Tensor:
    """Axis-angle (3,) -> unit quaternion (w, x, y, z); differentiable at 0."""
    theta = torch.sqrt((r * r).sum() + 1e-12)
    return torch.cat([torch.cos(theta / 2)[None], r * (torch.sin(theta / 2) / theta)])


def quat_to_matrix(q: Tensor) -> Tensor:
    w, x, y, z = q
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]),
    ])


def quat_multiply(a: Tensor, b: Tensor) -> Tensor:
    """Hamilton product of (N, 4) wxyz quaternions: rotate by b, then by a."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def _sh0_only(model: GaussianModel) -> GaussianModel:
    p = drop_nonfinite(model).raw_state()
    p["shN"] = p["shN"][:, :0]
    return GaussianModel(p, 0)


def run(cfg: DynamicConfig, log=print) -> Path:
    out = cfg.output_dir
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    log(f"loading {len(cfg.ticks)} ticks from {cfg.take_dir} at 1/{cfg.downscale} ...")
    take = load_take(cfg.take_dir, cfg.ticks, cfg.downscale)
    trainer = DynamicTrainer(cfg, take, load_ply(cfg.background))
    save_ply(out / "background.ply", trainer.background)

    first = out / "frames" / f"frame_{take.ticks[0]:05d}.ply"
    if cfg.reuse_first_frame and first.exists():
        log(f"reusing the fitted first frame {first}")
        trainer.fit_first_frame(load_ply(first))
    else:
        trainer.init_object()
        log(f"visual hull at tick {take.ticks[0]}: {trainer.hull_size} Gaussians; fitting the first frame ...")
        trainer.fit_first_frame()
        log(f"  {trainer.log[-1]}")
    for stale in (out / "frames").glob("frame_*.ply"):  # from an earlier run with other ticks or settings
        if stale != first:
            stale.unlink()
    save_ply(first, trainer.current())

    for ti in range(1, len(take.ticks)):
        trainer.fit_frame(ti)
        save_ply(out / "frames" / f"frame_{take.ticks[ti]:05d}.ply", trainer.current())
        e = trainer.log[-1]
        log(f"  tick {e['tick']}: photo loss {e['photo_loss']:.4f}, {e['seconds']:.1f} s")
    (out / "log.json").write_text(json.dumps(trainer.log, indent=2))
    return out


def parse_ticks(spec: str) -> tuple[int, ...]:
    """'55:196:2' -> (55, 57, ..., 195); '0,10,20' -> (0, 10, 20)."""
    if ":" in spec:
        parts = [int(p) for p in spec.split(":")]
        return tuple(range(*parts))
    return tuple(int(p) for p in spec.split(","))
