"""CLIPGS_STATIC=q (default 0 = off): cache the static part of a source clip during training (DSD-GS-style).

RESULT (sear_steak, 12 clips, 2026-12-15, output/compare_new_defaults): not worth it. Against the same run without the
cache (28.21 dB on clips 1-11, 2.69 s/clip): layer mode, all anchors, q=0.7: 25.77 dB, 1.92 s; + depth test 26.10 dB,
2.00 s; splats mode (exact compositing) all anchors 27.21 dB, 2.47 s; splats, reference anchors only 27.83 dB, 2.58 s.
Freezing the motion feature of "static" anchors loses per-clip variation the hash grid otherwise gives them, and the
layer's front-to-back approximation is far worse than the one-off probe (utils/static_probe.py) suggested.

From iteration CLIPGS_STATIC_AT (default PRUNE_AT, i.e. right after the joint prune) on:
  * static anchors: the lowest-q share of anchors by image motion (per anchor, the largest blurred motion difference
    at its projected centre over every CLIPGS_STATIC_STEP-th training view of the clip, scale CLIPGS_STATIC_SCALE;
    anchors that project onto moving pixels in ANY camera count as moving, whether in front of or behind the motion);
  * their motion-grid feature is fixed at the clip's middle frame time (time-independent), so their decoded children
    are constants: decoded once (no hash-grid query, no decoder MLPs, no gradients for them in this clip);
  * per camera and training scale, those children are rasterised ONCE into a static image (with the background
    colour behind them); every training render then rasterises only the dynamic anchors' children OVER that image
    (the accel rasteriser's per-pixel background: out = C_dyn + T_dyn * static image, exact gradients for the
    dynamic children). Approximation: within a pixel, dynamic content is composited in front of the static layer;
    since static anchors are the ones that never project onto moving pixels, the two layers rarely overlap.
  * the anchor optimiser's row mask drops the static residual anchors (no momentum drift away from the cache), and
    their carry score (CLIPGS_CARRY_SCORE) still accumulates as if they had been rendered (frozen opacities).
The clip is saved with history/point/{clip}.static.pt (which anchors are static and their fixed motion features),
and every later render of the clip (test views, videos) decodes them the same way (scene/gaussian_model_of_source.py
load_ply_source_clip, gaussian_renderer.generate_full_neural_gaussians). Installed by lossspawn/train_carry.py; the
training loop (trainSourceClip.py) calls train_view(). Needs CLIPGS_RASTERIZER=accel, CLIPGS_FAST_NGS=1 and
CLIPGS_GPU_IMAGES=1.
"""
import os
import time

import numpy as np
import torch

SHARE = float(os.environ.get('CLIPGS_STATIC', '0'))
AT = int(os.environ.get('CLIPGS_STATIC_AT', os.environ.get('PRUNE_AT', '50')))
STEP = int(os.environ.get('CLIPGS_STATIC_STEP', '4'))
SCALE = int(os.environ.get('CLIPGS_STATIC_SCALE', '0'))   # 0: the coarsest training scale
# CLIPGS_STATIC_REF=1 (default): only reference anchors can be static. Reference anchors are never optimised in a source
# clip, so caching them costs only their time variation; this clip's residual anchors keep training (freezing them
# after PRUNE_AT=50 left them undertrained and the loss accumulated over clips through the carry-over: -2.4 dB on 10 s)
REF_ONLY = os.environ.get('CLIPGS_STATIC_REF', '1') == '1'
# CLIPGS_STATIC_MODE: layer (cached static image per camera, dynamic children composited over it, with a depth test:
# dynamic children behind the static layer where it is opaque are hidden) | splats (exact: the cached static children
# are rasterised together with the dynamic ones every iteration; saves only their hash-grid query and decoding)
MODE = os.environ.get('CLIPGS_STATIC_MODE', 'layer')
OCC_ALPHA = float(os.environ.get('CLIPGS_STATIC_OCC_ALPHA', '0.5'))   # layer: static alpha above which it occludes
OCC_MARGIN = float(os.environ.get('CLIPGS_STATIC_OCC_MARGIN', '0.02'))   # ... children deeper than (1 + margin) x its depth


def enabled():
    return SHARE > 0


def active(pc, clip):
    return getattr(pc, '_static_clip', None) == int(clip) and getattr(pc, '_static_sel', None) is not None


@torch.no_grad()
def motion_score(pc, gv, s, step):
    """per anchor: the largest blurred image motion difference at its projected centre over every step-th view."""
    xyz = pc.get_anchor
    h = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1)
    score = torch.zeros(xyz.shape[0], device=xyz.device)
    for i in sorted(gv.full)[::step]:
        d = (gv.weight(i, s) - 1) / gv.alpha
        cam = gv.views[s][i]
        p = h @ cam.full_proj_transform
        ok = p[:, 3] > 1e-6
        ndc = p[:, :2] / p[:, 3:4].clamp(min=1e-6)
        ok &= (ndc.abs() <= 1).all(1)
        d = d[None, None] if d.dim() == 2 else d.mean(0, keepdim=True)[None]
        val = torch.nn.functional.grid_sample(d, ndc[None, None].float(), align_corners=False)[0, 0, 0]
        score = torch.maximum(score, val * ok)
    return score


class _T:   # a stand-in camera for generate_neural_gaussians_fast (it only reads .time)
    def __init__(self, t):
        self.time = t


@torch.no_grad()
def activate(pc, gv, clip):
    from utils.fast_ngs import generate_neural_gaussians_fast, hash_field_nosync
    torch.cuda.synchronize(); t0 = time.perf_counter()
    times = sorted({float(c.time.item() if torch.is_tensor(c.time) else c.time) for c in gv.full.values()})
    t_mid = times[len(times) // 2]
    s = SCALE if SCALE in gv.views else max(gv.views)
    score = motion_score(pc, gv, s, STEP)
    n_ref = pc.referenceClipGaussianModel.get_anchor.shape[0]
    if REF_ONLY:   # SHARE of the reference anchors
        sel = torch.zeros_like(score, dtype=torch.bool)
        sel[:n_ref] = score[:n_ref] <= torch.quantile(score[:n_ref], SHARE)
    else:
        sel = score <= torch.quantile(score, SHARE)
    dy, _ = hash_field_nosync(pc.dynamic_module, pc.get_anchor, t_mid)
    pc._static_sel, pc._static_dy, pc._static_clip = sel, dy, int(clip)
    xyz, color, opacity, scaling, rot, neural_opacity, _ = generate_neural_gaussians_fast(_T(t_mid), pc, sel)
    pc._static_splats = (xyz, color, opacity, scaling, rot)
    pc._static_all = (xyz, color, opacity, scaling, rot, neural_opacity)
    pc._static_pos = torch.cumsum(sel.long(), 0) - 1      # anchor -> its row block in the cached children
    osum = torch.zeros(sel.shape[0], device=sel.device)
    osum[sel] = neural_opacity.view(-1, pc.n_offsets).clamp(min=0).sum(1)
    pc._static_osum = osum
    pc._static_imgs = {}
    pc._static_builds = 0
    torch.cuda.synchronize()
    print(f'[static] clip {clip} it {AT}: {int(sel.sum())} of {sel.shape[0]} anchors static ({SHARE:.0%} {'of reference ' if REF_ONLY else ''}by motion at 1/{s}, '
          f'{sel[:n_ref].float().mean().item():.0%} of reference, {sel[n_ref:].float().mean().item():.0%} of residual), '
          f'{xyz.shape[0]} cached children, feature at t={t_mid:.3f}; set-up {time.perf_counter() - t0:.3f} s', flush=True)


@torch.no_grad()
def _static_image(pc, cam, pipe, bg):
    from gaussian_renderer import render_splats
    img, alpha, invd = render_splats(cam, pc._static_splats, pipe, bg, aux=True)
    invd = invd / alpha.clamp(min=1e-6)                 # normalised expected inverse depth of the static layer
    occ = torch.where(alpha > OCC_ALPHA, invd, torch.zeros_like(invd))   # 0: not opaque here, nothing is hidden
    return img, occ


def _occluder(cam, occ):
    """-> f(xyz) = 1 for dynamic children in front of the static layer (or where it is not opaque), 0 behind it."""
    P, V = cam.full_proj_transform, cam.world_view_transform

    def f(xyz):
        with torch.no_grad():
            h = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1)
            p = h @ P
            ndc = p[:, :2] / p[:, 3:4].clamp(min=1e-6)
            z = (h @ V)[:, 2]
            s_inv = torch.nn.functional.grid_sample(occ[None, None], ndc[None, None].float(), mode='nearest',
                                                    padding_mode='zeros', align_corners=False)[0, 0, 0]
            behind = (z > 0) & (s_inv > 0) & (z * s_inv > 1 + OCC_MARGIN)   # z > (1 + margin) / s_inv
            return (~behind).float()
    return f


def train_view(pc, gv, view_idx, s, cam, vis, pipe, bg):
    """-> (visible mask of the dynamic anchors, background image = the cached static layer of this camera)."""
    sel = pc._static_sel
    if MODE == 'splats':
        img = bg
        rows = (pc._static_pos[(vis & sel).nonzero().view(-1)][:, None] * pc.n_offsets +
                torch.arange(pc.n_offsets, device=sel.device)).view(-1)
        pc._static_extra = rows
    else:
        key = (gv.group[view_idx], s)
        c = pc._static_imgs.get(key)
        if c is None:
            c = pc._static_imgs[key] = _static_image(pc, cam, pipe, bg)
            pc._static_builds += 1
        img = c[0]
        pc._static_occ = _occluder(cam, c[1])
    if getattr(pc, '_carry_acc', None) is not None and pc._carry_acc.shape[0] == sel.shape[0]:
        pc._carry_acc += pc._static_osum * vis     # what the static anchors would have added (frozen opacities)
    dyn = vis & ~sel
    from utils.fast_adam import MaskedAdam
    if isinstance(getattr(pc, 'optimizer', None), MaskedAdam):
        n_ref = pc.referenceClipGaussianModel.get_anchor.shape[0]
        pc.optimizer.row_mask = dyn[n_ref:].contiguous()
    return dyn, img


def _loop_locals():
    import sys
    fr = sys._getframe(2)
    while fr is not None and fr.f_code.co_name != 'scene_reconstruction':
        fr = fr.f_back
    return fr.f_locals


def save_path(model_path, clip):
    return os.path.join(model_path, 'history', 'point', f'{clip}.static.pt')


def load(pc, path):
    """load_ply_source_clip: the clip's static anchors and their fixed motion features (None if the file is absent)."""
    f = os.path.splitext(path)[0] + '.static.pt'
    if not os.path.exists(f) or os.environ.get('CLIPGS_STATIC_IGNORE', '0') == '1':   # debug: time-varying features
        pc._static_sel = pc._static_dy = None
        return
    d = torch.load(f, map_location='cuda')
    sel = d['sel'].bool()
    dy = torch.zeros(sel.shape[0], d['dy'].shape[1], device='cuda', dtype=d['dy'].dtype)
    dy[sel] = d['dy']
    pc._static_sel, pc._static_dy = sel, dy
    print(f'[static] clip {pc.clip_id}: {int(sel.sum())} of {sel.shape[0]} anchors static ({f})')


def install():
    from scene import SourceClipGaussianModel
    orig_lr = SourceClipGaussianModel.update_learning_rate

    def update_learning_rate(self, iteration, *a, **k):
        out = orig_lr(self, iteration, *a, **k)    # the joint prune (PRUNE_AT) runs in here
        if iteration == 0:
            self._static_sel = self._static_dy = self._static_clip = self._static_splats = None
            self._static_extra = self._static_occ = None
            self._static_imgs = None
        elif iteration == AT:
            L = _loop_locals()
            if L.get('gpu_views') is not None:
                activate(self, L['gpu_views'], L['cur_clip'])
        return out
    SourceClipGaussianModel.update_learning_rate = update_learning_rate

    orig_save = SourceClipGaussianModel.save_ply_source_clip

    def save_ply_source_clip(self, path):
        out = orig_save(self, path)
        f = save_path(self.model_path, self.clip_id)
        if getattr(self, '_static_sel', None) is not None and getattr(self, '_static_clip', None) == int(self.clip_id):
            sel = self._static_sel
            torch.save({'sel': sel.cpu(), 'dy': self._static_dy[sel].cpu(), 'share': SHARE, 'at': AT}, f)
            print(f'[static] clip {self.clip_id}: cached {self._static_builds} static images; saved {f}', flush=True)
        elif os.path.exists(f):
            os.remove(f)                   # stale file from an earlier run of this clip in the same model dir
        return out
    SourceClipGaussianModel.save_ply_source_clip = save_ply_source_clip
