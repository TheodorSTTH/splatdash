"""CLIPGS_STATIC_PROBE=1 (debug, measurement only): how much of a source clip is static, and what caching it could save.

At iteration CLIPGS_PROBE_IT (default 150) of clip CLIPGS_PROBE_CLIP (default 3) every anchor is decoded (motion hash
grid + the fixed decoder MLPs) at each frame time of the clip. Per anchor, the largest change over the clip of its
children's colour, opacity and position (in units of the child's own size) against the clip's middle frame -> the
share of anchors that would count as static at several thresholds. Then, for the current training view, wall time of
decode + render + backward with all visible anchors vs only the dynamic ones (the upper bound of a cached static
layer), and of the decode alone. The probe's gradients are discarded (zero_grad), so training continues unchanged.
Installed by lossspawn/train_carry.py.
"""
import os
import sys
import time

import torch

PROBE_IT = int(os.environ.get('CLIPGS_PROBE_IT', '150'))
PROBE_CLIP = int(os.environ.get('CLIPGS_PROBE_CLIP', '3'))
THRESH = (0.005, 0.01, 0.02, 0.05, 0.1)


def _loop_locals():
    fr = sys._getframe(2)
    while fr is not None and fr.f_code.co_name != 'scene_reconstruction':
        fr = fr.f_back
    return fr.f_locals


@torch.no_grad()
def _change(pc, times):
    from utils.fast_ngs import hash_field_nosync, _decode_fused
    from fused_ngs import neural_gaussians
    K = pc.n_offsets
    anchor, sta, gscale = pc.get_anchor, pc.get_anchor_feat, pc.get_scaling
    outs = []
    for t in times:
        dy, _ = hash_field_nosync(pc.dynamic_module, anchor, t)
        feat = torch.cat([sta, dy], -1) if pc.opt.open_feat_cat else sta + dy
        o, c, v, f = _decode_fused(pc, feat)
        xyz, scal, _ = neural_gaussians(anchor, gscale, v, f, K)
        outs.append((o.view(-1, K), c.view(-1, K, 3), xyz.view(-1, K, 3), scal.view(-1, K, 3).max(-1).values))
    mid = outs[len(outs) // 2]
    d = torch.zeros(anchor.shape[0], device=anchor.device)
    parts = {k: torch.zeros_like(d) for k in ('opacity', 'colour', 'position')}
    for o, c, x, _ in outs:
        w = torch.maximum(o, mid[0])                       # weigh child changes by how visible the child is
        do = (o - mid[0]).abs().max(1).values
        dc = ((c - mid[1]).abs().max(-1).values * w).max(1).values
        dx = (((x - mid[2]).norm(dim=-1) / mid[3].clamp(min=1e-6)) * w).max(1).values
        for k, v in (('opacity', do), ('colour', dc), ('position', dx)):
            parts[k] = torch.maximum(parts[k], v)
        d = torch.maximum(d, torch.stack([do, dc, dx]).max(0).values)
    return d, parts


def _time(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def probe(pc, L):
    from gaussian_renderer import render
    from utils.fast_ngs import generate_neural_gaussians_fast
    gv = L['gpu_views']
    times = sorted({float(c.time.item() if torch.is_tensor(c.time) else c.time) for c in gv.full.values()})
    n_ref = pc.referenceClipGaussianModel.get_anchor.shape[0]
    d, parts = _change(pc, times)
    N = d.shape[0]
    print(f'[static-probe] clip {pc.clip_id} it {PROBE_IT}: {N} anchors ({n_ref} reference), {len(times)} frame times', flush=True)
    for name, v in [('all', d)] + list(parts.items()):
        q = torch.quantile(v, torch.tensor([.5, .75, .9, .99], device=v.device)).tolist()
        print(f'[static-probe]   {name:8s} change quantiles 50/75/90/99%: ' + ' '.join(f'{x:.4f}' for x in q), flush=True)
    for th in THRESH:
        s = d < th
        print(f'[static-probe]   static at max change < {th}: {s.float().mean().item():.3f} of all, '
              f'{s[:n_ref].float().mean().item():.3f} of reference, {s[n_ref:].float().mean().item():.3f} of residual', flush=True)
    vc, vis = L['viewpoint_cam'], L['voxel_visible_mask']
    pipe, bg = L['pipe'], L['background']

    def rend(mask):
        def f():
            out = render(vc, pc, pipe, bg, visible_mask=mask, clip_id=pc.clip_id)
            out['render'].mean().backward()
        return f

    def dec(mask):
        def f():
            out = generate_neural_gaussians_fast(vc, pc, mask)
            sum(t.float().sum() for t in out[:5]).backward()
        return f
    base_r, base_d = _time(rend(vis)), _time(dec(vis))
    print(f'[static-probe]   view {vc.image_width}x{vc.image_height}, {int(vis.sum())} visible anchors: '
          f'render+backward {base_r:.2f} ms, decode+backward {base_d:.2f} ms', flush=True)
    for th in THRESH:
        m = vis & (d >= th)
        print(f'[static-probe]   dynamic only (change >= {th}, {int(m.sum())} visible): render+backward '
              f'{_time(rend(m)):.2f} ms, decode+backward {_time(dec(m)):.2f} ms', flush=True)
    _frozen_static(pc, L, gv, times, rend)
    for o in (pc.optimizer, pc.dy_optimizer):
        o.zero_grad(set_to_none=True)


@torch.no_grad()
def _motion_score(pc, gv, s, step=4):
    """per anchor: the largest blurred image motion difference at its projected centre over every step-th training
    view of the clip (anchors behind moving things count as moving too: conservative)."""
    xyz = pc.get_anchor
    h = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1)
    score = torch.zeros(xyz.shape[0], device=xyz.device)
    for i in sorted(gv.full)[::step]:
        w = gv.weight(i, s)
        d = (w - 1) / gv.alpha
        cam = gv.views[s][i]
        p = h @ cam.full_proj_transform
        ok = p[:, 3] > 1e-6
        ndc = p[:, :2] / p[:, 3:4].clamp(min=1e-6)
        ok &= (ndc.abs() <= 1).all(1)
        val = torch.nn.functional.grid_sample(d[None, None] if d.dim() == 2 else d[None], ndc[None, None].float(),
                                              align_corners=False)[0, 0, 0] if d.dim() == 2 else \
            torch.nn.functional.grid_sample(d[None], ndc[None, None].float(), align_corners=False)[0].mean(0)[0]
        score = torch.maximum(score, val * ok)
    return score


@torch.no_grad()
def _frozen_static(pc, L, gv, times, rend_timer):
    from gaussian_renderer import render
    from utils.fast_ngs import hash_field_nosync
    from utils.image_utils import psnr
    s = 2 if 2 in gv.views else min(gv.views)
    score = _motion_score(pc, gv, s)
    dy_mid, _ = hash_field_nosync(pc.dynamic_module, pc.get_anchor, times[len(times) // 2])
    views = sorted(gv.full)[::max(1, len(gv.full) // 40)]
    pipe, bg = L['pipe'], L['background']

    def evaluate():
        a, m = [], []
        for i in views:
            v = gv.view(i, s)
            vis = __import__('gaussian_renderer').prefilter_voxel(v, pc, pipe, bg, clip_id=pc.clip_id)
            img = render(v, pc, pipe, bg, visible_mask=vis, clip_id=pc.clip_id)['render'].clamp(0, 1)
            gt = v.original_image
            a.append(psnr(img[None], gt[None]).mean().item())
            d = (gv.weight(i, s) - 1) / gv.alpha
            mask = (d > 0.02).float()
            if mask.sum() > 100:
                mse = (((img - gt) ** 2).mean(0) * mask).sum() / mask.sum()
                m.append((-10 * torch.log10(mse)).item())
        return sum(a) / len(a), (sum(m) / len(m) if m else float('nan'))
    base = evaluate()
    print(f'[static-probe] frozen-static test on {len(views)} training views at 1/{s}: normal PSNR {base[0]:.3f} '
          f'(moving pixels {base[1]:.3f}); anchor motion score quantiles 50/70/85/95%: ' +
          ' '.join(f'{x:.4f}' for x in torch.quantile(score, torch.tensor([.5, .7, .85, .95], device=score.device)).tolist()), flush=True)
    vc_vis = L['voxel_visible_mask']
    for q in (0.5, 0.7, 0.85, 0.95):
        sel = score <= torch.quantile(score, q)
        pc._static_sel, pc._static_dy = sel, dy_mid
        r = evaluate()
        pc._static_sel = pc._static_dy = None
        with torch.enable_grad():
            t_dyn = _time(rend_timer(vc_vis & ~sel))
        print(f'[static-probe]   static = lowest {q:.0%} motion ({int(sel.sum())} anchors, {sel[:pc.referenceClipGaussianModel.get_anchor.shape[0]].float().mean().item():.2f} of reference): '
              f'frozen PSNR {r[0]:.3f} ({r[0] - base[0]:+.3f}), moving {r[1]:.3f} ({r[1] - base[1]:+.3f}); '
              f'dynamic-only render+backward {t_dyn:.2f} ms', flush=True)


def install():
    from scene import SourceClipGaussianModel
    orig = SourceClipGaussianModel.update_learning_rate

    def wrapped(self, iteration, *a, **k):
        if iteration == PROBE_IT and int(self.clip_id) == PROBE_CLIP and not getattr(self, '_probed', False):
            self._probed = True
            probe(self, _loop_locals())
        return orig(self, iteration, *a, **k)
    SourceClipGaussianModel.update_learning_rate = wrapped
