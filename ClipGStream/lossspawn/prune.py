"""LightGaussian-style importance pruning, applied per anchor (ClipGStream / Scaffold-GS anchors).

Score of one generated (child) Gaussian g in one training view v (LightGaussian, Fan et al. 2024):
    s_v(g) = hits_v(g) * opacity_v(g) * volume_v(g) ** beta
  hits_v(g)    pixels of view v that g contributes to (alpha >= 1/255 before the pixel saturates; counted by
               the rasterizer's count_hits, which replays renderCUDA's forward rule exactly)
  opacity_v(g) g's neural opacity in that view (decoded by the opacity MLP at that view's time)
  volume_v(g)  product of g's three scales. LightGaussian divides by a percentile volume first; that is one
               constant for all Gaussians, so it does not change the ranking and is left out here.
Anchor score = sum over its (up to 10) children and over the scored views. The lowest-scoring fraction
`ratio` of the candidate anchors is removed.

Library use (residual pruning inside a training run, see train_carry.py: PRUNE_RES):
    scores = anchor_scores(pc, cams, pipe, clip_id, beta)
    prune_residuals(pc, keep_mask)
Command line (reference pruning, once, before the source clips):
    python lossspawn/prune.py --reference <ClipGStream model args> --prune_ratio 0.3 --beta 0.1 --view_frac 0.2
    rewrites <model>/history/point/0.ply with the kept reference anchors (the original is kept as 0.full.ply).
"""
import math, os, sys

import torch
from torch import nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
import diff_gaussian_rasterization_snug as SNUG  # noqa: E402
from gaussian_renderer import prefilter_voxel, generate_full_neural_gaussians  # noqa: E402


def _hits(cam, xyz, color, opacity, scaling, rot, bg):
    """Rasterize like render() does and return per-Gaussian pixel hits [M]."""
    H, W = int(cam.image_height), int(cam.image_width)
    empty = torch.empty(0, device='cuda')
    args = (bg, xyz.contiguous(), color.contiguous(), opacity.contiguous(), scaling.contiguous(), rot.contiguous(),
            1.0, empty, cam.world_view_transform.cuda(), cam.full_proj_transform.cuda(),
            math.tan(cam.FoVx * 0.5), math.tan(cam.FoVy * 0.5), H, W, empty, 1, cam.camera_center.cuda(),
            False, False)
    num_rendered, _, _, geom, binning, img = SNUG._C.rasterize_gaussians(*args)
    return SNUG._C.count_hits(xyz.shape[0], num_rendered, W, H, geom, binning, img)


@torch.no_grad()
def anchor_scores(pc, cams, pipe, clip_id, beta=0.1, bg=None):
    """Per-anchor LightGaussian score over the given cameras (each carries its own time). Returns [N_anchors]."""
    bg = torch.zeros(3, device='cuda') if bg is None else bg
    n = pc.get_anchor.shape[0]
    score = torch.zeros(n, device='cuda', dtype=torch.float64)
    for cam in cams:
        vis = prefilter_voxel(cam, pc, pipe, bg, clip_id=clip_id)
        xyz, color, opacity, scaling, rot, _, mask = generate_full_neural_gaussians(
            cam, pc, visible_mask=vis, is_training=True, clip_id=clip_id, render_mode=False)
        if xyz.shape[0] == 0:
            continue
        hits = _hits(cam, xyz, color, opacity, scaling, rot, bg)
        child = hits.double() * opacity.view(-1).double() * scaling.double().prod(1).clamp(min=1e-30).pow(beta)
        owner = vis.nonzero().view(-1).repeat_interleave(pc.n_offsets)[mask]     # child -> anchor index
        score.index_add_(0, owner, child)
    return score


def keep_mask_from_scores(scores, ratio):
    """True for anchors kept: drop the floor(ratio * n) lowest scores (ties broken by index, deterministic)."""
    n = scores.shape[0]
    n_drop = int(math.floor(ratio * n))
    keep = torch.ones(n, dtype=torch.bool, device=scores.device)
    if n_drop > 0:
        order = torch.argsort(scores, stable=True)
        keep[order[:n_drop]] = False
    return keep


def sample_cams(dataset, view_frac):
    """Every round(1/view_frac)-th training camera of the clip (dataset order), i.e. an even subset of
    views x frames. view_frac = 1 scores all of them."""
    step = max(1, int(round(1.0 / view_frac)))
    return [dataset[i] for i in range(0, len(dataset), step)]


@torch.no_grad()
def prune_residuals(pc, keep):
    """Remove residual anchors where keep is False from a SourceClipGaussianModel during training.
    Unlike SourceClipGaussianModel.prune_anchor this only removes rows: it does not clamp the remaining
    anchors' scaling. Adam state is sliced along. Reference anchors are untouched."""
    n_ref = pc.referenceClipGaussianModel.get_anchor.shape[0]
    assert keep.shape[0] == pc._anchor.shape[0]
    for group in pc.optimizer.param_groups:
        if group['name'] not in ('anchor', 'anchor_feat', 'opacity', 'scaling', 'rotation', 'offset'):
            continue
        old = group['params'][0]
        assert old.shape[0] == keep.shape[0], group['name']
        new = nn.Parameter(old.detach()[keep].clone(), requires_grad=old.requires_grad)
        state = pc.optimizer.state.pop(old, None)
        if state is not None:
            for key in ('exp_avg', 'exp_avg_sq'):
                if key in state:
                    state[key] = state[key][keep]
            pc.optimizer.state[new] = state
        group['params'][0] = new
        setattr(pc, '_' + group['name'], new)
    if pc._offset.shape[0] == keep.shape[0]:                 # _offset is not optimised in source clips
        pc._offset = nn.Parameter(pc._offset.detach()[keep].clone(), requires_grad=pc._offset.requires_grad)
    # per-anchor bookkeeping over [reference + residual] (densification statistics; unused when it is off)
    full_keep = torch.cat([torch.ones(n_ref, dtype=torch.bool, device=keep.device), keep])
    child_keep = full_keep.repeat_interleave(pc.n_offsets)
    for name in ('opacity_accum', 'opacity_max', 'anchor_demon', 'dynamic_mask'):
        t = getattr(pc, name, None)
        if torch.is_tensor(t) and t.shape[0] == full_keep.shape[0]:
            setattr(pc, name, t[full_keep])
    for name in ('grad_max', 'grad_max_points', 'offset_gradient_accum', 'offset_denom'):
        t = getattr(pc, name, None)
        if torch.is_tensor(t) and t.shape[0] == child_keep.shape[0]:
            setattr(pc, name, t[child_keep])
    if hasattr(pc, 'reference_anchors_mask') and torch.is_tensor(pc.reference_anchors_mask) \
            and pc.reference_anchors_mask.shape[0] == full_keep.shape[0]:
        pc.reference_anchors_mask = pc.reference_anchors_mask[full_keep.to(pc.reference_anchors_mask.device)]
    torch.cuda.empty_cache()


def _main_reference():
    """Prune the reference anchors once: score them on the reference clip, write history/point/0.ply."""
    import json, time
    from argparse import ArgumentParser
    import numpy as np
    from plyfile import PlyData
    from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams, get_combined_args  # noqa
    from scene import ReferenceClipGaussianModel, ReferenceClipScene

    parser = ArgumentParser()
    model, pipeline, op, hp = ModelParams(parser), PipelineParams(parser), OptimizationParams(parser), ModelHiddenParams(parser)
    parser.add_argument('--reference', action='store_true')
    parser.add_argument('--configs', type=str)
    parser.add_argument('--prune_ratio', type=float, required=True)
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--view_frac', type=float, default=0.2)
    parser.add_argument('--iteration', type=int, default=1000)
    parser.add_argument('--frames_start_end', type=int, nargs=2, default=[0, 25])
    args = parser.parse_args()
    if args.configs:
        import mmcv
        from utils.general_utils import merge_hparams
        args = merge_hparams(args, mmcv.Config.fromfile(args.configs))
    dataset, opt, hyper, pipe = model.extract(args), op.extract(args), hp.extract(args), pipeline.extract(args)
    T0 = time.perf_counter()
    torch.set_grad_enabled(False)
    pc = ReferenceClipGaussianModel(hyper, opt, dataset.feat_dim, 10, dataset.voxel_size, dataset.update_depth,
                                    dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank,
                                    dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist,
                                    dataset.add_color_dist, frames_start_end=list(args.frames_start_end),
                                    iteration=args.iteration, model_path=dataset.model_path)
    scene = ReferenceClipScene(dataset, pc, frames_start_end=list(args.frames_start_end), load_iteration=args.iteration,
                               shuffle=False)
    for m in (pc.get_opacity_mlp, pc.get_color_mlp, pc.get_cov_mlp, pc.get_offset_mlp):
        m.eval()
    cams = sample_cams(scene.getTrainCameras(), args.view_frac)
    scores = anchor_scores(pc, cams, pipe, clip_id=0, beta=args.beta)
    keep = keep_mask_from_scores(scores, args.prune_ratio).cpu().numpy()

    path = os.path.join(dataset.model_path, 'history', 'point', '0.ply')
    full = os.path.join(dataset.model_path, 'history', 'point', '0.full.ply')
    if not os.path.exists(full):
        os.replace(path, full)
    ply = PlyData.read(full)
    v = ply['vertex']
    assert len(v.data) == keep.shape[0], (len(v.data), keep.shape)   # 0.ply rows == loaded anchors, in order
    xyz = np.stack([v['x'], v['y'], v['z']], 1)
    assert np.allclose(xyz, pc.get_anchor.detach().cpu().numpy(), atol=1e-6), '0.ply anchors differ from the loaded model'
    v.data = v.data[keep]
    ply.write(path)
    s = scores.cpu().numpy()
    log = dict(n_before=int(keep.shape[0]), n_after=int(keep.sum()), ratio=args.prune_ratio, beta=args.beta,
               views_scored=len(cams), score_share_kept=float(s[keep].sum() / max(s.sum(), 1e-30)),
               zero_score_anchors=int((s == 0).sum()), seconds=round(time.perf_counter() - T0, 1))
    json.dump(log, open(os.path.join(dataset.model_path, 'prune_reference.json'), 'w'), indent=1)
    print('[prune-ref]', log)


if __name__ == '__main__':
    _main_reference()
