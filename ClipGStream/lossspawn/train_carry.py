"""Train a ClipGStream source clip with what the previous clip learned carried over (env switches):
  CARRY_FEATURES=1 (default 1): carried anchors keep their trained parameters (below).
  PRUNE_RES=p      (default 0): LightGaussian per-anchor pruning of this clip's residual anchors at iteration
                   PRUNE_AT (500), see lr_with_prune and lossspawn/prune.py (PRUNE_BETA, PRUNE_VIEW_FRAC).
  REF_SUBSET=n     (default 0): keep a random n of the reference anchors from the start of each clip (control
                   for PRUNE_TARGET: same counts, no scores), see apply_ref_subset.
  PRUNE_TARGET=n   (default 0): joint LightGaussian pruning of reference AND residual anchors of this clip down
                   to n anchors in total at iteration PRUNE_AT, scored for free on the training renders of
                   iterations PRUNE_FROM..PRUNE_AT-1 (hit counts replayed from each forward's own buffers), see
                   lr_with_target. The reference anchors this clip keeps are saved as history/point/k.refkeep.npy,
                   which SourceClipGaussianModel.load_ply_sparse_gaussian applies (render.py, next clip's spawn).
  WARM_GRID=1      (default 0): the clip's motion grid (SpaceTimeHashingField: 4D hash grid + mask MLP and
                   its bounding box) starts from clip k-1's trained grid history/FDHash_{k-1}.pth instead of
                   from scratch; it stays fully trainable with a fresh Adam state. Note the grid's time input
                   is clip-relative (0..24/25), so at t=0 it starts from what clip k-1 learned for ITS first frame.

  python lossspawn/train_carry.py <curves_dir> trainSourceClip.py <script args...>

Wraps SourceClipGaussianModel.create_source_anchors_with_reference (ClipGStream's own files are unchanged):
after ClipGStream initialises the residual anchors (features 0, offsets 0, scale from neighbour distance,
opacity 0.1), the first n_carried of them, the anchors spawn.py carried over from clip k-1, get their
trained parameters from clip k-1's residual file history/point/{k-1}.ply: anchor features, offsets,
scaling, opacity and rotation. They stay trainable exactly like every other residual anchor. New anchors
are initialised as ClipGStream does. The motion hash grid is still fresh per clip (unchanged).
Then runs the curve-logging harness (output/.../curves/train_curves.py) on the training script.
"""
import os, runpy, sys

import numpy as np
import torch
from torch import nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from plyfile import PlyData  # noqa: E402
from scene import SourceClipGaussianModel  # noqa: E402

HARNESS = os.path.join(REPO, 'lossspawn', 'train_curves.py')   # copy of output/n3dv_sear_steak-10s-12clips/curves/train_curves.py (+ CURVES_NOMEM)


def arg(name):
    a = sys.argv
    return a[a.index(name) + 1]


def read_residuals(path):
    v = PlyData.read(path).elements[0]
    names = [p.name for p in v.properties]
    col = lambda pre: np.stack([np.asarray(v[n]) for n in sorted([n for n in names if n.startswith(pre)],
                                                                    key=lambda x: int(x.split('_')[-1]))], 1)
    xyz = np.stack([v['x'], v['y'], v['z']], 1)
    off = col('f_offset_')
    off = off.reshape(off.shape[0], 3, -1).transpose(0, 2, 1)           # [N, n_offsets, 3], as load_ply_sparse_gaussian
    return dict(xyz=xyz, feat=col('f_anchor_feat_'), offset=off, opacity=np.asarray(v['opacity'])[:, None],
                scaling=col('scale_'), rotation=col('rot_'))


orig = SourceClipGaussianModel.create_source_anchors_with_reference


def create_with_carry(self, pcd, *a, **k):
    out = orig(self, pcd, *a, **k)
    model_path = arg('-m')
    start = int(sys.argv[sys.argv.index('--frames_start_end') + 1])
    clip = start // int(self.opt.clip_size)
    ply_path = arg('--ply_path')
    idx_file = os.path.join(ply_path, f'{start // 10}.ply.carried_idx.npy')   # SourceClipScene reads ply start//10
    if clip < 2 or not os.path.exists(idx_file):
        print(f'[carry] clip {clip}: nothing to carry'); return out
    idx = np.load(idx_file)
    n = len(idx)
    if n == 0:
        print(f'[carry] clip {clip}: nothing to carry'); return out
    prev = read_residuals(os.path.join(model_path, 'history', 'point', f'{clip - 1}.ply'))
    sel = {key: torch.tensor(val[idx], dtype=torch.float, device='cuda') for key, val in prev.items()}
    # ClipGStream drops residual anchors whose squared neighbour distance is >= 10; carried anchors sit among
    # trained anchors and must all survive, in order, as the first n rows.
    assert self._anchor.shape[0] >= n and torch.allclose(self._anchor[:n].detach(), sel['xyz'], atol=1e-5), \
        'carried anchors are not the first rows of the residual set'
    with torch.no_grad():
        def put(name, val, grad=True):
            p = getattr(self, name).detach().clone()
            assert p[:n].shape == val.shape, (name, p.shape, val.shape)
            p[:n] = val
            setattr(self, name, nn.Parameter(p, requires_grad=grad))
        put('_anchor_feat', sel['feat']); put('_offset', sel['offset']); put('_scaling', sel['scaling'])
        put('_opacity', sel['opacity'], grad=False); put('_rotation', sel['rotation'], grad=False)
    print(f'[carry] clip {clip}: {n} anchors carry their trained parameters from clip {clip - 1}; '
          f'{self._anchor.shape[0] - n} new anchors initialised as usual')
    return out


orig_setup = SourceClipGaussianModel.training_setup


def setup_with_warm_grid(self, *a, **k):
    out = orig_setup(self, *a, **k)
    clip = self.clip_id
    path = os.path.join(arg('-m'), 'history', f'FDHash_{clip - 1}.pth')
    from utils import stream_cache
    kept = stream_cache.get_model(clip - 1, arg('-m'))
    if kept is not None:              # CLIPGS_KEEP_MODEL: the previous clip's trained grid, still in GPU memory
        sd, path = kept.dynamic_module.state_dict(), f'clip {clip - 1} kept in memory (= {path})'
    else:
        sd = torch.load(path, map_location='cuda')
    with torch.no_grad():
        self.dynamic_module.load_state_dict(sd)          # in place: dy_optimizer keeps pointing at the same tensors
    print(f'[warm-grid] clip {clip}: motion grid initialised from {path}')
    return out


PRUNE_RES = float(os.environ.get('PRUNE_RES', '0'))        # fraction of this clip's residual anchors to remove
PRUNE_AT = int(os.environ.get('PRUNE_AT', '500'))          # ... at the start of this iteration
PRUNE_BETA = float(os.environ.get('PRUNE_BETA', '0.1'))    # LightGaussian volume exponent
PRUNE_VIEW_FRAC = float(os.environ.get('PRUNE_VIEW_FRAC', '0.2'))   # share of the clip's training images scored
orig_lr = SourceClipGaussianModel.update_learning_rate


def lr_with_prune(self, iteration, *a, **k):
    """PRUNE_RES > 0: at iteration PRUNE_AT, score every anchor of this clip (lossspawn/prune.py, LightGaussian
    score summed over each anchor's children and over a PRUNE_VIEW_FRAC subset of the clip's training images)
    and remove the lowest-scoring PRUNE_RES fraction of the RESIDUAL anchors. Reference anchors are untouched.
    Training then continues with the remaining anchors; the clip's saved residuals (history/point/k.ply) are the
    pruned set, so the next clip carries from the survivors."""
    if PRUNE_RES > 0 and iteration == PRUNE_AT and not getattr(self, '_pruned', False):
        import json, time
        from lossspawn.prune import anchor_scores, keep_mask_from_scores, prune_residuals, sample_cams
        fr = sys._getframe(1)
        while fr is not None and fr.f_code.co_name != 'scene_reconstruction':
            fr = fr.f_back
        L = fr.f_locals
        t0 = time.perf_counter()
        cams = sample_cams(L['scene'].getTrainCameras(), PRUNE_VIEW_FRAC)
        scores = anchor_scores(self, cams, L['pipe'], clip_id=L['cur_clip'], beta=PRUNE_BETA)
        n_ref = self.referenceClipGaussianModel.get_anchor.shape[0]
        res = scores[n_ref:]
        keep = keep_mask_from_scores(res, PRUNE_RES)
        n_before = int(keep.shape[0])
        prune_residuals(self, keep)
        torch.cuda.synchronize()
        log = dict(clip=int(L['cur_clip']), iteration=iteration, ratio=PRUNE_RES, beta=PRUNE_BETA, views_scored=len(cams),
                   n_reference=int(n_ref), n_residual_before=n_before, n_residual_after=int(keep.sum()),
                   residual_score_share_kept=float(res[keep].sum() / res.sum().clamp(min=1e-30)),
                   residual_zero_score=int((res == 0).sum()), seconds=round(time.perf_counter() - t0, 2))
        os.makedirs(os.path.join(arg('-m'), 'prune'), exist_ok=True)
        json.dump(log, open(os.path.join(arg('-m'), 'prune', f'prune_clip{log["clip"]:02d}.json'), 'w'), indent=1)
        print('[prune-res]', log)
        self._pruned = True
    return orig_lr(self, iteration, *a, **k)


PRUNE_TARGET = int(float(os.environ.get('PRUNE_TARGET', '0')))   # total anchors (reference + residual) to keep
PRUNE_FROM = int(os.environ.get('PRUNE_FROM', '100'))
# PRUNE_MOTION=g (default 0 = off): protect moving anchors. While scoring, each visible anchor's centre is projected
# into the training view and the blurred motion difference d (utils/gpu_views.py, the motion-weighted L1's map) is read
# there; m = its mean over the scored views that saw the anchor. At PRUNE_AT the score becomes score * (1 + g * m / mean m).
PRUNE_MOTION = float(os.environ.get('PRUNE_MOTION', '0'))             # first training iteration whose render is scored
REC = None


@torch.no_grad()
def _accumulate_motion(self, L, vc):
    """PRUNE_MOTION: add the blurred motion difference at each visible anchor's projected centre (previous render)."""
    gv = L.get('gpu_views')
    last = getattr(gv, '_blur_last', None) if gv is not None else None
    # this hook runs at the start of an iteration, after view_idx moved on but before the new view's weight():
    # _blur_last still holds the map of the previous iteration's view, the one render_pkg / viewpoint_cam belong to
    if last is None or tuple(last[2].shape[-2:]) != (int(vc.image_height), int(vc.image_width)):
        return
    d = last[2]                                                    # [1, h, w] at the render's resolution
    vis = L['voxel_visible_mask'].nonzero().view(-1)
    xyz = self.get_anchor.index_select(0, vis)
    P = vc.full_proj_transform.to(xyz.device)
    ph = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ P
    w = ph[:, 3:4]
    ndc = ph[:, :2] / w.clamp(min=1e-7)
    ok = (w[:, 0] > 1e-7) & (ndc.abs() <= 1).all(1)
    val = torch.nn.functional.grid_sample(d[None], ndc.view(1, -1, 1, 2), mode='bilinear', align_corners=False).view(-1)
    self._mot.index_add_(0, vis, val * ok)
    self._mot_n.index_add_(0, vis, ok.float())


def lr_with_target(self, iteration, *a, **k):
    """PRUNE_TARGET > 0. Called at the start of every iteration, when the loop's locals still hold the previous
    iteration's render: for iterations PRUNE_FROM..PRUNE_AT-1 add that render's per-anchor LightGaussian score
    (lossspawn/prune.py: hits x opacity x volume^beta summed over each anchor's children). At PRUNE_AT keep the
    PRUNE_TARGET best-scoring anchors among reference + residual anchors and remove the rest for this clip."""
    import json, time
    from lossspawn.prune import accumulate_train_score, keep_top, prune_residuals
    if PRUNE_TARGET > 0 and not getattr(self, '_pruned', False):
        if iteration == PRUNE_FROM:
            REC.active = True
            self._score = torch.zeros(self.get_anchor.shape[0], device='cuda', dtype=torch.float64)
            self._scored_views = 0; self._t_score = 0.0
            if PRUNE_MOTION > 0:
                self._mot = torch.zeros(self.get_anchor.shape[0], device='cuda')
                self._mot_n = torch.zeros(self.get_anchor.shape[0], device='cuda')
        if PRUNE_FROM < iteration <= PRUNE_AT:
            t0 = time.perf_counter()
            fr = sys._getframe(1)
            while fr is not None and fr.f_code.co_name != 'scene_reconstruction':
                fr = fr.f_back
            L = fr.f_locals
            # hits are pixels of the rendered view; at a reduced training resolution (CLIPGS_RES) scale them to
            # full-resolution pixels so every scored view weighs the same
            vc, full = L['viewpoint_cam'], L['viewpoint_cams'][0]
            px = float(full.image_height * full.image_width) / float(vc.image_height * vc.image_width)
            assert accumulate_train_score(self._score, L['render_pkg'], L['voxel_visible_mask'], REC, PRUNE_BETA,
                                          self.n_offsets, weight=px), f'no hits recorded for the training render of it {iteration - 1}'
            if PRUNE_MOTION > 0:
                _accumulate_motion(self, L, vc)
            self._scored_views += 1
            self._t_score += time.perf_counter() - t0
        if iteration == PRUNE_AT:
            REC.active = False; REC.hits.clear()
            t0 = time.perf_counter()
            n_ref = self.referenceClipGaussianModel.get_anchor.shape[0]
            score = self._score
            mlog = {}
            if PRUNE_MOTION > 0:
                m = self._mot / self._mot_n.clamp(min=1)
                boost = 1 + PRUNE_MOTION * m / m[self._mot_n > 0].mean().clamp(min=1e-12)
                keep_plain = keep_top(score, PRUNE_TARGET)
                score = score * boost.double()
                keep = keep_top(score, PRUNE_TARGET)
                hi = m > torch.quantile(m[self._mot_n > 0], 0.9)          # the 10% most-moving seen anchors
                mlog = dict(prune_motion=PRUNE_MOTION, motion_mean=float(m[self._mot_n > 0].mean()),
                            boost_max=float(boost.max()), kept_changed=int((keep != keep_plain).sum() // 2),
                            top10pct_motion_kept=float(keep[hi].float().mean()), top10pct_motion_kept_plain=float(keep_plain[hi].float().mean()))
                del self._mot, self._mot_n
            else:
                keep = keep_top(score, PRUNE_TARGET)
            keep_ref, keep_res = keep[:n_ref], keep[n_ref:]
            n_res = int(keep_res.shape[0])
            prune_residuals(self, keep_res, keep_ref)
            self._ref_keep = keep_ref.cpu().numpy()
            torch.cuda.synchronize()
            tot = score.sum().clamp(min=1e-30)
            log = dict(clip=int(self.clip_id), iteration=iteration, target=PRUNE_TARGET, scored_from=PRUNE_FROM,
                       views_scored=self._scored_views, beta=PRUNE_BETA,
                       n_reference_before=int(n_ref), n_reference_after=int(keep_ref.sum()),
                       n_residual_before=n_res, n_residual_after=int(keep_res.sum()),
                       score_share_kept=float(score[keep].sum() / tot),
                       reference_score_share=float(score[:n_ref].sum() / tot),
                       zero_score_reference=int((score[:n_ref] == 0).sum()), zero_score_residual=int((score[n_ref:] == 0).sum()),
                       seconds_scoring_hooks=round(self._t_score, 3), seconds_prune=round(time.perf_counter() - t0, 3), **mlog)
            os.makedirs(os.path.join(arg('-m'), 'prune'), exist_ok=True)
            json.dump(log, open(os.path.join(arg('-m'), 'prune', f'prune_clip{log["clip"]:02d}.json'), 'w'), indent=1)
            print('[prune-target]', log)
            del self._score
            self._pruned = True
    return orig_lr(self, iteration, *a, **k)


orig_save_src = SourceClipGaussianModel.save_ply_source_clip


def save_with_refkeep(self, path):
    out = orig_save_src(self, path)
    f = os.path.join(self.model_path, 'history', 'point', f'{self.clip_id}.refkeep.npy')
    if getattr(self, '_ref_keep', None) is not None:
        np.save(f, self._ref_keep)
    elif os.path.exists(f):
        os.remove(f)                       # stale mask from an earlier run of this clip in the same model dir
    return out


ADAM_MODE = os.environ.get('CLIPGS_ADAM', 'torch')          # utils/fast_adam.py: torch | fused | sparse
WARM_GRID = os.environ.get('WARM_GRID', '0') == '1'


def setup_wrapped(self, *a, **k):
    """training_setup, then (WARM_GRID) the warm motion grid and (CLIPGS_ADAM) the faster optimizers."""
    out = (setup_with_warm_grid if WARM_GRID else orig_setup)(self, *a, **k)
    if ADAM_MODE != 'torch':
        from utils.fast_adam import convert_optimizers
        convert_optimizers(self, ADAM_MODE)
        print(f'[adam] clip {self.clip_id}: optimizers -> {ADAM_MODE} '
              f'({type(self.optimizer).__name__}, {type(self.dy_optimizer).__name__})')
    if REF_SUBSET > 0:
        apply_ref_subset(self)
    args = a[0] if a else k.get('training_args')
    lrs = {g['name']: g['lr'] for g in self.optimizer.param_groups}
    print(f'[lr] clip {self.clip_id}: spatial_lr_scale {self.spatial_lr_scale:.4g}, residual anchors {lrs}, '
          f'hash grid {self.dy_scheduler_args(0):.3g} -> {self.dy_scheduler_args(int(args.iterations) - 1):.3g} '
          f'(it 0 -> {int(args.iterations) - 1}), lambda_dssim {args.lambda_dssim}')
    return out


REF_SUBSET = int(float(os.environ.get('REF_SUBSET', '0')))   # keep this many reference anchors, chosen at random
REF_SUBSET_SEED = int(os.environ.get('REF_SUBSET_SEED', '0'))


def apply_ref_subset(self):
    """REF_SUBSET=n: before training starts, keep a uniformly random subset of n reference anchors for this clip
    (the same subset in every clip: fixed seed over the same reference) and drop the rest, as if they had never
    been there. The control for PRUNE_TARGET: same anchor counts, no score-based choice. Saved as k.refkeep.npy."""
    from lossspawn.prune import prune_residuals
    n_ref = self.referenceClipGaussianModel.get_anchor.shape[0]
    assert REF_SUBSET < n_ref, (REF_SUBSET, n_ref)
    g = torch.Generator().manual_seed(REF_SUBSET_SEED)
    keep_ref = torch.zeros(n_ref, dtype=torch.bool)
    keep_ref[torch.randperm(n_ref, generator=g)[:REF_SUBSET]] = True
    keep_ref = keep_ref.cuda()
    prune_residuals(self, torch.ones(self._anchor.shape[0], dtype=torch.bool, device='cuda'), keep_ref)
    self._ref_keep = keep_ref.cpu().numpy()
    print(f'[ref-subset] clip {self.clip_id}: reference {n_ref} -> {REF_SUBSET} (random, seed {REF_SUBSET_SEED}), '
          f'residual {self._anchor.shape[0]}')


def install_visibility_capture():
    """CLIPGS_ADAM=sparse: the training loop's frustum prefilter (gaussian_renderer.prefilter_voxel, called with grad
    enabled; evaluation renders run under no_grad) sets the anchor optimizer's row mask to the visible residuals."""
    import gaussian_renderer as GR
    from utils.fast_adam import MaskedAdam
    orig_pf = GR.prefilter_voxel

    def prefilter_voxel(viewpoint_camera, pc, *a, **k):
        vis = orig_pf(viewpoint_camera, pc, *a, **k)
        if torch.is_grad_enabled() and isinstance(getattr(pc, 'optimizer', None), MaskedAdam):
            n_ref = pc.referenceClipGaussianModel.get_anchor.shape[0]
            pc.optimizer.row_mask = vis[n_ref:].contiguous()
        return vis
    GR.prefilter_voxel = prefilter_voxel        # before runpy: trainSourceClip imports it from gaussian_renderer


if PRUNE_RES > 0 and PRUNE_TARGET > 0:
    raise SystemExit('PRUNE_RES and PRUNE_TARGET are exclusive')
if REF_SUBSET > 0 and (PRUNE_RES > 0 or PRUNE_TARGET > 0):
    raise SystemExit('REF_SUBSET is the no-pruning control: not with PRUNE_RES / PRUNE_TARGET')
if REF_SUBSET > 0:
    SourceClipGaussianModel.save_ply_source_clip = save_with_refkeep
if PRUNE_RES > 0:
    SourceClipGaussianModel.update_learning_rate = lr_with_prune
if PRUNE_TARGET > 0:
    from lossspawn.prune import HitRecorder
    REC = HitRecorder().install()
    SourceClipGaussianModel.update_learning_rate = lr_with_target
    SourceClipGaussianModel.save_ply_source_clip = save_with_refkeep
if os.environ.get('CLIPGS_CARRY_SCORE', '0') == '1':
    _save_before_carry = SourceClipGaussianModel.save_ply_source_clip

    def save_with_carry_score(self, path):
        """also history/point/{clip}.carry_score.npy: the training-time carry score of the residual anchors, in the
        order of the residual file (lossspawn/spawn.py reads it instead of rendering every training view)."""
        out = _save_before_carry(self, path)
        f = os.path.join(self.model_path, 'history', 'point', f'{self.clip_id}.carry_score.npy')
        acc = getattr(self, '_carry_acc', None)
        n_res = self._anchor.shape[0]
        if acc is not None and acc.shape[0] >= n_res:
            np.save(f, acc[acc.shape[0] - n_res:].cpu().numpy())
        elif os.path.exists(f):
            os.remove(f)
        return out
    SourceClipGaussianModel.save_ply_source_clip = save_with_carry_score
if os.environ.get('CARRY_FEATURES', '1') == '1':
    SourceClipGaussianModel.create_source_anchors_with_reference = create_with_carry
if True:   # setup_wrapped also logs the learning rates
    SourceClipGaussianModel.training_setup = setup_wrapped
if ADAM_MODE == 'sparse':
    install_visibility_capture()
if float(os.environ.get('CLIPGS_STATIC', '0')) > 0:   # utils/static_cache.py (after the prune / carry wrappers)
    from utils import static_cache
    static_cache.install()
if os.environ.get('CLIPGS_STATIC_PROBE', '0') == '1':   # debug measurement, utils/static_probe.py
    from utils import static_probe
    static_probe.install()
sys.argv = [HARNESS] + sys.argv[1:]
runpy.run_path(HARNESS, run_name='__main__')
