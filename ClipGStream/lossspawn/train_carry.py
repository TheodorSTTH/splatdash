"""Train a ClipGStream source clip with what the previous clip learned carried over (env switches):
  CARRY_FEATURES=1 (default 1): carried anchors keep their trained parameters (below).
  PRUNE_RES=p      (default 0): LightGaussian per-anchor pruning of this clip's residual anchors at iteration
                   PRUNE_AT (500), see lr_with_prune and lossspawn/prune.py (PRUNE_BETA, PRUNE_VIEW_FRAC).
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

HARNESS = os.path.join(REPO, 'output', 'n3dv_sear_steak-10s-12clips', 'curves', 'train_curves.py')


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


if PRUNE_RES > 0:
    SourceClipGaussianModel.update_learning_rate = lr_with_prune
if os.environ.get('CARRY_FEATURES', '1') == '1':
    SourceClipGaussianModel.create_source_anchors_with_reference = create_with_carry
if os.environ.get('WARM_GRID', '0') == '1':
    SourceClipGaussianModel.training_setup = setup_with_warm_grid
sys.argv = [HARNESS] + sys.argv[1:]
runpy.run_path(HARNESS, run_name='__main__')
