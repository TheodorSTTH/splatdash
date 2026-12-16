"""Faster optimizer steps for source-clip training (env CLIPGS_ADAM), applied by lossspawn/train_carry.py.

  torch  (default) ClipGStream's optimizers unchanged (torch.optim.Adam, for-each implementation).
  fused  the same two Adam optimizers with fused=True (one CUDA kernel per parameter group).
  sparse anchor optimizer -> MaskedAdam: only the residual anchors visible in the current training view (the
         frustum prefilter's mask, the rows that can have a gradient) are updated, moments included; the other rows
         are left exactly as they are, as in Taming 3DGS / graphdeco's sparse Adam. Unlike graphdeco's kernel the
         update keeps torch Adam's bias correction (with the optimizer's global step count), so visible rows get the
         same step torch Adam would give them. Groups whose lr is 0 (the anchor positions here) are skipped: their
         parameters never move. The motion-grid optimizer uses fused Adam.
"""
import math
import os

import torch

# CLIPGS_ADAMWGS=1: AdamW-GS (Ding et al., "A Step to Decouple Optimization in 3DGS", ICLR 2026, arXiv 2601.16736) on
# top of the masked (sparse) Adam, which already is its first part (invisible rows keep their moments):
#   RSR  Re-State Regularization: every CLIPGS_RSR_EVERY steps, a random CLIPGS_RSR_FRAC of the rows get their moments
#        rescaled, m *= 0.2, v *= 0.04 (alpha2 = alpha1^2, the paper's defaults)
#   DAR  Decoupled Attribute Regularization on the anchor scales (log-scale s, activation exp): visible rows also step
#        by -lr * min(lambda * exp(s) / (sqrt(v_hat) + eps), C), outside the moments (lambda CLIPGS_DAR_SCALE, C
#        CLIPGS_DAR_CLIP). The paper's opacity DAR has no counterpart: the anchors' opacity is not trained here.
ADAMWGS = os.environ.get('CLIPGS_ADAMWGS', '0') == '1'
RSR_EVERY = int(os.environ.get('CLIPGS_RSR_EVERY', '100'))
RSR_FRAC = float(os.environ.get('CLIPGS_RSR_FRAC', '0.1'))
RSR_A1 = float(os.environ.get('CLIPGS_RSR_A1', '0.2'))
DAR_SCALE = float(os.environ.get('CLIPGS_DAR_SCALE', '1e-5'))
DEBUG = os.environ.get('CLIPGS_ADAMWGS_DEBUG', '0') == '1'
DAR_CLIP = float(os.environ.get('CLIPGS_DAR_CLIP', '10'))


class MaskedAdam(torch.optim.Adam):
    """torch.optim.Adam whose step() updates only the rows (dim 0) where `row_mask` is True.
    State layout (step, exp_avg, exp_avg_sq) is torch Adam's, so code that slices optimizer state keeps working.
    Parameters whose first dimension differs from the mask take a normal Adam step."""

    def __init__(self, params, lr=0.0, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, lr=lr, betas=betas, eps=eps)
        self.row_mask = None
        from diff_gaussian_rasterization_accel import _C
        self._kernel = _C.adam_update_masked

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        mask = self.row_mask
        if mask is None:
            return super().step()
        dense = []
        for group in self.param_groups:
            lr, (b1, b2), eps = group['lr'], group['betas'], group['eps']
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.shape[0] != mask.shape[0]:
                    dense.append(p); continue
                if lr == 0.0:
                    continue
                st = self.state[p]
                if len(st) == 0:
                    st['step'] = torch.tensor(0.0)
                    st['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st['step'] += 1
                k = float(st['step'])
                self._kernel(p.data, p.grad.contiguous(), st['exp_avg'], st['exp_avg_sq'], mask, float(lr), b1, b2,
                             eps, 1.0 - b1 ** k, math.sqrt(1.0 - b2 ** k))
                if ADAMWGS:
                    self._adamw_gs(group, p, st, mask, lr, eps, math.sqrt(1.0 - b2 ** k), int(k))
        if dense:
            raise RuntimeError(f'MaskedAdam: {len(dense)} parameters do not match the row mask')
        return None


def _adamw_gs(self, group, p, st, mask, lr, eps, bc2_sqrt, k):
    """AdamW-GS parts 2 and 3 (see ADAMWGS above), without host syncs (dense masked arithmetic over the rows)."""
    if DAR_SCALE > 0 and group.get('name') == 'scaling':
        denom = st['exp_avg_sq'].sqrt() / bc2_sqrt + eps
        reg = (DAR_SCALE * p.data.exp() / denom).clamp_(max=DAR_CLIP)
        p.data.sub_(lr * reg * mask.view(-1, *([1] * (p.dim() - 1))))
        if DEBUG and k in (20, 60, 150, 250):
            vis = mask.bool()
            adam = (st['exp_avg'] / (1 - group['betas'][0] ** k)) / denom
            print(f"[adamw-gs] step {k} scaling rows {int(vis.sum())}/{mask.shape[0]} DAR reg mean {reg[vis].mean().item():.4g} "
                  f"p95 {reg[vis].flatten().quantile(.95).item():.4g} clipped {(reg[vis] >= DAR_CLIP).float().mean().item():.4f} "
                  f"|adam dir| mean {adam[vis].abs().mean().item():.4g} exp(s) mean {p.data[vis].exp().mean().item():.4g}", flush=True)
    if RSR_EVERY > 0 and k % RSR_EVERY == 0 and RSR_FRAC > 0:
        if self._rsr_step != k:                      # one row sample per step, shared by all groups
            self._rsr_step = k
            self._rsr_sel = torch.rand(mask.shape[0], device=p.device) < RSR_FRAC
        sel = self._rsr_sel.view(-1, *([1] * (p.dim() - 1)))
        st['exp_avg'].mul_(torch.where(sel, RSR_A1, 1.0))
        st['exp_avg_sq'].mul_(torch.where(sel, RSR_A1 * RSR_A1, 1.0))


MaskedAdam._adamw_gs = _adamw_gs
MaskedAdam._rsr_step = -1


def _rebuild(opt, cls, **extra):
    # drop the per-group implementation flags torch stores in every group (fused=None, foreach=None): they would
    # override the constructor's fused=True and silently leave the step on the slower for-each path
    groups = [{k: v for k, v in g.items() if k not in ('fused', 'foreach')} for g in opt.param_groups]
    d = opt.defaults
    return cls(groups, lr=d['lr'], betas=d['betas'], eps=d['eps'], **extra)


def convert_optimizers(gaussians, mode):
    """Replace gaussians.optimizer / gaussians.dy_optimizer right after training_setup (state still empty)."""
    if mode == 'torch':
        return
    assert all(len(o.state) == 0 for o in (gaussians.optimizer, gaussians.dy_optimizer)), 'convert before any step'
    if os.environ.get('CLIPGS_HASH_ADAM', '0') == '1':
        # utils/hash_adam.py: the hash grid trains from a persistent fp16 copy; unscale + sanitise + Adam + copy
        # refresh in one kernel (bit-identical to the stock steps). Installed after any warm-grid load.
        from utils.hash_adam import install, HashAdam
        gaussians.dy_optimizer = _rebuild(gaussians.dy_optimizer, HashAdam, mirrors=install(gaussians.dynamic_module))
    else:
        gaussians.dy_optimizer = _rebuild(gaussians.dy_optimizer, torch.optim.Adam, fused=True)
    if mode == 'fused':
        gaussians.optimizer = _rebuild(gaussians.optimizer, torch.optim.Adam, fused=True)
    elif mode == 'sparse':
        gaussians.optimizer = _rebuild(gaussians.optimizer, MaskedAdam)
    else:
        raise ValueError(f'CLIPGS_ADAM={mode!r}: expected torch, fused or sparse')
