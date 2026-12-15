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
        if dense:
            raise RuntimeError(f'MaskedAdam: {len(dense)} parameters do not match the row mask')
        return None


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
