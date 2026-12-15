"""CLIPGS_HASH_ADAM=1: the motion hash grid's optimizer step in one pass (fused_ngs._adam, csrc/hash_adam.cu).

tiny-cuda-nn keeps the hash grid as an fp32 master vector (63M values on GZ) and trains it in half precision.
The stock path makes five full passes over that vector per iteration besides Adam's own:
  forward   params.to(half)                      (tcnn Module.forward)
  backward  raw_grad16 / loss_scale              (tcnn _module_function_backward)
            float(grad16)                        (autograd, backward of .to(half))
            NaN -> 0, clamp to +-1000            (utils/grad_utils.sanitize_grads_)
  step      torch fused Adam on the fp32 master
install() gives each large tcnn module a persistent fp16 copy of its parameters that the forward uses directly,
and keeps the raw (loss-scaled) fp16 gradient on that copy. HashAdam.step then does unscale + sanitise + Adam +
refresh of the fp16 copy in one kernel, with the arithmetic of the stock path (see csrc/hash_adam.cu).
Smaller parameters of the same optimizer (mlp_mask) take a normal fused Adam step and are sanitised as before.
The master fp32 vector stays the module's parameter, so state_dict / saving / loading are unchanged.
"""
import os
import types

import torch
import tinycudann.modules as tm

from fused_ngs import _adam

MIN_NUMEL = 1_000_000          # only the hash-grid modules; the small tcnn MLPs keep the stock path
GRAD_LO, GRAD_HI = -1000.0, 1000.0   # utils/grad_utils.sanitize_grads_ bounds
STATS = os.environ.get('CLIPGS_HASH_STATS', '0') == '1'
LAZY = os.environ.get('CLIPGS_HASH_LAZY', '0') == '1'   # sparse step: skip entries whose gradient is exactly 0 (csrc/hash_adam.cu)


class _HalfParamsFn(torch.autograd.Function):
    """tcnn's _module_function with the parameters given in half precision and the parameter gradient returned
    as tcnn computes it (fp16, multiplied by loss_scale); first-order gradients only."""

    @staticmethod
    def forward(ctx, native, x, p16, loss_scale):
        ctx.set_materialize_grads(False)
        native_ctx, out = native.fwd(x, p16)
        ctx.save_for_backward(x, p16, out)
        ctx.native, ctx.native_ctx, ctx.loss_scale = native, native_ctx, loss_scale
        return out

    @staticmethod
    def backward(ctx, dout):
        if dout is None:
            return None, None, None, None
        x, p16, out = ctx.saved_tensors
        with torch.no_grad():
            ig, pg = ctx.native.bwd(ctx.native_ctx, x, p16, out, dout * ctx.loss_scale)
        ig = None if (ig is None or len(ig.shape) == 0 or not ctx.needs_input_grad[1]) else ig / ctx.loss_scale
        pg = None if (pg is None or len(pg.shape) == 0) else pg
        return None, ig, pg, None


def _forward(self, x):
    """tcnn Module.forward, with self._p16 in place of self.params.to(half)."""
    batch_size = x.shape[0]
    gran = int(tm._C.batch_size_granularity())
    padded = (batch_size + gran - 1) // gran * gran
    x_padded = x if batch_size == padded else torch.nn.functional.pad(x, [0, 0, 0, padded - batch_size])
    out = _HalfParamsFn.apply(self.native_tcnn_module, x_padded.to(torch.float).contiguous(), self._p16, self.loss_scale)
    return out[:batch_size, :self.n_output_dims]


def install(module):
    """Give every large half-precision tcnn module inside `module` a persistent fp16 parameter copy.
    Call after the parameters have their training start values (after any load_state_dict).
    -> {master fp32 parameter: tcnn module}."""
    out = {}
    for mod in module.modules():
        if isinstance(mod, tm.Module) and mod.params.numel() >= MIN_NUMEL and mod.dtype == torch.half:
            mod._p16 = mod.params.detach().half().requires_grad_(True)
            mod.forward = types.MethodType(_forward, mod)
            out[mod.params] = mod
    return out


class HashAdam(torch.optim.Adam):
    """Fused torch Adam for the ordinary parameters; the installed tcnn modules' master parameters are stepped
    from their fp16 copy's gradient by fused_ngs._adam.hash_adam_step. Optimizer state keeps torch's layout."""

    def __init__(self, params, mirrors, lr=0.0, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, lr=lr, betas=betas, eps=eps, fused=True)
        self.mirrors = mirrors

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        super().step()                       # mirrored masters have no .grad: torch skips them
        for group in self.param_groups:
            b1, b2 = group['betas']
            for p in group['params']:
                mod = self.mirrors.get(p)
                if mod is None or mod._p16.grad is None:
                    continue
                st = self.state[p]
                if len(st) == 0:
                    st['step'] = torch.tensor(0.0, dtype=torch.float32)
                    st['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st['step'] += 1
                if STATS and int(st['step']) in (20, 60, 120, 200, 280):   # CLIPGS_HASH_STATS=1: gradient sparsity
                    nz = (mod._p16.grad != 0)
                    n = nz.numel() // 32 * 32
                    print(f"[hash-stats] step {int(st['step'])} n={nz.numel()} nonzero {nz.float().mean().item():.4f} "
                          f"8-chunks {nz[:n].view(-1, 8).any(1).float().mean().item():.4f} "
                          f"32-groups {nz[:n].view(-1, 32).any(1).float().mean().item():.4f}", flush=True)
                _adam.hash_adam_step(p, mod._p16, mod._p16.grad.contiguous(), st['exp_avg'], st['exp_avg_sq'],
                                     float(group['lr']), float(b1), float(b2), float(group['eps']), float(st['step']),
                                     float(mod.loss_scale), GRAD_LO, GRAD_HI, LAZY)

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for mod in self.mirrors.values():
            mod._p16.grad = None
