"""Gradient sanitising in one pass.

The training loops used to run, per motion-grid parameter and per iteration:
    if torch.isnan(g).any(): pass      # full read pass + reduction + a GPU->CPU sync; result unused
    g.nan_to_num_()                    # read+write pass (NaN -> 0, +-inf -> +-float max)
    torch.clamp_(g, -1000, 1000)       # read+write pass
sanitize_grads_ gives the bit-identical result (NaN -> 0, everything else clamped to [-1000, 1000], so
+-inf -> +-1000 as before) with one fused read+write pass and no host sync. The kernel is compiled at
runtime by NVRTC through torch's jiterator (no host C compiler needed); if that is unavailable it falls
back to the two original torch ops.
"""
import torch

_CODE = """
template <typename T> T sanitize_grad(T x, T lo, T hi) {
    if (x != x) return T(0);
    return x < lo ? lo : (x > hi ? hi : x);
}
"""
_fn = None
_jit_ok = True


def _fused(g, lo, hi):
    global _fn, _jit_ok
    if _fn is None:
        _fn = torch.cuda.jiterator._create_jit_fn(_CODE, lo=-1000.0, hi=1000.0)
    return _fn(g, lo=lo, hi=hi)


def sanitize_grads_(params, lo: float = -1000.0, hi: float = 1000.0):
    """NaN -> 0 and clamp to [lo, hi] for every .grad of params, replacing each grad tensor."""
    global _jit_ok
    for p in params:
        g = p.grad
        if g is None:
            continue
        if _jit_ok and g.is_cuda and g.dtype in (torch.float32, torch.float16):
            try:
                p.grad = _fused(g, lo, hi)
                continue
            except Exception as e:  # NVRTC missing / unsupported: use the original ops from now on
                print(f"[grad_utils] fused sanitising unavailable ({type(e).__name__}: {e}); using torch ops")
                _jit_ok = False
        g.nan_to_num_()
        torch.clamp_(g, lo, hi)
