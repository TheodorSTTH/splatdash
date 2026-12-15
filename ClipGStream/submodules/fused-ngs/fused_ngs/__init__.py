"""Fused neural-Gaussian glue: xyz / scale / rotation of every child of every visible anchor in one CUDA kernel
(forward and backward). See csrc/ngs.cu for the exact formulas; they match gaussian_renderer's
generate_full_neural_gaussians before its opacity masking."""
import torch
from . import _C


class _NGS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, gscale, cov, off, K):
        anchor, gscale, cov, off = (t.contiguous().float() for t in (anchor, gscale, cov, off))
        xyz, sc, rot = _C.forward(anchor, gscale, cov, off, K)
        ctx.save_for_backward(gscale, cov, off)
        ctx.K = K
        return xyz, sc, rot

    @staticmethod
    def backward(ctx, dxyz, dsc, drot):
        gscale, cov, off = ctx.saved_tensors
        z = lambda g, n: torch.zeros(gscale.shape[0] * ctx.K, n, device=gscale.device) if g is None else g.contiguous()
        da, dg, dc, do = _C.backward(gscale, cov, off, z(dxyz, 3), z(dsc, 3), z(drot, 4), ctx.K)
        return da, dg, dc.view_as(cov), do.view_as(off), None


def neural_gaussians(anchor, gscale, cov, off, K):
    """anchor [N,3], gscale [N,6] (activated anchor scaling), cov [N,K*7] (cov MLP), off [N,K*3] (offset MLP)
    -> xyz, scaling, rotation, each [N*K, 3/3/4]."""
    return _NGS.apply(anchor, gscale, cov, off, K)
