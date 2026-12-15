"""CLIPGS_FAST_NGS=1: synchronisation-free neural-Gaussian generation for source-clip TRAINING renders.

Same model and the same math as gaussian_renderer.generate_full_neural_gaussians + SpaceTimeHashingField.forward,
restructured so the CPU never has to wait for the GPU (each wait drained the GPU queue; ~20 per iteration):
  * visible anchors are gathered with ONE index computation (visible_mask.nonzero) instead of three boolean
    selections (and their boolean-mask backward scatters);
  * the motion hash field gets the frame time as a Python float (no time[0].item()), and its in-bounds mask is
    applied by clamping + multiplying instead of boolean indexing (identical result: out-of-bounds anchors get
    zero dynamic features and zero dynamic factor, as before);
  * repeat + cat + mask-select + split + the per-child element-wise ops are ONE CUDA kernel, forward and
    backward (submodules/fused-ngs);
  * no opacity compaction: children with neural opacity <= 0 are kept with opacity 0 (ReLU), so no output size
    depends on GPU data. The SnugBox rasteriser gives an opacity-0 Gaussian zero tiles (it is never sorted or
    blended, only preprocessed), and ReLU passes exactly the gradients the mask did. `mask` (opacity > 0) is
    returned so losses/statistics over the selected children stay identical (see trainSourceClip scaling_reg).
Evaluation / render.py renders keep the original path.
"""
import contextlib
import os
import numpy as np
import torch
from fused_ngs import neural_gaussians


def hash_field_nosync(dm, xyz, t):
    """SpaceTimeHashingField.forward(xyz, time) without host syncs. t: the frame time as a Python float."""
    t32 = float(np.float32(t))                       # the original reads it back from a float32 tensor
    with torch.no_grad():
        c = (xyz - dm.xyz_bound_min) / (dm.xyz_bound_max - dm.xyz_bound_min)
        inb = ((c >= 0) & (c <= 1)).all(dim=1, keepdim=True).float()
        c = c.clamp(0, 1)
    n = xyz.shape[0]
    tt = torch.full((n, 1), t32, device=xyz.device, dtype=torch.float32)
    hash_inputs = torch.cat([c, tt], dim=-1)
    f0 = dm.enc_models[0](hash_inputs)
    if dm.levels != 0:
        lvl = int(t32 * dm.levels)
        hash_inputs = torch.cat([c, tt * dm.levels - lvl], dim=-1)
        f1 = dm.enc_models[lvl + 1](hash_inputs)
        out = torch.cat([f0, f1], dim=-1)
    else:
        out = f0
    dyn_feat = out.float() * inb
    dyn_mask = torch.sigmoid(dm.mlp_mask(hash_inputs).float()) * inb
    return dyn_feat, dyn_mask


# CLIPGS_MLP_PREC: precision of the four decoder MLPs' matrix multiplies (outputs are fp32 either way).
#   fp32 (default, unchanged) | tf32 (fp32 storage, tensor-core multiplies with 10-bit mantissa inputs, fp32 sums)
#   | bf16 (autocast: weights and activations in bfloat16, fp32 master weights and fp32 outputs)
MLP_PREC = os.environ.get('CLIPGS_MLP_PREC', 'fp32')
if MLP_PREC == 'tf32':
    torch.backends.cuda.matmul.allow_tf32 = True


def _mlp_precision():
    if MLP_PREC == 'bf16':
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


# CLIPGS_FUSED_DEC=1: the four decoder MLPs (fixed during source clips: no optimizer steps them) as ONE first-layer
# GEMM over the shared input with the bias and ReLU fused (addmm + relu), then the four second layers as ONE GEMM with a
# block-diagonal weight (exact zeros off the blocks). The weights are cast once (bf16 under CLIPGS_MLP_PREC=bf16) and carry no
# gradient, so the backward pass computes only the input gradient: no weight-gradient GEMMs, bias-gradient
# reductions, weight-cast backward or .grad accumulation for weights nobody reads.
FUSED_DEC = os.environ.get('CLIPGS_FUSED_DEC', '0') == '1'
_DEC_CACHE = {}


def _layers(mlp):
    lin = [m for m in mlp.children() if isinstance(m, torch.nn.Linear)] if not isinstance(mlp, torch.jit.ScriptModule) else None
    if lin is None:   # TorchScript Sequential: children are script modules; read the parameters by name
        ps = dict(mlp.named_parameters())
        return (ps['0.weight'], ps['0.bias']), (ps['2.weight'], ps['2.bias'])
    assert len(lin) == 2, mlp
    return (lin[0].weight, lin[0].bias), (lin[1].weight, lin[1].bias)


def _fused_decoder(pc):
    mlps = (pc.get_opacity_mlp, pc.get_color_mlp, pc.get_cov_mlp, pc.get_offset_mlp)
    layers = [_layers(m) for m in mlps]
    key = tuple((id(w1), w1._version, w2._version) for (w1, _), (w2, _) in layers)
    dec = _DEC_CACHE.get('dec')
    if dec is None or dec['key'] != key:
        dt = torch.bfloat16 if MLP_PREC == 'bf16' else torch.float32
        with torch.no_grad():
            w1 = torch.cat([l[0][0] for l in layers]).to(dt).t().contiguous()      # [in, H]
            b1 = torch.cat([l[0][1] for l in layers]).to(dt)
            hs = [l[0][0].shape[0] for l in layers]
            outs = [l[1][0].shape[0] for l in layers]
            w2 = torch.zeros(sum(hs), sum(outs), device=w1.device, dtype=dt)         # block diagonal [H, O]
            r = c = 0
            for l, h, o in zip(layers, hs, outs):
                w2[r:r + h, c:c + o] = l[1][0].t().to(dt)
                r += h; c += o
            b2 = torch.cat([l[1][1] for l in layers]).to(dt)
        dec = dict(key=key, dt=dt, w1=w1, b1=b1, w2=w2, b2=b2, outs=outs)
        _DEC_CACHE['dec'] = dec
    return dec


class _FrozenDecoder(torch.autograd.Function):
    """y = relu(x W1 + b1) W2 + b2 with fixed weights: the backward pass is the input gradient only."""

    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2):
        h = torch._addmm_activation(b1, x, w1)       # cuBLASLt GEMM with the bias + ReLU epilogue
        ctx.save_for_backward(h, w1, w2)
        return torch.addmm(b2, h, w2)

    @staticmethod
    def backward(ctx, gy):
        h, w1, w2 = ctx.saved_tensors
        gh = torch.ops.aten.threshold_backward(gy.to(h.dtype) @ w2.t(), h, 0)
        return gh @ w1.t(), None, None, None, None


def _decode_fused(pc, feat):
    d = _fused_decoder(pc)
    x = feat.to(d['dt'])
    o, c, v, f = _FrozenDecoder.apply(x, d['w1'], d['b1'], d['w2'], d['b2']).split(d['outs'], dim=1)
    return torch.sigmoid(o).float(), torch.sigmoid(c).float(), v.float(), f.float()


def generate_neural_gaussians_fast(viewpoint_camera, pc, visible_mask):
    """-> xyz, color, opacity, scaling, rot (all N_vis * n_offsets rows), neural_opacity [N_vis*K, 1], mask [N_vis*K]."""
    K = pc.n_offsets
    idx = visible_mask.nonzero().view(-1)            # the one remaining sync (compaction of visible anchors)
    anchor = pc.get_anchor.index_select(0, idx)
    sta_feat = pc.get_anchor_feat.index_select(0, idx)
    gscale = pc.get_scaling.index_select(0, idx)
    t = viewpoint_camera.time
    t = float(t.item() if torch.is_tensor(t) else t)
    dy_feat, _ = hash_field_nosync(pc.dynamic_module, anchor, t)
    if getattr(pc, '_static_dy', None) is not None:   # utils/static_probe.py: static anchors' time-independent feature
        dy_feat = torch.where(pc._static_sel.index_select(0, idx)[:, None], pc._static_dy.index_select(0, idx), dy_feat)
    feat = torch.cat([sta_feat, dy_feat], dim=-1) if pc.opt.open_feat_cat else sta_feat + dy_feat
    if FUSED_DEC:
        neural_opacity, color, cov, off = _decode_fused(pc, feat)
        neural_opacity, color = neural_opacity.reshape(-1, 1), color.reshape(-1, 3)
    else:
      with _mlp_precision():
        neural_opacity = pc.get_opacity_mlp(feat).float().reshape(-1, 1)
        color = pc.get_color_mlp(feat).float().reshape(-1, 3)
        cov = pc.get_cov_mlp(feat).float()
        off = pc.get_offset_mlp(feat).float()
    mask = (neural_opacity > 0).view(-1)
    opacity = torch.relu(neural_opacity)
    xyz, scaling, rot = neural_gaussians(anchor, gscale, cov, off, K)
    occ = getattr(pc, '_static_occ', None)
    if occ is not None:   # utils/static_cache.py layer mode: hide dynamic children behind the opaque static layer
        opacity = opacity * occ(xyz)[:, None]
    rows = getattr(pc, '_static_extra', None)
    if rows is not None:  # utils/static_cache.py splats mode: append the cached static children (constants)
        sx = [t.index_select(0, rows) for t in pc._static_all]
        xyz, color, opacity, scaling, rot = (torch.cat([a, b]) for a, b in
                                             zip((xyz, color, opacity, scaling, rot), (sx[0], sx[1], sx[2], sx[3], sx[4])))
        neural_opacity = torch.cat([neural_opacity, sx[5]])
        mask = torch.cat([mask, sx[5].view(-1) > 0])
    return xyz, color, opacity, scaling, rot, neural_opacity, mask
