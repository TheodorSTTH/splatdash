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
    feat = torch.cat([sta_feat, dy_feat], dim=-1) if pc.opt.open_feat_cat else sta_feat + dy_feat
    with _mlp_precision():
        neural_opacity = pc.get_opacity_mlp(feat).float().reshape(-1, 1)
        color = pc.get_color_mlp(feat).float().reshape(-1, 3)
        cov = pc.get_cov_mlp(feat).float()
        off = pc.get_offset_mlp(feat).float()
    mask = (neural_opacity > 0).view(-1)
    opacity = torch.relu(neural_opacity)
    xyz, scaling, rot = neural_gaussians(anchor, gscale, cov, off, K)
    return xyz, color, opacity, scaling, rot, neural_opacity, mask
