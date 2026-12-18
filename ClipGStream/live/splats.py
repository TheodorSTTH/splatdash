"""Decode a trained clip into explicit Gaussians and pack them in Spark's PackedSplats layout.

A clip's model on disk (<model>/history, written by trainReferenceClip / trainSourceClip):
  point/0.ply + decoder/          clip 0's anchors and the four decoder MLPs (shared by every clip)
  point/k.ply, point/k.refkeep.npy clip k's own anchors, and which clip-0 anchors it kept (no file: all)
  FDHash_k.pth                    clip k's motion hash grid
Decoding is the training renderer's own code (utils/fast_ngs.generate_neural_gaussians_fast, with the stream's
bf16 fused decoder), for all anchors instead of the visible ones. Nothing depends on the camera: the colour MLP
gets no view direction, so the Gaussians are exact for any viewpoint.

Spark's packed splat (PackedSplats.packedArray, 4 x uint32 = 16 bytes, spark 2.4 setPackedSplat):
  word 0: r | g << 8 | b << 16 | a << 24                         (uint8 each, colour and opacity in [0, 1])
  word 1: half(x) | half(y) << 16
  word 2: half(z) | quatU << 16 | quatV << 24                     (octahedral axis, 8 bits each)
  word 3: sx | sy << 8 | sz << 16 | quatAngle << 24               (log scale: 1 + round((ln s + 12) * 254 / 21))
"""
import argparse
import copy
import math
import os
import struct
import sys
import time
import zlib
from types import SimpleNamespace

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
# the stream trainer's decoder settings (live/pipeline.py stream_env): decode exactly what training rendered
os.environ.setdefault('CLIPGS_MLP_PREC', 'bf16')
os.environ.setdefault('CLIPGS_FUSED_DEC', '1')

LN_MIN, LN_MAX = -12.0, 9.0          # spark DEFAULT_SPLAT_ENCODING
CLIP_SIZE = 25


def load_cfg(model):
    """<model>/cfg_args: the training arguments (an argparse.Namespace repr)."""
    with open(os.path.join(model, 'cfg_args')) as f:
        return eval(f.read(), {'Namespace': argparse.Namespace})


class ClipLoader:
    """Builds clip k's model from <model>/history. Clip 0's anchors and decoder are read once and shared."""

    def __init__(self, model):
        from scene.gaussian_model_of_reference import ReferenceClipGaussianModel
        self.model = model
        self.hist = os.path.join(model, 'history')
        c = self.cfg = load_cfg(model)
        self._ref_args = (c, c, c.feat_dim, c.n_offsets, c.voxel_size, c.update_depth, c.update_init_factor,
                          c.update_hierachy_factor, c.use_feat_bank, c.appearance_dim, c.ratio, c.add_opacity_dist,
                          c.add_cov_dist, c.add_color_dist)
        with torch.no_grad():
            self.ref = ReferenceClipGaussianModel(*self._ref_args, loaded_for_source=True, model_path=model)
        self.n_ref = self.ref._anchor.shape[0]          # clip 0's anchors: the shared rows (see decode_slots)

    def ready(self, k):
        """Clip k's files are complete: its stream record (written after the anchors) and its hash grid
        (CLIPGS_ASYNC_SAVE writes FDHash_k.pth.tmp, then renames it)."""
        if k == 0:
            return os.path.exists(os.path.join(self.hist, 'FDHash_0.pth'))
        return (os.path.exists(os.path.join(self.model, 'stream', f'clip{k:02d}.json'))
                and os.path.exists(os.path.join(self.hist, f'FDHash_{k}.pth')))

    @torch.no_grad()
    def load(self, k):
        from scene.gaussian_model_of_reference import ReferenceClipGaussianModel
        from scene.gaussian_model_of_source import SourceClipGaussianModel
        c = self.cfg
        if k == 0:
            pc = ReferenceClipGaussianModel(*self._ref_args, loaded_for_source=False, model_path=self.model)
            pc.load_ply_sparse_gaussian(os.path.join(self.hist, 'point', '0.ply'))
            pc.load_model(self.model)        # FDHash_0 + decoder
            pc._ref_rows = torch.arange(pc._anchor.shape[0], device='cuda')
            assert pc._anchor.shape[0] == self.n_ref
            return pc
        ref = copy.copy(self.ref)            # load_ply_sparse_gaussian slices the reference (refkeep) by rebinding
        pc = SourceClipGaussianModel(ref, c, c, c.feat_dim, 10, c.voxel_size, c.update_depth, c.update_init_factor,
                                     c.update_hierachy_factor, c.use_feat_bank, c.appearance_dim, c.ratio,
                                     c.add_opacity_dist, c.add_cov_dist, c.add_color_dist,
                                     frames_start_end=[CLIP_SIZE * k, CLIP_SIZE * (k + 1)], clip_id=k,
                                     model_path=self.model)
        pc.load_ply_sparse_gaussian(os.path.join(self.hist, 'point', f'{k}.ply'))
        pc.load_dynamic_module()
        pc.dynamic_module = pc.dynamic_module.cuda()
        f = os.path.join(self.hist, 'point', f'{k}.refkeep.npy')
        keep = torch.from_numpy(np.load(f)).bool() if os.path.exists(f) else torch.ones(self.n_ref, dtype=torch.bool)
        pc._ref_rows = keep.nonzero().view(-1).cuda()
        assert pc._ref_rows.shape[0] == pc.referenceClipGaussianModel._anchor.shape[0]
        return pc


@torch.no_grad()
def decode(pc, i, clip_size=CLIP_SIZE):
    """Frame i of the clip -> xyz [M,3], rgb [M,3], opacity [M], scale [M,3], quat (w, x, y, z) [M,4], all fp32."""
    from utils.fast_ngs import generate_neural_gaussians_fast
    vis = torch.ones(pc.get_anchor.shape[0], dtype=torch.bool, device='cuda')
    xyz, color, opacity, scaling, rot, _, _ = generate_neural_gaussians_fast(SimpleNamespace(time=i / clip_size), pc, vis)
    return xyz, color, opacity.view(-1), scaling, rot


def _quat_oct88r8(q):
    """spark encodeQuatOctXy88R8 for a batch of (w, x, y, z) quaternions -> (u, v, angle) uint8 as int32 [M] each."""
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
    q = torch.where(q[:, :1] < 0, -q, q)
    w, axis = q[:, 0].clamp(-1, 1), q[:, 1:]
    theta = 2 * torch.acos(w)
    n = axis.norm(dim=1, keepdim=True)
    axis = torch.where(n < 1e-6, torch.tensor([1.0, 0, 0], device=q.device), axis / n.clamp_min(1e-12))
    s = axis.abs().sum(dim=1)
    px, py = axis[:, 0] / s, axis[:, 1] / s
    neg = axis[:, 2] < 0
    sgn = lambda v: torch.where(v >= 0, 1.0, -1.0)
    px, py = (torch.where(neg, (1 - py.abs()) * sgn(px), px), torch.where(neg, (1 - px.abs()) * sgn(py), py))
    u = torch.round((px * 0.5 + 0.5) * 255).to(torch.int32)
    v = torch.round((py * 0.5 + 0.5) * 255).to(torch.int32)
    a = torch.round(theta * (255 / math.pi)).to(torch.int32)
    return u, v, a


def _u8(x):
    return torch.round(x.clamp(0, 1) * 255).to(torch.int32)


def _half_bits(x):
    return x.to(torch.float16).view(torch.int16).to(torch.int32) & 0xFFFF


def _ln_scale(s):
    q = torch.round((torch.log(s.clamp_min(1e-30)) - LN_MIN) * (254 / (LN_MAX - LN_MIN))).to(torch.int32) + 1
    return torch.where(s < math.exp(-30), 0, q.clamp(1, 255))


@torch.no_grad()
def pack(xyz, rgb, opacity, scale, quat):
    """-> int32 [M, 4] tensor whose bytes are spark's packedArray (little-endian uint32 words)."""
    r, g, b = _u8(rgb).unbind(1)
    a = _u8(opacity)
    hx, hy, hz = _half_bits(xyz).unbind(1)
    qu, qv, qa = _quat_oct88r8(quat)
    sx, sy, sz = _ln_scale(scale).unbind(1)
    w0 = r | (g << 8) | (b << 16) | (a << 24)
    w1 = hx | (hy << 16)
    w2 = hz | (qu << 16) | (qv << 24)
    w3 = sx | (sy << 8) | (sz << 16) | (qa << 24)
    return torch.stack([w0, w1, w2, w3], dim=1)


@torch.no_grad()
def unpack(p):
    """packed [M, 4] int32 -> (xyz, rgb, opacity, scale, quat (w, x, y, z)), as spark decodes them (for tests)."""
    p = p.to(torch.int64) & 0xFFFFFFFF
    byte = lambda w, s: ((p[:, w] >> s) & 255).float()
    def half(w, s):
        u = (p[:, w] >> s) & 0xFFFF
        return torch.where(u >= 32768, u - 65536, u).to(torch.int16).view(torch.float16).float()
    rgb = torch.stack([byte(0, 0), byte(0, 8), byte(0, 16)], 1) / 255
    opacity = byte(0, 24) / 255
    xyz = torch.stack([half(1, 0), half(1, 16), half(2, 0)], 1)
    sq = torch.stack([byte(3, 0), byte(3, 8), byte(3, 16)], 1)
    scale = torch.where(sq == 0, 0.0, torch.exp((sq - 1) / (254 / (LN_MAX - LN_MIN)) + LN_MIN))
    fx, fy = (byte(2, 16) / 255 - 0.5) * 2, (byte(2, 24) / 255 - 0.5) * 2
    fz = 1 - (fx.abs() + fy.abs())
    t = (-fz).clamp_min(0)
    fx, fy = fx + torch.where(fx >= 0, -t, t), fy + torch.where(fy >= 0, -t, t)
    axis = torch.stack([fx, fy, fz], 1)
    axis = axis / axis.norm(dim=1, keepdim=True)
    half_theta = byte(3, 24) / 255 * math.pi * 0.5
    quat = torch.cat([torch.cos(half_theta)[:, None], axis * torch.sin(half_theta)[:, None]], 1)
    return xyz, rgb, opacity, scale, quat




# ---------------------------------------------------------------------------------------------------------------
# Slots: every Gaussian has a fixed row in the client's buffer. Clip 0's anchors keep theirs across clips
# (row = anchor * n_offsets + child; a clip that pruned an anchor leaves its rows empty), so the change from one
# clip to the next is sent as a delta like any other frame. A clip's own anchors follow, in new rows each clip.
# An empty row is all zeros (alpha 0: spark skips it).

class OwnRows:
    """Row assignment for the clips' own anchors. An anchor carried over unchanged from the previous clip (lossspawn
    keeps about half of them at exactly the same position) keeps its rows, so its change is a small delta; new
    anchors take the rows of anchors that are gone, then new rows at the end. Rows are never given back (the
    buffer only grows), so a client never has to move data."""

    def __init__(self):
        self.xyz = torch.zeros(0, 3, device='cuda')     # anchor position per row block (NaN: free)
        self.carried = 0

    @torch.no_grad()
    def assign(self, anchors):
        """anchors [n, 3] of this clip (own anchors, in model order) -> row block per anchor [n] (long)."""
        n, m = anchors.shape[0], self.xyz.shape[0]
        blk = torch.full((n,), -1, dtype=torch.long, device='cuda')
        if m and n:
            used = torch.isfinite(self.xyz[:, 0])
            old = torch.where(used[:, None], self.xyz, torch.full_like(self.xyz, 1e30))
            nn = [torch.cdist(anchors[i:i + 4096], old).min(1) for i in range(0, n, 4096)]
            d, j = torch.cat([x[0] for x in nn]), torch.cat([x[1] for x in nn])
            hit = d < 1e-6
            # one anchor per block: of several new anchors on one old block, keep the first
            first = torch.full((m,), n, dtype=torch.long, device='cuda')
            first.scatter_reduce_(0, j[hit], torch.nonzero(hit).view(-1), 'amin')
            ok = hit & (first[j] == torch.arange(n, device='cuda'))
            blk[ok] = j[ok]
        self.carried = int((blk >= 0).sum())
        taken = torch.zeros(m, dtype=torch.bool, device='cuda')
        taken[blk[blk >= 0]] = True
        free = torch.nonzero(~taken).view(-1)
        need = torch.nonzero(blk < 0).view(-1)
        k = min(free.shape[0], need.shape[0])
        blk[need[:k]] = free[:k]
        extra = need.shape[0] - k
        if extra > 0:
            blk[need[k:]] = torch.arange(m, m + extra, device='cuda')
        self.xyz = torch.full((m + max(extra, 0), 3), float('nan'), device='cuda')
        self.xyz[blk] = anchors
        return blk


@torch.no_grad()
def decode_slots(pc, n_ref, i, own_blocks, n_blocks, min_alpha=5):
    """Frame i of the loaded clip -> (packed [S, 4] int32, xyz [S, 3]) on the GPU, S = (n_ref + n_blocks) * K.
    own_blocks: the row block of each own anchor (OwnRows.assign). Rows whose 8-bit alpha is below min_alpha
    are empty."""
    K = pc.n_offsets
    xyz, rgb, op, sc, q = decode(pc, i)
    p = pack(xyz, rgb, op, sc, q)
    vis = ((p[:, 0] >> 24) & 255) >= min_alpha
    p = torch.where(vis[:, None], p, 0)
    xyz = torch.where(vis[:, None], xyz, 0)
    kept = pc._ref_rows                       # anchor indices (into clip 0's anchors) this clip kept, in order
    n_kept = kept.shape[0] * K
    ar = torch.arange(K, device='cuda')
    rows = torch.cat([(kept[:, None] * K + ar).view(-1), ((n_ref + own_blocks)[:, None] * K + ar).view(-1)])
    out = torch.zeros((n_ref + n_blocks) * K, 4, dtype=torch.int32, device='cuda')
    oxyz = torch.zeros(out.shape[0], 3, device='cuda')
    out[rows], oxyz[rows] = p, xyz
    return out, oxyz


class ClipDecoder:
    """ClipLoader + OwnRows: load(k) then frame(i) -> (packed, xyz) in stable rows."""

    def __init__(self, model):
        self.L = ClipLoader(model)
        self.own = OwnRows()
        self.pc = None

    @property
    def n_ref_rows(self):
        return self.L.n_ref * self.L.cfg.n_offsets

    def load(self, k):
        self.pc = self.L.load(k)
        n_kept = self.pc._ref_rows.shape[0]
        own_anchors = self.pc.get_anchor[n_kept:] if k else self.pc.get_anchor[:0]
        self.blocks = self.own.assign(own_anchors.detach())
        self.n_blocks = self.own.xyz.shape[0]
        return self.pc

    def frame(self, i):
        return decode_slots(self.pc, self.L.n_ref, i, self.blocks, self.n_blocks)


HEADER = struct.Struct('<4sHHIHHIIdII')    # 40 bytes: magic, version, flags, clip, frame, frames per clip,
#                                           shared rows, own rows, media time, body length, crc32 of the buffer
MAGIC, VERSION = b'CGSP', 1
FLAG_FULL, FLAG_NEW_CLIP = 1, 2


class Encoder:
    """Closed-loop delta coder. `state` is exactly what every in-sync client holds. Each frame, a field of a row is
    updated only when it moved more than its tolerance (colour/opacity steps, world distance, scale/rotation
    steps) or the row appeared/disappeared; the message is the byte-wise change of the buffer (mod 256) in the
    rows that changed (see message()). A FULL message is the state itself (the change from an empty buffer)."""

    def __init__(self, tol_color=24, tol_pos=0.08, tol_shape=12, level=1):
        self.tc, self.tp, self.tq, self.level = tol_color, tol_pos, tol_shape, level
        self.state = self.state_xyz = None
        self.n_ref_rows = self.n_own_rows = 0
        self.clip = -1

    @staticmethod
    def _bytes(p, w, shifts):
        return torch.stack([(p[:, w] >> s) & 255 for s in shifts], 1)

    @torch.no_grad()
    def step(self, clip, frame, fps, packed, xyz, n_ref_rows):
        """Advance to this frame. -> (delta message bytes, the new state (GPU) for full snapshots)."""
        flags = 0
        S = packed.shape[0]
        if self.state is None or n_ref_rows != self.n_ref_rows:
            self.state = torch.zeros_like(packed)
            self.state_xyz = torch.zeros_like(xyz)
            flags |= FLAG_FULL
        if S > self.state.shape[0]:          # more rows (OwnRows grew): the client appends empty rows
            n = S - self.state.shape[0]
            self.state = torch.cat([self.state, torch.zeros(n, 4, dtype=torch.int32, device='cuda')])
            self.state_xyz = torch.cat([self.state_xyz, torch.zeros(n, 3, device='cuda')])
        if clip != self.clip:
            flags |= FLAG_NEW_CLIP
        old, cur = self.state, packed
        vis_old = ((old[:, 0] >> 24) & 255) > 0
        vis_cur = ((cur[:, 0] >> 24) & 255) > 0
        flip = vis_old != vis_cur
        both = vis_old & vis_cur
        dc = (self._bytes(cur, 0, (0, 8, 16, 24)) - self._bytes(old, 0, (0, 8, 16, 24))).abs().amax(1)
        dq = torch.cat([self._bytes(cur, 3, (0, 8, 16, 24)) - self._bytes(old, 3, (0, 8, 16, 24)),
                        self._bytes(cur, 2, (16, 24)) - self._bytes(old, 2, (16, 24))], 1).abs().amax(1)
        dp = (xyz - self.state_xyz).norm(dim=1)
        upd_c = flip | (both & (dc > self.tc))
        upd_p = flip | (both & (dp > self.tp))
        upd_q = flip | (both & (dq > self.tq))
        new = old.clone()
        new[:, 0] = torch.where(upd_c, cur[:, 0], old[:, 0])
        new[:, 1] = torch.where(upd_p, cur[:, 1], old[:, 1])
        new[:, 2] = (torch.where(upd_p, cur[:, 2], old[:, 2]) & 0xFFFF) | (torch.where(upd_q, cur[:, 2], old[:, 2]) & ~0xFFFF)
        new[:, 3] = torch.where(upd_q, cur[:, 3], old[:, 3])
        self.state_xyz = torch.where(upd_p[:, None], xyz, self.state_xyz)
        delta = (new.view(torch.uint8) - old.view(torch.uint8)).view(S, 16)     # uint8 wraps: mod 256
        self.state, self.clip, self.n_ref_rows, self.n_own_rows = new, clip, n_ref_rows, S - n_ref_rows
        msg = self.message(delta, new, flags, clip, frame, fps, n_ref_rows)
        return msg, new

    def message(self, rows_u8, state, flags, clip, frame, fps, n_ref_rows):
        """[S, 16] uint8 (GPU) -> header + deflate(row mask + byte planes of the rows in the mask).
        The mask has one bit per row (row r: bit r % 8 of byte r // 8) for the rows that are not all zero: the
        changed rows of a delta, the non-empty rows of a FULL message. The planes follow: byte b of every masked
        row, for b = 0..15. The header's crc32 is that of the resulting buffer (state, all rows in order), so a
        client can check its reconstruction. Thread-safe (the server makes FULL messages in worker threads while
        the producer encodes)."""
        sel = (rows_u8 != 0).any(1)
        mask = np.packbits(sel.cpu().numpy(), bitorder='little').tobytes()
        planes = rows_u8[sel].t().contiguous().cpu().numpy().tobytes()
        body = zlib.compress(mask + planes, self.level)
        crc = zlib.crc32(state.cpu().numpy().tobytes())
        t = (CLIP_SIZE * clip + frame) / CLIP_SIZE
        return HEADER.pack(MAGIC, VERSION, flags, clip, frame, int(fps), n_ref_rows, rows_u8.shape[0] - n_ref_rows, t,
                           len(body), crc) + body

    def diff(self, state, held, clip, frame, fps):
        """A delta message from a buffer a client holds (an earlier state; fewer or as many rows) to this state:
        how a client that skipped frames catches up. Thread-safe."""
        if held.shape[0] < state.shape[0]:
            held = torch.cat([held, torch.zeros(state.shape[0] - held.shape[0], 4, dtype=torch.int32, device=held.device)])
        delta = (state.view(torch.uint8) - held.view(torch.uint8)).view(-1, 16)
        return self.message(delta, state, 0, clip, frame, fps, self.n_ref_rows)

    def full(self, state, clip, frame, fps):
        """A FULL message for a client joining (or re-syncing) at this frame (state: as step() returned it)."""
        return self.message(state.view(torch.uint8).view(-1, 16), state, FLAG_FULL, clip, frame, fps, self.n_ref_rows)


def clip_frames(fps):
    """Indices in a clip of the frames sent at this rate (25 % fps need not be 0: nearest frames)."""
    n = max(1, min(CLIP_SIZE, round(fps * CLIP_SIZE / 25)))
    return sorted({round(j * CLIP_SIZE / n) for j in range(n)})


def _main():
    p = argparse.ArgumentParser(description='measure the splat stream of a finished live run: size and time per clip')
    p.add_argument('--model', required=True)
    p.add_argument('--clips', type=int, nargs=2, default=[0, 10], help='first last')
    p.add_argument('--fps', type=float, nargs='+', default=[5, 10, 25])
    p.add_argument('--tol', type=float, nargs=3, default=[24, 0.08, 12], help='colour steps, world distance, shape steps')
    p.add_argument('--level', type=int, default=6)
    a = p.parse_args()
    for fps in a.fps:
        D = ClipDecoder(a.model)
        enc = Encoder(*a.tol, level=a.level)
        frames = clip_frames(fps)
        sizes, bound, t_dec, t_enc, carried = [], [], [], [], []
        for k in range(a.clips[0], a.clips[1] + 1):
            D.load(k)
            carried.append(D.own.carried)
            for i in frames:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                packed, xyz = D.frame(i)
                torch.cuda.synchronize(); t1 = time.perf_counter()
                msg, _ = enc.step(k, i, len(frames), packed, xyz, D.n_ref_rows)
                t2 = time.perf_counter()
                if k > a.clips[0]:
                    (bound if i == frames[0] else sizes).append(len(msg))
                    t_dec.append(t1 - t0); t_enc.append(t2 - t1)
        per_s = (np.mean(bound) + np.sum(sizes) / (a.clips[1] - a.clips[0])) if sizes else np.mean(bound)
        print(f'{len(frames)} frames per clip: {8 * per_s / 1e6:.0f} Mbit/s | clip start {np.mean(bound) / 1e6:.2f} MB, '
              f'others {np.mean(sizes) / 1e6 if sizes else 0:.2f} MB | per frame: decode {1000 * np.mean(t_dec):.1f} ms, '
              f'delta + deflate {1000 * np.mean(t_enc):.0f} ms | rows {packed.shape[0]}, '
              f'carried own anchors {np.mean(carried[1:]):.0f}', flush=True)


if __name__ == '__main__':
    _main()
