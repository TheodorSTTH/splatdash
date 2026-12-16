#!/bin/bash
# Live-mode timing: the prefetch pipeline (logs/prefetch_queue.sh) without any evaluation (EVAL_EVERY=0) or rendering,
# clips 1..LAST. usage: TAG=<name> [DS=gz|n3dv] [LAST=4] bash logs/live_bench.sh   -> per-clip phases in <run>/stream/clipKK.json
# defaults (the "half-bf16" setup): training capped at 1/2 resolution (RES=fixed:4@0,2@100), images decoded at 1/2
# (LOAD_SCALE=2), bf16 decoder MLPs (MLP_PREC=bf16), motion-protected pruning (PRUNE_MOTION=4),
# compact box CB_BETA=0.75, L2=4, lean stream + fused decoder (LEAN=1 FUSED_DEC=1), joint prune at iteration 50 to 45k anchors
# (N=25000 spawned), sear_steak clip 0 in 800 iterations (output/n3dv_ref800-r7); the old full-res setup: RES=fixed:4@0,2@100,1@200 LOAD_SCALE=1 MLP_PREC=fp32
cd /data/gs/splatdash/ClipGStream
# ~1 s per clip on sear_steak (logs/fast1s_queue*.sh, output/compare_1s_per_clip): 110 iterations, 1/2 res from 37, joint
# prune at 18 to 35k anchors (15k spawned), motion weight 60. FAST=0 (and GZ, untested there): the previous 300-iteration
# setup (1/2 res from 100, prune at 50 to 45k, 25k spawned, motion weight 30)
if [ "${FAST:-1}" = 1 ] && [ "${DS:-gz}" != gz ]; then
  D_IT=110 D_RES=fixed:4@0,2@37 D_PA=18 D_MA=60 D_N=15000 D_PT=35000
else
  D_IT=300 D_RES=fixed:4@0,2@100 D_PA=50 D_MA=30 D_N=25000 D_PT=45000
fi
export CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_ADAM=sparse CLIPGS_RES=${RES:-$D_RES} EVAL_EVERY=0
export CLIPGS_GPU_IMAGES=1 CLIPGS_FAST_NGS=1 CURVES_ASYNC=1 CLIPGS_MOTION_ALPHA=${MA:-$D_MA} CLIPGS_CARRY_SCORE=1 CLIPGS_PREFETCH=${PREFETCH:-1}
# the realtime switches (off = the previous pipeline): fused hash-grid step, fused motion weight, model kept in memory, background saves
export CLIPGS_HASH_ADAM=${HASH_ADAM:-1} CLIPGS_FAST_MOTION=${FAST_MOTION:-1} CLIPGS_KEEP_MODEL=${KEEP_MODEL:-1} CLIPGS_ASYNC_SAVE=${ASYNC_SAVE:-1}
export CLIPGS_TILE_MASK=${TILE_MASK:-0}   # utils/gpu_views.py: train only the moving tiles + a sampled share of static ones
export CLIPGS_LOAD_SCALE=${LOAD_SCALE:-2} CLIPGS_MLP_PREC=${MLP_PREC:-bf16}   # utils/jpeg_pool.py, utils/fast_ngs.py
export PRUNE_MOTION=${PRUNE_MOTION:-4}   # lossspawn/train_carry.py: protect moving anchors when pruning (score x (1 + 4 m / mean m))
export CLIPGS_CB_BETA=${CB_BETA:-0.75} CLIPGS_L2=${L2:-4}   # compact box (rasteriser tile test, FastGS) and an extra 4 x MSE loss term
# lossspawn/stream_loop.py + utils/gpu_views.py: cheaper per-clip set-up/tear-down; utils/fast_ngs.py: the fixed decoder MLPs as one
# fused GEMM pair with an input-gradient-only backward
export CURVES_NOMEM=${LEAN:-1} CLIPGS_STREAM_LEAN=${LEAN:-1} CLIPGS_BATCH_UPLOAD=${LEAN:-1} CLIPGS_FUSED_DEC=${FUSED_DEC:-1}
# off by default (tested on sear_steak, no gain there): sparse hash-grid Adam CLIPGS_HASH_LAZY=1 (utils/hash_adam.py),
# AdamW-GS CLIPGS_ADAMWGS=1 [CLIPGS_DAR_SCALE, CLIPGS_RSR_FRAC] (utils/fast_adam.py)
# utils/static_cache.py (off by default: STATIC=0.7 turns it on): from the joint prune on, the least-moving anchors get a
# time-independent motion feature and are cached; on the 10 s sequence it cost 0.4-2.4 dB for 4-29% speed, see output/compare_new_defaults
export CLIPGS_STATIC=${STATIC:-0}
# fewer anchors, gentler prune: 25k residual anchors spawned per clip, joint prune of reference + residual to 45k
export METHOD=track N=${N:-$D_N} R=0.5 WARMGRID=1 IT=${IT:-$D_IT} PRUNE_TARGET=${PRUNE_TARGET:-$D_PT} PRUNE_FROM=0 PRUNE_AT=${PRUNE_AT:-$D_PA} LAST=${LAST:-4} STREAM=1 RENDER=${RENDER:-0} EXTRA="--floor 0.1"
if [ "${DS:-gz}" = gz ]; then
  ENVFILE=$PWD/data/gz_env.sh DSARGS="--project_total_frames 250 --llffhold 10 --ratio 6" PREFIX=gz_live BASE=output/gz_ref-fast \
    REFPLY=$PWD/data/vru_gz_densecmp/fast/plys/0.ply CFGFILE=lossspawn/configs/gz_300it.py bash lossspawn/run_exp2.sh
else
  # clip 0: trained by the live pipeline in 800 iterations, 25k reference anchors (logs/ref_clip0.sh; the old 1000-iteration
  # reference: REF=output/n3dv_ref-fast)
  [ -n "$REF" ] || [ -f output/n3dv_ref800-r7/history/FDHash_0.pth ] || bash logs/ref_clip0.sh
  PREFIX=n3dv_live BASE=${REF:-output/n3dv_ref800-r7} REFPLY=$PWD/data/n3dv_densecmp/fast/plys/0.ply CFGFILE=${CFG:-lossspawn/configs/sear_steak_${IT}it.py} \
    bash lossspawn/run_exp2.sh
fi
