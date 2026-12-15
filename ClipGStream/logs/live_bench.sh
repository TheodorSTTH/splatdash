#!/bin/bash
# Live-mode timing: the prefetch pipeline (logs/prefetch_queue.sh) without any evaluation (EVAL_EVERY=0) or rendering,
# clips 1..LAST. usage: TAG=<name> [DS=gz|n3dv] [LAST=4] bash logs/live_bench.sh   -> per-clip phases in <run>/stream/clipKK.json
# defaults (the "half-bf16" setup): training capped at 1/2 resolution (RES=fixed:4@0,2@100), images decoded at 1/2
# (LOAD_SCALE=2), bf16 decoder MLPs (MLP_PREC=bf16), motion-protected pruning (PRUNE_MOTION=4),
# compact box CB_BETA=0.75, L2=4, lean stream + fused decoder (LEAN=1 FUSED_DEC=1), joint prune at iteration 50; the old full-res setup: RES=fixed:4@0,2@100,1@200 LOAD_SCALE=1 MLP_PREC=fp32
cd /data/gs/splatdash/ClipGStream
export CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_ADAM=sparse CLIPGS_RES=${RES:-fixed:4@0,2@100} EVAL_EVERY=0
export CLIPGS_GPU_IMAGES=1 CLIPGS_FAST_NGS=1 CURVES_ASYNC=1 CLIPGS_MOTION_ALPHA=30 CLIPGS_CARRY_SCORE=1 CLIPGS_PREFETCH=${PREFETCH:-1}
# the realtime switches (off = the previous pipeline): fused hash-grid step, fused motion weight, model kept in memory, background saves
export CLIPGS_HASH_ADAM=${HASH_ADAM:-1} CLIPGS_FAST_MOTION=${FAST_MOTION:-1} CLIPGS_KEEP_MODEL=${KEEP_MODEL:-1} CLIPGS_ASYNC_SAVE=${ASYNC_SAVE:-1}
export CLIPGS_TILE_MASK=${TILE_MASK:-0}   # utils/gpu_views.py: train only the moving tiles + a sampled share of static ones
export CLIPGS_LOAD_SCALE=${LOAD_SCALE:-2} CLIPGS_MLP_PREC=${MLP_PREC:-bf16}   # utils/jpeg_pool.py, utils/fast_ngs.py
export PRUNE_MOTION=${PRUNE_MOTION:-4}   # lossspawn/train_carry.py: protect moving anchors when pruning (score x (1 + 4 m / mean m))
export CLIPGS_CB_BETA=${CB_BETA:-0.75} CLIPGS_L2=${L2:-4}   # compact box (rasteriser tile test, FastGS) and an extra 4 x MSE loss term
# lossspawn/stream_loop.py + utils/gpu_views.py: cheaper per-clip set-up/tear-down; utils/fast_ngs.py: the fixed decoder MLPs as one
# fused GEMM pair with an input-gradient-only backward
export CLIPGS_STREAM_LEAN=${LEAN:-1} CLIPGS_BATCH_UPLOAD=${LEAN:-1} CLIPGS_FUSED_DEC=${FUSED_DEC:-1}
# off by default (tested on sear_steak, no gain there): sparse hash-grid Adam CLIPGS_HASH_LAZY=1 (utils/hash_adam.py),
# AdamW-GS CLIPGS_ADAMWGS=1 [CLIPGS_DAR_SCALE, CLIPGS_RSR_FRAC] (utils/fast_adam.py)
export METHOD=track N=30000 R=0.5 WARMGRID=1 IT=300 PRUNE_TARGET=50000 PRUNE_FROM=0 PRUNE_AT=${PRUNE_AT:-50} LAST=${LAST:-4} STREAM=1 RENDER=${RENDER:-0} EXTRA="--floor 0.1"
if [ "${DS:-gz}" = gz ]; then
  ENVFILE=$PWD/data/gz_env.sh DSARGS="--project_total_frames 250 --llffhold 10 --ratio 6" PREFIX=gz_live BASE=output/gz_ref-fast \
    REFPLY=$PWD/data/vru_gz_densecmp/fast/plys/0.ply CFGFILE=lossspawn/configs/gz_300it.py bash lossspawn/run_exp2.sh
else
  PREFIX=n3dv_live BASE=output/n3dv_ref-fast REFPLY=$PWD/data/n3dv_densecmp/fast/plys/0.ply CFGFILE=lossspawn/configs/sear_steak_300it.py \
    bash lossspawn/run_exp2.sh
fi
