#!/bin/bash
# one hyperparameter variant of the current pipeline (fast 800 px ref, N=30k, prune to 50k at it 100, accel + fused SSIM +
# sparse Adam, fixed 1/4,1/2,1 schedule, one process), source clips 1..${LAST:-4}, with test videos (RENDER=0 skips).
# config defaults are the tuned ones (lossspawn/configs/sear_steak_300it.py) since the motion-loss runs
# usage: [CLIPGS_MOTION_ALPHA=a] tune_one.sh <name> "<python dict body of OptimizationParams overrides>"
cd /data/gs/splatdash/ClipGStream
NAME=$1; OV=$2; C=lossspawn/configs/tune/$NAME.py
printf "_base_ = '%s'\nOptimizationParams = dict(iterations=300, %s)\n" "$PWD/lossspawn/configs/sear_steak_300it.py" "$OV" > $C
export CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_ADAM=sparse CLIPGS_RES=fixed:4@0,2@100,1@200 EVAL_EVERY=100
# speed path (GPU images, fused neural-Gaussian kernel, event timing); CLIPGS_MOTION_ALPHA passes through from the caller
export CLIPGS_GPU_IMAGES=1 CLIPGS_FAST_NGS=1 CURVES_ASYNC=1 CLIPGS_MOTION_ALPHA=${CLIPGS_MOTION_ALPHA:-0}
BASE=output/n3dv_ref-fast REFPLY=$PWD/data/n3dv_densecmp/fast/plys/0.ply METHOD=random N=30000 R=0.5 WARMGRID=1 IT=300 \
  PRUNE_TARGET=50000 PRUNE_FROM=0 PRUNE_AT=100 LAST=${LAST:-4} STREAM=1 RENDER=${RENDER:-1} CFGFILE=$C TAG=tune-$NAME \
  bash lossspawn/run_exp2.sh > logs/tune/$NAME.log 2>&1
echo "[$(date -u +%T)] $NAME exit $?"
