#!/bin/bash
# as logs/track_queue.sh + CLIPGS_PREFETCH=1: only the views training draws are loaded, the next clip's in the background
# 6 s = clips 0-5, GZ first, then N3DV sear_steak. Compare: motion spawn / random spawn runs with alpha 30 (frames 25-149).
cd /data/gs/splatdash/ClipGStream
export CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_ADAM=sparse CLIPGS_RES=fixed:4@0,2@100,1@200 EVAL_EVERY=100
export CLIPGS_GPU_IMAGES=1 CLIPGS_FAST_NGS=1 CURVES_ASYNC=1 CLIPGS_MOTION_ALPHA=30 CLIPGS_CARRY_SCORE=1 CLIPGS_PREFETCH=1
export METHOD=track N=30000 R=0.5 WARMGRID=1 IT=300 PRUNE_TARGET=50000 PRUNE_FROM=0 PRUNE_AT=100 LAST=5 STREAM=1 RENDER=1 EXTRA="--floor 0.1"
echo "[$(date -u +%T)] GZ track"
ENVFILE=$PWD/data/gz_env.sh DSARGS="--project_total_frames 250 --llffhold 10 --ratio 6" PREFIX=gz_ls BASE=output/gz_ref-fast \
  REFPLY=$PWD/data/vru_gz_densecmp/fast/plys/0.ply CFGFILE=lossspawn/configs/gz_300it.py TAG=motion_a30-6s-prefetch \
  bash lossspawn/run_exp2.sh > logs/prefetch_gz.log 2>&1; echo "[$(date -u +%T)] GZ exit $?"
echo "[$(date -u +%T)] N3DV track"
BASE=output/n3dv_ref-fast REFPLY=$PWD/data/n3dv_densecmp/fast/plys/0.ply CFGFILE=lossspawn/configs/sear_steak_300it.py TAG=motion_a30-6s-prefetch \
  bash lossspawn/run_exp2.sh > logs/prefetch_n3dv.log 2>&1; echo "[$(date -u +%T)] N3DV exit $?"
echo "[$(date -u +%T)] PREFETCH DONE"
