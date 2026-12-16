#!/bin/bash
# motion-guided spawning (lossspawn/spawn.py --method motion, floor 10%) + motion-weighted L1 (alpha 30), 6 s = clips 0-5
# on GZ (first: the user waits on it) and N3DV sear_steak. Baselines: random spawning + alpha 30 (motion_a30 runs, frames 25-149).
cd /data/gs/splatdash/ClipGStream
while pgrep -f "bash logs/gz_queue.sh" >/dev/null; do sleep 5; done
export CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_ADAM=sparse CLIPGS_RES=fixed:4@0,2@100,1@200 EVAL_EVERY=100
export CLIPGS_GPU_IMAGES=1 CLIPGS_FAST_NGS=1 CURVES_ASYNC=1 CLIPGS_MOTION_ALPHA=30
COMMONENV="METHOD=motion N=30000 R=0.5 WARMGRID=1 IT=300 PRUNE_TARGET=50000 PRUNE_FROM=0 PRUNE_AT=100 LAST=5 STREAM=1 RENDER=1"
echo "[$(date -u +%T)] GZ motion spawn"
env $COMMONENV ENVFILE=$PWD/data/gz_env.sh DSARGS="--project_total_frames 250 --llffhold 10 --ratio 6" PREFIX=gz_ls \
  BASE=output/gz_ref-fast REFPLY=$PWD/data/vru_gz_densecmp/fast/plys/0.ply CFGFILE=lossspawn/configs/gz_300it.py TAG=motion_a30-6s \
  EXTRA="--floor 0.1" bash lossspawn/run_exp2.sh > logs/ms_gz.log 2>&1; echo "[$(date -u +%T)] GZ exit $?"
echo "[$(date -u +%T)] N3DV motion spawn"
env $COMMONENV BASE=output/n3dv_ref-fast REFPLY=$PWD/data/n3dv_densecmp/fast/plys/0.ply CFGFILE=lossspawn/configs/sear_steak_300it.py \
  TAG=motion_a30-6s EXTRA="--floor 0.1" bash lossspawn/run_exp2.sh > logs/ms_n3dv.log 2>&1; echo "[$(date -u +%T)] N3DV exit $?"
echo "[$(date -u +%T)] MOTIONSPAWN DONE"
