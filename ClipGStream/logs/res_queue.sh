#!/bin/bash
# 300 it/clip, clips 1-8, N=60k random, joint prune to 100k at 200, accel backward + fused SSIM + sparse Adam;
# training resolution: full vs fixed 1/4,1/2,1 vs DashGaussian
cd /data/gs/splatdash/ClipGStream
export CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_ADAM=sparse
for R in full fixed:4@0,2@100,1@200 dash; do
  T=fast-res${R%%:*}
  echo "[$(date -u +%T)] start $T ($R)"
  CLIPGS_RES=$R METHOD=random N=60000 R=0.5 WARMGRID=1 IT=300 PRUNE_TARGET=100000 PRUNE_FROM=100 PRUNE_AT=200 LAST=8 TAG=prune100k-$T bash lossspawn/run_exp2.sh
done
echo "[$(date -u +%T)] RES QUEUE DONE"
