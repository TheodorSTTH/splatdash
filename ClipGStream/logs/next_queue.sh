#!/bin/bash
# Queued after logs/densecmp_queue.sh. New default pipeline (D + accel backward + fused SSIM + sparse Adam + fixed
# 1/4 -> 1/2 -> full schedule), plus: all clips in ONE Python process (STREAM=1), joint prune at iteration 100
# (scored on the training renders of iterations 0-99), clip 0 from the fastest dense stereo (800 px, photometric,
# 3 iterations: output/n3dv_ref-fast, 35k reference anchors), and half the anchors: N=30k spawned, prune to 50k.
# EVAL_EVERY=100: test evals at iterations 0/100/200/300 only (measurement overhead; training is unaffected).
cd /data/gs/splatdash/ClipGStream
while pgrep -f "bash logs/densecmp_queue.sh" > /dev/null; do sleep 20; done
echo "[$(date -u +%T)] densecmp queue finished; start"
export CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_ADAM=sparse CLIPGS_RES=fixed:4@0,2@100,1@200 EVAL_EVERY=100
BASE=output/n3dv_ref-fast REFPLY=$PWD/data/n3dv_densecmp/fast/plys/0.ply METHOD=random N=30000 R=0.5 WARMGRID=1 IT=300 \
  PRUNE_TARGET=50000 PRUNE_FROM=0 PRUNE_AT=100 LAST=8 STREAM=1 TAG=prune50k-at100-fast-resfixed-reffast-stream \
  bash lossspawn/run_exp2.sh
echo "[$(date -u +%T)] NEXT QUEUE DONE"
