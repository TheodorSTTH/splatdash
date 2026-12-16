#!/bin/bash
# control for joint pruning to 100k: same counts (64k reference + 36k residual, the mean split pruning chose in
# prune100k-fast-resfixed) but chosen up front: random reference subset, 36k spawned residuals, no pruning.
cd /data/gs/splatdash/ClipGStream
export CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_ADAM=sparse
echo "[$(date -u +%T)] start refsub"
CLIPGS_RES=fixed:4@0,2@100,1@200 METHOD=random N=36000 R=0.5 WARMGRID=1 IT=300 REF_SUBSET=64000 LAST=8 TAG=refsub64k-fast-resfixed bash lossspawn/run_exp2.sh
echo "[$(date -u +%T)] REFSUB QUEUE DONE"
