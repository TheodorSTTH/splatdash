#!/bin/bash
# Pruning comparison on N3DV clips 1-4: random placement, N=120000, r=0.5, warm-started motion grid, all on the
# same code. (1) current, (2) + LightGaussian per-anchor pruning of every clip's residuals (50% at it 500),
# (3) + pruning of the reference anchors once (30%) before clip 1.
cd /data/gs/splatdash/ClipGStream
echo "[$(date -u +%T)] current";    env METHOD=random N=120000 R=0.5 WARMGRID=1 LAST=4 TAG=current bash lossspawn/run_exp2.sh > logs/pr_current.log 2>&1 || echo "current FAILED"
echo "[$(date -u +%T)] prune-res";  env METHOD=random N=120000 R=0.5 WARMGRID=1 LAST=4 TAG=pruneres50 PRUNE_RES=0.5 PRUNE_AT=500 bash lossspawn/run_exp2.sh > logs/pr_res.log 2>&1 || echo "prune-res FAILED"
echo "[$(date -u +%T)] prune-ref";  env METHOD=random N=120000 R=0.5 WARMGRID=1 LAST=4 TAG=pruneref30 PRUNE_REF=0.3 bash lossspawn/run_exp2.sh > logs/pr_ref.log 2>&1 || echo "prune-ref FAILED"
echo "[$(date -u +%T)] PRUNE QUEUE DONE"
