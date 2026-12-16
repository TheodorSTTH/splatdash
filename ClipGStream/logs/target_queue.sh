#!/bin/bash
# 300 it/clip, clips 1-8: spawn N in {120k, 60k} x {no pruning, joint reference+residual pruning to 100k at it 200}
cd /data/gs/splatdash/ClipGStream
for cfg in "120000 " "120000 100000" "60000 " "60000 100000"; do
  set -- $cfg; N=$1; T=$2
  echo "[$(date -u +%T)] start N=$N target=${T:-none}"
  if [ -n "$T" ]; then
    METHOD=random N=$N R=0.5 WARMGRID=1 IT=300 PRUNE_TARGET=$T PRUNE_FROM=100 PRUNE_AT=200 LAST=8 TAG=prune100k bash lossspawn/run_exp2.sh
  else
    METHOD=random N=$N R=0.5 WARMGRID=1 IT=300 LAST=8 bash lossspawn/run_exp2.sh
  fi
done
echo "[$(date -u +%T)] TARGET QUEUE DONE"
