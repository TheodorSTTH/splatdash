#!/bin/bash
# 6 s live runs (half-bf16 defaults) with motion-protected pruning PRUNE_MOTION=g, GZ + sear_steak.
# The volume is nearly full: after each run has rendered its test videos + metrics, its per-clip hash-grid
# checkpoints (history/FDHash_*.pth, ~250 MB each on GZ) are deleted; the run can then not be re-rendered.
cd /data/gs/splatdash/ClipGStream
for G in 1 4; do for DS in gz n3dv; do
  export PRUNE_MOTION=$G
  TAG=pm$G-6s DS=$DS LAST=5 RENDER=1 bash logs/live_bench.sh > logs/pm$G-6s-$DS.log 2>&1
  rm -f output/${DS}_live-track-N30000-r0.5-warmgrid-it300-pm$G-6s/history/FDHash_*.pth
done; done
echo ALL DONE
