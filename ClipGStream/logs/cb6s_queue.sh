#!/bin/bash
# 6 s live runs (current defaults: half-bf16 + PRUNE_MOTION=4) with the compact box (FastGS): CLIPGS_CB_BETA = 0.75, 0.5
cd /data/gs/splatdash/ClipGStream
for B in 0.75 0.5; do for DS in gz n3dv; do
  CLIPGS_CB_BETA=$B TAG=cb$B-6s DS=$DS LAST=5 RENDER=1 bash -c 'export CLIPGS_CB_BETA; bash logs/live_bench.sh' > logs/cb$B-6s-$DS.log 2>&1
done; done
echo ALL DONE
