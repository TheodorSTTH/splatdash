#!/bin/bash
# 6 s live runs (current defaults: half-bf16 + PRUNE_MOTION=4): per-clip LR decay (CLIPGS_LR_DECAY = 0.1, 0.01: hash grid +
# anchor features decay geometrically to f x over the clip's 300 iterations) and an extra L2 term (CLIPGS_L2 = 1, 4)
cd /data/gs/splatdash/ClipGStream
until grep -q "ALL DONE" logs/cb6s_queue.log 2>/dev/null; do sleep 20; done
for V in "lrd0.1 CLIPGS_LR_DECAY=0.1" "lrd0.01 CLIPGS_LR_DECAY=0.01" "l2w1 CLIPGS_L2=1" "l2w4 CLIPGS_L2=4"; do set -- $V
  for DS in gz n3dv; do
    env $2 TAG=$1-6s DS=$DS LAST=5 RENDER=1 bash logs/live_bench.sh > logs/$1-6s-$DS.log 2>&1
  done
done
echo ALL DONE
