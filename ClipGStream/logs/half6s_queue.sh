#!/bin/bash
# 6 s (clips 1-5) live runs capped at 1/2 resolution (images decoded at 1/2 in worker processes): fp32 vs bf16 MLPs
cd /data/gs/splatdash/ClipGStream
for DS in gz n3dv; do for P in fp32 bf16; do
  TAG=half-$P-6s RES=fixed:4@0,2@100 LOAD_SCALE=2 MLP_PREC=$P DS=$DS LAST=5 RENDER=1 bash logs/live_bench.sh > logs/half-$P-6s-$DS.log 2>&1
done; done
echo ALL DONE
