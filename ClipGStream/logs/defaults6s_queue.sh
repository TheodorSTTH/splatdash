#!/bin/bash
# the new defaults (half-bf16 + PRUNE_MOTION=4 + CB_BETA=0.75 + L2=4): 6 s runs on GZ + sear_steak, then per-iteration profiles
cd /data/gs/splatdash/ClipGStream
for DS in gz n3dv; do TAG=defaults-6s DS=$DS LAST=5 RENDER=1 bash logs/live_bench.sh > logs/defaults-6s-$DS.log 2>&1; done
cd /tmp/claude-1000/s/021793318203/scratchpad/bench
for DS in gz n3dv; do
  CLIPGS_CB_BETA=0.75 CLIPGS_L2=4 PRUNE_MOTION=4 RES=fixed:4@0,2@100 LOAD_SCALE=2 MLP_PREC=bf16 SUF=_defaults bash prof_live.sh $DS > /dev/null 2>&1
done
echo ALL DONE
