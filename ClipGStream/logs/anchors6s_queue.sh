#!/bin/bash
# Fewer anchors before the joint prune + a gentler prune, with clip 0 retrained in 300 iterations by the live pipeline
# (logs/ref300.sh). sear_steak (cooking) only, 6 s runs (clips 1-5) with test videos, current live defaults otherwise.
cd /data/gs/splatdash/ClipGStream
for R in 5 7; do [ -f output/n3dv_ref300-r$R/history/FDHash_0.pth ] || IT=300 RATIO=$R bash logs/ref_clip0.sh; done
run() {   # run <tag> <env...>
  local tag=$1; shift
  env "$@" TAG=$tag-6s DS=n3dv LAST=5 RENDER=1 bash logs/live_bench.sh > logs/$tag-6s-n3dv.log 2>&1
  echo "[$(date -u +%T)] $tag exit $?"
}
run ref300r5-n30k-p50k REF=output/n3dv_ref300-r5 N=30000 PRUNE_TARGET=50000
run ref300r7-n20k-p40k REF=output/n3dv_ref300-r7 N=20000 PRUNE_TARGET=40000
run ref300r7-n25k-p45k REF=output/n3dv_ref300-r7 N=25000 PRUNE_TARGET=45000
run ref300r7-n20k-noprune REF=output/n3dv_ref300-r7 N=20000 PRUNE_TARGET=0
echo ALL DONE
