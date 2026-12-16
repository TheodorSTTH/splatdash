#!/bin/bash
# towards 1 s per clip, round 3: the combined candidates (motion weight 60 + fewer anchors, iterations to fill ~1 s)
cd /data/gs/splatdash/ClipGStream
run() { local tag=$1; shift; env "$@" TAG=$tag DS=n3dv LAST=11 RENDER=1 bash logs/live_bench.sh > logs/$tag-n3dv.log 2>&1
  echo "[$(date -u +%T)] $tag exit $?"; rm -rf output/n3dv_live-*-$tag/history output/n3dv_live-*-$tag/_prefetch_ply; }
run fast-a-10s IT=110 RES=fixed:4@0,2@37 PRUNE_AT=18 MA=60 N=15000 PRUNE_TARGET=35000
run fast-b-10s IT=100 RES=fixed:4@0,2@33 PRUNE_AT=16 MA=60 N=20000 PRUNE_TARGET=40000
echo ALL DONE
