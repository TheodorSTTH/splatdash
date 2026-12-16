#!/bin/bash
# towards 1 s per clip, round 2, at 100 iterations (1/2 res from 33, prune at 16): learning rates x2, motion weight x2,
# fewer anchors. Whole sear_steak sequence with test videos; checkpoints (history/) deleted after the render (disk).
cd /data/gs/splatdash/ClipGStream
run() { local tag=$1; shift; env "$@" TAG=$tag DS=n3dv LAST=11 RENDER=1 bash logs/live_bench.sh > logs/$tag-n3dv.log 2>&1
  echo "[$(date -u +%T)] $tag exit $?"; rm -rf output/n3dv_live-*-$tag/history output/n3dv_live-*-$tag/_prefetch_ply; }
S="IT=100 RES=fixed:4@0,2@33 PRUNE_AT=16"
run it100-lean-10s $S
run it100-lr2-10s $S CFG=lossspawn/configs/sear_steak_100it_lr2.py
run it100-ma60-10s $S MA=60
run it100-n20k-p40k-10s $S N=20000 PRUNE_TARGET=40000
run it100-n15k-p35k-10s $S N=15000 PRUNE_TARGET=35000
echo ALL DONE
