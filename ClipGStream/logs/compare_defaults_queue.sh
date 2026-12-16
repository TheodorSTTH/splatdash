#!/bin/bash
# Old vs new live defaults on the whole sear_steak (cooking) sequence: clip 0 + clips 1-11 (10 s), test videos + metrics.
#   old       committed defaults before 2026-12-15: 1000-iteration clip 0 (output/n3dv_ref-fast), 30k spawned -> 50k, no static cache
#   new-nocache  800-iteration live clip 0 (output/n3dv_ref800-r7), 25k spawned -> 45k, no static cache
#   new       the new defaults: as new-nocache + static-layer cache (CLIPGS_STATIC=0.7)
# then logs/compare_runs.py -> output/compare_new_defaults
cd /data/gs/splatdash/ClipGStream
run() {   # run <tag> <env...>
  local tag=$1; shift
  env "$@" TAG=$tag DS=n3dv LAST=11 RENDER=1 bash logs/live_bench.sh > logs/$tag-n3dv.log 2>&1
  echo "[$(date -u +%T)] $tag exit $?"
}
run old-defaults-10s REF=output/n3dv_ref-fast N=30000 PRUNE_TARGET=50000 STATIC=0
run new-nocache-10s STATIC=0
run new-defaults-10s
echo ALL DONE
