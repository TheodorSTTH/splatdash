#!/bin/bash
# static-cache modes on the whole sear_steak sequence (new defaults otherwise), see utils/static_cache.py
cd /data/gs/splatdash/ClipGStream
while pgrep -f "TAG=static-all70-at150|static-all70-at150-10s" > /dev/null; do sleep 5; done
run() { local tag=$1; shift; env "$@" TAG=$tag DS=n3dv LAST=11 RENDER=1 bash logs/live_bench.sh > logs/$tag-n3dv.log 2>&1; echo "[$(date -u +%T)] $tag exit $?"; }
run static-splats-all70-10s CLIPGS_STATIC_MODE=splats CLIPGS_STATIC_REF=0
run static-layerdepth-all70-10s CLIPGS_STATIC_MODE=layer CLIPGS_STATIC_REF=0
echo ALL DONE
