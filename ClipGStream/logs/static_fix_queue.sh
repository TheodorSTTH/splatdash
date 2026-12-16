#!/bin/bash
# static-cache fixes on the whole sear_steak sequence (new defaults otherwise), see utils/static_cache.py
cd /data/gs/splatdash/ClipGStream
run() { local tag=$1; shift; env "$@" TAG=$tag DS=n3dv LAST=11 RENDER=1 bash logs/live_bench.sh > logs/$tag-n3dv.log 2>&1; echo "[$(date -u +%T)] $tag exit $?"; }
run static-ref70-10s CLIPGS_STATIC_REF=1
run static-all70-at150-10s CLIPGS_STATIC_REF=0 CLIPGS_STATIC_AT=150
echo ALL DONE
