#!/bin/bash
# towards 1 s per clip: fewer iterations with the resolution switch (1/3) and joint prune (1/6) scaled along;
# whole sear_steak sequence (clips 1-11) with test videos, new defaults otherwise. compare: logs/compare_runs.py
cd /data/gs/splatdash/ClipGStream
run() { local tag=$1; shift; env "$@" TAG=$tag DS=n3dv LAST=11 RENDER=1 bash logs/live_bench.sh > logs/$tag-n3dv.log 2>&1; echo "[$(date -u +%T)] $tag exit $?"; }
for I in ${ITS:-200 150 100}; do
  run it$I-10s IT=$I RES=fixed:4@0,2@$((I/3)) PRUNE_AT=$((I/6))
done
echo ALL DONE
