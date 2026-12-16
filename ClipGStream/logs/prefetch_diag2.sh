#!/bin/bash
# timing-only runs: keep the phase table, delete the output afterwards (the volume is nearly full)
cd /data/gs/splatdash/ClipGStream
for v in "nopin CLIPGS_PREFETCH_PIN=0" "w2 CLIPGS_PREFETCH_WORKERS=2"; do set -- $v
  env TAG=pf-$1 $2 LAST=3 bash logs/live_bench.sh > logs/pf-$1.log 2>&1
  .venv/bin/python /tmp/claude-1000/s/021793318203/scratchpad/bench/phases.py output/gz_live-track-N30000-r0.5-warmgrid-it300-pf-$1 > logs/pf-$1.phases 2>&1
  rm -rf output/gz_live-track-N30000-r0.5-warmgrid-it300-pf-$1
done
echo ALL DONE
