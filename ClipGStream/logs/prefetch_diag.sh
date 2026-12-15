#!/bin/bash
# Why does the background prefetch slow training? GZ clips 1-3, no render: prefetch off / on / unpinned / 2 workers
cd /data/gs/splatdash/ClipGStream
TAG=pf-off PREFETCH=0 LAST=3 bash logs/live_bench.sh > logs/pf-off.log 2>&1
TAG=pf-on LAST=3 bash logs/live_bench.sh > logs/pf-on.log 2>&1
TAG=pf-nopin CLIPGS_PREFETCH_PIN=0 LAST=3 bash logs/live_bench.sh > logs/pf-nopin.log 2>&1
TAG=pf-w2 CLIPGS_PREFETCH_WORKERS=2 LAST=3 bash logs/live_bench.sh > logs/pf-w2.log 2>&1
echo ALL DONE
