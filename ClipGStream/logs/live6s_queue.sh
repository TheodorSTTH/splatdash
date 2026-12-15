#!/bin/bash
# 6 s (clips 1-5) with every realtime switch on + test-view render: quality vs the *-motion_a30-6s-prefetch runs
cd /data/gs/splatdash/ClipGStream
echo "[$(date -u +%T)] GZ"; DS=gz LAST=5 RENDER=1 TAG=live-all-6s bash logs/live_bench.sh > logs/live6s_gz.log 2>&1; echo "[$(date -u +%T)] GZ exit $?"
echo "[$(date -u +%T)] N3DV"; DS=n3dv LAST=5 RENDER=1 TAG=live-all-6s bash logs/live_bench.sh > logs/live6s_n3dv.log 2>&1; echo "[$(date -u +%T)] N3DV exit $?"
echo "[$(date -u +%T)] LIVE6S DONE"
