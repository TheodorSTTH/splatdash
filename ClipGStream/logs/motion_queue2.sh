#!/bin/bash
# rest of the motion sweep, one at a time (two runs with all images on the GPU do not fit in 32 GB)
cd /data/gs/splatdash/ClipGStream
while pgrep -f "tune_one.sh motion_a100" >/dev/null; do sleep 10; done
CLIPGS_MOTION_ALPHA=30 LAST=4 bash logs/tune_one.sh motion_a30 ""
CLIPGS_MOTION_ALPHA=0 LAST=8 bash logs/tune_one.sh motion8_a0 ""
echo "[$(date -u +%T)] MOTION QUEUE DONE"
