#!/bin/bash
# motion-weighted L1 sweep (utils/motion_map.py), tuned defaults, clips 1-4, two runs at a time; then the 8-clip baseline (alpha 0)
cd /data/gs/splatdash/ClipGStream
run() { CLIPGS_MOTION_ALPHA=$1 LAST=$3 bash logs/tune_one.sh $2 ""; }
run 0 motion_a0 4 & run 3 motion_a3 4 & wait
run 10 motion_a10 4 & run 30 motion_a30 4 & wait
run 100 motion_a100 4 & run 0 motion8_a0 8 & wait
echo "[$(date -u +%T)] MOTION QUEUE DONE"
