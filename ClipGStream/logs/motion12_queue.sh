#!/bin/bash
# all 12 clips (12 s), with and without the motion-weighted L1, one at a time; renders include the GT video
cd /data/gs/splatdash/ClipGStream
CLIPGS_MOTION_ALPHA=0 LAST=11 bash logs/tune_one.sh motion12_a0 ""
CLIPGS_MOTION_ALPHA=30 LAST=11 bash logs/tune_one.sh motion12_a30 ""
echo "[$(date -u +%T)] MOTION12 DONE"
