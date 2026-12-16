#!/bin/bash
# run every "name|overrides" line of $1 through tune_one.sh, ${P:-3} at a time
cd /data/gs/splatdash/ClipGStream
while IFS='|' read -r n ov; do [ -n "$n" ] && printf '%s\0%s\0' "$n" "$ov"; done < $1 | xargs -0 -n2 -P ${P:-3} bash logs/tune_one.sh
echo "[$(date -u +%T)] ROUND DONE $1"
