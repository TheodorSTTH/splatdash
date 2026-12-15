#!/bin/bash
# 6 s (clips 1-5) live runs with the fixed rasteriser (BlockReduce max_contrib): unmasked baseline vs CLIPGS_TILE_MASK, GZ + sear_steak
cd /data/gs/splatdash/ClipGStream
for DS in gz n3dv; do
  TAG=live-fix-6s DS=$DS LAST=5 RENDER=1 bash logs/live_bench.sh > logs/live-fix-6s-$DS.log 2>&1
  TAG=tilemask-6s TILE_MASK=1 DS=$DS LAST=5 RENDER=1 bash logs/live_bench.sh > logs/tilemask-6s-$DS.log 2>&1
done
echo ALL DONE
