#!/bin/bash
# Loss-guided residual anchors experiment on N3DV sear_steak (10 s, 12 clips x 25 frames, 1000 it/clip).
# Reuses the trained reference clip (clip 0) of the COLMAP baseline run, so every method starts from the
# identical clip 0; only how the source clips' residual anchors are created differs.
# usage: METHOD=loss|random|none N=120000 R=0.5 [LAST=4] [CARRYFEAT=1] [WARMGRID=1] [EXTRA="--alpha_edge 0"] [TAG=...] bash lossspawn/run_exp2.sh
set -e
source /data/gs/splatdash/ClipGStream/data/n3dv_env.sh
METHOD=${METHOD:-loss}; N=${N:-120000}; R=${R:-0.5}; IT=1000
BASE=output/n3dv_sear_steak-10s-12clips
E_=output/n3dv_ls-${METHOD}-N${N}-r${R}${CARRYFEAT:+-carryfeat}${WARMGRID:+-warmgrid}${TAG:+-$TAG}
P=$PWD/$E_/plys
if [ -n "$CARRYFEAT$WARMGRID" ]; then export CARRY_FEATURES=${CARRYFEAT:-0} WARM_GRID=${WARMGRID:-0}; CURVES="$PY lossspawn/train_carry.py $E_/curves"; else CURVES="$PY $BASE/curves/train_curves.py $E_/curves"; fi
COMMON="--iterations $IT --clip_size 25 --project_total_frames 300 -s $D -m $E_ --configs $BASE/sear_steak_1000it.py --downsample 2 --llffhold 6 --ratio 5"
if [ -z "$FIRST" ]; then
  mkdir -p $E_/history/point $E_/point_cloud $E_/curves $P
  cp $BASE/history/point/0.ply $E_/history/point/; cp $BASE/history/FDHash_0.pth $E_/history/
  cp -r $BASE/history/decoder $E_/history/; cp -r $BASE/point_cloud/iteration_999 $E_/point_cloud/
  cp $BASE/cfg_args $E_/ 2>/dev/null || true
  cp $BASE/curves/clip00_* $E_/curves/
  ln -sfn $D/plys/0.ply $P/0.ply
fi
for k in $(seq ${FIRST:-1} ${LAST:-11}); do
  echo "[$(date -u +%T)] spawn clip $k"
  $PY lossspawn/spawn.py $COMMON --ply_path $P --clip $k --method $METHOD --N $N --r $R $EXTRA \
      --out_ply $P/$(( 25*k/10 )).ply --log_dir $E_/spawn > $E_/spawn_clip$k.log 2>&1
  echo "[$(date -u +%T)] source clip $k"
  $CURVES trainSourceClip.py $COMMON --ply_path $P --frames_start_end $((25*k)) $((25*k+25)) > $E_/train_clip$k.log 2>&1
done
if [ "${LAST:-11}" != 11 ]; then $PY $BASE/curves/plot_curves.py $E_/curves || true; echo "[$(date -u +%T)] done $E_ (clips ${FIRST:-1}-$LAST, no render)"; exit 0; fi
echo "[$(date -u +%T)] render"
$PY render.py $COMMON --ply_path $P --iteration $IT --frames_start_end 0 300 --skip_video --skip_train --metrics > $E_/render.log 2>&1   # streams MP4s + writes {view}.csv, no PNGs
$PY $BASE/curves/plot_curves.py $E_/curves || true
echo "[$(date -u +%T)] done $E_"
