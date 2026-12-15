#!/bin/bash
# Loss-guided residual anchors experiment on N3DV sear_steak (10 s, 12 clips x 25 frames, 1000 it/clip).
# Reuses the trained reference clip (clip 0) of the COLMAP baseline run, so every method starts from the
# identical clip 0; only how the source clips' residual anchors are created differs.
# usage: METHOD=loss|random|none N=120000 R=0.5 [LAST=4] [CARRYFEAT=1] [WARMGRID=1] [EXTRA="--alpha_edge 0"] [TAG=...]
#        [PRUNE_RES=0.5 PRUNE_AT=500] [PRUNE_REF=0.3] [PRUNE_BETA=0.1 PRUNE_VIEW_FRAC=0.2]
#        [BASE=output/... REFPLY=/abs/0.ply (another trained clip 0 and its point cloud)]
#        [RENDER=0 (skip the final test-view videos)]
#        [CFGFILE=lossspawn/configs/...py (config override)]
#        [STREAM=1 (all clips in one Python process, lossspawn/stream_loop.py)]
#        [IT=300 (iterations per source clip; config lossspawn/configs/sear_steak_${IT}it.py)]
#        [PRUNE_TARGET=100000 PRUNE_FROM=100 PRUNE_AT=200 (joint reference+residual pruning, train-time scores)]
#        bash lossspawn/run_exp2.sh
set -e
# dataset: ENVFILE (sets D), DSARGS (dataset arguments), PREFIX (output name); defaults = N3DV sear_steak
source ${ENVFILE:-/data/gs/splatdash/ClipGStream/data/n3dv_env.sh}
DSARGS=${DSARGS:---project_total_frames 300 --downsample 2 --llffhold 6 --ratio 5}
METHOD=${METHOD:-loss}; N=${N:-120000}; R=${R:-0.5}; IT=${IT:-1000}
BASE=${BASE:-output/n3dv_sear_steak-10s-12clips}   # model dir whose trained reference clip (clip 0) is reused
if [ "$IT" = 1000 ]; then CFG=$BASE/sear_steak_1000it.py; ITTAG=; else CFG=lossspawn/configs/sear_steak_${IT}it.py; ITTAG=-it$IT; fi
CFG=${CFGFILE:-$CFG}   # CFGFILE: another config (e.g. hyperparameter overrides with _base_ = the default one)
E_=output/${PREFIX:-n3dv_ls}-${METHOD}-N${N}-r${R}${CARRYFEAT:+-carryfeat}${WARMGRID:+-warmgrid}${ITTAG}${TAG:+-$TAG}
P=$PWD/$E_/plys
if [ -n "$CARRYFEAT$WARMGRID$PRUNE_RES$PRUNE_TARGET$REF_SUBSET" ]; then export CARRY_FEATURES=${CARRYFEAT:-0} WARM_GRID=${WARMGRID:-0} PRUNE_RES=${PRUNE_RES:-0} PRUNE_TARGET=${PRUNE_TARGET:-0} REF_SUBSET=${REF_SUBSET:-0}; CURVES="$PY lossspawn/train_carry.py $E_/curves"; else CURVES="$PY $BASE/curves/train_curves.py $E_/curves"; fi
COMMON="--iterations $IT --clip_size 25 -s $D -m $E_ --configs $CFG $DSARGS"
if [ -z "$FIRST" ]; then
  mkdir -p $E_/history/point $E_/point_cloud $E_/curves $P
  cp $BASE/history/point/0.ply $E_/history/point/; cp $BASE/history/FDHash_0.pth $E_/history/
  cp -r $BASE/history/decoder $E_/history/; cp -r $BASE/point_cloud/iteration_999 $E_/point_cloud/
  cp $BASE/cfg_args $E_/ 2>/dev/null || true
  cp $BASE/curves/clip00_* $E_/curves/
  ln -sfn ${REFPLY:-$D/plys/0.ply} $P/0.ply   # REFPLY: the point cloud BASE's clip 0 was trained from
  if [ -n "$PRUNE_REF" ]; then   # prune the reference anchors once (LightGaussian score on clip 0), rewrites history/point/0.ply
    $PY lossspawn/prune.py --reference $COMMON --prune_ratio $PRUNE_REF --beta ${PRUNE_BETA:-0.1} --view_frac ${PRUNE_VIEW_FRAC:-0.2} \
        --iteration 1000 --frames_start_end 0 25 > $E_/prune_reference.log 2>&1
  fi
fi
if [ "$STREAM" = 1 ]; then   # all clips in one Python process (lossspawn/stream_loop.py), same scripts and args
  $CURVES lossspawn/stream_loop.py --first ${FIRST:-1} --last ${LAST:-11} --model $E_ --ply_dir $P --common "$COMMON" \
      --spawn "--method $METHOD --N $N --r $R $EXTRA" 2>&1 | tee $E_/stream.log | grep --line-buffered "^\[" || true
  test -f $E_/stream/clip$(printf %02d ${LAST:-11}).json || { echo "stream run failed, see $E_/stream.log"; exit 1; }
fi
for k in $( [ "$STREAM" = 1 ] || seq ${FIRST:-1} ${LAST:-11} ); do
  echo "[$(date -u +%T)] spawn clip $k"
  $PY lossspawn/spawn.py $COMMON --ply_path $P --clip $k --method $METHOD --N $N --r $R $EXTRA \
      --out_ply $P/$(( 25*k/10 )).ply --log_dir $E_/spawn > $E_/spawn_clip$k.log 2>&1
  echo "[$(date -u +%T)] source clip $k"
  $CURVES trainSourceClip.py $COMMON --ply_path $P --frames_start_end $((25*k)) $((25*k+25)) > $E_/train_clip$k.log 2>&1
done
# test-view videos (one MP4 per held-out camera, frames 0 .. end of clip LAST) + per-frame metrics; RENDER=0 skips
if [ "${RENDER:-1}" = 1 ]; then
  echo "[$(date -u +%T)] render frames 0-$((25*(${LAST:-11}+1)))"
  $PY render.py $COMMON --ply_path $P --iteration $IT --frames_start_end 0 $((25*(${LAST:-11}+1))) --skip_video --skip_train --metrics > $E_/render.log 2>&1   # streams MP4s + writes {view}.csv, no PNGs
  ls $E_/test/ours_$IT/videos/*/*.mp4
fi
$PY $BASE/curves/plot_curves.py $E_/curves || true
echo "[$(date -u +%T)] done $E_ (clips ${FIRST:-1}-${LAST:-11})"
