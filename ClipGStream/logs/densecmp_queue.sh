#!/bin/bash
# Option 1: cheaper COLMAP dense stereo for the reference frame (frame 0) of N3DV sear_steak.
# Each variant runs in its own workspace data/n3dv_densecmp/<V> (images and sparse model symlinked, read only),
# then step 6's voxel downsampling, then clip 0 (official trainReferenceClip, 1000 it, as in the baseline),
# then clips 1-8 with the current fast pipeline (prune100k-fast-resfixed settings) on top of that clip 0.
# "orig" = the existing cloud data/n3dv_sear_steak/plys/0.ply (1600 px + geometric consistency, 8.0 min), retrained.
set -e
cd /data/gs/splatdash/ClipGStream
source data/n3dv_env.sh
W=$PWD/data/n3dv_densecmp
F0=$D/frame000000
#   name    max_image_size  geom_consistency  num_iterations
VARIANTS="fast:800:0:3 s800g:800:1:5 s1600p:1600:0:5 orig"
for VS in $VARIANTS; do
  IFS=: read V SZ G IT_PM <<< "$VS"
  if [ "$V" != orig ]; then
    WS=$W/$V; mkdir -p $WS/stereo/depth_maps $WS/stereo/normal_maps $WS/stereo/consistency_graphs $W/$V/plys
    ln -sfn $F0/images $WS/images; ln -sfn $F0/sparse $WS/sparse
    cp $F0/stereo/patch-match.cfg $F0/stereo/fusion.cfg $WS/stereo/
    TYPE=$([ $G = 1 ] && echo geometric || echo photometric)
    echo "[$(date -u +%T)] $V: patch_match max_image_size=$SZ geom=$G iters=$IT_PM"
    t0=$(date +%s.%N); t1=$t0
    if [ ! -s $WS/stereo/fused.ply ]; then   # resume: a finished stereo run is reused (its times stay in the COLMAP logs)
    $COLMAP patch_match_stereo --workspace_path $WS --workspace_format COLMAP --PatchMatchStereo.max_image_size $SZ \
        --PatchMatchStereo.geom_consistency $G --PatchMatchStereo.num_iterations $IT_PM > $W/$V.patchmatch.log 2>&1
    t1=$(date +%s.%N)
    $COLMAP stereo_fusion --workspace_path $WS --workspace_format COLMAP --input_type $TYPE \
        --output_path $WS/stereo/fused.ply > $W/$V.fusion.log 2>&1
    fi
    t2=$(date +%s.%N)
    $PY $W/voxel.py $WS/stereo/fused.ply $W/$V/plys/0.ply
    t3=$(date +%s.%N)
    python3 -c "print('[time] $V patch_match %.1f s, fusion %.1f s, voxel %.1f s' % ($t1-$t0, $t2-$t1, $t3-$t2))"
    PLYDIR=$W/$V/plys
  else
    PLYDIR=$D/plys
  fi
  M=output/n3dv_ref-$V; mkdir -p $M/curves
  cp output/n3dv_sear_steak-10s-12clips/curves/*.py $M/curves/
  echo "[$(date -u +%T)] $V: clip 0"
  $PY $M/curves/train_curves.py $M/curves trainReferenceClip.py --iterations 1000 --clip_size 25 --project_total_frames 300 \
      -s $D -m $M --configs output/n3dv_sear_steak-10s-12clips/sear_steak_1000it.py --downsample 2 --llffhold 6 --ratio 5 \
      --ply_path $PLYDIR --frames_start_end 0 25 > logs/densecmp_clip0_$V.log 2>&1
  echo "[$(date -u +%T)] $V: clips 1-8"
  CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_ADAM=sparse CLIPGS_RES=fixed:4@0,2@100,1@200 \
    BASE=$M REFPLY=$PLYDIR/0.ply METHOD=random N=60000 R=0.5 WARMGRID=1 IT=300 PRUNE_TARGET=100000 PRUNE_FROM=100 PRUNE_AT=200 \
    LAST=8 TAG=prune100k-fast-resfixed-ref$V bash lossspawn/run_exp2.sh
done
echo "[$(date -u +%T)] DENSECMP QUEUE DONE"
