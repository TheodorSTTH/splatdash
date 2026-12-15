#!/bin/bash
# VRU Basketball GZ, our pipeline. Clips 0-8 only (frames 0-224): undistorted frames 243+ are incomplete (frame 243 has a
# truncated cam30.jpg, 244-249 are missing), so clip 9 is left out.
# 1. fast COLMAP dense stereo on frame 0 (same setting as N3DV "fast": 800 px, photometric, 3 iterations) + voxel 0.012
# 2. reference clip 0 (official trainReferenceClip, 1000 it), RATIO chosen for ~35k anchors as on N3DV (35k)
# 3. clips 1-8: fast pipeline + tuned settings, without / with the motion-weighted L1 (alpha 30), videos
set -e
cd /data/gs/splatdash/ClipGStream
source data/gz_env.sh
W=$PWD/data/vru_gz_densecmp; F0=$D/frame000000; WS=$W/fast
mkdir -p $WS/stereo/depth_maps $WS/stereo/normal_maps $WS/stereo/consistency_graphs $W/fast/plys
ln -sfn $F0/images $WS/images; ln -sfn $F0/sparse/0 $WS/sparse   # GZ: the undistorted model is sparse/0
cp $F0/stereo/patch-match.cfg $F0/stereo/fusion.cfg $WS/stereo/
if [ ! -s $WS/stereo/fused.ply ]; then
  echo "[$(date -u +%T)] stereo"; t0=$(date +%s)
  $COLMAP patch_match_stereo --workspace_path $WS --workspace_format COLMAP --PatchMatchStereo.max_image_size 800 \
      --PatchMatchStereo.geom_consistency 0 --PatchMatchStereo.num_iterations 3 > $W/fast.patchmatch.log 2>&1
  $COLMAP stereo_fusion --workspace_path $WS --workspace_format COLMAP --input_type photometric \
      --output_path $WS/stereo/fused.ply > $W/fast.fusion.log 2>&1
  echo "[$(date -u +%T)] stereo + fusion $(( $(date +%s) - t0 )) s"
fi
$PY data/n3dv_densecmp/voxel.py $WS/stereo/fused.ply $W/fast/plys/0.ply
N0=$($PY -c "from plyfile import PlyData; print(PlyData.read('$W/fast/plys/0.ply')['vertex'].count)")
RATIO=$(( (N0 + 17500) / 35000 )); [ $RATIO -lt 1 ] && RATIO=1
echo "[$(date -u +%T)] clip 0 points $N0 -> ratio $RATIO"
DS="--project_total_frames 250 --llffhold 10 --ratio $RATIO"
M=output/gz_ref-fast
if [ ! -f $M/point_cloud/iteration_999/point_cloud.ply ] && [ ! -d $M/point_cloud/iteration_999 ]; then
  mkdir -p $M/curves; cp output/n3dv_sear_steak-10s-12clips/curves/*.py $M/curves/
  echo "[$(date -u +%T)] clip 0"
  $PY $M/curves/train_curves.py $M/curves trainReferenceClip.py --iterations 1000 --clip_size 25 -s $D -m $M \
      --configs lossspawn/configs/gz_1000it.py $DS --ply_path $W/fast/plys --frames_start_end 0 25 > logs/gz_clip0.log 2>&1
fi
export CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_ADAM=sparse CLIPGS_RES=fixed:4@0,2@100,1@200 EVAL_EVERY=100
export CLIPGS_GPU_IMAGES=1 CLIPGS_FAST_NGS=1 CURVES_ASYNC=1
for A in 0 30; do
  echo "[$(date -u +%T)] clips 1-8, motion alpha $A"
  CLIPGS_MOTION_ALPHA=$A ENVFILE=$PWD/data/gz_env.sh DSARGS="$DS" PREFIX=gz_ls BASE=$M REFPLY=$W/fast/plys/0.ply \
    METHOD=random N=30000 R=0.5 WARMGRID=1 IT=300 PRUNE_TARGET=50000 PRUNE_FROM=0 PRUNE_AT=100 LAST=8 STREAM=1 RENDER=1 \
    CFGFILE=lossspawn/configs/gz_300it.py TAG=motion_a$A bash lossspawn/run_exp2.sh > logs/gz_motion_a$A.log 2>&1
done
echo "[$(date -u +%T)] GZ QUEUE DONE"
