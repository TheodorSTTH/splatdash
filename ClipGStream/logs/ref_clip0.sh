#!/bin/bash
# Clip 0 (reference clip) of N3DV sear_steak with the live pipeline (default 800 iterations): trainReferenceClip.py with
# CLIPGS_REF_FAST=1 (GPU views at the 1/4 -> 1/2 schedule, 1/2 JPEG decode, motion-weighted L1, fused SSIM, L2=4,
# fused Adam, accel rasteriser with compact box). usage: [RATIO=7] [IT=800 CFG=lossspawn/configs/sear_steak_ref800.py]
# bash logs/ref_clip0.sh  -> output/n3dv_ref${IT}-r$RATIO (the default output/n3dv_ref800-r7 is logs/live_bench.sh's clip 0)
# RATIO keeps every RATIO-th point of the dense cloud as a reference anchor (174,636 points: 5 -> 35k, 7 -> 25k).
cd /data/gs/splatdash/ClipGStream
source data/n3dv_env.sh
IT=${IT:-800}; R=${RATIO:-7}; M=${OUT:-output/n3dv_ref$IT-r$R}; rm -rf $M; mkdir -p $M/curves
cp output/n3dv_sear_steak-10s-12clips/curves/*.py $M/curves/
export CLIPGS_REF_FAST=1 CLIPGS_RASTERIZER=accel CLIPGS_SSIM=fused CLIPGS_RES=${RES:-fixed:4@0,2@100} CLIPGS_LOAD_SCALE=${LOAD_SCALE:-2}
export CLIPGS_MOTION_ALPHA=30 CLIPGS_FAST_MOTION=1 CLIPGS_L2=4 CLIPGS_CB_BETA=0.75 CURVES_ASYNC=1 EVAL_EVERY=${EVAL_EVERY:-0}   # 0: no test evaluations
t0=$(date +%s.%N)
$PY $M/curves/train_curves.py $M/curves trainReferenceClip.py --iterations $IT --clip_size 25 --project_total_frames 300 \
    -s $D -m $M --configs ${CFG:-lossspawn/configs/sear_steak_ref$IT.py} --downsample 2 --llffhold 6 --ratio $R \
    --ply_path $PWD/data/n3dv_densecmp/fast/plys --frames_start_end 0 25 > $M/train_clip0.log 2>&1
rc=$?; t1=$(date +%s.%N)
python3 -c "print('[ref-clip0] $IT iterations, ratio $R exit $rc, process wall %.1f s' % ($t1 - $t0))"
grep -a "\[ref-fast\]" $M/train_clip0.log | sed 's/ \[1.\/12.*//'
