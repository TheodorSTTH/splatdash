#!/bin/bash
# VRU Basketball GZ: download -> frames -> COLMAP poses on frame 0 -> undistort -> dense stereo on the 10 clip-start frames
# -> residual point clouds -> COLMAP-residual baseline training (10 clips x 25 frames, 1000 it). Stereo workspaces are
# deleted after fusion (only fused.ply kept) to stay within the 90 GB volume.
set -e
source /data/gs/splatdash/ClipGStream/data/gz_env.sh
free() { df --output=avail -BG /data/gs | tail -1 | tr -dc 0-9; }
need() { [ $(free) -ge $1 ] || { echo "ABORT: only $(free) GB free, need $1"; exit 1; }; }
t() { echo "[$(date -u +%T)] $* (free $(free) GB)"; }
mkdir -p $D
if [ ! -f $D/view_33.mp4 ]; then
  t download; need 3
  curl -sSL -C - -o $D/Basketball_gz.zip https://huggingface.co/datasets/BestWJH/VRU_Basketball/resolve/main/Basketball_gz.zip
  (cd $D && unzip -q -o Basketball_gz.zip && for f in videos/*/*.mp4; do i=$(basename $f .mp4); mv $f $(printf "view_%02d.mp4" $i); done && rm -rf videos Basketball_gz.zip)
fi
ls $D/view_*.mp4 | wc -l
[ -f $D/frame000249/cam33.jpg ] || { t step1 frames; need 8; (cd $D && $PY /data/gs/splatdash/ClipGStream/$CP/1video2stream.py --source $D > /data/gs/splatdash/ClipGStream/logs/gz_step1.log 2>&1); }
[ -d $D/frame000000/sparse ] || { t step2 colmap frame0; $PY $CP/2convert.py --source $D/frame000000 --colmap_executable $COLMAP > logs/gz_step2.log 2>&1; }
t step3; $PY $CP/3copy_cams.py --source $D/frame000000 --scene $D > logs/gz_step3.log 2>&1
t step4 undistort; need 6
$PY $CP/4convert_frames.py --source_path $D --colmap_executable $COLMAP --start_frame_id 1 --last_frame_id 249 > logs/gz_step4.log 2>&1
for f in $(seq 0 25 225); do
  n=$(printf "frame%06d" $f)
  [ -f $D/$n/stereo/fused.ply ] && continue
  t "step5 dense $n"; need 4
  $PY $CP/5sparse2dense.py --source_path $D --colmap_executable $COLMAP --start_frame_id $f --last_frame_id $f > logs/gz_step5_f$f.log 2>&1
  find $D/$n/stereo -mindepth 1 -maxdepth 1 ! -name fused.ply -exec rm -rf {} +
done
t step6; $PY $CP/6geometry_aware_deduplication.py --source_path $D --clip_size 1 > logs/gz_step6.log 2>&1
mkdir -p $D/plys_by10; for k in $(seq 0 9); do ln -sfn ../plys/$k.ply $D/plys_by10/$(( 25*k/10 )).ply; done
N0=$($PY -c "from plyfile import PlyData; print(PlyData.read('$D/plys/0.ply')['vertex'].count)")
RATIO=$(( (N0 + 99999) / 100000 )); [ $RATIO -lt 1 ] && RATIO=1
t "clip0 points $N0 -> RATIO $RATIO; training"; need 4
RATIO=$RATIO bash output/vru_gz-10s-10clips/run.sh > logs/gz_train.log 2>&1
t "ALL DONE"
