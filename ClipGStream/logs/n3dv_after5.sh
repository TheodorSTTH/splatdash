source /data/gs/splatdash/ClipGStream/data/n3dv_env.sh
until grep -q "STEP5 DONE\|FAILED" logs/n3dv_step5.log; do sleep 30; done
grep -q FAILED logs/n3dv_step5.log && { echo "step5 failed"; exit 1; }
echo "[$(date -u +%T)] step6"
$PY $CP/6geometry_aware_deduplication.py --source_path $D --clip_size 1 > logs/n3dv_step6.log 2>&1 || { echo "step6 failed"; exit 1; }
mkdir -p $D/plys_by10
for k in $(seq 0 11); do ln -sfn ../plys/$k.ply $D/plys_by10/$(( 25*k/10 )).ply; done
ls -l $D/plys_by10
N0=$($PY -c "from plyfile import PlyData; print(PlyData.read('$D/plys/0.ply')['vertex'].count)")
RATIO=$(( (N0 + 99999) / 100000 )); [ $RATIO -lt 1 ] && RATIO=1
echo "[$(date -u +%T)] clip0 points $N0 -> RATIO $RATIO"
RATIO=$RATIO STAGE=all bash output/n3dv_sear_steak-10s-12clips/run.sh > logs/n3dv_train.log 2>&1 || { echo "train failed"; exit 1; }
echo "[$(date -u +%T)] ALL DONE"
