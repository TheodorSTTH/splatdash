source /data/gs/splatdash/ClipGStream/data/n3dv_env.sh
for f in $(seq 25 25 275); do
  n=$(printf "frame%06d" $((f+1)))
  until [ -d $D/$n/images ] || grep -q "STEP4 EXIT" logs/n3dv_step4b.log; do sleep 10; done
  echo "[$(date -u +%T)] dense frame $f"
  $PY $CP/5sparse2dense.py --source_path $D --colmap_executable $COLMAP --start_frame_id $f --last_frame_id $f > logs/n3dv_step5_f$f.log 2>&1 || { echo "FAILED frame $f"; exit 1; }
done
echo "[$(date -u +%T)] STEP5 DONE"
