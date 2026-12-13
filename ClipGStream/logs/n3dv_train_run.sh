cd /data/gs/splatdash/ClipGStream
RATIO=5 STAGE=all bash output/n3dv_sear_steak-10s-12clips/run.sh > logs/n3dv_train.log 2>&1 && echo "[$(date -u +%T)] ALL DONE" || echo "[$(date -u +%T)] train failed"
