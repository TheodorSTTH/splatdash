source /data/gs/splatdash/ClipGStream/data/n3dv_env.sh
$PY $CP/4convert_frames.py --source_path $D --colmap_executable $COLMAP --start_frame_id 16 --last_frame_id 299
echo "STEP4 EXIT $?"
