cd /data/gs/splatdash/ClipGStream
env METHOD=random N=120000 R=0.5 WARMGRID=1 LAST=4 bash lossspawn/run_exp2.sh > logs/ls_random_warmgrid.log 2>&1 || { echo "A failed"; exit 1; }
A=output/n3dv_ls-random-N120000-r0.5-warmgrid; B=output/n3dv_ls-random-N120000-r0.5-carryfeat-warmgrid
mkdir -p $B/history/point $B/point_cloud $B/curves $B/plys $B/spawn
cp $A/history/point/0.ply $A/history/point/1.ply $B/history/point/; cp $A/history/FDHash_0.pth $A/history/FDHash_1.pth $B/history/
cp -r $A/history/decoder $B/history/; cp -r $A/point_cloud/iteration_999 $B/point_cloud/; cp $A/curves/clip00_* $A/curves/clip01_* $B/curves/
cp $A/spawn/spawn_clip01.json $B/spawn/; ln -sfn /data/gs/splatdash/ClipGStream/data/n3dv_sear_steak/plys/0.ply $B/plys/0.ply; cp $A/plys/2.ply $B/plys/
env METHOD=random N=120000 R=0.5 WARMGRID=1 CARRYFEAT=1 FIRST=2 LAST=4 bash lossspawn/run_exp2.sh > logs/ls_random_carryfeat_warmgrid.log 2>&1 || { echo "B failed"; exit 1; }
echo WARM QUEUE DONE
