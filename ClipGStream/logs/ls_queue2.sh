cd /data/gs/splatdash/ClipGStream
while pgrep -f "^bash logs/ls_queue.sh" > /dev/null; do sleep 20; done
env METHOD=loss N=120000 R=0.25 bash lossspawn/run_exp.sh > logs/ls_loss_r025.log 2>&1
echo QUEUE2 DONE
