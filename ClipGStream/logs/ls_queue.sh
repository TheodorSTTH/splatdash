cd /data/gs/splatdash/ClipGStream
while pgrep -f "^bash lossspawn/run_exp.sh" > /dev/null; do sleep 20; done
env METHOD=random N=120000 R=0.5 bash lossspawn/run_exp.sh > logs/ls_random.log 2>&1
env METHOD=none N=120000 R=0.5 bash lossspawn/run_exp.sh > logs/ls_none.log 2>&1
echo QUEUE DONE
