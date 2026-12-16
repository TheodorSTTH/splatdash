#!/bin/bash
# Each speed-up / optimizer change alone on top of the defaults: 6 s runs (clips 1-5, test videos) on sear_steak (cooking) only,
# then per-iteration profiles of the kernel-level ones. GZ hash-grid checkpoints (history/FDHash_*.pth, ~250 MB per
# clip) are deleted after rendering (disk space): those runs cannot be re-rendered.
cd /data/gs/splatdash/ClipGStream
run() {   # run <tag> <env...>
  local tag=$1; shift
  for DS in n3dv; do
    env "$@" TAG=$tag-6s DS=$DS LAST=5 RENDER=1 bash logs/live_bench.sh > logs/$tag-6s-$DS.log 2>&1
    echo "[$(date -u +%T)] $tag $DS exit $?"
    [ $DS = gz ] && rm -f output/gz_live-track-N30000-r0.5-warmgrid-it300-$tag-6s/history/FDHash_*.pth
  done
}
run lean   CLIPGS_STREAM_LEAN=1 CLIPGS_BATCH_UPLOAD=1
run fdec   CLIPGS_FUSED_DEC=1
run lazy   CLIPGS_HASH_LAZY=1
run pa50   PRUNE_AT=50
run awgs6  CLIPGS_ADAMWGS=1 CLIPGS_DAR_SCALE=1e-6
run awgs7  CLIPGS_ADAMWGS=1 CLIPGS_DAR_SCALE=1e-7
run rsr    CLIPGS_ADAMWGS=1 CLIPGS_DAR_SCALE=0
cd /tmp/claude-1000/s/021793318203/scratchpad/bench
P="CLIPGS_CB_BETA=0.75 CLIPGS_L2=4 PRUNE_MOTION=4 RES=fixed:4@0,2@100 LOAD_SCALE=2 MLP_PREC=bf16"
for DS in n3dv; do
  env $P SUF=_defaults2 bash prof_live.sh $DS > /dev/null 2>&1
  env $P CLIPGS_FUSED_DEC=1 SUF=_fdec bash prof_live.sh $DS > /dev/null 2>&1
  env $P CLIPGS_HASH_LAZY=1 SUF=_lazy bash prof_live.sh $DS > /dev/null 2>&1
  env $P PRUNE_AT=50 SUF=_pa50 bash prof_live.sh $DS > /dev/null 2>&1
  echo "[$(date -u +%T)] profiles $DS done"
done
echo ALL DONE
