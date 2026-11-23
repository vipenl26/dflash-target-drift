#!/bin/bash
# dspark-free-compare on praj: free rollouts (drafter writes alone, no check) on the 256 train prompts of
# dflash5-free-pilot-v1 with scripts/free_rollout_compare.py. User 2026-11-21: "run the rollout on praj, and copy the
# data". Arms: dspark-k7, dflash-k15, dflash-k7. Greedy, cap 2,048 new tokens. No timing.
#
# Two GPU processes only (the GPU of Slurm job $DF_JOB is shared with other work, about 71 GB in use on 2026-11-21):
#   process A: dflash shard 0 of 2
#   process B: dspark (all 256), then dflash shard 1 of 2
# Both run under one hold of the overnight GPU lock (the same lock file as the other praj chains).
# Resume: a new launch skips the (arm, prompt) pairs that the record files hold.
#
# Launch (from friday, after push-to-praj.sh):
#   ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift && mkdir -p ../logs/dspark-free-compare && \
#     setsid nohup bash results/dspark-free-compare/run-praj.sh > ../logs/dspark-free-compare/run.out 2>&1 < /dev/null &'
# Watch:  ssh praj 'tail -2 /data/group_ravi/users/pratyush.jena/misc/flowday/logs/dspark-free-compare/*.log'
# Stop:   ssh praj pkill -f dspark-free-compare/run-praj.sh; ssh praj pkill -f free_rollout_compare.py
# Pull:   bash results/dspark-free-compare/pull-from-praj.sh (friday keeps the master copy)
R=/data/group_ravi/users/pratyush.jena/misc/flowday
PY=/data/group_ravi/scratch/miniconda3/envs/pratyush.jena/specrnn/bin/python
JOB=${DF_JOB:-1526}
LOCK=$R/target-drift/results/overnight-1029/gpu.lock
OUT=$R/data/target-drift/dspark-free-compare
LOGS=$R/logs/dspark-free-compare
cd $R/target-drift || exit 1
mkdir -p $OUT $LOGS
export PYTHONPATH=$R/pylibs:$R/target-drift/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
stamp() { echo "$(date -u '+%F %T UTC') / $(TZ=Asia/Kolkata date '+%F %T IST') $*"; }
run() {  # run <log> <args...>
    local log=$1; shift
    srun --jobid=$JOB --overlap --gres=gpu:96g:1 -N1 -n1 $PY scripts/free_rollout_compare.py "$@" >> $LOGS/$log 2>&1
}
stamp "start (job $JOB)"
sha256sum scripts/free_rollout_compare.py scripts/dspark_model.py $R/data/target-drift/dflash5-free-pilot-v1/prompts.jsonl
exec 9> $LOCK
flock -w 600 9 || { stamp "STOP: the GPU lock is held by another chain"; exit 1; }
stamp "lock held"
( run dflash.shard0.log --drafter dflash --partition train --shard 0 --shards 2 --records $OUT/dflash.shard0of2.jsonl
  stamp "process A exit $?" ) &
( run dspark.log --drafter dspark --partition train --records $OUT/dspark.shard0of1.jsonl
  stamp "process B dspark exit $?"
  run dflash.shard1.log --drafter dflash --partition train --shard 1 --shards 2 --records $OUT/dflash.shard1of2.jsonl
  stamp "process B dflash exit $?" ) &
wait
stamp "done"; wc -l $OUT/*.jsonl
