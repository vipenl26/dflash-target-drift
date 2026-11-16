#!/bin/bash
# vd-v1 full-set correctness run on praj: 4 arms x all prompts of gsm8k, math500, humaneval, mbpp
# (1319 + 500 + 164 + 257 = 2240 prompts), greedy, 2048 new tokens. Generation only; grading is a separate step.
# Output: results/vd-v1-fullset/<arm>/<set>.shard<K>of<N>.jsonl and results/vd-v1-fullset/manifest.json.
# Usage on praj:  bash $R/target-drift/results/vd-v1/chain-fullset-praj.sh   (SHARDS=3 by default)
# A second start resumes: each shard skips the lines it already wrote. Keep SHARDS the same on a resume.
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
cd $R/target-drift
LOG=$R/logs/vd-v1-fullset-chain.log
SHARDS=${SHARDS:-3}
stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
echo "chain start shards=$SHARDS $(stamp)" >> $LOG
# 1. Smoke: 2 prompts per set, all 4 arms (32 decoder calls, a few minutes). Stops the chain on failure.
$R/run703.sh $R/logs/vd-v1-fullset-smoke.log scripts/vd_v1_fullset.py --limit 2 --output-dir results/vd-v1-fullset-smoke
S=$?; echo "smoke exit $S $(stamp)" >> $LOG; [ $S -ne 0 ] && exit $S
# 2. Full sets: SHARDS processes at the same time on the one 96 GB GPU (overlapping srun steps).
PIDS=()
for K in $(seq 0 $((SHARDS - 1))); do
  $R/run703.sh $R/logs/vd-v1-fullset-shard$K.log scripts/vd_v1_fullset.py --shard $K --num-shards $SHARDS &
  PIDS+=($!)
  echo "shard $K started (pid $!) $(stamp)" >> $LOG
done
FAIL=0
for K in $(seq 0 $((SHARDS - 1))); do
  wait ${PIDS[$K]}; S=$?
  echo "shard $K exit $S $(stamp)" >> $LOG
  [ $S -ne 0 ] && FAIL=1
done
echo "chain end failed=$FAIL $(stamp)" >> $LOG
exit $FAIL
