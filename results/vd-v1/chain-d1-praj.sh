#!/bin/bash
# vd-v1 stage D1 on praj: strict recording runs and single-admission branch labels for the D2 judge.
# Prompts: $R/data/target-drift/vd-v1-d1/prompts.jsonl (train gsm8k 600, math 400, mbpp 254; dev 48), written by
# scripts/vd_v1_d1_prompts.py on vipen's machine and copied by results/vd-v1/sync-to-praj.sh. Cap 2048, block 16, greedy.
# Steps (each through run703.sh):
#   1. smoke: 4 train prompts, 2 branches each, results/vd-v1-d1-smoke, --require-identity: the recording output must
#      equal the plain official decoder and each branch must admit and keep the strict prefix (else exit 4).
#      A failed smoke stops the chain.
#   2. dev:   recording only (no branches), 48 dev prompts, one process.
#   3. train: SHARDS processes (default 3) at the same time on the one 96 GB GPU (overlapping srun steps).
# Output: results/vd-v1-d1/ (manifest.json, record/, features/, branch/). Logs: $R/logs/vd-v1-d1-*.log.
# A second start resumes: each step skips the prompts and branches it already wrote. Keep SHARDS the same on a resume.
# Usage on praj (detached):
#   cd $R/target-drift && nohup bash results/vd-v1/chain-d1-praj.sh > $R/logs/vd-v1-d1-chain.out 2>&1 < /dev/null &
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
cd $R/target-drift
LOG=$R/logs/vd-v1-d1-chain.log
SHARDS=${SHARDS:-3}
PROMPTS=$R/data/target-drift/vd-v1-d1/prompts.jsonl
stamp() { echo "$(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"; }
exec 9> $R/logs/vd-v1-d1-chain.lock
if ! flock -n 9; then echo "another vd-v1 D1 chain runs; stop $(stamp)" >> $LOG; exit 1; fi
echo "chain start shards=$SHARDS $(stamp)" >> $LOG
if [ ! -f $PROMPTS ]; then
  echo "prompts missing: $PROMPTS $(stamp)" >> $LOG; echo "chain end failed=1 $(stamp)" >> $LOG; exit 1
fi
# 1. Smoke: 4 prompts x (1 recording + 1 plain decoder + up to 2 branches), a few minutes. Stops the chain on failure.
$R/run703.sh $R/logs/vd-v1-d1-smoke.log scripts/vd_v1_d1_labels.py --prompts $PROMPTS --split train --limit 4 \
    --branches 2 --output-dir results/vd-v1-d1-smoke --require-identity
S=$?; echo "smoke exit $S $(stamp)" >> $LOG
if [ $S -ne 0 ]; then echo "chain end failed=1 $(stamp)" >> $LOG; exit $S; fi
FAIL=0
# 2. Dev recording: one process.
$R/run703.sh $R/logs/vd-v1-d1-dev.log scripts/vd_v1_d1_labels.py --prompts $PROMPTS --split dev
S=$?; echo "dev exit $S $(stamp)" >> $LOG
[ $S -ne 0 ] && FAIL=$((FAIL + 1))
# 3. Train: SHARDS processes at the same time.
PIDS=()
for K in $(seq 0 $((SHARDS - 1))); do
  $R/run703.sh $R/logs/vd-v1-d1-shard$K.log scripts/vd_v1_d1_labels.py --prompts $PROMPTS --split train \
      --shard $K --num-shards $SHARDS &
  PIDS+=($!)
  echo "shard $K started (pid $!) $(stamp)" >> $LOG
done
for K in $(seq 0 $((SHARDS - 1))); do
  wait ${PIDS[$K]}; S=$?
  echo "shard $K exit $S $(stamp)" >> $LOG
  [ $S -ne 0 ] && FAIL=$((FAIL + 1))
done
echo "chain end failed=$FAIL $(stamp)" >> $LOG
[ $FAIL -ne 0 ] && exit 1
exit 0
