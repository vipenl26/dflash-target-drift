#!/bin/bash
# Rule sweep (2026-11-18, user: "only 3% is drafter token, that is very low"; target: >= 80% agreement with the target,
# no gibberish). Drafter-led rollouts with the ORIGINAL DFlash drafter on the 256 pilot prompts (dflash5-free-pilot-v1),
# cap 2048, 6 shards, one rule after the other (the chain lock allows one chain). Smoke skipped (ONLY=collect).
# Baseline delta-4 rows for the same prompts: dflash5-pinned-delta4 (stopped run, first rows of each shard).
R=/data/group_ravi/users/pratyush.jena/misc/flowday
cd $R/target-drift || exit 1
for rule in ${RULES:-relax-g4-m4-r05 relax-g6-m4-r10 relax-g8-m8-r20 relax-g8-open}; do
  DR_R=$R DF_JOB=1526 SRC=dflash5-free-pilot-v1 RUN=dflash5-sweep-$rule MODE=delta4 RULE=configs/vd-v1/$rule.json \
  DRAFTER=$R/models/Qwen3-4B-DFlash-b16 MAX_NEW=2048 EXPECT_TRAIN=256 SHARDS=6 COLLECT_HOURS=2 ONLY=collect \
    bash results/dflash10-rollouts/chain-praj.sh
  echo "[$(TZ=Asia/Kolkata date '+%F %T IST')] sweep $rule exit $?"
done
echo "[$(TZ=Asia/Kolkata date '+%F %T IST')] sweep end"
