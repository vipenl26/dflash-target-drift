#!/bin/bash
# DSpark rule sweep, step A of docs/dspark-rollouts-plan-2026-11-23.md (prepared 2026-11-23; NOT RUN; launch only on
# the user's yes). DSpark-led rollouts: the official DSpark drafter (deepseek-ai/dspark_qwen3_4b_block7, 7 drafts per
# round) proposes, the target (Qwen3-4B) checks each block with one admission rule. Prompts: the 256 pilot prompts
# (dflash5-free-pilot-v1), the same prompts as the 18 Nov DFlash sweep and the 21 Nov DSpark free run (catalog 26c).
# Cap 2048, greedy, $SHARDS processes (default 6) under the chain lock and the GPU lock; one rule after the other.
# Smoke skipped (ONLY=collect): run results/dspark-rollouts/smoke-praj.sh first.
# Runs: $R/data/target-drift/dspark-sweep-<rule>. Logs: $R/logs/dflash10/ (chain) and $R/logs/dspark-rollouts/sweep.log.
# Options: RULES="<rule> ..." (names of configs/vd-v1/<rule>.json), SHARDS=<processes>, DF_JOB=<slurm job id>.
R=/data/group_ravi/users/pratyush.jena/misc/flowday
cd $R/target-drift || exit 1
L=$R/logs/dspark-rollouts
mkdir -p $L
ist() { TZ=Asia/Kolkata date '+%F %T IST'; }
echo "[$(ist)] sweep start rules=[${RULES:-default}] shards=${SHARDS:-6} job=${DF_JOB:-1526}" | tee -a $L/sweep.log
for rule in ${RULES:-relax-g8-k0-open relax-g12-k0-open relax-g16-k0-open relax-g16-k0-lg8 relax-ginf-k0-lg8}; do
  echo "[$(ist)] sweep $rule start" | tee -a $L/sweep.log
  DR_R=$R DF_JOB=${DF_JOB:-1526} DRAFTER_KIND=dspark SRC=dflash5-free-pilot-v1 RUN=dspark-sweep-$rule \
  SMOKE=dspark-sweep-$rule-smoke MODE=delta4 RULE=configs/vd-v1/$rule.json DRAFTER=$R/models/dspark_qwen3_4b_block7 \
  MAX_NEW=2048 EXPECT_TRAIN=256 SHARDS=${SHARDS:-6} COLLECT_HOURS=2 ONLY=collect \
    bash results/dflash10-rollouts/chain-praj.sh
  rc=$?
  echo "[$(ist)] sweep $rule exit $rc" | tee -a $L/sweep.log
done
echo "[$(ist)] sweep end" | tee -a $L/sweep.log
