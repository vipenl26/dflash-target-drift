#!/bin/bash
# DSpark smoke, before step A of docs/dspark-rollouts-plan-2026-11-23.md (prepared 2026-11-23; NOT RUN; launch only on
# the user's yes). One smoke per rule: the chain smoke step (ONLY=smoke) with 1 shard, 2 pilot prompts (--limit 2),
# cap 2048, then the merge and the chain layout check (mode delta4, rule config equal to the file, DSpark sha256,
# drafter_kind dspark, block_size 8, dev rows equal to co-align-v1). About 3 to 6 min per rule (model load + 2 prompts).
# Runs: $R/data/target-drift/dspark-smoke-<rule> (the smoke step deletes and rebuilds the run each time).
# Logs: $R/logs/dflash10/ (chain.log, smoke.shard0.log, smoke-layout.log) and $R/logs/dspark-rollouts/smoke.log.
# Options: RULES="<rule> ..." (names of configs/vd-v1/<rule>.json), DF_JOB=<slurm job id>, PARITY=0 (skip the parity check).
R=/data/group_ravi/users/pratyush.jena/misc/flowday
cd $R/target-drift || exit 1
L=$R/logs/dspark-rollouts
mkdir -p $L
ist() { TZ=Asia/Kolkata date '+%F %T IST'; }
fail=0
echo "[$(ist)] smoke start rules=[${RULES:-default}] job=${DF_JOB:-1526}" | tee -a $L/smoke.log
# GPU parity first (plan section 6; scripts/dspark_rollout_parity.py): 8 pilot prompts, cap 512. The new decoder with no
# hook and with a strict hook must give the same tokens as speculative_dspark (the 20 Nov smoke decoder). A failure
# stops the smoke before any rule runs. Output: $L/parity.json and $L/parity.log (pull-from-praj.sh copies both).
if [ "${PARITY:-1}" = 1 ]; then
  echo "[$(ist)] parity start" | tee -a $L/smoke.log
  DR_R=$R DF_JOB=${DF_JOB:-1526} bash results/dflash10-rollouts/run-gpu-locked.sh $L/parity.log \
    scripts/dspark_rollout_parity.py --prompts 8 --max-new-tokens 512 --out $L/parity.json
  rc=$?
  echo "[$(ist)] parity exit $rc ($(tail -1 $L/parity.log))" | tee -a $L/smoke.log
  [ $rc = 0 ] || { echo "[$(ist)] smoke end failed=1 (parity)" | tee -a $L/smoke.log; exit 1; }
fi
for rule in ${RULES:-relax-g8-k0-open relax-g12-k0-open relax-g16-k0-open relax-g16-k0-lg8 relax-ginf-k0-lg8}; do
  echo "[$(ist)] smoke $rule start" | tee -a $L/smoke.log
  # RUN = SMOKE: the chain dry run then reads only the smoke run (no sweep run is touched).
  DR_R=$R DF_JOB=${DF_JOB:-1526} DRAFTER_KIND=dspark SRC=dflash5-free-pilot-v1 RUN=dspark-smoke-$rule \
  SMOKE=dspark-smoke-$rule MODE=delta4 RULE=configs/vd-v1/$rule.json DRAFTER=$R/models/dspark_qwen3_4b_block7 \
  MAX_NEW=2048 EXPECT_TRAIN=256 SHARDS=1 ONLY=smoke \
    bash results/dflash10-rollouts/chain-praj.sh
  rc=$?
  [ $rc = 0 ] || fail=1
  echo "[$(ist)] smoke $rule exit $rc" | tee -a $L/smoke.log
done
echo "[$(ist)] smoke end failed=$fail" | tee -a $L/smoke.log
exit $fail
