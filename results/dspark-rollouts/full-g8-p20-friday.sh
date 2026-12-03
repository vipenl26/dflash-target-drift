#!/bin/bash
# DSpark full run on friday (RTX 3090 24 GB), rule G8-20. User request 2026-11-25: "run the full run with G8-20 on friday".
# Rule configs/vd-v1/ladder-g8-p20.json: greedy DSpark drafts, gap limit 8 nats, ledger cap 20 % (+2), loop guard 8.
# Gap ladder (docs/dspark-ladder-plan-2026-11-24.md sec 9): share 12.3 %, correct 20/32 (= target), grade -0.5 vs L0.
# Prompts: dflash5-v1 (40,000 train rows; dev rows copied from co-align-v1). Cap 2,048 new tokens. 2 GPU processes.
# Chain: results/dflash10-rollouts/chain-praj.sh (smoke 2 prompts per shard, then collect). A stop is safe; launch again
# to resume (keep SHARDS=2).
# Launch (friday, folder target-drift):
#   mkdir -p ../logs/dspark-g8-p20 && setsid nohup bash results/dspark-rollouts/full-g8-p20-friday.sh \
#     > ../logs/dspark-g8-p20/chain.out 2>&1 < /dev/null &
# Watch: tail -f ../logs/dspark-g8-p20/chain.log ; tail -2 ../logs/dspark-g8-p20/collect.shard*.log
# Stop:  pkill -f full-g8-p20-friday.sh; pkill -f chain-praj.sh; pkill -f "dr_v1_collect.py.*dspark-g8-p20"
R=/home/vipen/Documents/viplol
export DR_R=$R DR_PY=/home/vipen/.conda/envs/viplol/bin/python DF_JOB=none DF_SRUN=none
export CHAIN_LOGS=$R/logs/dspark-g8-p20
export DRAFTER_KIND=dspark MODE=delta4 DRAFTER=$R/models/dspark_qwen3_4b_block7 RULE=configs/vd-v1/ladder-g8-p20.json
export SRC=dflash5-v1 EXPECT_TRAIN=40000 RUN=dspark-g8-p20 SMOKE=dspark-g8-p20-smoke
export SHARDS=${SHARDS:-2} MAX_NEW=2048 COLLECT_HOURS=${COLLECT_HOURS:-72}
[ -n "${ONLY+x}" ] && export ONLY
exec bash $R/target-drift/results/dflash10-rollouts/chain-praj.sh
