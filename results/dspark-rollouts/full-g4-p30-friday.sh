#!/bin/bash
# DSpark full run on friday (RTX 3090 24 GB), rule gap 4 (S4 of the gap sweep). User request 2026-11-26 (IST):
# "start gap 4 rollout on friday and we will give more weigh to drafter-only tokens".
# Rule configs/vd-v1/sweep-g4-p30.json: greedy DSpark drafts, gap limit 4 nats, ledger cap 30 % (+2; does not act at
# gap 4), loop guard 8. Gap sweep (docs/dspark-ladder-plan-2026-11-24.md sec 11): share 9.9 % on the train prompts,
# correct = L0 (5 lost, 5 gained of 182), loops 6.2 %, completed 93 %.
# Prompts: dflash5-v1 (40,000 train rows; dev rows copied from co-align-v1). Cap 2,048 new tokens. 2 GPU processes.
# Same prompts and the same shard split as the paused G8-20 run (full-g8-p20-friday.sh), thus the first rows of each
# shard are the same prompts in both runs.
# Chain: results/dflash10-rollouts/chain-praj.sh (smoke 2 prompts per shard, then collect). A stop is safe; launch again
# to resume (keep SHARDS=2).
# Launch (friday, folder target-drift):
#   mkdir -p ../logs/dspark-g4-p30 && setsid nohup bash results/dspark-rollouts/full-g4-p30-friday.sh \
#     > ../logs/dspark-g4-p30/chain.out 2>&1 < /dev/null &
# Watch: tail -f ../logs/dspark-g4-p30/chain.log ; tail -n 2 ../logs/dspark-g4-p30/collect.shard*.log
# Stop:  find the PIDs with  ps -eo pid,cmd | grep -E "[f]ull-g4-p30|[c]hain-praj|[d]r_v1_collect.*dspark-g4-p30"
#        and kill them by PID (a pkill -f pattern can also match the shell that runs it).
R=/home/vipen/Documents/viplol
export DR_R=$R DR_PY=/home/vipen/.conda/envs/viplol/bin/python DF_JOB=none DF_SRUN=none
export CHAIN_LOGS=$R/logs/dspark-g4-p30
export DRAFTER_KIND=dspark MODE=delta4 DRAFTER=$R/models/dspark_qwen3_4b_block7 RULE=configs/vd-v1/sweep-g4-p30.json
export SRC=dflash5-v1 EXPECT_TRAIN=40000 RUN=dspark-g4-p30 SMOKE=dspark-g4-p30-smoke
export SHARDS=${SHARDS:-2} MAX_NEW=2048 COLLECT_HOURS=${COLLECT_HOURS:-72}
[ -n "${ONLY+x}" ] && export ONLY
exec bash $R/target-drift/results/dflash10-rollouts/chain-praj.sh
