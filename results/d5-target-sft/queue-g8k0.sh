#!/bin/bash
# Queue (2026-11-19 IST, user: "gpu is not idle so just queue it"): start the target SFT on the 10 % drafter-only
# rollouts (run dflash5-g8k0, rule relax-g8-k0-open) when the friday GPU is free. The GPU is shared: start only after
# GPU 0 has >= 16 GiB free in 10 checks in a row (one check per minute), so that a short gap between someone
# else's jobs does not start it. Then run run-friday.sh once and stop.
#   Data: the friday copy of dflash5-g8k0 (pull loop logs/dflash10/pull-praj-g8k0.sh), --drop-cut (rows cut at the
#   2048 cap are not trained: most loop rows are cut rows).
#   Out: models/target-drift/d5-target-sft/g8k0; logs: logs/d5-target-sft-g8k0; wandb run name d5-target-sft-g8k0.
# Start:  setsid nohup bash results/d5-target-sft/queue-g8k0.sh > /home/vipen/Documents/viplol/logs/d5-target-sft-g8k0.queue.log 2>&1 < /dev/null &
# Cancel: pkill -f "[q]ueue-g8k0.sh"
L=/home/vipen/Documents/viplol
cd $L/target-drift || exit 1
stamp() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }
NEED_MIB=16384
ok=0
echo "[$(stamp)] queued; waiting for >= $NEED_MIB MiB free on GPU 0 in 10 checks in a row"
while [ $ok -lt 10 ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null | head -1)
  if [ -n "$free" ] && [ "$free" -ge $NEED_MIB ]; then ok=$((ok + 1)); else ok=0; fi
  sleep 60
done
echo "[$(stamp)] GPU free (${free} MiB); starting the trainer"
RUN_NAME=d5-target-sft-g8k0 OUT=$L/models/target-drift/d5-target-sft/g8k0 LOG_DIR=$L/logs/d5-target-sft-g8k0 \
  bash results/d5-target-sft/run-friday.sh \
  --shards "$L/data/target-drift/dflash5-g8k0/shards/rollouts.shard*of6.jsonl" \
  --chain-after "[2026-11-18 18:25" --pull-log $L/logs/dflash10/pull-praj-g8k0.log --drop-cut
echo "[$(stamp)] queue done (exit $?)"
