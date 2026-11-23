#!/bin/bash
# dflash5-v1 drafter finetune on harshajarvis (RTX 3090 24 GB, no Slurm). User request 2026-11-17 ~19:10 UTC:
# "with whatever rollout we have start the finetune on harshajarvis".
#
# Data: dflash5-delta4 (40,000 drafter-led delta-4 rollouts, cap 512; 48 dev rows of co-align-v1). The cap-2048
#   regen of the 25,539 cut rows (dflash5-cut2048-delta4) still runs on friday and is NOT in this data. A cut row
#   is still a correct prefix of the delta-4 decode, so it is valid training text.
# Recipe: the D3-drafterled recipe of drafter-rollouts-v1 (= drafter-auf recipe): AUF loss, LoRA r64 on all drafter
#   projections + fc, LR 1e-4, seed 17, init = pinned Qwen3-4B-DFlash-b16, --labels target-argmax.
#   Steps = 3 epochs x training rows / 4 (config default). Eval and checkpoint every 2,500 steps (each checkpoint is a
#   merged drafter of about 1.1 GB; every 500 steps would be about 60 GB).
#
# Launch (from friday):
#   ssh harshajarvis 'cd /home/harsha/viplol/friday-run/target-drift && \
#     setsid nohup bash results/dflash5-train/run-harshajarvis.sh > ../logs/dflash5-train/train.out 2>&1 < /dev/null &'
#   SMOKE=1 before "setsid" runs the 2-step smoke (longest rows) instead.
# Watch:  ssh harshajarvis tail -3 /home/harsha/viplol/friday-run/logs/dflash5-train/train.out
# Stop:   ssh harshajarvis pkill -f 'train_drafter.py.*D5-drafterled'   (D5-new for the new rollout run)
# Env: RUN_NAME, SRC (defaults = the old rollout run), SMOKE=1, LEVERS_MEM_CAP_GIB (default 20).
# Pull back to friday after the run (friday is main): results/dflash5-v1/D5-drafterled, the logs, and the best
#   checkpoint(s) from models/target-drift/dflash5-v1/D5-drafterled.
R=/home/harsha/viplol/friday-run
cd $R/target-drift || exit 1
PY=/home/harsha/miniconda3/envs/viplol/bin/python
export PYTHONPATH=$R/target-drift/scripts HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 LEVERS_MEM_CAP_GIB=${LEVERS_MEM_CAP_GIB:-20} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN_NAME=${RUN_NAME:-D5-drafterled}   # D5-drafterled = old rollout run (2026-11-17); D5-new = new rollout run
SRC=${SRC:-dflash5-delta4}            # old rollout; the new rollout run uses a dflash5-delta4-new<UTC stamp> snapshot
ARGS="--config configs/dflash5-v1.json --run-name $RUN_NAME --experiment-id dflash5-v1 --support auf --seed 17 \
  --lr 1e-4 --source-run $SRC --labels target-argmax"
echo "[$(date -u '+%F %T UTC')] start host=$(hostname) smoke=${SMOKE:-0} run=$RUN_NAME src=$SRC mem_cap=$LEVERS_MEM_CAP_GIB"
if [ "${SMOKE:-0}" = 1 ]; then
  $PY scripts/train_drafter.py $ARGS --smoke --steps 2 --eval-interval 2
else
  $PY scripts/train_drafter.py $ARGS --eval-interval 2500
fi
rc=$?
echo "[$(date -u '+%F %T UTC')] end exit $rc"
exit $rc
