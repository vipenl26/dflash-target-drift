#!/bin/bash
# dspark-free-compare: copy the record files and the logs from praj to friday (friday keeps the master copy), then
# merge them here (CPU) into the two JSON files:
#   results/dspark-free-compare/dspark-free-256.json and dflash-free-256.json
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowday
L=/home/vipen/Documents/viplol/target-drift
D=/home/vipen/Documents/viplol/data/target-drift/dspark-free-compare
PY=/home/vipen/.conda/envs/viplol/bin/python
mkdir -p $D $L/results/dspark-free-compare/praj-logs
rsync -a praj:$R/data/target-drift/dspark-free-compare/ $D/
rsync -a praj:$R/logs/dspark-free-compare/ $L/results/dspark-free-compare/praj-logs/
cd $L/scripts
CUDA_VISIBLE_DEVICES= $PY free_rollout_compare.py --drafter dspark --merge "$D/dspark.shard*.jsonl" \
    --output $L/results/dspark-free-compare/dspark-free-256.json
CUDA_VISIBLE_DEVICES= $PY free_rollout_compare.py --drafter dflash --merge "$D/dflash.shard*.jsonl" \
    --output $L/results/dspark-free-compare/dflash-free-256.json
echo "pulled and merged $(TZ=Asia/Kolkata date '+%F %T IST')"
