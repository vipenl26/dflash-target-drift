#!/bin/bash
# dspark-free-compare: copy the code, the run script and the DSpark checkpoint to praj (flowday only), then check sha256.
#   DRY=1 bash results/dspark-free-compare/push-to-praj.sh   -> list what would change; copy nothing
# The pilot prompts (dflash5-free-pilot-v1) and the Qwen3-4B / DFlash-b16 checkpoints are on praj already
# (sha256 of prompts.jsonl checked: fb6fa483...).
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowday
T=$R/target-drift
L=/home/vipen/Documents/viplol/target-drift
M=/home/vipen/Documents/viplol/models/dspark_qwen3_4b_block7
cd $L
OPT="-a -i --checksum"
[ "${DRY:-0}" = 1 ] && OPT="$OPT -n" && echo "DRY RUN: nothing is copied"
FILES="scripts/free_rollout_compare.py scripts/dspark_model.py configs/model-sources.json configs/deepspec-source.json
  results/dspark-free-compare/run-praj.sh"
sha256sum $FILES > results/dspark-free-compare/SHA256SUMS
[ "${DRY:-0}" = 1 ] || ssh praj "mkdir -p $T/results/dspark-free-compare $R/models/dspark_qwen3_4b_block7"
rsync $OPT scripts/free_rollout_compare.py scripts/dspark_model.py praj:$T/scripts/
rsync $OPT configs/model-sources.json configs/deepspec-source.json praj:$T/configs/
rsync $OPT results/dspark-free-compare/run-praj.sh results/dspark-free-compare/SHA256SUMS praj:$T/results/dspark-free-compare/
rsync $OPT $M/ praj:$R/models/dspark_qwen3_4b_block7/
if [ "${DRY:-0}" != 1 ]; then
  ssh praj "cd $T && sha256sum --quiet -c results/dspark-free-compare/SHA256SUMS" && echo "code: files match SHA256SUMS on praj"
  a=$(cd $M && sha256sum model.safetensors config.json | sha256sum | cut -d' ' -f1)
  b=$(ssh praj "cd $R/models/dspark_qwen3_4b_block7 && sha256sum model.safetensors config.json | sha256sum | cut -d' ' -f1")
  [ "$a" = "$b" ] || { echo "STOP: the DSpark checkpoint differs on praj"; exit 1; }
  echo "model: DSpark checkpoint matches ($a)"
fi
echo "pushed $(TZ=Asia/Kolkata date '+%F %T IST')"
