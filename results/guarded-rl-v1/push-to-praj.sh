#!/bin/bash
# guarded-rl-v1: copy the code and the prompt data to praj (flowday only), then check them there (prepared 2026-11-30 IST).
#   DRY=1 bash results/guarded-rl-v1/push-to-praj.sh   -> lists what would change; copies nothing
#   bash results/guarded-rl-v1/push-to-praj.sh         -> copies, then checks sha256 on praj
# Copies scripts/, configs/, tests/, results/guarded-rl-v1/ (scripts and README only) and
# data/target-drift/guarded-rl-v1/ into $R. Nothing on praj is deleted. Models are not copied: the script checks the
# sha256 of the g8k0 start adapter and the DFlash drafter on praj against friday.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowday
T=$R/target-drift
L=/home/vipen/Documents/viplol/target-drift
LD=/home/vipen/Documents/viplol/data/target-drift
LM=/home/vipen/Documents/viplol/models
cd $L
OPT="-a -i --checksum --exclude=__pycache__ --exclude=*.pyc --exclude=.git"
[ "${DRY:-0}" = 1 ] && OPT="$OPT -n" && echo "DRY RUN: nothing is copied"
DIRS="scripts configs tests"
for f in scripts/guarded_rl.py scripts/grl_reward.py scripts/grl_data.py configs/guarded-rl-v1.json \
         results/guarded-rl-v1/run-praj.sh $LD/guarded-rl-v1/train.jsonl $LD/guarded-rl-v1/dev.jsonl; do
  [ -s $f ] || { echo "STOP: $f is missing here"; exit 1; }
done
find $DIRS -type f ! -path '*/__pycache__/*' ! -name '*.pyc' | LC_ALL=C sort | xargs sha256sum > results/guarded-rl-v1/SHA256SUMS
sha256sum results/guarded-rl-v1/*.sh results/guarded-rl-v1/README.md >> results/guarded-rl-v1/SHA256SUMS
[ "${DRY:-0}" = 1 ] || ssh praj "mkdir -p $T/results/guarded-rl-v1 $R/data/target-drift/guarded-rl-v1 $R/logs/guarded-rl-v1"
for d in $DIRS; do
  rsync $OPT $d/ praj:$T/$d/
done
rsync $OPT results/guarded-rl-v1/*.sh results/guarded-rl-v1/README.md results/guarded-rl-v1/SHA256SUMS \
  praj:$T/results/guarded-rl-v1/
rsync $OPT $LD/guarded-rl-v1/ praj:$R/data/target-drift/guarded-rl-v1/
if [ "${DRY:-0}" != 1 ]; then
  ssh praj "cd $T && sha256sum --quiet -c results/guarded-rl-v1/SHA256SUMS" \
    && echo "code: $(wc -l < results/guarded-rl-v1/SHA256SUMS) files match SHA256SUMS on praj"
  a=$(cd $LD/guarded-rl-v1 && sha256sum train.jsonl dev.jsonl manifest.json)
  b=$(ssh praj "cd $R/data/target-drift/guarded-rl-v1 && sha256sum train.jsonl dev.jsonl manifest.json")
  [ "$a" = "$b" ] || { echo "STOP: guarded-rl-v1 data differs on praj"; exit 1; }
  echo "data: guarded-rl-v1 train/dev/manifest match"
  for f in target-drift/d5-target-sft/g8k0/adapter_model.safetensors target-drift/d5-target-sft/g8k0/adapter_config.json \
           Qwen3-4B-DFlash-b16/model.safetensors; do
    a=$(sha256sum $LM/$f | cut -d' ' -f1)
    b=$(ssh praj "sha256sum $R/models/$f | cut -d' ' -f1")
    [ "$a" = "$b" ] || { echo "STOP: $f differs on praj ($b) from friday ($a)"; exit 1; }
    echo "model: $f matches"
  done
fi
echo "pushed $(TZ=Asia/Kolkata date '+%F %T IST')"
