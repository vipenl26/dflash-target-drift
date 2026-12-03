#!/bin/bash
# dspark-rollouts: copy the code to praj (flowday only), then check it there (prepared 2026-11-23).
#   DRY=1 bash results/dspark-rollouts/push-to-praj.sh   -> lists what would change (checksums); copies nothing
#   bash results/dspark-rollouts/push-to-praj.sh         -> copies, then checks sha256 on praj
# Copies: scripts/, configs/, tests/, results/dflash10-rollouts/, results/dspark-rollouts/, third_party/dflash/ and
# third_party/deepspec/ (no .git, no __pycache__) into $R/target-drift. friday is the source of truth; nothing is
# deleted on praj. No data and no model are copied: the pilot prompts (dflash5-free-pilot-v1), dflash5-v1, co-align-v1
# and the DSpark checkpoint are on praj already; the script checks the DSpark sha256 and the pilot prompts sha256.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowday
T=$R/target-drift
L=/home/vipen/Documents/viplol/target-drift
LD=/home/vipen/Documents/viplol/data/target-drift
DSPARK_SHA=f9e31587608441f235d46410e7201f8cb1647be5cd077065c89cc02c37ae86a7
cd $L
OPT="-a -i --checksum --exclude=__pycache__ --exclude=*.pyc --exclude=.git"
[ "${DRY:-0}" = 1 ] && OPT="$OPT -n" && echo "DRY RUN: nothing is copied"
DIRS="scripts configs tests results/dflash10-rollouts results/dspark-rollouts third_party/dflash third_party/deepspec"
for f in configs/vd-v1/relax-ginf-k0-lg8.json scripts/dspark_speculation.py tests/test_dspark_rollouts.py; do
  [ -s $f ] || { echo "STOP: $f is missing here (write and test the Python side first)"; exit 1; }
done
# The checksum list of every pushed file (SHA256SUMS itself is not in it).
find $DIRS -type f ! -path '*/__pycache__/*' ! -name '*.pyc' ! -path '*/.git/*' ! -name '.git' \
     ! -path results/dspark-rollouts/SHA256SUMS | LC_ALL=C sort | xargs sha256sum > results/dspark-rollouts/SHA256SUMS
[ "${DRY:-0}" = 1 ] || ssh praj "mkdir -p $T/results/dspark-rollouts $T/third_party $R/logs/dspark-rollouts"
for d in $DIRS; do
  rsync $OPT $d/ praj:$T/$d/
done
if [ "${DRY:-0}" != 1 ]; then
  ssh praj "cd $T && sha256sum --quiet -c results/dspark-rollouts/SHA256SUMS" \
    && echo "code: $(wc -l < results/dspark-rollouts/SHA256SUMS) files match SHA256SUMS on praj"
  b=$(ssh praj "sha256sum $R/models/dspark_qwen3_4b_block7/model.safetensors | cut -d' ' -f1")
  [ "$b" = "$DSPARK_SHA" ] || { echo "STOP: DSpark model.safetensors on praj has sha256 $b, expected $DSPARK_SHA"; exit 1; }
  echo "model: DSpark model.safetensors on praj matches ($DSPARK_SHA)"
  a=$(sha256sum $LD/dflash5-free-pilot-v1/prompts.jsonl | cut -d' ' -f1)
  b=$(ssh praj "sha256sum $R/data/target-drift/dflash5-free-pilot-v1/prompts.jsonl | cut -d' ' -f1")
  [ "$a" = "$b" ] || { echo "STOP: dflash5-free-pilot-v1 prompts differ on praj ($b) from friday ($a)"; exit 1; }
  echo "data: dflash5-free-pilot-v1 prompts match ($a)"
fi
echo "pushed $(TZ=Asia/Kolkata date '+%F %T IST')"
