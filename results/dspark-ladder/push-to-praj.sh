#!/bin/bash
# dspark-ladder: copy the code to praj (flowday only), then check it there (prepared 2026-11-24 IST).
#   DRY=1 bash results/dspark-ladder/push-to-praj.sh   -> lists what would change; copies nothing
#   bash results/dspark-ladder/push-to-praj.sh         -> copies, then checks sha256 on praj
# Copies scripts/, configs/, tests/, results/dflash10-rollouts/ (the GPU lock wrapper), results/dspark-ladder/,
# third_party/dflash/ and third_party/deepspec/ into $R/target-drift (no .git, no __pycache__). Nothing on praj is
# deleted. No data and no model are copied: the script checks the DSpark sha256 and the pilot prompts sha256 on praj.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowday
T=$R/target-drift
L=/home/vipen/Documents/viplol/target-drift
LD=/home/vipen/Documents/viplol/data/target-drift
DSPARK_SHA=f9e31587608441f235d46410e7201f8cb1647be5cd077065c89cc02c37ae86a7
cd $L
OPT="-a -i --checksum --exclude=__pycache__ --exclude=*.pyc --exclude=.git"
[ "${DRY:-0}" = 1 ] && OPT="$OPT -n" && echo "DRY RUN: nothing is copied"
DIRS="scripts configs tests results/dflash10-rollouts results/dspark-ladder third_party/dflash third_party/deepspec"
for f in scripts/dspark_ladder.py scripts/ladder_score.py tests/test_dspark_ladder.py configs/vd-v1/ladder-p80.json; do
  [ -s $f ] || { echo "STOP: $f is missing here"; exit 1; }
done
find $DIRS -type f ! -path '*/__pycache__/*' ! -name '*.pyc' ! -path '*/.git/*' ! -name '.git' \
     ! -path results/dspark-ladder/SHA256SUMS ! -path 'results/dspark-ladder/grading/*' ! -name 'quality.*' \
     ! -name 'samples.html' | LC_ALL=C sort | xargs sha256sum > results/dspark-ladder/SHA256SUMS
[ "${DRY:-0}" = 1 ] || ssh praj "mkdir -p $T/results/dspark-ladder $T/third_party $R/logs/dspark-ladder"
for d in $DIRS; do
  rsync $OPT $d/ praj:$T/$d/
done
if [ "${DRY:-0}" != 1 ]; then
  ssh praj "cd $T && sha256sum --quiet -c results/dspark-ladder/SHA256SUMS" \
    && echo "code: $(wc -l < results/dspark-ladder/SHA256SUMS) files match SHA256SUMS on praj"
  b=$(ssh praj "sha256sum $R/models/dspark_qwen3_4b_block7/model.safetensors | cut -d' ' -f1")
  [ "$b" = "$DSPARK_SHA" ] || { echo "STOP: DSpark model.safetensors on praj has sha256 $b, expected $DSPARK_SHA"; exit 1; }
  echo "model: DSpark model.safetensors on praj matches ($DSPARK_SHA)"
  a=$(sha256sum $LD/dflash5-free-pilot-v1/prompts.jsonl | cut -d' ' -f1)
  b=$(ssh praj "sha256sum $R/data/target-drift/dflash5-free-pilot-v1/prompts.jsonl | cut -d' ' -f1")
  [ "$a" = "$b" ] || { echo "STOP: dflash5-free-pilot-v1 prompts differ on praj ($b) from friday ($a)"; exit 1; }
  echo "data: dflash5-free-pilot-v1 prompts match ($a)"
fi
echo "pushed $(TZ=Asia/Kolkata date '+%F %T IST')"
