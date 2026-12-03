#!/bin/bash
# dspark-ladder: copy the ladder runs and logs from praj to friday (friday keeps the master copy), compare sha256 of
# every copied data file, then (CPU, friday) write results/dspark-ladder/quality.md, quality.json, samples.html and the
# blind-grading packet (scripts/ladder_quality.py). Prepared 2026-11-24 IST. Safe while a run is active (a growing
# file gives a sha256 difference: run the script again). QUALITY=0 skips the quality step. Nothing on praj changes.
#   bash results/dspark-ladder/pull-from-praj.sh
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowday
D=$R/data/target-drift
L=/home/vipen/Documents/viplol/target-drift
LD=/home/vipen/Documents/viplol/data/target-drift
LL=/home/vipen/Documents/viplol/logs/dspark-ladder-praj
PY=/home/vipen/.conda/envs/viplol/bin/python
mkdir -p $LD $LL
runs=$(ssh praj "cd $D && ls -d dspark-ladder dspark-ladder-smoke dspark-ladder-gap 2>/dev/null" || true)
[ -n "$runs" ] || echo "no dspark-ladder runs on praj"
for run in $runs; do
  rsync -a praj:$D/$run/ $LD/$run/
done
rsync -a praj:$R/logs/dspark-ladder/ $LL/ 2>/dev/null || echo "no praj logs/dspark-ladder yet"
if [ -n "$runs" ]; then
  a=$(cd $LD && find $runs -type f | LC_ALL=C sort | xargs sha256sum)
  b=$(ssh praj "cd $D && find $(echo $runs) -type f | LC_ALL=C sort | xargs sha256sum")
  if [ "$a" = "$b" ]; then
    echo "sha256: $(echo "$a" | wc -l) files equal on friday and praj ($(echo $runs | wc -w) runs)"
  else
    echo "sha256 DIFFERS (a run is still writing? run the script again):"; diff <(echo "$b") <(echo "$a") | head -20
    exit 1
  fi
fi
# QRUN picks the run for the quality step (default dspark-ladder; the gap ladder: QRUN=dspark-ladder-gap, output in
# results/dspark-ladder/gap/).
QRUN=${QRUN:-dspark-ladder}
QOUT=$L/results/dspark-ladder; [ "$QRUN" = dspark-ladder ] || QOUT=$QOUT/${QRUN#dspark-ladder-}
if [ "${QUALITY:-1}" = 1 ] && [ -s $LD/$QRUN/arms.json ] && ls $LD/$QRUN/arms/*.jsonl > /dev/null 2>&1; then
  cd $L
  mkdir -p $QOUT
  CUDA_VISIBLE_DEVICES= $PY scripts/ladder_quality.py --run $QRUN --out $QOUT || echo "quality step failed"
fi
echo "pulled $(TZ=Asia/Kolkata date '+%F %T IST')"
