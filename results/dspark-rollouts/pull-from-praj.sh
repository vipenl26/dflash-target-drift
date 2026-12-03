#!/bin/bash
# dspark-rollouts: copy the DSpark smoke and sweep runs and the logs from praj to friday (friday keeps the master copy),
# then compare sha256 of every copied data file on the two machines (prepared 2026-11-23). Safe to run while a run is
# active (a shard file that grows between the copy and the check gives a sha256 difference: run the script again).
#   bash results/dspark-rollouts/pull-from-praj.sh
# Data:  praj $R/data/target-drift/dspark-smoke-* and dspark-sweep-*  ->  friday /home/vipen/Documents/viplol/data/target-drift/
# Logs:  praj $R/logs/dflash10/ and $R/logs/dspark-rollouts/  ->  friday /home/vipen/Documents/viplol/logs/dspark-rollouts-praj/
# Then (CPU, friday): the sweep table results/dspark-rollouts/rule-sweep.md (+ .json) from the sweep runs that are here.
# SUMMARY=0 skips the table. Nothing on praj is changed or deleted.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowday
D=$R/data/target-drift
L=/home/vipen/Documents/viplol/target-drift
LD=/home/vipen/Documents/viplol/data/target-drift
LL=/home/vipen/Documents/viplol/logs/dspark-rollouts-praj
PY=/home/vipen/.conda/envs/viplol/bin/python
mkdir -p $LD $LL/dflash10 $LL/dspark-rollouts
runs=$(ssh praj "cd $D && ls -d dspark-smoke-* dspark-sweep-* 2>/dev/null" || true)
[ -n "$runs" ] || echo "no dspark-smoke-* or dspark-sweep-* runs on praj"
for run in $runs; do
  rsync -a praj:$D/$run/ $LD/$run/
done
rsync -a praj:$R/logs/dflash10/ $LL/dflash10/
rsync -a praj:$R/logs/dspark-rollouts/ $LL/dspark-rollouts/ 2>/dev/null || echo "no praj logs/dspark-rollouts yet"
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
sweep=$(for run in $runs; do case $run in dspark-sweep-*) echo $run ;; esac; done)
if [ "${SUMMARY:-1}" = 1 ] && [ -n "$sweep" ]; then
  cd $L/scripts
  CUDA_VISIBLE_DEVICES= $PY rule_sweep_summary.py --runs $sweep --out $L/results/dspark-rollouts/rule-sweep.md \
    || echo "summary failed (a run with no finished row?)"
fi
echo "pulled $(TZ=Asia/Kolkata date '+%F %T IST')"
