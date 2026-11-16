#!/bin/bash
# Copy the vd-v1 D1 outputs and logs from praj to this machine (results only; nothing goes to praj).
# A pull during a run can catch a half-written last line; the D1 readers drop a truncated last line.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
L=/home/vipen/Documents/viplol/target-drift
mkdir -p $L/results/vd-v1/praj-logs
for D in vd-v1-d1-smoke vd-v1-d1; do
  if ssh praj "test -d $R/target-drift/results/$D"; then
    mkdir -p $L/results/$D
    rsync -a --exclude '.*.tmp' praj:$R/target-drift/results/$D/ $L/results/$D/
  else
    echo "no results/$D on praj yet"
  fi
done
rsync -a "praj:$R/logs/vd-v1-d1-*" $L/results/vd-v1/praj-logs/
echo "pulled $(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"
