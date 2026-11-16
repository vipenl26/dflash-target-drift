#!/bin/bash
# Copy the vd-v1 D4 speed outputs and logs from praj to this machine (results only; nothing goes to praj).
# Then write the report here (results/vd-v1/speed.md and speed.json):
#   /home/vipen/.conda/envs/viplol/bin/python scripts/vd_v1_speed_report.py
# Smoke report (optional):
#   /home/vipen/.conda/envs/viplol/bin/python scripts/vd_v1_speed_report.py --input-dir results/vd-v1-speed-smoke \
#       --md results/vd-v1/speed-smoke.md --json results/vd-v1/speed-smoke.json
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
L=/home/vipen/Documents/viplol/target-drift
mkdir -p $L/results/vd-v1/praj-logs
for D in vd-v1-speed-smoke vd-v1-speed; do
  if ssh praj "test -d $R/target-drift/results/$D"; then
    mkdir -p $L/results/$D
    rsync -a praj:$R/target-drift/results/$D/ $L/results/$D/
  else
    echo "no results/$D on praj yet"
  fi
done
rsync -a "praj:$R/logs/vd-v1-speed-*" $L/results/vd-v1/praj-logs/
echo "pulled $(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"
