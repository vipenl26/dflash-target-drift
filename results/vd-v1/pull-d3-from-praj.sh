#!/bin/bash
# Copy the vd-v1 D3 outputs and logs from praj to this machine (results only; nothing goes to praj).
# A pull during a run can catch a half-written last line; the readers drop a truncated last line.
# Then, here (bwrap sandbox for code):
#   1. Full sets (strict and delta-4 come from the 27 October run in results/vd-v1-fullset):
#      /home/vipen/.conda/envs/viplol/bin/python scripts/vd_v1_fullset_grade.py --run-dir results/vd-v1-d3-fullset \
#          --base-run-dir results/vd-v1-fullset --base-arms strict delta-4-k1-m2-ledger \
#          --rules delta-4-k1-m2-ledger judge-A_v judge-B_v omega-rank-k1-m2-ledger \
#          --reference delta-4-k1-m2-ledger --output-name d3-fullset-correctness
#   2. Speed (results/vd-v1/d3-speed.md and .json):
#      /home/vipen/.conda/envs/viplol/bin/python scripts/vd_v1_speed_report.py --input-dir results/vd-v1-d3-speed \
#          --md results/vd-v1/d3-speed.md --json results/vd-v1/d3-speed.json
#   3. Parity: results/vd-v1-d3-parity/parity.json (and the log $R/logs/vd-v1-d3-parity.log).
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
L=/home/vipen/Documents/viplol/target-drift
mkdir -p $L/results/vd-v1/praj-logs
for D in vd-v1-d3-smoke vd-v1-d3-parity vd-v1-d3-fullset vd-v1-d3-speed-smoke vd-v1-d3-speed; do
  if ssh praj "test -d $R/target-drift/results/$D"; then
    mkdir -p $L/results/$D
    rsync -a --exclude '.*.tmp' praj:$R/target-drift/results/$D/ $L/results/$D/
  else
    echo "no results/$D on praj yet"
  fi
done
rsync -a "praj:$R/logs/vd-v1-d3-*" $L/results/vd-v1/praj-logs/
echo "pulled $(date -u '+%F %T UTC') ($(TZ=Asia/Kolkata date '+%T IST'))"
