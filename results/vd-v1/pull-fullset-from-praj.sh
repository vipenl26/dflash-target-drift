#!/bin/bash
# Copy the vd-v1 full-set outputs and logs from praj to this machine (results only; nothing goes to praj).
# Then grade here (bwrap sandbox for code):
#   /home/vipen/.conda/envs/viplol/bin/python scripts/vd_v1_fullset_grade.py
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
L=/home/vipen/Documents/viplol/target-drift
mkdir -p $L/results/vd-v1-fullset $L/results/vd-v1/praj-logs
rsync -a praj:$R/target-drift/results/vd-v1-fullset/ $L/results/vd-v1-fullset/
rsync -a "praj:$R/logs/vd-v1-fullset-*" $L/results/vd-v1/praj-logs/
echo "pulled $(date -u '+%F %T UTC')"
