#!/bin/bash
# Pull the vd-v1 online D0 outputs from praj (results only; nothing is sent to praj).
# Usage: bash results/vd-v1/pull-from-praj.sh
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift/target-drift
L=/home/vipen/Documents/viplol/target-drift
mkdir -p $L/results/vd-v1 $L/results/dflash-baseline-praj
rsync -a praj:$R/results/vd-v1/compare-*-vs-strict.json $L/results/vd-v1/
for RULE in delta-2-k1-m2-ledger delta-4-k1-m2-ledger delta-1-k0; do
  mkdir -p $L/results/dflash-vd-v1-$RULE
  rsync -a praj:$R/results/dflash-vd-v1-$RULE/ $L/results/dflash-vd-v1-$RULE/
done
rsync -a praj:$R/results/dflash-baseline-praj/ $L/results/dflash-baseline-praj/
mkdir -p $L/results/vd-v1/praj-logs
rsync -a "praj:/data/group_ravi/users/pratyush.jena/misc/flowdrift/logs/vd-v1-*" $L/results/vd-v1/praj-logs/
echo "pulled $(date -u)"
