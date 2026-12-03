#!/bin/bash
# guarded-rl-v1: copy a praj run back to friday (friday keeps the master copy). Prepared 2026-11-30 IST.
#   RUN=smoke bash results/guarded-rl-v1/pull-from-praj.sh
#   RUN=main  bash results/guarded-rl-v1/pull-from-praj.sh
# Copies $R/logs/guarded-rl-v1/$RUN -> /home/vipen/Documents/viplol/logs/guarded-rl-v1/$RUN-praj and
# $R/models/target-drift/guarded-rl-v1/$RUN -> /home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/$RUN-praj.
# Nothing on praj is deleted (delete it by hand after the copy is checked).
set -e
RUN=${RUN:?set RUN (smoke or main)}
R=/data/group_ravi/users/pratyush.jena/misc/flowday
V=/home/vipen/Documents/viplol
mkdir -p $V/logs/guarded-rl-v1/$RUN-praj $V/models/target-drift/guarded-rl-v1/$RUN-praj
rsync -a praj:$R/logs/guarded-rl-v1/$RUN/ $V/logs/guarded-rl-v1/$RUN-praj/
rsync -a praj:$R/models/target-drift/guarded-rl-v1/$RUN/ $V/models/target-drift/guarded-rl-v1/$RUN-praj/
echo "pulled run $RUN: logs $(du -sh $V/logs/guarded-rl-v1/$RUN-praj | cut -f1), models $(du -sh $V/models/target-drift/guarded-rl-v1/$RUN-praj | cut -f1) ($(TZ=Asia/Kolkata date '+%F %T IST'))"
