#!/bin/bash
# =====================================================================================================================
# NOT RUN (full). Launch only after the user approves. (Prepared 2026-11-20 IST.)
# run-both-praj.sh: the E8 chain (results/e8-g8k0/chain-praj.sh) first, then the gp2 opening probe chain
# (results/gp2-opening-probe/chain-praj.sh). Each chain writes its own logs. The probe runs also when E8 fails (the
# wrapper logs the E8 exit code). Both chains take the same GPU flock, so they never share the GPU in time.
#
# Launch (on praj, detached; ONLY after approval):
#   ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift && mkdir -p ../logs/e8-g8k0 && \
#     setsid nohup bash results/e8-g8k0/run-both-praj.sh > ../logs/e8-g8k0/run-both.out 2>&1 < /dev/null &'
# Options (put them before "setsid"): DF_JOB=<slurm job id> (both chains), E8_ONLY / PROBE_ONLY (the ONLY value of each
#   chain; unset = the chain default, the full run), E8_SHARDS (default 2 per arm = 4 processes), PROBE_SHARDS
#   (default 4). Smoke of both: E8_ONLY=smoke PROBE_ONLY=smoke.
# Watch:  ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowday/logs/e8-g8k0/run-both.log
#         ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowday/logs/e8-g8k0/chain.log
#         ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowday/logs/gp2-opening-probe/chain.log
# Stop:   ssh praj "pkill -f e8-g8k0/run-both-praj.sh; pkill -f e8-g8k0/chain-praj.sh; pkill -f gp2-opening-probe/chain-praj.sh"
#         then the GPU processes: ssh praj "pkill -f 'output-dir results/e8-g8k0'; pkill -f gp2_opening_probe.py"
#         A stop is safe: a new launch resumes both chains.
# Exit code: 0 when both chains exit 0, else 1 (see run-both.log for the two exit codes).
R=${DR_R:-/data/group_ravi/users/pratyush.jena/misc/flowday}
cd $R/target-drift || exit 1
L1=$R/logs/e8-g8k0
L2=$R/logs/gp2-opening-probe
mkdir -p $L1 $L2
LOG=$L1/run-both.log
stamp() { TZ=Asia/Kolkata date '+%F %T IST'; }
say() { echo "[$(stamp)] $*" >> $LOG; echo "[$(stamp)] $*"; }
exec 8> $L1/run-both.lock
if ! flock -n 8; then echo "[$(stamp)] another run-both-praj.sh runs; stop" >> $LOG; exit 1; fi
# run_chain SCRIPT OUT ONLY_VAR SHARDS_VAR: one chain with its own ONLY and SHARDS (unset = the chain default).
run_chain() {
  local script=$1 out=$2 only_var=$3 shards_var=$4
  local env_args=(-u ONLY -u SHARDS)
  [ -n "${!only_var+x}" ] && env_args+=("ONLY=${!only_var}")
  [ -n "${!shards_var}" ] && env_args+=("SHARDS=${!shards_var}")
  env "${env_args[@]}" bash $script > $out 2>&1 < /dev/null
}
say "run-both start host=$(hostname) job=${DF_JOB:-1526} e8_only=[${E8_ONLY-default}] probe_only=[${PROBE_ONLY-default}] \
e8_shards=${E8_SHARDS:-default} probe_shards=${PROBE_SHARDS:-default}"
t=$SECONDS
run_chain results/e8-g8k0/chain-praj.sh $L1/chain.out E8_ONLY E8_SHARDS
s1=$?
say "E8 chain exit $s1 ($(( (SECONDS - t) / 60 )) min); last line: $(tail -n 1 $L1/chain.log 2>/dev/null)"
[ $s1 -ne 0 ] && say "E8 failed; the probe runs anyway"
t=$SECONDS
run_chain results/gp2-opening-probe/chain-praj.sh $L2/chain.out PROBE_ONLY PROBE_SHARDS
s2=$?
say "probe chain exit $s2 ($(( (SECONDS - t) / 60 )) min); last line: $(tail -n 1 $L2/chain.log 2>/dev/null)"
say "run-both end e8=$s1 probe=$s2"
[ $s1 -eq 0 ] && [ $s2 -eq 0 ]
