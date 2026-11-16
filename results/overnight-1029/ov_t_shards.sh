#!/bin/bash
# usage (inside: flock $O/gpu.lock env OV_GPU_LOCK_HELD=1 bash ov_t_shards.sh <log-prefix> <N> script.py args...)
# Starts N GPU processes (shard k of N) at the same time and waits for all. Exit 0 only if all exit 0.
prefix=$1; n=$2; shift 2
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
pids=()
for k in $(seq 0 $((n - 1))); do
    "$R/run703-locked.sh" "$prefix.shard$k.log" "$@" --shard "$k" --num-shards "$n" &
    pids+=($!)
    sleep 20  # stagger the model loads
done
rc=0
for p in "${pids[@]}"; do
    wait "$p" || rc=1
done
exit $rc
