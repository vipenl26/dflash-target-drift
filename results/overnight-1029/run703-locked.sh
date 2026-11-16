#!/bin/bash
# usage: run703-locked.sh <logfile> <script.py> [args...]
# The GPU lock of the overnight batch (2026-10-29): take an exclusive flock on $O/gpu.lock, then run run703.sh.
# Every GPU process of the batch goes through this file, so no two GPU processes overlap.
# A step that runs several GPU processes at the same time takes the lock once for the group:
#     flock $O/gpu.lock env OV_GPU_LOCK_HELD=1 bash -c '... run703-locked.sh ... & ... & wait'
# With OV_GPU_LOCK_HELD=1 (set only inside such a group) this file does not take the lock again.
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
O=$R/target-drift/results/overnight-1029
if [ "${OV_GPU_LOCK_HELD:-0}" = 1 ]; then
    exec "$R/run703.sh" "$@"
fi
exec flock "$O/gpu.lock" "$R/run703.sh" "$@"
