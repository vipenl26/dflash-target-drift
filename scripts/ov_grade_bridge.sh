#!/bin/bash
# Overnight 2026-10-29: local code-grading bridge for the praj queue.
# Start on this machine (not on praj):
#     nohup bash scripts/ov_grade_bridge.sh >> results/overnight-1029/bridge.log 2>&1 < /dev/null &
# Every 3 minutes: pull $O/to-grade/ from praj, grade each new or changed file in the bwrap sandbox
# (scripts/ov_t_bridge_grade.py, conda env viplol), push the result to $O/graded/<same name>.
# A file is graded again when its sha256 changes. It stops when $O/DONE exists on praj (checked each loop)
# or when the local file results/overnight-1029/bridge.stop exists.
set -u
REPO=/home/vipen/Documents/viplol/target-drift
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
O=$R/target-drift/results/overnight-1029
L=$REPO/results/overnight-1029/bridge
PY=/home/vipen/.conda/envs/viplol/bin/python
mkdir -p "$L/to-grade" "$L/graded" "$L/state"
stamp() { echo "$(date -u '+%Y-%m-%d %H:%M:%S') UTC | $(TZ=Asia/Kolkata date '+%H:%M:%S') IST"; }
echo "[$(stamp)] bridge start pid $$"
echo $$ > "$L/bridge.pid"
while true; do
    if [ -e "$REPO/results/overnight-1029/bridge.stop" ]; then
        echo "[$(stamp)] bridge.stop found; exit"; exit 0
    fi
    if rsync -a --timeout=120 "praj:$O/to-grade/" "$L/to-grade/" 2>>"$L/rsync.err"; then
        for f in "$L"/to-grade/*.jsonl; do
            [ -e "$f" ] || continue
            name=$(basename "$f")
            sum=$(sha256sum "$f" | cut -d' ' -f1)
            if [ -e "$L/state/$name.sha256" ] && [ "$(cat "$L/state/$name.sha256")" = "$sum" ] && [ -e "$L/graded/$name" ]; then
                continue
            fi
            echo "[$(stamp)] grade $name ($(wc -l < "$f") lines)"
            if (cd "$REPO" && nice -n 5 "$PY" scripts/ov_t_bridge_grade.py "$f" "$L/graded/$name" --workers 6); then
                if rsync -a --timeout=120 "$L/graded/$name" "praj:$O/graded/$name"; then
                    echo "$sum" > "$L/state/$name.sha256"
                    echo "[$(stamp)] pushed graded/$name"
                else
                    echo "[$(stamp)] push of $name failed; retry next loop"
                fi
            else
                echo "[$(stamp)] grading of $name failed; retry next loop"
            fi
        done
    else
        echo "[$(stamp)] pull failed (see bridge/rsync.err); retry next loop"
    fi
    if ssh -o ConnectTimeout=30 praj "test -e $O/DONE" 2>/dev/null; then
        echo "[$(stamp)] $O/DONE exists; one last pass done; exit"; exit 0
    fi
    sleep 180
done
