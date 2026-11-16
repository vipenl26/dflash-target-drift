#!/bin/bash
# Overnight queue runner (2026-10-29). Start with nohup on the praj login node:
#     nohup bash $O/runner.sh > $O/runner.out 2>&1 < /dev/null &
# Rules (plan section 3):
# - It always runs the lexically smallest file queue/NN-name.sh that has no line in status.tsv.
# - It runs `timeout <TIMEOUT_MIN>m bash queue/NN-name.sh` (header line `# TIMEOUT_MIN=90`; default 60),
#   in $R/target-drift, with the log in logs/NN-name.log.
# - Exit code 0 = OK, 3 = SKIP, 124 = TIMEOUT (a FAIL), any other = FAIL. It continues after SKIP and FAIL.
# - status.tsv: name, start UTC, end UTC, exit code, status. A line is written when the step ends.
# - It exits when queue/END exists and nothing is pending, then writes DONE. Safety: it also exits (and writes
#   DONE with the reason) after 6 h with nothing pending.
# - Only one runner at a time (flock on runner.lock).
# OV_R, OV_O, OV_IDLE_S, OV_POLL_S and OV_TIMEOUT_UNIT exist only for the local test of this file.
R=${OV_R:-/data/group_ravi/users/pratyush.jena/misc/flowdrift}
O=${OV_O:-$R/target-drift/results/overnight-1029}
IDLE_LIMIT_S=${OV_IDLE_S:-$((6 * 3600))}
POLL_S=${OV_POLL_S:-60}
UNIT=${OV_TIMEOUT_UNIT:-m}
export R O
cd "$R/target-drift" || exit 1
mkdir -p "$O/queue" "$O/logs" "$O/decisions"
touch "$O/status.tsv"
exec 8>"$O/runner.lock"
if ! flock -n 8; then
    echo "another runner holds $O/runner.lock; exit"
    exit 1
fi
stamp() { echo "$(date -u '+%Y-%m-%d %H:%M:%S') UTC | $(TZ=Asia/Kolkata date '+%H:%M:%S') IST"; }
say() { echo "[$(stamp)] $*" >> "$O/runner.log"; }
pending() {
    # Lexically sorted queue files (C locale) without a status line.
    local f name
    for f in $(cd "$O/queue" && LC_ALL=C ls -1 -- *.sh 2>/dev/null | LC_ALL=C sort); do
        name=${f%.sh}
        if ! cut -f1 "$O/status.tsv" | grep -qxF -- "$name"; then
            echo "$f"
        fi
    done
}
say "runner start pid $$ host $(hostname)"
echo $$ > "$O/runner.pid"
idle_since=$(date +%s)
while true; do
    next=$(pending | head -n 1)
    if [ -z "$next" ]; then
        if [ -e "$O/queue/END" ]; then
            say "queue/END exists and nothing is pending; exit"
            echo "DONE $(stamp) reason: queue/END and nothing pending" > "$O/DONE"
            exit 0
        fi
        now=$(date +%s)
        if [ $((now - idle_since)) -ge $IDLE_LIMIT_S ]; then
            say "nothing pending for 6 h; safety exit"
            echo "DONE $(stamp) reason: safety exit after 6 h with nothing pending (no queue/END)" > "$O/DONE"
            exit 0
        fi
        sleep $POLL_S
        continue
    fi
    name=${next%.sh}
    file="$O/queue/$next"
    tmin=$(grep -m1 -oE '^# TIMEOUT_MIN=[0-9]+' "$file" | cut -d= -f2)
    tmin=${tmin:-60}
    start_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
    echo "$name" > "$O/current.txt"
    say "start $name (timeout ${tmin} min)"
    {
        echo "=== $name start $(stamp) timeout ${tmin} min"
    } >> "$O/logs/$name.log"
    timeout --kill-after=120 "${tmin}${UNIT}" bash "$file" >> "$O/logs/$name.log" 2>&1 < /dev/null
    code=$?
    end_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
    case $code in
        0) status=OK ;;
        3) status=SKIP ;;
        124|137) status=TIMEOUT ;;
        *) status=FAIL ;;
    esac
    echo "=== $name end $(stamp) exit $code $status" >> "$O/logs/$name.log"
    printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$start_utc" "$end_utc" "$code" "$status" >> "$O/status.tsv"
    rm -f "$O/current.txt"
    say "end $name exit $code $status"
    idle_since=$(date +%s)
done
