#!/bin/bash
# TIMEOUT_MIN=30
# Overnight 2026-10-29, Q3 (agent C): gate G-R for R1-relaxcut and R2-relaxset (decisions/G-R-<arm>.json,
# summary agent-C/ov_d-summary.json). CPU only (login node), about 2 min. Math is graded here; code grades
# come from graded/<arm>.jsonl (the local bridge). Without them the decision is math-only (code pending), and a
# background job (no GPU) waits at most 60 min for the code grades and then writes the decisions again.
# The queue does not wait for that job. Exit 0 OK (decisions written), 3 SKIP (no delta-4 arm folder), other FAIL.
source scripts/ov_d_lib.sh
for d in auf-delta4 R1-relaxcut-delta4 R2-relaxset-delta4; do
    [ -d $BASE/fullset/$d ] || { echo "SKIP: missing $BASE/fullset/$d"; exit 3; }
done
mkdir -p $BASE/agent-C
[ -f $PINNED_GRADES ] || say "note: $PINNED_GRADES missing; the accuracy criterion is math-only"
ARGS="--fullset-dir $BASE/fullset --graded-dir $GRADED --decisions-dir $DECISIONS --output $BASE/agent-C/ov_d-summary.json"
[ -f $PINNED_GRADES ] && ARGS="$ARGS --pinned-grades $PINNED_GRADES"
lpy scripts/ov_d_summary.py $ARGS --wait-min 0 > $LOGS/ov_d-summary.log 2>&1
rc=$?
grep -v "Warning\|cached" $LOGS/ov_d-summary.log | tail -15
[ $rc -eq 0 ] || { say "FAIL: summary exit $rc"; exit 1; }
missing=""
for d in auf-delta4 R1-relaxcut-delta4 R2-relaxset-delta4; do [ -f $GRADED/$d.jsonl ] || missing="$missing $d"; done
if [ -n "$missing" ] && [ "$WAIT_MIN" != 0 ]; then
    say "code grades missing:$missing; a background job waits at most $WAIT_MIN min, then writes the decisions again"
    nohup setsid bash -c "source scripts/ov_d_lib.sh; lpy scripts/ov_d_summary.py $ARGS --wait-min $WAIT_MIN; echo background summary exit \$? \$(date -u)" \
        > $LOGS/ov_d-summary-background.log 2>&1 < /dev/null &
fi
for f in $DECISIONS/G-R-*.json; do
    lpy -c "import json,sys; d=json.load(open(sys.argv[1])); c=d.get('criteria',{}); print(sys.argv[1].split('/')[-1], d['verdict'], {k:(v.get('value', v.get('value_points')), v.get('met')) for k,v in c.items()})" $f
done
say "OK: G-R decisions written"
exit 0
