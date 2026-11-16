# TIMEOUT_MIN=75
# Overnight 2026-10-29, agent B2. Gate G-PA (plan section 7) -> $O/decisions/G-PA.json: code rounds ratio vs the
# pinned delta-4 full set (per set, paired bootstrap), graded-prefix identity, code accuracy (bridge grades vs the
# delta-4 grades), math identity, tail length ratio, tail target NLL vs the delta-4 tail, tail parse failures.
# CPU only; waits at most 60 min for $O/graded/PA-delta4.jsonl (then INCOMPLETE without code accuracy).
# Expected: 3-60 min. Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
is_complete "$BASE/fullset/PA-delta4" || skip "PA-delta4 is not complete"
REFG=$O/agent-C/ref/grades-delta-4-k1-m2-ledger.json
[ -s "$REFG" ] || skip "delta-4 grades missing: $REFG"
if [ "$SMOKE" = 1 ]; then
    GRADED=$O/graded/smoke-B2-PA.jsonl; EXTRA="--allow-partial --wait-min ${OV_B2_WAIT_MIN:-15}"
else
    GRADED=$O/graded/PA-delta4.jsonl; EXTRA="--wait-min 60"
fi
NLL=$BASE/b2/pa-tail-nll.json
[ -s "$NLL" ] || say "note: no tail NLL file ($NLL); the NLL item stays empty"
cpu scripts/ov_b2_pa_summary.py --arm-dir "$BASE/fullset/PA-delta4" --ref-dir results/vd-v1-fullset/delta-4-k1-m2-ledger \
    --ref-grades "$REFG" --graded "$GRADED" --rows "$O/ref/fullset-rows.json" --tail-nll "$NLL" \
    --output "$BASE/decisions/G-PA.json" $EXTRA
rc=$?
[ $rc -eq 0 ] || exit $rc
cpu -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['verdict'], json.dumps({k: v.get('met') for k, v in d['criteria'].items()}))" "$BASE/decisions/G-PA.json"
exit 0
