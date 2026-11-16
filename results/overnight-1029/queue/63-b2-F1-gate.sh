# TIMEOUT_MIN=75
# Overnight 2026-10-29, agent B2. Gate G-T for F1-oldfull (S1-S3 against the strict original on the same GPU; plan
# section 4) -> $O/decisions/G-T-F1-oldfull.json (agent B's scripts/ov_t_fullset_summary.py collect). Waits at most
# 60 min for $O/graded/fullset-F1-oldfull.jsonl, then continues without code labels and records that.
# Expected: 2-60 min CPU (the wait for the bridge). Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
if [ "$SMOKE" = 1 ]; then
    ARM=smoke-F1; DIR=results/vd-v1-fullset/delta-4-k1-m2-ledger; WAIT=${OV_B2_WAIT_MIN:-0}
else
    ARM=F1-oldfull; DIR=$O/fullset/F1-oldfull; WAIT=60
fi
[ -d "$DIR" ] || skip "no arm folder $DIR"
[ -f "$BASE/fullset-grades/$ARM-math.json" ] || skip "no math grades of $ARM (step 62 did not run)"
cpu scripts/ov_t_fullset_summary.py collect --arm "$ARM" --arm-dir "$DIR" $(ref_args) --o "$BASE" --wait-min "$WAIT"
rc=$?
[ $rc -eq 0 ] || exit $rc
cpu -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['verdict'], 'S1', d['S1'], 'S2', d['S2'].get('diff_points'), d['S2'].get('passed'), 'S3', d['S3'])" "$BASE/decisions/G-T-$ARM.json"
