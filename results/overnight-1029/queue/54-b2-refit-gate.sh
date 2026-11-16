# TIMEOUT_MIN=75
# Overnight 2026-10-29, agent B2. Refit, part 5: decisions/G-F-<arm>.json: the refit pair against (original target +
# drafter-auf, strict) and against the strict original: rounds ratio, tokens per round, length, accuracy (math here;
# code from the bridge, wait at most 60 min), target share. CPU. Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
PLAN=$BASE/b2/refit-plan.json
[ -s "$PLAN" ] || skip "no refit plan (step 50 skipped)"
ARM=$(jget "$PLAN" arm)
[ -d "$BASE/fullset/refit-$ARM" ] || skip "no refit full set"
if [ "$SMOKE" = 1 ]; then EXTRA="--allow-partial --wait-min ${OV_B2_WAIT_MIN:-10} --graded-prefix smoke-B2-"; else EXTRA="--wait-min 60"; fi
[ -e "$BASE/ref" ] || ln -s "$O/ref" "$BASE/ref"
cpu scripts/ov_b2_refit.py summary --plan "$PLAN" --o "$BASE" --arm-dir "$BASE/fullset/refit-$ARM" \
    --auf-dir "$BASE/fullset/auf-strict" --ref-grades "$O/ref/strict-grades.json" \
    --graded-dir "$O/graded" --output "$BASE/decisions/G-F-$ARM.json" $EXTRA
