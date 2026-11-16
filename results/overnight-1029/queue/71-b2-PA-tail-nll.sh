# TIMEOUT_MIN=40
# Overnight 2026-10-29, agent B2. Arm PA-delta4: one forward pass of the original target on every HumanEval and MBPP
# output of PA-delta4 and of the pinned delta-4 full set; NLL of the tail (text after the graded block) ->
# $O/b2/pa-tail-nll.json (input of gate G-PA). Expected: about 5 min on the GPU. Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
is_complete "$BASE/fullset/PA-delta4" || skip "PA-delta4 is not complete"
gpu scripts/ov_b2_pa_tail_nll.py --arm-dir "$BASE/fullset/PA-delta4" \
    --ref-dir results/vd-v1-fullset/delta-4-k1-m2-ledger --output "$BASE/b2/pa-tail-nll.json" $LIMIT_ARGS
rc=$?
[ $rc -eq 0 ] && [ -s "$BASE/b2/pa-tail-nll.json" ] || { tail -10 "$LOG"; fail "tail NLL exit $rc"; }
grep -E "tail NLL|outputs," "$LOG" | tail -2
exit 0
