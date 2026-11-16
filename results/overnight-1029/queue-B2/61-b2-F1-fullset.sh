# TIMEOUT_MIN=150
# Overnight 2026-10-29, agent B2. Full sets (GSM8K, MATH-500, HumanEval, MBPP: 2240 prompts, cap 2048), strict
# decoding, pinned drafter, target F1-oldfull -> $O/fullset/F1-oldfull (3 shards at the same time under one GPU
# lock; the harness resumes). If the identity smoke did not pass, the fresh strict reference $O/fullset/orig-strict
# runs first (agent B's step 30 runs it only when G-P is GO).
# Expected: about 35-45 min on the GPU. Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
if [ "$SMOKE" = 1 ]; then CK=$M/F1-oldfull-smoke-B2; else CK=$M/F1-oldfull; fi
[ -f "$CK/training-record.json" ] && [ -f "$CK/config.json" ] || skip "model $CK is not complete"
if ! identity_pass && ! is_complete "$BASE/fullset/orig-strict"; then
    say "identity smoke did not pass: run the fresh strict reference orig-strict first"
    gpu_shards 3 scripts/vd_v1_fullset.py --arms strict --arm-labels orig-strict --output-dir "$BASE/fullset" $LIMIT_ARGS
    is_complete "$BASE/fullset/orig-strict" || fail "orig-strict is not complete"
fi
for attempt in 1 2; do
    is_complete "$BASE/fullset/F1-oldfull" && break
    say "attempt $attempt: full set F1-oldfull"
    gpu_shards 3 scripts/vd_v1_fullset.py --arms strict --arm-labels F1-oldfull --target-checkpoint "$CK" \
        --output-dir "$BASE/fullset" $LIMIT_ARGS
done
is_complete "$BASE/fullset/F1-oldfull" || { tail -5 "$BASE/logs/$STEP".shard*.log; fail "F1-oldfull is not complete"; }
cpu scripts/ov_d_tools.py complete "$BASE/fullset/F1-oldfull" $([ "$SMOKE" = 1 ] && echo "--per-set ${OV_B2_LIMIT:-1}")
say "OK: $BASE/fullset/F1-oldfull"
exit 0
