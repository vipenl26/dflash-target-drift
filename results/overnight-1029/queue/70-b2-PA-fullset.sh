# TIMEOUT_MIN=120
# Overnight 2026-10-29, agent B2. Arm PA-delta4 (plan section 7): delta-4-k1-m2-ledger plus free acceptance of every
# mismatch after the end of the graded code block (first closed Python block that defines the tested function;
# detected online from the committed tokens; EOS never free; free admissions not in the ledger). Full sets (GSM8K,
# MATH-500, HumanEval, MBPP: 2240 prompts, cap 2048), pinned target and drafter -> $O/fullset/PA-delta4 (3 shards
# at the same time under one GPU lock; scripts/ov_b2_pa_fullset.py = the vd-v1 harness with admission.PostAnswerHook).
# Then $O/to-grade/PA-delta4.jsonl for the local code bridge. First: the CPU unit tests of the hook.
# Expected: about 35-45 min on the GPU. Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
if [ "$SMOKE" = 1 ]; then TOGRADE=$O/to-grade/smoke-B2-PA.jsonl; else TOGRADE=$O/to-grade/PA-delta4.jsonl; fi
say "unit tests (tests/test_ov_b2_post_answer.py, tests/test_ov_b2_tools.py, CPU)"
cpu -m unittest tests.test_ov_b2_post_answer tests.test_ov_b2_tools > "$BASE/logs/$STEP.unittest.log" 2>&1 || {
    tail -20 "$BASE/logs/$STEP.unittest.log"; fail "unit tests"; }
tail -3 "$BASE/logs/$STEP.unittest.log"
for attempt in 1 2; do
    is_complete "$BASE/fullset/PA-delta4" && break
    say "attempt $attempt: full set PA-delta4"
    gpu_shards 3 scripts/ov_b2_pa_fullset.py --arms delta-4-k1-m2-ledger --arm-labels PA-delta4 \
        --output-dir "$BASE/fullset" $LIMIT_ARGS
done
is_complete "$BASE/fullset/PA-delta4" || { tail -5 "$BASE/logs/$STEP".shard*.log; fail "PA-delta4 is not complete"; }
cpu scripts/ov_d_tools.py to-grade "$BASE/fullset/PA-delta4" "$TOGRADE" || fail "to-grade file"
say "OK: $BASE/fullset/PA-delta4; code outputs in $TOGRADE"
exit 0
