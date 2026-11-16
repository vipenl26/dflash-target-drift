# TIMEOUT_MIN=150
# Overnight 2026-10-29, agent B2. Refit, part 2: the picked target's greedy outputs (strict DFlash, lossless; cap 512;
# stop ids 151645, 151643) on the co-align-v1 stage-0 prompts (8,491 prompts of drafter-auf) -> data root
# overnight-1029-refit-<arm>/ (prompts.jsonl, rollouts.jsonl, manifest.json). 4 shards at the same time under one GPU
# lock; resumes by prompt id. Expected: 40-70 min on the GPU. Exit 0 OK, 3 SKIP (no plan), other FAIL.
source scripts/ov_b2_lib.sh
PLAN=$BASE/b2/refit-plan.json
[ -s "$PLAN" ] || skip "no refit plan (step 50 skipped)"
RUN=$(jget "$PLAN" run)
if [ "$SMOKE" = 1 ]; then EXTRA="--limit 2"; else EXTRA=; fi
for attempt in 1 2; do
    say "attempt $attempt: rollouts of $RUN"
    gpu_shards 4 scripts/ov_b2_refit.py rollouts --plan "$PLAN" $EXTRA
    cpu scripts/ov_b2_refit.py merge --plan "$PLAN" --num-shards 4 $EXTRA && break
done
[ -s "$R/data/target-drift/$RUN/rollouts.jsonl" ] || fail "rollouts of $RUN are not complete"
say "OK: $R/data/target-drift/$RUN"
exit 0
