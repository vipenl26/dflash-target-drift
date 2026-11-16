# TIMEOUT_MIN=180
# Overnight 2026-10-29, agent B2. Refit, part 4: full sets (2240 prompts, cap 2048), strict, new target + refit drafter
# -> $O/fullset/refit-<arm> (3 shards). If $O/fullset/auf-strict (agent C's step 44) is not complete, it runs in the
# same lock group (2 shards). Then to-grade files for the code bridge: refit-<arm>.jsonl, and auf-strict.jsonl when
# it is not graded yet. Expected: 40-80 min on the GPU. Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
PLAN=$BASE/b2/refit-plan.json
[ -s "$PLAN" ] || skip "no refit plan (step 50 skipped)"
ARM=$(jget "$PLAN" arm); KIND=$(jget "$PLAN" kind); MPATH=$(jget "$PLAN" path)
AUF=$R/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280
if [ "$SMOKE" = 1 ]; then CK=$M/refit-$ARM-smoke/checkpoint-000004; TG=$O/to-grade/smoke-B2-; else CK=$M/refit-$ARM/checkpoint-006280; TG=$O/to-grade/; fi
[ -f "$CK/model.safetensors" ] || skip "no refit drafter $CK"
if [ "$KIND" = target_checkpoint ]; then TARGS="--target-checkpoint $MPATH"; else TARGS="--target-adapter $MPATH"; fi
LABEL=refit-$ARM
for attempt in 1 2; do
    cmds=""
    if ! is_complete "$BASE/fullset/$LABEL"; then
        for k in 0 1 2; do
            cmds="$cmds '$R/run703-locked.sh' '$BASE/logs/$STEP.$LABEL.shard$k.log' scripts/vd_v1_fullset.py --arms strict --arm-labels $LABEL $TARGS --drafter-checkpoint '$CK' --output-dir '$BASE/fullset' --shard $k --num-shards 3 $LIMIT_ARGS & sleep 20;"
        done
    fi
    if ! is_complete "$BASE/fullset/auf-strict"; then
        n=2
        [ -f "$BASE/fullset/auf-strict/manifest.json" ] && n=$(jget "$BASE/fullset/auf-strict/manifest.json" settings.num_shards)
        for k in $(seq 0 $((n - 1))); do
            cmds="$cmds '$R/run703-locked.sh' '$BASE/logs/$STEP.auf-strict.shard$k.log' scripts/vd_v1_fullset.py --arms strict --arm-labels auf-strict --drafter-checkpoint '$AUF' --output-dir '$BASE/fullset' --shard $k --num-shards $n $LIMIT_ARGS & sleep 20;"
        done
    fi
    [ -z "$cmds" ] && break
    say "attempt $attempt"
    flock "$O/gpu.lock" env OV_GPU_LOCK_HELD=1 bash -c "$cmds wait"
done
is_complete "$BASE/fullset/$LABEL" || fail "$LABEL is not complete"
is_complete "$BASE/fullset/auf-strict" || fail "auf-strict is not complete"
cpu scripts/ov_d_tools.py to-grade "$BASE/fullset/$LABEL" "${TG}$LABEL.jsonl" || fail "to-grade $LABEL"
[ -s "$O/graded/auf-strict.jsonl" ] || [ -s "${TG}auf-strict.jsonl" ] || \
    cpu scripts/ov_d_tools.py to-grade "$BASE/fullset/auf-strict" "${TG}auf-strict.jsonl" || fail "to-grade auf-strict"
say "OK: $BASE/fullset/$LABEL"
exit 0
