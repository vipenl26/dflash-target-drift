# TIMEOUT_MIN=100
# Overnight 2026-10-29, agent B2. Refit, part 3: the drafter-auf recipe on the new target's features and outputs:
# scripts/train_drafter.py --config configs/co-align-v1.json --support auf --seed 17 --lr 1e-4 --steps 6280 (the
# step count of drafter-auf), LoRA r64 on all projections + fc, start from the pinned drafter (as drafter-auf),
# --source-run overnight-1029-refit-<arm>, --adapter = the LoRA adapter, or for a full checkpoint its 36 decoder
# layers in the full_layers format. -> $R/models/target-drift/overnight-1029/refit-<arm>/checkpoint-006280.
# Expected: about 30 min on the GPU. Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
PLAN=$BASE/b2/refit-plan.json
[ -s "$PLAN" ] || skip "no refit plan (step 50 skipped)"
ARM=$(jget "$PLAN" arm); KIND=$(jget "$PLAN" kind); MPATH=$(jget "$PLAN" path); RUN=$(jget "$PLAN" run)
[ -s "$R/data/target-drift/$RUN/rollouts.jsonl" ] || skip "no rollouts of $RUN"
NAME=refit-$ARM
if [ "$SMOKE" = 1 ]; then
    TRAIN="--smoke --steps 4 --eval-interval 4"; CKNAME=checkpoint-000004; DIRNAME=$NAME-smoke; STEPS=4
else
    TRAIN="--steps 6280"; CKNAME=checkpoint-006280; DIRNAME=$NAME; STEPS=6280
fi
OUTM=$M/$DIRNAME
CK=$OUTM/$CKNAME
if [ "$SMOKE" != 1 ] && [ -f "$CK/model.safetensors" ] && [ -f "$CK/training-record.json" ]; then
    say "reuse: $CK"; exit 0
fi
if [ "$KIND" = target_checkpoint ]; then
    ADAPTER=$M/$NAME-target-layers
    gpu scripts/ov_b2_refit.py full-layers --checkpoint "$MPATH" --out "$ADAPTER" || fail "full-layers conversion"
else
    ADAPTER=$MPATH
fi
ts=$(date -u +%Y%m%dT%H%M%SZ)
if [ "$SMOKE" = 1 ]; then
    rm -rf "${OUTM:?}" "$R/target-drift/results/overnight-1029/$DIRNAME"
else
    [ -d "$OUTM" ] && mv "$OUTM" "$OUTM.partial-$ts" && say "moved incomplete $OUTM aside"
    [ -d "$R/target-drift/results/overnight-1029/$NAME" ] && mv "$R/target-drift/results/overnight-1029/$NAME" \
        "$R/target-drift/results/overnight-1029/$NAME.partial-$ts"
fi
say "train $DIRNAME (adapter $ADAPTER, source run $RUN)"
gpu scripts/train_drafter.py --config configs/co-align-v1.json --run-name "$NAME" --experiment-id overnight-1029 \
    --support auf --seed 17 --lr 1e-4 --source-run "$RUN" --adapter "$ADAPTER" $TRAIN
rc=$?
[ $rc -eq 0 ] && [ -f "$CK/model.safetensors" ] || { tail -20 "$LOG"; fail "trainer exit $rc; $CK missing"; }
cpu - "$OUTM/run-config.json" "$STEPS" <<'PYEOF' || fail "run-config does not match the drafter-auf recipe"
import json, sys
rc = json.load(open(sys.argv[1]))
c = rc['config']
ok = (rc['steps'] == int(sys.argv[2]) and rc['seed'] == 17 and c['support'] == 'auf' and c['learning_rate'] == 1e-4
      and rc['init'].endswith('Qwen3-4B-DFlash-b16') and rc['target_adapter'] and c['lora']['r'] == 64
      and c.get('train_fc') is True)
print(json.dumps(dict(steps=rc['steps'], sequences=rc['training_sequences'], source_run=rc['source_run'],
                      init=rc['init'], target_adapter=rc['target_adapter'], recipe_ok=ok)))
sys.exit(0 if ok else 1)
PYEOF
say "OK: $CK"
exit 0
