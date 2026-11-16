# Overnight 2026-10-29, Q3 (agent C): body of queue steps 41 and 42 (sourced; needs NAME and SETW).
source scripts/ov_d_lib.sh
M=$MODELS_EXP/$NAME$SUFFIX
CK=$M/$CKNAME
RES=$O/$NAME$SUFFIX
if [ "$SMOKE" != 1 ] && [ -f $CK/model.safetensors ] && [ -f $CK/training-record.json ]; then
    say "reuse: $CK exists (complete checkpoint)"
    exit 0
fi
for f in $R/run703-locked.sh $R/data/target-drift/co-align-v1/rollouts.jsonl $R/data/target-drift/co-align-v1/prompts.jsonl; do
    [ -e $f ] || { echo "SKIP: missing $f"; exit 3; }
done
ts=$(date -u +%Y%m%dT%H%M%SZ)
if [ "$SMOKE" = 1 ]; then
    rm -rf "${MODELS_EXP:?}/${NAME:?}-smoke" "${O:?}/${NAME:?}-smoke"
else  # an earlier incomplete run: keep it aside (the trainer refuses to overwrite and appends to its log)
    [ -d $M ] && mv $M $M.partial-$ts && say "moved incomplete $M aside"
    [ -d $RES ] && mv $RES $RES.partial-$ts && say "moved incomplete $RES aside"
fi
say "train $NAME$SUFFIX start (set-loss weight $SETW)"
$R/run703-locked.sh $LOGS/ov_d-train-$NAME$SUFFIX.log scripts/train_drafter.py --config configs/co-align-v1.json \
    --run-name $NAME --experiment-id overnight-1029 --support auf --seed 17 --lr 1e-4 \
    --auf-cut relaxed --relax-gap 4.0 --relax-max-admit 2 --relax-k-min 1 --relax-set-loss-weight $SETW $TRAIN_ARGS
rc=$?
say "train $NAME$SUFFIX exit $rc"
if [ $rc -ne 0 ] || [ ! -f $CK/model.safetensors ] || [ ! -f $CK/training-record.json ]; then
    echo "FAIL: trainer exit $rc; checkpoint $CK missing or incomplete; log $LOGS/ov_d-train-$NAME$SUFFIX.log"
    tail -20 $LOGS/ov_d-train-$NAME$SUFFIX.log
    exit 1
fi
# The recipe must match drafter-auf (steps, sequences, seed, LR, support) plus the relax settings.
lpy - $M/run-config.json $RES/training-log.jsonl $EXPECT_STEPS $EXPECT_SEQ $SETW <<'PYEOF'
import json, sys
rc = json.load(open(sys.argv[1]))
log = [json.loads(l) for l in open(sys.argv[2])]
steps, seqs, setw = int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
c = rc['config']
ok = (rc['steps'] == steps and rc['training_sequences'] == seqs and rc['seed'] == 17 and c['support'] == 'auf'
      and c['learning_rate'] == 1e-4 and c['relax']['gap'] == 4.0 and c['relax']['max_admit'] == 2
      and c['relax']['k_min'] == 1 and c['relax']['set_loss_weight'] == setw and len(log) == steps)
def mean(k, part):
    return sum(r.get(k, 0.0) for r in part) / max(len(part), 1)
first, last = log[:300], log[-300:]
print(json.dumps(dict(steps=rc['steps'], sequences=rc['training_sequences'], recipe_ok=ok,
                      block_loss_first300=mean('block_loss', first), block_loss_last300=mean('block_loss', last),
                      support_auf_last300=mean('support_auf', last), support_relaxed_last300=mean('support_relaxed', last),
                      admitted_per_block_last300=mean('admitted_per_block', last),
                      set_nll_rows=sum(r.get('set_nll_count', 0) for r in log)), indent=1))
sys.exit(0 if ok else 1)
PYEOF
[ $? -eq 0 ] || { echo "FAIL: run-config or training log does not match the recipe"; exit 1; }
say "OK: $CK"
exit 0
