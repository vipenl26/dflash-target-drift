#!/bin/bash
# TIMEOUT_MIN=45
# Overnight 2026-10-29, Q3 (agent C): smoke of the drafter relaxed line. Expected: about 5 min on the GPU.
# 1. CPU unit tests (tests/test_ov_d_relaxed.py) on the login node.
# 2. 10 steps of each trainer variant (R1 relaxed cut, R2 relaxed cut + set loss), smoke outputs.
# 3. Support statistics on 256 training sequences: plain AUF cut against the relaxed cut (pinned drafter,
#    drafter-auf, the R1 smoke checkpoint).
# 4. Full-set harness, drafter-auf, strict + delta-4 on 2 prompts per set (8 prompts): the strict outputs must
#    equal the pinned strict full set and the earlier praj drafter-auf outputs (where they exist); delta-4 must
#    admit tokens. The R1 smoke checkpoint under delta-4 on 1 prompt per set (it loads and decodes).
# Exit 0 OK, 3 SKIP (input missing), other FAIL.
source scripts/ov_d_lib.sh
S=$O/smoke-C/step40
mkdir -p $S
for f in $R/run703-locked.sh $AUF/model.safetensors $R/data/target-drift/co-align-v1/rollouts.jsonl results/vd-v1-fullset/strict; do
    [ -e $f ] || { echo "SKIP: missing $f"; exit 3; }
done
fail=0
say "1. unit tests"
lpy -m unittest tests.test_ov_d_relaxed > $S/unittest.log 2>&1 || { say "FAIL: unit tests"; fail=1; }
tail -3 $S/unittest.log
say "2. trainer smoke"
for v in "R1-relaxcut 0" "R2-relaxset 1.0"; do
    set -- $v
    rm -rf "${MODELS_EXP:?}/${1:?}-smoke" "${O:?}/${1:?}-smoke"
    $R/run703-locked.sh $S/train-$1.log scripts/train_drafter.py --config configs/co-align-v1.json --run-name $1 \
        --experiment-id overnight-1029 --support auf --seed 17 --lr 1e-4 --auf-cut relaxed --relax-gap 4.0 \
        --relax-max-admit 2 --relax-k-min 1 --relax-set-loss-weight $2 --smoke --steps 10 --eval-interval 10
    rc=$?
    if [ $rc -ne 0 ] || [ ! -f $MODELS_EXP/$1-smoke/checkpoint-000010/model.safetensors ]; then
        say "FAIL: trainer smoke $1 exit $rc"; tail -5 $S/train-$1.log; fail=1; continue
    fi
    lpy - $O/$1-smoke/training-log.jsonl $2 <<'PYEOF'
import json, sys
log = [json.loads(l) for l in open(sys.argv[1])]
w = float(sys.argv[2])
auf = sum(r['support_auf'] for r in log) / len(log)
rel = sum(r['support_relaxed'] for r in log) / len(log)
adm = sum(r['admitted_per_block'] for r in log) / len(log)
sets = sum(r.get('set_nll_count', 0) for r in log)
print(json.dumps(dict(log=sys.argv[1], steps=len(log), support_auf=auf, support_relaxed=rel, admitted_per_block=adm,
                      set_loss_rows=sets, last_loss=log[-1]['block_loss'])))
ok = len(log) == 10 and rel >= auf and all(r['support_relaxed'] >= r['support_auf'] for r in log) and \
    all(r['block_loss'] == r['block_loss'] for r in log) and ((sets > 0) == (w > 0) or adm == 0)
sys.exit(0 if ok else 1)
PYEOF
    [ $? -eq 0 ] || { say "FAIL: trainer smoke log check $1"; fail=1; }
done
say "3. support statistics (256 training sequences)"
$R/run703-locked.sh $S/support-stats.log scripts/ov_d_support_stats.py --drafter pinned --drafter auf=$AUF \
    --drafter R1-smoke=$MODELS_EXP/R1-relaxcut-smoke/checkpoint-000010 --sequences 256 --output $S/support-stats.json
[ $? -eq 0 ] && [ -f $S/support-stats.json ] || { say "FAIL: support statistics"; fail=1; }
grep '^{' $S/support-stats.log | tail -3
say "4. full-set harness smoke"
rm -rf "${S:?}/fullset"
$R/run703-locked.sh $S/harness-auf.log scripts/vd_v1_fullset.py --arms strict $DELTA4 \
    --arm-labels smoke-auf-strict smoke-auf-delta4 --drafter-checkpoint $AUF --output-dir $S/fullset --limit 2 \
    --identity-dir results/vd-v1-fullset --identity-arms strict
rc=$?
say "harness drafter-auf exit $rc (4 = strict differs from the pinned strict full set)"
[ $rc -eq 0 ] || { tail -5 $S/harness-auf.log; fail=1; }
lpy scripts/ov_d_tools.py smoke-check --strict $S/fullset/smoke-auf-strict --delta $S/fullset/smoke-auf-delta4 \
    --output $S/smoke-check.json || { say "FAIL: smoke check"; fail=1; }
if [ -f $MODELS_EXP/R1-relaxcut-smoke/checkpoint-000010/model.safetensors ]; then
    $R/run703-locked.sh $S/harness-r1smoke.log scripts/vd_v1_fullset.py --arms $DELTA4 --arm-labels smoke-R1-delta4 \
        --drafter-checkpoint $MODELS_EXP/R1-relaxcut-smoke/checkpoint-000010 --output-dir $S/fullset --limit 1
    lpy scripts/ov_d_tools.py complete $S/fullset/smoke-R1-delta4 --per-set 1 || { say "FAIL: R1 smoke checkpoint in the harness"; fail=1; }
fi
lpy scripts/ov_d_tools.py to-grade $S/fullset/smoke-auf-delta4 $S/to-grade/smoke-auf-delta4.jsonl || fail=1
if [ $fail -ne 0 ]; then say "FAIL: see above"; exit 1; fi
say "OK: smoke of the drafter relaxed line"
exit 0
