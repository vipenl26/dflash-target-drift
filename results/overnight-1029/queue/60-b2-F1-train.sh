# TIMEOUT_MIN=150
# Overnight 2026-10-29, agent B2. F1-oldfull: full fine-tune of the target with the T3 recipe (scripts/ov_t_train.py
# --mode full: all 36 decoder layers train; embeddings, final norm and lm_head frozen; lr 1e-5; FP32 master
# weights; gradient checkpointing; BF16 compute; 2 epochs; accum 8) on the simple-drift p100 data (the sd-v1-p100
# selection: 1,332 checked trajectories + 196 general rollouts = 1,528 sequences, 408 k response tokens;
# $O/data/simple-drift/train-F1.jsonl, built by scripts/ov_b2_build_f1_data.py). Runs regardless of G-P.
# Expected: 382 optimizer steps, about 30-50 min on the GPU (alone). Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
DATA=$O/data/simple-drift/train-F1.jsonl
[ -s "$DATA" ] || skip "no F1 training file $DATA"
if [ "$SMOKE" = 1 ]; then
    OUT=$M/F1-oldfull-smoke-B2; EXTRA="--max-steps 2"
    rm -rf "${OUT:?}"
else
    OUT=$M/F1-oldfull; EXTRA=
fi
if [ -f "$OUT/training-record.json" ] && [ -f "$OUT/config.json" ]; then
    say "reuse: $OUT is complete"
    exit 0
fi
say "train F1-oldfull -> $OUT"
gpu scripts/ov_t_train.py --data "$DATA" --mode full --lr 1e-5 --epochs 2 --accum 8 --out "$OUT" \
    --log-dir "$BASE/train/F1-oldfull" $EXTRA
rc=$?
[ $rc -eq 0 ] || { tail -20 "$LOG"; fail "trainer exit $rc"; }
[ -f "$OUT/training-record.json" ] && [ -f "$OUT/config.json" ] || fail "checkpoint $OUT is not complete"
cpu - "$OUT/training-record.json" "$SMOKE" <<'PYEOF' || fail "training record does not match the recipe"
import json, sys
r = json.load(open(sys.argv[1]))
want = 2 if sys.argv[2] == '1' else 382
print(json.dumps({k: r.get(k) for k in ('mode', 'rows', 'dropped', 'epochs', 'accum', 'lr', 'optimizer_steps',
                                         'frozen', 'master_weights', 'loss_first_20', 'loss_last_20', 'seconds',
                                         'peak_gib')}))
ok = r['mode'] == 'full' and r['rows'] == 1528 and r['lr'] == 1e-5 and r['epochs'] == 2 and r['accum'] == 8 \
    and r['optimizer_steps'] == want and r['master_weights'] == 'fp32'
sys.exit(0 if ok else 1)
PYEOF
say "OK: $OUT"
exit 0
