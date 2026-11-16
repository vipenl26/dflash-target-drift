# TIMEOUT_MIN=420
# Overnight 2026-10-29, agent B2. Exclusive speed run (plan section 4, vd-v1 D4 protocol) for every arm whose decision
# says it passed ALL its gates (G-T S1-S3 for target arms, G-F, G-R, G-PA; scripts/ov_b2_speed_plan.py plan), and
# the post-hoc arm STACK (plan section 8, no gate) when decisions/STACK.json says REPORT: auf-strict and auf-delta4,
# each against strict and delta-4 (decisions/speed.json "post_hoc"). No passed arm and no STACK: SKIP. Else ONE
# process (scripts/ov_b2_speed.py = vd_v1_speed.py with spec arms): arms strict, hook-strict, delta-4,
# the references the candidates need (auf-delta4, auf-strict) and the candidates; official 5 sets x 32 prompts,
# cap 2048, 3 passes, ar in pass 0; --exclusive gate (no other GPU compute process, util <= 5 %, load <= 16; give up
# after 3 h) and the nvidia-smi watcher (contaminated calls are marked). The GPU lock is held for the whole group,
# and nvidia-smi is sampled inside the allocation before and after. Then decisions/speed.json (each candidate against
# its reference, paired bootstrap over prompts) and the vd-v1 speed report JSON.
# Expected: about 70 min for 1 candidate (PA-delta4), about 20 min more per extra arm (STACK only: about 90 min).
# Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
AUF=$R/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280
SPEC=$BASE/b2/speed-spec.json
ARMSF=$BASE/b2/speed-arms.txt
GPULOG=$BASE/b2/speed-gpu.jsonl
OUTD=$BASE/speed
if [ "$SMOKE" = 1 ]; then
    DEC_O=${OV_B2_DECISIONS_O:-$BASE/fake}; MODELS=${OV_B2_MODELS:-$BASE/fake/models}
    RUNARGS="--limit 1 --passes 1 --max-new-tokens ${OV_B2_SPEED_CAP:-512} --warmup-tokens 64 --gate-hours 0.2"
else
    DEC_O=$O; MODELS=$M
    RUNARGS="--gate-hours 3"
fi
rm -f "$SPEC" "$ARMSF"
cpu scripts/ov_b2_speed_plan.py plan --o "$DEC_O" --models "$MODELS" --auf "$AUF" --out "$SPEC" --arms-out "$ARMSF"
rc=$?
[ $rc -eq 3 ] && exit 3
[ $rc -eq 0 ] && [ -s "$SPEC" ] || fail "speed plan exit $rc"
ARMS=$(cat "$ARMSF")
say "speed run: arms $ARMS -> $OUTD"
flock "$O/gpu.lock" env OV_GPU_LOCK_HELD=1 bash -c "
    '$R/run703-locked.sh' '$LOG' scripts/ov_b2_speed_plan.py gpu --output '$GPULOG' --label before
    '$R/run703-locked.sh' '$LOG' scripts/ov_b2_speed.py --spec '$SPEC' --arms $ARMS --exclusive --output-dir '$OUTD' \
        --require-identity $RUNARGS
    rc=\$?
    '$R/run703-locked.sh' '$LOG' scripts/ov_b2_speed_plan.py gpu --output '$GPULOG' --label after
    exit \$rc"
rc=$?
say "speed run exit $rc (3 = the exclusive gate did not open; 4 = hook-strict differs from strict)"
[ -s "$OUTD/records.jsonl" ] || fail "no speed records"
cpu scripts/ov_b2_speed_plan.py summary --input-dir "$OUTD" --spec "$SPEC" \
    --fullset-dir results/vd-v1-fullset "$O/fullset" --output "$BASE/decisions/speed.json" \
    --report-json "$BASE/b2/speed-report.json" --gpu-log "$GPULOG" || fail "speed summary"
[ $rc -eq 0 ] || fail "speed run exit $rc (decisions/speed.json written from the records that exist)"
exit 0
