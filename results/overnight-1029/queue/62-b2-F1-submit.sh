# TIMEOUT_MIN=20
# Overnight 2026-10-29, agent B2. Math grades of F1-oldfull on praj (answer_grading); code outputs to
# $O/to-grade/fullset-F1-oldfull.jsonl for the local bwrap bridge (agent B's scripts/ov_t_fullset_summary.py submit).
# Smoke: the complete pinned delta-4 folder stands in for the arm (label smoke-F1), outputs under $O/smoke-B2.
# Expected: about 3-5 min CPU. Exit 0 OK, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
if [ "$SMOKE" = 1 ]; then
    ARM=smoke-F1; DIR=results/vd-v1-fullset/delta-4-k1-m2-ledger
    [ -e "$BASE/ref" ] || ln -s "$O/ref" "$BASE/ref"
else
    ARM=F1-oldfull; DIR=$O/fullset/F1-oldfull
fi
[ -d "$DIR" ] || skip "no arm folder $DIR"
cpu scripts/ov_t_fullset_summary.py submit --arm "$ARM" --arm-dir "$DIR" $(ref_args) --o "$BASE"
