# TIMEOUT_MIN=10
# Overnight 2026-10-29, agent B2. Gate G-F, part 1 (plan section 4): SKIP when G-P is not GO or no decisions/G-T-*.json
# exists; else pick the target arm (T1-sel-lora, T2-rand-lora, T3-sel-full) with the lowest rounds ratio and run the
# refit (steps 51-54) only if that ratio is <= 0.98 -> $O/b2/refit-plan.json. CPU, under 1 min. Exit 0, 3 SKIP, other FAIL.
source scripts/ov_b2_lib.sh
rm -f "$BASE/b2/refit-plan.json"
cpu scripts/ov_b2_refit.py pick --o "$O" --models "$M" --out "$BASE/b2/refit-plan.json"
