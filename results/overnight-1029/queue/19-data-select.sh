# TIMEOUT_MIN=10
# Training files: T1 = most draftable correct sample per prompt; T2 = random correct sample (seed 17).
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
cpu scripts/ov_t_data.py select --root "$D/main" --o "$O"
