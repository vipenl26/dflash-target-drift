# TIMEOUT_MIN=75
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
cpu scripts/ov_t_data.py collect --root "$D/main" --o "$O" --wait-min 60
