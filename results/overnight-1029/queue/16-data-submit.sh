# TIMEOUT_MIN=20
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
cpu scripts/ov_t_data.py submit --root "$D/main" --o "$O"
