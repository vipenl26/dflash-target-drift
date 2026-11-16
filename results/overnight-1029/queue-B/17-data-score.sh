# TIMEOUT_MIN=100
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
gpu scripts/ov_t_data.py score --root "$D/main" --o "$O" --reuse "$D/pilot"
