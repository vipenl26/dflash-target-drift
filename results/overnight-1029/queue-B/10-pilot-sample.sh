# TIMEOUT_MIN=45
# Pilot: 200 prompts x 8 samples (T 0.8, cap 1024) + the strict DFlash greedy output (cap 1024).
source "$O/ov_t_lib.sh"
[ -s "$D/pilot/prompts.jsonl" ] || skip "no pilot prompts"
gpu scripts/ov_t_data.py sample --root "$D/pilot" --o "$O"
