# TIMEOUT_MIN=150
# Main data set (only after G-P = GO): 2,500 prompts (the 200 pilot prompts are reused) x 8 samples + greedy.
# No greedy outputs for the main set (only the pilot gate uses them; the pilot greedy lines are reused).
# The sampler stops starting new batches after 120 min (the data set is then smaller; select-summary.json counts it).
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO ($(jget "$O/decisions/G-P.json" verdict))"
gpu scripts/ov_t_data.py sample --root "$D/main" --o "$O" --reuse "$D/pilot" --budget-min 120 --no-greedy
