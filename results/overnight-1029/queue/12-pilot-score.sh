# TIMEOUT_MIN=30
# Pilot: draftability of every complete sample and every greedy output.
source "$O/ov_t_lib.sh"
ls "$D"/pilot/samples.*.jsonl > /dev/null 2>&1 || skip "no pilot samples"
gpu scripts/ov_t_data.py score --root "$D/pilot" --o "$O"
