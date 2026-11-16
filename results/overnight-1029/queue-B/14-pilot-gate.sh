# TIMEOUT_MIN=10
# Gate G-P (plan section 4) -> decisions/G-P.json.
source "$O/ov_t_lib.sh"
[ -s "$D/pilot/grades.jsonl" ] && [ -s "$D/pilot/scores.jsonl" ] || skip "pilot grades or scores missing"
cpu scripts/ov_t_data.py gate --root "$D/pilot" --o "$O"
