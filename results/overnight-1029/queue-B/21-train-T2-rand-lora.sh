# TIMEOUT_MIN=60
# T2-rand-lora (control): the same as T1, on a random correct sample per prompt (seed 17).
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
[ -s "$D/main/train-T2.jsonl" ] || skip "no T2 training file"
gpu scripts/ov_t_train.py --data "$D/main/train-T2.jsonl" --mode lora --lr 1e-4 --epochs 2 --accum 8 \
    --out "$M/T2-rand-lora" --log-dir "$O/train/T2-rand-lora"
