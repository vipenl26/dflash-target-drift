# TIMEOUT_MIN=60
# T1-sel-lora: narrow64 LoRA (layers 34/35, all linear, rank 64), plain CE on T1 data, 2 epochs, lr 1e-4.
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
[ -s "$D/main/train-T1.jsonl" ] || skip "no T1 training file"
gpu scripts/ov_t_train.py --data "$D/main/train-T1.jsonl" --mode lora --lr 1e-4 --epochs 2 --accum 8 \
    --out "$M/T1-sel-lora" --log-dir "$O/train/T1-sel-lora"
