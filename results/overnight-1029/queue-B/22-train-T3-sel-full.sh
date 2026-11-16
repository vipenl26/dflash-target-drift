# TIMEOUT_MIN=120
# T3-sel-full: full fine-tune of all 36 decoder layers (embeddings, final norm, lm_head frozen), lr 1e-5,
# FP32 master weights, gradient checkpointing, BF16 compute, 2 epochs, T1 data.
source "$O/ov_t_lib.sh"
gp_go || skip "G-P is not GO"
[ -s "$D/main/train-T1.jsonl" ] || skip "no T1 training file"
gpu scripts/ov_t_train.py --data "$D/main/train-T1.jsonl" --mode full --lr 1e-5 --epochs 2 --accum 8 \
    --out "$M/T3-sel-full" --log-dir "$O/train/T3-sel-full"
