# d5 target SFT (streaming)

Prepared 2026-11-18 IST. The full run is NOT started. Start it only when the user approves.

## What

This run trains a LoRA adapter on the target model (Qwen3-4B). The training data is the delta-4 rollouts of the
run `dflash5-pinned-delta4`. The trainer starts while praj still writes the rollouts. Epoch 1 uses each row
when it comes to friday. Epoch 2 uses all rows of epoch 1 again, in a new order.

Script: `scripts/d5_target_stream_sft.py`. Tests: `tests/test_d5_target_stream_sft.py` (CPU).

## Data

- Rollouts: `/home/vipen/Documents/viplol/data/target-drift/dflash5-pinned-delta4/shards/rollouts.shard{K}of6.jsonl`
  (40,000 train prompts of dflash5-v1, 6 shards, cap 2048 new tokens). The loop
  `logs/dflash10/pull-praj-pinned.sh` copies the shards from praj to friday every 15 min. The trainer only
  reads these files.
- Prompt tokens: `/home/vipen/Documents/viplol/data/target-drift/dflash5-v1/prompts.jsonl`. The trainer joins
  each rollout row on `prompt_id` (field `id` -> `input_ids`, chat template applied).
- Only rows of partition `train` are used. A row with `completed=False` (cut at 2048 tokens) is kept;
  `--drop-cut` removes it. The step log and the training record give the number of cut rows used.
- Held out: a row with `int(sha1(prompt_id), 16) % 100 == 0` never trains (377 of the 40,000 prompts).
  The eval set is the first 64 held-out rows by arrival.
- Data on 2026-11-18 18:47 IST (dry run): 2,098 rows, 21 held out, 2,077 trainable, 183 of them cut,
  0 rows over 3072 tokens, 1.71M response tokens, mean sequence 1,053 tokens.

## Recipe

| Item | Value |
| --- | --- |
| Adapter | preset `sld_narrow64_lora`: LoRA r64, alpha 128, layers 34 and 35, all linear modules. The drafter reads layers 1, 9, 17, 25 and 33, so its features do not change. |
| Loss | cross-entropy on the response tokens, token mean per optimizer step (as `ov_t_train.py`) |
| Optimizer | AdamW, lr 1e-4, betas (0.9, 0.99), weight decay 0, gradient clip 1.0 |
| Batch | 8 sequences per optimizer step |
| Schedule | warmup 10 steps, cosine to 10 % of the peak (`levers_train.lr_at`) |
| Steps | fixed at the start: ceil(39,600 x 2 / 8) = 9,900. 39,600 = 40,000 minus the expected held-out share (1 %). |
| Context | 3072 tokens (prompt <= 1024 + response <= 2048) |
| Seed | 17 |
| Eval | every 250 steps, at step 0 and at the end: response CE (nats/token), argmax token match, KL(base \|\| adapted) per response token |
| Checkpoints | `ckpt-latest` every 500 steps (adapter, optimizer, data position, RNG); adapter copy `ckpt-<step>` every 2,500 steps |

Epoch 1 ends when the praj chain log has a `chain end` line (after 2026-11-18 17:08 IST), the copy loop has
done its last copy (its log says `watcher stops`, or 30 min passed), and a read of the shards finds no new
rows. It also ends when all 40,000 train rows are read.

## Command

From `/home/vipen/Documents/viplol/target-drift`:

```bash
bash results/d5-target-sft/run-friday.sh
```

The script refuses to start when GPU 0 has less than 16 GB free, when the trainer runs already, or when the
run is complete. Output: `/home/vipen/Documents/viplol/models/target-drift/d5-target-sft/stream`.
Logs: `/home/vipen/Documents/viplol/logs/d5-target-sft/` (`train.out`, `train.pid`, `training-log.jsonl`).
wandb: project `target-drift`, group `d5-target-sft`, run name `d5-target-sft-stream`.

## How to watch

```bash
tail -f /home/vipen/Documents/viplol/logs/d5-target-sft/train.out
tail -1 /home/vipen/Documents/viplol/logs/d5-target-sft/training-log.jsonl
```

During epoch 1 the trainer is faster than the rollout collect. Thus it often waits for rows. The log shows
`waiting for rows`; the step log has `wait_seconds` and `wait_total`.

## How to stop and resume

- Stop: `kill -TERM $(cat /home/vipen/Documents/viplol/logs/d5-target-sft/train.pid)`. The trainer finishes
  the current step, writes `ckpt-latest`, and stops.
- Resume: run `bash results/d5-target-sft/run-friday.sh` again with the same arguments. The trainer continues
  from `ckpt-latest` (same step, queue, epoch and wandb run). After a crash without SIGTERM, it continues from
  the last `ckpt-latest` (at most 500 steps back).
- A run with `training-record.json` in the output folder is complete. The trainer does not write it again.

## Smoke on friday (2026-11-18, 18:48-18:52 IST)

- 30 steps, `--no-save`, eval every 15 steps, 21 eval rows (the eval set is not full yet):
  2.0 s/step (8 rows, mean 6,330 response tokens per step), peak 9.1 GiB, eval 8.5 s for 21 rows.
- Eval: step 0 CE 0.175, match 0.973, KL 0.000; step 15 CE 0.157, match 0.955, KL 0.041;
  step 30 CE 0.153, match 0.959, KL 0.031. Log: `logs/d5-target-sft-smoke/`.
- Resume: 10 steps with `--save-every 5`, SIGTERM at step 8, restart. The run continued at step 9 with the
  same rows and lr; the losses of steps 9-10 agree with a run without a stop within the GPU noise (about 3e-4).
- Estimate: epoch 2 (about 4,950 steps) takes about 3 h. Epoch 1 waits for the collect most of the time.
- Note: until the eval set has 64 rows, eval numbers at different steps use different rows.
