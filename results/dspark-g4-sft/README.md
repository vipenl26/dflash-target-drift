# dspark-g4-sft: weighted-loss target finetune on the gap-4 DSpark rollouts

Status: W = 3 run STARTED on friday 28 Nov 2026 01:15 IST (user: "start training the target model with higher
weightage for drafter only tokens"), pid 1267143. W = 1 control QUEUED 01:39 IST (user "Queue W=1 after"):
queue-w1-after-w3.sh starts it after W = 3 completes (log /home/vipen/Documents/viplol/logs/dspark-g4-sft-w1/queue.log). Code written and tested on CPU on 26 Nov 2026 (IST).
Plan: `docs/dspark-ladder-plan-2026-11-24.md` section 12.

## 1. What

A LoRA finetune of the target (Qwen3-4B) on the gap-4 DSpark rollouts (run `dspark-g4-p30`,
rule `configs/vd-v1/sweep-g4-p30.json`, 40,000 dflash5-v1 prompts, cap 2,048).
User (26 Nov): "we will give more weigh to drafter-only tokens".

- A drafter-only token is an admitted draft token that is not the target argmax.
- Loss: token cross-entropy on all response tokens. A drafter-only token has weight W (`DRAFTER_WEIGHT`, default 3).
  Other tokens have weight 1. Loss per optimizer step = sum(w_i x CE_i) / sum(w_i).
- W = 1 gives the plain line-13 loss and gradients, bit for bit (CPU test). Thus a plain control is the same code
  with `DRAFTER_WEIGHT=1`.
- Rows cut at the 2,048 cap (`--drop-cut`) and loop rows (`--drop-loops`: the last 512 tokens have a distinct 32-gram
  ratio < 0.5) are not trained and not used for the eval.

Recipe (the line-13 recipe, `scripts/d5_target_stream_sft.py`): preset `sld_narrow64_lora` (LoRA r64, alpha 128,
layers 34 and 35), AdamW lr 1e-4, 8 sequences per step, warmup 10, cosine to 10 %, 2 epochs, context 3,072, seed 17.
Held out: 1 % of the prompts (sha1 rule); eval set: the first 64 held-out rows.

## 2. Drafter-only positions

The rollout rows (`scripts/dr_v1_collect.py`, mode delta4, `--drafter-kind dspark`) do not store the positions.
They store the admission records: `admissions = [{start, admissions: [{t, gap, ...}]}]`.

    output index = start + 1 + t - (prompt length)

- `start` is the absolute position of block slot 0 (prompt included).
- An admission at walk index t is the draft in block slot t + 1.
- Every admission is a mismatch with the target argmax, and every accepted mismatch is an admission.
- Admissions at or after the end of the output are left out. The output is cut after the first stop id or at the cap.

Proof (CPU, `tests/test_d5_target_stream_sft.py::test_drafter_only_positions_equal_the_decoder_stats_exactly`): the
collector decode with `dspark_generate` on a tiny model pair, 3 rules, 2 seeds, with and without stop ids. The rule
applied to the stored record equals `stats.drafter_only_positions` of the decoder in every case, also when admissions
came after a stop id.

GPU check at step 0: the eval gives the base model's argmax match at the drafter-only positions
(`eval/match_drafter_base`) and at the other positions (`eval/match_other_base`). The first must be near 0 and the
second must be high (the other tokens were the target argmax when the rollout was made). Small differences come from
the different numerics of the teacher-forced pass.

## 3. Log fields (in addition to the line-13 fields)

| Field | Meaning |
|---|---|
| `drafter_tokens` (step) | drafter-only tokens in the 8 rows of the step |
| `weighted_loss` (step) | sum(w x CE) / sum(w); `loss` stays the plain CE token mean |
| `weight_sum` (step) | sum(w) of the step |
| `eval/match_drafter`, `eval/match_drafter_base` | argmax = the drafter token, adapted and base model |
| `eval/match_other`, `eval/match_other_base` | argmax = the rollout token at the other positions |
| `eval/drafter_tokens` | drafter-only tokens in the eval rows |

## 4. Commands (friday, folder target-drift)

CPU dry run (any time; it only reads the shards):

```bash
DRY=1 bash results/dspark-g4-sft/run-friday.sh
```

Training with W = 3 (only after the user says yes). GPU 0 needs at least 16 GiB free, so not while the gap-4 rollout runs:

```bash
bash results/dspark-g4-sft/run-friday.sh
```

Plain control (W = 1):

```bash
DRAFTER_WEIGHT=1 RUN_NAME=dspark-g4-sft-w1 OUT=/home/vipen/Documents/viplol/models/target-drift/dspark-g4-sft/w1 LOG_DIR=/home/vipen/Documents/viplol/logs/dspark-g4-sft-w1 bash results/dspark-g4-sft/run-friday.sh
```

`PRINT=1` prints the trainer command and starts nothing. Extra arguments go to the trainer (for example
`--expected-rows N`).

Watch: `tail -f /home/vipen/Documents/viplol/logs/dspark-g4-sft/train.out`.
Stop: `kill -TERM $(cat /home/vipen/Documents/viplol/logs/dspark-g4-sft/train.pid)` (it writes ckpt-latest).
Resume: the same command again.

Output: `/home/vipen/Documents/viplol/models/target-drift/dspark-g4-sft/w3`; logs `/home/vipen/Documents/viplol/logs/dspark-g4-sft`;
wandb project `target-drift`, group `dspark-g4-sft`.

Epoch 1 ends after the "chain end" line of the gap-4 collect chain (`logs/dspark-g4-p30/chain.log`, lines after
`[2026-11-25 21:52:40` UTC = 26 Nov 03:22:40 IST; the preflight-only chain end of 03:22:37 IST does not count).
A chain end with a failure (for example the 72 h timeout) also ends epoch 1, as in line 13.

## 5. Dry run (26 Nov 03:47 IST, the first 378 rows of the running rollout)

378 train rows read, 5 held out, 37 cut rows and 1 loop row dropped, 335 trainable, 235,851 response tokens,
24,566 drafter-only tokens (10.4 %), 604 drafter-only tokens in the 5 eval rows.

Total steps: the script sets 9,900 steps at the start (from 40,000 expected rows). With about 10 % of the rows
dropped, the run ends when epoch 2 ends (about 9,000 steps), before the end of the cosine schedule (as in line 13:
8,527 of 9,900). `--expected-rows N` changes this.
