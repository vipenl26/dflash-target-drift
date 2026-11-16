# co-align-v1: alternating drafter/target alignment under a drift budget (25 October 2026)

Status: plan. Written 25 October 2026, 17:30 UTC (23:00 IST). No run of this
experiment has started. The measured record of all earlier target-only runs is
in `docs/target-drift-report-2026-10-25.md`.

## 1. Question

Can a drift-bounded LoRA on the target raise DFlash acceptance **when the
drafter is trained at the same time**, and how much of the gain belongs to
the target?

The name is `co-align-v1`. "Co" because both models move. "Align" because the
objective is agreement between the drafter and the target, not the target's
own loss. The experiment id is used for the config, the results folder, the
models folder and the status file.

## 2. Why this and not another target-only run

The record gives three facts:

1. Every target-only adapter (11 runs) measures 0.977 to 1.028 on the official
   DFlash evaluator. `select_final.py` selected none.
2. Of 74,869 drafter/target mismatches on the benchmark blocks, 6.3 % have a
   gap of 1 nat or less and 80 % have a gap above 4 nats. The hazard is flat
   across the 15 draft positions.
3. With the hazard model of `docs/simple-drift-design-2026-10-24.md`, flipping
   every mismatch with gap <= 2 nats gives +9 % tokens per round at perfect
   recall. Measured recall is 23-42 % of the <= 0.5 nat tier.

So the target alone cannot reach +10 %. The published methods that gain on the
target side (Medusa-2, LayerSkip, MTP) all train the drafter at the same time.
For our exact pair (Qwen3-4B + DFlash-b16) a drafter-only continuation
fine-tune gives +0.5 to +0.8 tokens per round and a block 16 -> 24 expansion
gives +1.1 to +1.4 (arXiv 2608.30427, Table 4). Our best target-only result on
the same benchmark is +0.03.

The one lever that only a moving drafter unlocks: the target can change its
**tapped hidden states** (layers 1, 9, 17, 25, 33) while a KL anchor keeps its
**output** near the original. The drafter is then retrained on the new
features. In the limit this is lossless. FSD (`fsd-v1`) tried the first half
with a frozen drafter and the KL term dominated.

## 3. Design

### 3.1 Objective

Maximize agreement between the drafter and the target, subject to a drift
budget on the target:

    minimize   E[ decayed block CE of the drafter given target features ]
    subject to mean KL(p_orig || p_target) <= 0.002 nats/token (training)
               mean KL on the 64 drift contexts <= 0.0057 (INT8, selection)

"Maximize alignment" without the constraint has a trivial solution: both
models move to low-entropy text. Medusa-2 saw quality fall from plain
fine-tuning on self-generated data and needed a KL to the original model. The
budget is the design.

The two sides are not symmetric. The drafter moves at zero quality cost. The
target pays drift for every flip. The optimizer must therefore put most of the
movement on the drafter. The target moves only where the drafter cannot
follow. The stages below enforce that order.

### 3.2 Stages

Each stage has a frozen side, one trainable side and one measurement. Each
stage is a control for the next one.

| Stage | Trainable | Frozen | Data | Loss | Measurement |
|---|---|---|---|---|---|
| 0 | - | - | unused prompts | - | original-target rollouts with the lossless DFlash decoder |
| 1 | drafter | target (original) | stage-0 rollouts | decayed block CE (`levers.decayed_block_loss`, decay 0.9) or AUF-truncated CE | official evaluator: drafter-1 vs drafter-0, both with the original target |
| 2 | target LoRA, layers 0-33 | drafter-1 | stage-0 rollouts | drafter-1 block CE through the tapped features + beta * KL(p_orig ‖ p) at the output, fixed beta | paired 96-prompt eval and drift; official evaluator with drafter-1 |
| 3 | drafter (from drafter-1) | target + adapter-2 | stage-0 rollouts, features from the adapted target | as stage 1 | official evaluator: (target-2, drafter-3) vs (target-0, drafter-1) |
| 4 | repeat 2-3 once | | | | stop rule in 5.3 |

Controls, all on the official evaluator with the same 32 prompts per set:

- (a) original target + original drafter: `results/dflash-baseline-vipen-3090`.
- (b) original target + drafter-1: the drafter's share.
- (c) adapted target + drafter-3: the full system.
- **The target's share is (c) minus (b).** That difference is the result of the
  experiment. Report it with its paired confidence interval, also when it is
  zero.

### 3.3 Drafter training (stages 1 and 3)

- Model: `Qwen3-4B-DFlash-b16`, 537 M parameters (5 layers 505 M, `fc`
  projection 33 M). The DFlash training recipe is not public; the forward pass
  we need already exists in `levers.draft_blocks` (one batched pass over the
  sampled blocks of one sequence, gradients flow into the drafter when its
  parameters require grad).
- Default scope: LoRA r64 / alpha 128 on q, k, v, o, gate, up, down of the 5
  drafter layers, plus the full `fc` projection trainable. This keeps the
  optimizer state small enough for the shared-GPU memory cap (10 GiB).
- Full fine-tune option: all 537 M parameters with 8-bit AdamW. Needs about
  12 GiB. Run it only in an exclusive window. Use it in stage 1 only if the
  LoRA scope fails the stage-1 gate (5.1).
- Blocks: `block_starts` with a random offset, 8 blocks per sequence, block 16,
  as FSD. Target features come from a no-grad forward of the frozen target
  each step. Do not cache features on disk (25 KB per token; 6,000 sequences
  are about 150 GB).
- Loss: `decayed_block_loss`, decay 0.9. Variant `--support auf`: zero the CE
  weight after the drafter's first argmax error inside the block
  (Spec-AUF, arXiv 2607.01893). Run the variant in stage 1 only if the default
  passes the gate; it is a second drafter, not a second experiment.
- Optimizer: AdamW, LR 1e-4 for LoRA (6e-4 was the from-scratch DFlash rate),
  cosine, warmup 20, clip 1.0, 3 epochs over the stage-0 rollouts, gradient
  accumulation 4.
- Development check every 100 steps: `levers_train.Evaluator` decode tokens
  per round on 18 prompts, as the SLD runs. It is a progress signal only.
  Selection uses the official evaluator.

### 3.4 Target training (stage 2)

- Script: `scripts/train_fsd.py` with two additions: `--draft PATH` to load
  drafter-1 and `--init-adapter` for stage 4.
- Scope: the `fsd` LoRA of `configs/levers-v1.json` (r16 / alpha 32,
  o_proj + down_proj, layers 0-33; 10.3 M parameters). Layers 34 and 35 stay
  frozen so the output change comes only through the features.
- Loss: decayed block CE of drafter-1 back-propagated through the drafter into
  the tapped features, plus beta * KL(p_orig ‖ p) on 24 response positions.
  Fixed beta (`--fixed-kl`), no dual controller. The FSD runs showed the dual
  controller pinned at its cap and the KL term dominating.
- Settings: LR 2e-5 (the `fsd-v1-lowlr` rate, the only one that held the
  budget), 400 steps, accumulation 4, beta 30 at the start. If training KL
  stays below 0.001 for the first 100 steps, restart with beta 10. If it
  passes 0.002 for 20 consecutive steps, restart with beta 100.
- Checkpoint rule: best development decode score with training KL <= 0.004
  (2x budget), as FSD.

### 3.5 What stays fixed

- Inference stays strict greedy verification, block 16. Relaxed verification
  is not part of this experiment.
- The target's last two layers do not train.
- The official evaluator does not change: 32 prompts per set, 512-token cap,
  temperature 0, `block_size=16`.

## 4. Data

Stage 0 builds one rollout set, `data/target-drift/co-align-v1/`, in the
`mdpd` rollout format so `levers_train.load_rollouts('co-align-v1')` works
unchanged: `prompts.jsonl` (id, domain, input_ids, partition) and
`rollouts.jsonl` (prompt_id, partition, step 0, output_ids, completed).

| Domain | Pool | Unused prompts | Take | Note |
|---|---|---:|---:|---|
| math | GSM8K train (7,473) | about 6,400 | 3,000 | 1,076 ids used; exclude every id in `results/levers-v1/*/candidates.jsonl` and the MDPD prompt tables |
| math | MATH numeric (`fresh-pools/math-train.jsonl`) | 4,425 | 1,500 | 400 ids used |
| code | MBPP full train | 0 | 0 | all 254 used; keep the 254 existing greedy rollouts |
| code | CodeAlpaca | not downloaded | 1,000 | DFlash's own code source; download to `data/target-drift/hf` with `download_models.py`-style pinning |
| general | Alpaca (`dataset-manifest.json`, not downloaded) | - | 1,000 | MT-Bench-like register; unchecked, used for the drafter only |

Plus the 2,350 existing original-target greedy rollouts (`sld-v1-collect-r1`
304, `-fresh` 1,254, `-official` 241, MDPD r03 548). Target: about 9,000
sequences, 2.5 M tokens. Generation uses the DFlash decoder itself; it is
lossless, so the text equals greedy AR output.

Hold out 48 prompts (16 per domain) as `partition: validation` for the
development check. They must not overlap the 96 paired-eval prompts or the
160 official prompts.

## 5. Decision rules (fixed before the first run)

### 5.1 Stage-1 gate (is the drafter recipe real?)

Official evaluator, drafter-1 vs drafter-0, same 32 prompts per set, paired
bootstrap over prompts (`scripts/compare_dflash_runs.py`):

- Pass: acceptance-length ratio >= 1.03 on the pooled 5 sets with the 95 %
  interval above 1.00, and no set below 0.99.
- Fail: stop. Do not start stage 2. Debug the drafter trainer first (compare
  with the published +0.5 to +0.8 tokens). A target step on a broken drafter
  measures nothing.

### 5.2 Stage-2/3 gates (is the target's share real?)

- Drift: mean KL on the 64 drift contexts <= 0.0057; argmax flips <= 2.8 %.
- Correctness: paired 96-prompt eval (`eval_levers.py --extra-dev`), correct
  count >= reference and at most 1 regression.
- Target share: (c) minus (b) on the official evaluator, pooled ratio, 95 %
  interval. Report the number whatever it is. Call it a gain only if the
  interval excludes 1.00 and the point estimate is >= 1.02.

### 5.3 Stop rule

Stop after stage 4 if the target share did not move by more than its
interval between stage 3 and stage 4. Two rounds without movement is the
result. Do not add a third round, a wider scope or a higher LR.

### 5.4 Pre-registered outcomes

- Drafter share >= +5 %, target share within noise: the target is not the
  lever even with a moving drafter. This closes the target-side line.
- Both shares positive: report the split and the drift paid for it.
- Drafter share fails 5.1: the result is about our trainer, not the thesis.

## 6. Compute plan (RTX 3090, 24 GB, shared)

Measured references: `fsd-v1` ran 1,600 sequences (8 blocks each, backward
through the drafter) in 959 s, 0.6 s per sequence, peak 9.65 GiB under the
10 GiB cap. The official evaluator takes about 1.5 h per model. The 96-prompt
paired eval takes about 1 h.

| Stage | Work | Estimate | GPU mode |
|---|---|---|---|
| 0 | 6,500 rollouts with the DFlash decoder, 512-token cap | 5 s per prompt shared, about 9 h | shared |
| 1 | 9,000 seq x 3 epochs at about 0.5 s | about 4 h | shared (LoRA) / exclusive (full) |
| 1 eval | official evaluator x 1 | 1.5 h | exclusive |
| 2 | 400 steps x 4 = 1,600 seq | 20 min | shared |
| 2 eval | paired 96 + drift + official evaluator | 2.5 h | exclusive |
| 3 | as stage 1, target forward with adapter | about 5 h | shared |
| 3 eval | official evaluator | 1.5 h | exclusive |

Rule from the 20 October decision: every official-evaluator run goes through
`run_jobs.py --exclusive`. Target training (stage 2) shares the GPU under
`LEVERS_MEM_CAP_GIB=10`. Drafter training (stages 1 and 3) needs
`LEVERS_MEM_CAP_GIB=12`: the first smoke (25 October, 18:13 UTC / 23:43 IST)
ran out of memory at the first step under 10 GiB, because the BF16 target
(8.05 GB), the drafter (1.07 GB) and the LoRA optimizer state (0.5 GB) leave
no room for activations. Start it only when 13.5 GB is free and set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Speed numbers from a
shared window are not reported.

## 7. How to run

All commands run from the repo root in the `viplol` conda env:

```bash
conda activate viplol
```

Config: `configs/co-align-v1.json` (to write; copy `configs/levers-v1.json`,
set `experiment_id` to `co-align-v1`, `source_run` to `co-align-v1`, keep the
`gpu` and `eval` sections, add the `drafter` section of 3.3 and the `target`
section of 3.4). Every path below is derived from it.

### 7.1 Scripts (written 25 October 2026)

| Script | Purpose | Reuses |
|---|---|---|
| `scripts/collect_rollouts.py` | stage 0: unused prompts -> `data/target-drift/co-align-v1/{prompts,rollouts}.jsonl` with the DFlash decoder; imports the earlier greedy rollouts | `speculation.py`, `sld_collect.py` used-id exclusion and pools |
| `scripts/train_drafter.py` | stages 1 and 3; `--support decay|auf`, `--full`, `--adapter`, `--init` | `levers.draft_blocks`, `decayed_block_loss`, `block_starts`, `levers_train.Evaluator`, `lr_at` |
| `scripts/train_fsd.py` | stage 2; `--draft PATH`, `--init-adapter PATH`; output folders follow `experiment_id` | existing |
| `scripts/run_dflash_baseline.py`, `eval_levers.py`, `block_replay.py` | `--draft PATH` evaluates a trained drafter; `levers.load_draft(path)` | existing |

Each script writes `artifacts/co-align-v1-<run>-status.json` as the levers
scripts do, so `resume.sh`-style chaining works.

### 7.2 Smoke test (first, always)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LEVERS_MEM_CAP_GIB=12 python scripts/train_drafter.py --config configs/co-align-v1.json --run-name drafter-1 --source-run mdpd-v1-full-s17-r03 --smoke
```

`--source-run` points the smoke at the MDPD rollouts because the co-align
rollouts do not exist before stage 0. Expected: 2 steps on the longest
admissible sequences, peak memory printed, disposable output under
`drafter-1-smoke`. Record the s/sequence; it sets the stage-1 duration.

### 7.3 Stage 0

```bash
LEVERS_MEM_CAP_GIB=10 python scripts/collect_rollouts.py --config configs/co-align-v1.json
```

Counts come from the `collect` section of the config (`take`,
`validation_per_domain`, `imports`). Stages `prompts -> import -> rollout`
run in one call; `--stage prompts` stops after the prompt table and the
imports; `--limit N` rolls out N prompts (smoke). Resumable by prompt id.
Output: `data/target-drift/co-align-v1/`; progress in
`artifacts/co-align-v1-collect-status.json`.

### 7.4 Stage 1 and its gate

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LEVERS_MEM_CAP_GIB=12 python scripts/train_drafter.py --config configs/co-align-v1.json --run-name drafter-1
```

Then the exclusive evaluation chain, `results/co-align-v1/jobs-stage1.json`:

```bash
python scripts/run_jobs.py --config configs/co-align-v1.json --jobs results/co-align-v1/jobs-stage1.json --exclusive --hours 3
```

Checkpoints are merged full drafters at
`models/target-drift/co-align-v1/drafter-1/checkpoint-NNNNNN/`;
`best-checkpoint.json` in the run folder names the best one by the
development decode score. Below, `<drafter-1>` is that checkpoint directory.

The chain has two jobs: `run_dflash_baseline.py --draft <drafter-1> --reference-dir results/dflash-baseline-vipen-3090 --output-dir results/dflash-co-align-drafter-1`
and `compare_dflash_runs.py --baseline-dir results/dflash-baseline-vipen-3090 --adapted-dir results/dflash-co-align-drafter-1`. Apply gate 5.1.

### 7.5 Stage 2

```bash
LEVERS_MEM_CAP_GIB=10 python scripts/train_fsd.py --config configs/co-align-v1.json --run-name target-2 --draft <drafter-1> --fixed-kl
```

Evaluation chain `jobs-stage2.json` (exclusive): `eval_levers.py --extra-dev
../data/target-drift/fresh-pools/dev-official.jsonl --adapter <best checkpoint>
--draft drafter-1` (a new reference pass with `--reference --draft drafter-1`
first, because the reference changes with the drafter), drift, then
`run_dflash_baseline.py --adapter <best> --draft drafter-1`. Apply gate 5.2.

### 7.6 Stage 3 and the result

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LEVERS_MEM_CAP_GIB=12 python scripts/train_drafter.py --config configs/co-align-v1.json --run-name drafter-3 --init <drafter-1> --adapter <best stage-2 checkpoint>
```

Evaluation chain `jobs-stage3.json` (exclusive): `run_dflash_baseline.py
--adapter <best> --draft drafter-3`, then `compare_dflash_runs.py` for (c)
vs (b) and (c) vs (a). This gives the target share.

### 7.7 Stage 4

Repeat 7.5 with `--init-adapter <stage-2 best> --draft drafter-3`, then 7.6
from `drafter-3`. Apply the stop rule 5.3.

## 8. Outputs

| Path | Content |
|---|---|
| `data/target-drift/co-align-v1/` | stage-0 prompts and rollouts |
| `models/target-drift/co-align-v1/drafter-1`, `drafter-3`, `target-2`, `target-4` | trained drafters (full safetensors, loadable by `levers.load_draft` with a path) and adapters |
| `results/co-align-v1/<run>/training-log.jsonl`, `eval-step-*.json`, `summary.json` | training records |
| `results/dflash-co-align-*/` | official-evaluator runs, one folder per (target, drafter) pair |
| `results/co-align-v1/report.md` | the three controls, the target share with its interval, drift, correctness |
| `artifacts/co-align-v1-status.json` | chain state |

## 9. Reporting

- Report tokens per round and paired correctness on the official sets. Speed
  only from exclusive windows.
- Always show (a), (b) and (c) in one table. Never report (c) vs (a) alone;
  that number mixes the drafter's share into the target's.
- Give times in UTC and IST.
- A null target share is a result. Write it as one.

## 10. Risks

- The drafter trainer is new code. The stage-1 gate exists to catch it. If
  drafter-1 does not reach +3 %, the published numbers say the trainer is
  wrong, not the idea.
- Feature drift without output drift is the hypothesis, not a fact. The KL
  anchor measures only output drift. Add the replay metric (forced acceptance
  of the reference trajectory under the adapted features) to every stage-2
  eval; it isolates the feature effect, as it did for FSD.
- Stage 3 retrains the drafter on adapted features. If the stage-2 adapter is
  later rejected, drafter-3 is tied to it and is not reusable. Keep drafter-1.
- Shared GPU: another tenant's job can push a run over the cap. The watchdog
  kills our stage first (`gpu.kill_when_free_below_mib`). Every stage must be
  resumable from its last checkpoint.
