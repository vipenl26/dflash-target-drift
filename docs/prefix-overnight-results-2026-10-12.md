# Prefix-loss overnight result — 12 October 2026

The 12,000-step run did **not** produce a trained checkpoint with a demonstrated acceptance gain inside the configured drift limits. The selected adapter is the zero-step checkpoint, equivalent to the original target at initialization. No trained adapter was evaluated on the task-quality suite or the official DFlash speed benchmark in this run.

## Experiment and outcome

The target was Qwen3-4B with rank-8 LoRA on `o_proj` and `down_proj` in layers 34–35; Qwen3-4B-DFlash-b16 remained frozen. Training used the [prefix acceptance and constrained KL loss](prefix-loss-design.md), greedy verification, 160 GSM8K training prompts, 80 sanitized MBPP training prompts, and 160 Alpaca training prompts. Another eight prompts per domain were held out by whole prompt group. The code split was smaller because only 88 unused MBPP training prompts remained after excluding earlier pilot prompts. The run started at 01:59 IST, finished training at 05:12 IST, and completed diagnostics at 05:59 IST on 12 October 2026. It reached the configured 12,000-step limit without a numerical or large-drift stop.

Checkpoint selection measured the average **contiguous accepted draft tokens per full verification block** on 48 fixed blocks per domain. This is a mean accepted-token count, not a percentage acceptance rate or an end-to-end speed measurement. It included mismatches that the training loss considered ineligible. Every domain had to meet both block-prefix and ordinary-anchor forward-KL limits: mean ≤0.0005 and worst-10%-of-positions mean ≤0.005 nats per token. These are provisional drift limits, not proof of the agreed one-percentage-point task-quality budget.

| Step | Held-out accepted draft tokens/block | All measured KL limits met? | Interpretation |
|---:|---:|:---:|---|
| 0 | 3.5208 | Yes | Original-target reference; selected fallback |
| 256 | 3.5069 | No | Acceptance slightly lower; mean KL already over budget |
| 2,304 | **3.5556** | No | Highest measured mean: +0.0347 tokens/block, about +1.0% relative to step 0 |
| 12,000 | 3.5208 | No | No net aggregate acceptance change |

Across all 48 saved checkpoints, only step 0 met every measured KL limit. At step 2,304, block mean KL was 0.000713 in math, 0.000646 in code, and 0.000682 in general; all exceeded the 0.0005 limit. Math and code also exceeded the 0.005 block-tail limit. At the final step, code and general block mean KL still exceeded 0.0005, as did general ordinary-anchor mean KL. The acceptance signal was small even when drift was allowed to exceed these limits: the maximum represented five additional accepted draft tokens across the 144 fixed blocks. The final aggregate returned to its starting value, with small domain offsets that canceled.

The training log records nonzero alignment loss and parameter gradient norms; this was not an empty training run. The drift monitor used a stop threshold of **four times** a budget for three consecutive windows (or a controller at its maximum multiplier while still over budget), whereas checkpoint selection required meeting the budget itself. Thus the run could complete with every trained checkpoint ineligible for selection. The records establish this outcome; they do not establish whether the limiting factor was LoRA capacity, the loss, the available eligible draft proposals, or the chosen KL limits.

## What the completed evaluations cover

The runner selected [checkpoint 000000](../checkpoints/prefix-overnight-20261012-r1/checkpoint-000000) before starting its post-training jobs. On 64 examples per task, ARC-Challenge, HellaSwag, WinoGrande, and GSM8K scores matched the original target because the evaluated adapter had received no training updates. That sample is too small to certify a one-percentage-point budget, and it says nothing about the trained checkpoints' quality. Functional coding pass@1 and MT-Bench judging were not run.

The official DFlash check used the same selected zero-step adapter, 32 prompts per dataset, a 512-token cap, and the saved original prompt selection. Its aggregate full generation throughput was 146.94 versus 147.12 tokens/s (+0.12%) on the sampled workload. This is a comparison of the original target to the unchanged fallback and cannot be counted as a training speedup; small one-pass timing differences also need repeated measurement. No trained checkpoint has a matched DFlash acceptance or throughput result from this run.

The practical conclusion is narrow: **the tested loss and settings did not yield a qualifying improvement on these fixed held-out blocks**. Before deciding whether to train longer or change the loss, measure actual DFlash acceptance and task quality for one or more trained checkpoints, including the step-2,304 checkpoint, and investigate why the KL budget was exceeded so early. Those evaluations were not performed here.

## Evidence

- [Pipeline report](../results/prefix-overnight-20261012-r1/report.md), [training status](../artifacts/prefix-overnight-20261012-r1-training-status.json), and [run configuration](../configs/prefix-overnight.json).
- Checkpoint validation files under `checkpoints/prefix-overnight-20261012-r1/checkpoint-*/validation.json`; [step 0](../checkpoints/prefix-overnight-20261012-r1/checkpoint-000000/validation.json), [step 2,304](../checkpoints/prefix-overnight-20261012-r1/checkpoint-002304/validation.json), and [step 12,000](../checkpoints/prefix-overnight-20261012-r1/checkpoint-012000/validation.json).
- [Training metrics](../checkpoints/prefix-overnight-20261012-r1/training-log.jsonl), [quality diagnostic](../results/prefix-overnight-20261012-r1/quality-diagnostic.json), and [matched speed comparison](../results/prefix-overnight-20261012-r1/dflash/comparison.json).
- [Prompt split manifest](/home/harsha/viplol/data/target-drift/prefix-overnight-20261012-r1/manifest.json) and [selected checkpoint record](../results/prefix-overnight-20261012-r1/selected-checkpoint.json).
