---
base_model: Qwen/Qwen3-4B
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
- lora
- peft
- speculative-decoding
- dflash
---

# dflash-target-drift: big-model LoRAs for a frozen DFlash drafter

**Can we change the big model so that a frozen drafter guesses it better?**

LoRA adapters for the big model (target) Qwen/Qwen3-4B. The block drafter
[z-lab/Qwen3-4B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16)
(revision b74e3a3) is unchanged; this repository has no drafter weights.
Course project, Programming AI Accelerators (IIIT Hyderabad), 2026.

- Code, tests, run scripts, final report and a catalog of every experiment:
  [github.com/vipenl26/dflash-target-drift](https://github.com/vipenl26/dflash-target-drift)
- Blog: [vipenl26.github.io/dflash-target-drift](https://vipenl26.github.io/dflash-target-drift/)
- Slides (final evaluation, 4 December 2026): `slides/3-final-evaluation.pptx` in the GitHub repository

## Key take-aways

1. Changing the big model costs accuracy.
2. The accept rule is the cheapest speed, but it can change answers.
3. Check time per answer, not only accepted guesses.

## Result (RTX 3090, greedy, BF16)

Reference: the original big model with the strict DFlash check. Accuracy: 2,240
problems (GSM8K, MATH-500, HumanEval, MBPP). Speed: tokens per second, 160 prompts
x 3 runs, GPU not shared. Accuracy intervals are 95 % paired bootstrap intervals;
n.s. = not significant. "delta-4" is the accept rule: at the first wrong guess,
accept it if the big model nearly agrees (gap at most 4 nats), only if 1 later guess
agrees, at most 2 per block, with a budget per answer. It is lossy: the output can
change.

| Big model | Check | Tokens per check | Speed | Time per answer | Accuracy (points) |
|---|---|---:|---:|---:|---:|
| Original (DFlash reference) | strict | 6.77 | x1.000 | x1.000 | 85.18 % correct |
| Original | delta-4 | x1.132 | **x1.097** | x0.934 | **-0.85** [-1.96, +0.31] |
| `g8k0-sft` (Eval 2 LoRA) | strict | x1.035 | x1.110 | x0.966 (n.s.) | -1.34 [-2.41, -0.31] |
| `g8k0-sft` (Eval 2 LoRA) | delta-4 | x1.161 | x1.185 | x0.861 | -2.90 [-4.15, -1.65] |
| Full finetune, all 36 layers (not uploaded) | strict | x1.034 | x1.054 | x0.902 | -3.35 [-4.78, -1.92] |
| Full finetune, all 36 layers (not uploaded) | delta-4 | x1.155 | x1.194 | x0.807 | -5.36 [-6.88, -3.84] |

- The Eval 2 LoRA's answers are 7.3 % longer, so time per answer falls only 3.4 %
  (not significant).
- For both trained models the accuracy interval is below 0. Training toward the
  drafter also changes the model's own choices, and some changes break answers.

`dspark-g4-w1` and `dspark-g4-w3` were evaluated with the official DSpark drafter
(DeepSeek, block 7), not with DFlash: -1.43 and -2.05 points; tokens per check
x1.015 and x1.000.

## Adapters

All adapters: LoRA rank 64, alpha 128, dropout 0, all linear modules (q, k, v, o,
gate, up, down) of layers 34 and 35 only (7.34 M parameters).

| Folder | Training | sha256 of `adapter_model.safetensors` |
|---|---|---|
| `g8k0-sft` | the Eval 2 LoRA. SFT, 2 epochs, lr 1e-4, on 34,106 of 40,000 drafter-led answers: the frozen DFlash drafter writes each block, and a wrong guess is kept if the big model's gap is at most 8 nats (10.3 % drafter-only tokens). Prompts: Nemotron Post-Training V2 + CodeAlpaca | `e9201eb985b54814703838b30621c49a8844bb75aac853676f5ed8bb601212a5` |
| `dspark-g4-w1` | SFT, 2 epochs, lr 1e-4, on 34,706 rows of 40,000 DSpark drafter-led rollouts (gap at most 4 nats), weight 1 on drafter-only tokens | `f4a245806816d9bd00f93690d033b532eb8f78a89e3b49109d6ed3cc62f632a2` |
| `dspark-g4-w3` | same, weight 3 on drafter-only tokens | `df0877bea896650c95816bf96623ce2becbd54ef9f7d861dde381f2e053b74af` |

Each folder also has `training-record.json` (full configuration and data manifest
of the run; paths are from the training machines).

Other folders: `guarded-rl-main`, `guarded-rl-lam0` and `eval/` are from a later run
(30 November to 2 December 2026) that is not in the final slides. The final report
on GitHub (`docs/final-report-2026-12-03.md`) describes them.

## Use

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id, rev = "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"
tok = AutoTokenizer.from_pretrained(base_id, revision=rev)
base = AutoModelForCausalLM.from_pretrained(base_id, revision=rev, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "vipenl26/dflash-target-drift", subfolder="g8k0-sft")
model = model.merge_and_unload()  # use as the big model (target) of DFlash
```

The results above use greedy decoding, thinking off, and the official DFlash
decoder (commit 94e4abc) with the merged big model.

## Limits

- Greedy decoding only; sampling was not tested.
- One big model (Qwen3-4B) and one drafter (DFlash-b16); DSpark only for the
  `dspark-g4-*` adapters.
- Chat quality (MT-Bench) is not graded.
