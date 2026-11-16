# Original versus continued LoRA DFlash speed

| Dataset | Original full tok/s | Adapted full tok/s | Change | Original committed/block | Adapted committed/block |
|---|---:|---:|---:|---:|---:|
| gsm8k | 178.71 | 176.04 | -1.49% | 6.29 | 6.24 |
| math500 | 214.40 | 217.18 | +1.30% | 7.86 | 7.94 |
| humaneval | 189.53 | 186.92 | -1.37% | 6.80 | 6.69 |
| mbpp | 160.45 | 159.74 | -0.44% | 5.78 | 5.78 |
| mt-bench | 96.49 | 96.88 | +0.41% | 4.18 | 4.18 |

Across this sampled workload mix: 146.94 → 146.58 full tok/s (-0.24%).

Changes compare original DFlash against adapted DFlash, not AR against DFlash. One timed run per prompt: intervals bootstrap workload conversations, not repeated-timing noise. Small differences need repeated timings. MT-Bench second turns use each run's speculative first-turn history; same-input counts disclose differences. Merging into BF16 weights can differ numerically from unmerged PEFT inference. These are speed checks, not quality certification.

The first process completed GSM8K, MATH-500 and HumanEval, then ran out of memory while loading MBPP before timing it. MBPP and MT-Bench were run in fresh isolated processes with identical warmup and decoder settings. Raw peak allocated memory can include resident models from earlier datasets; it must not be interpreted as a per-model memory comparison.
