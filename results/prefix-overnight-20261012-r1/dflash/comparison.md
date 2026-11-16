# Original versus continued LoRA DFlash speed

| Dataset | Original full tok/s | Adapted full tok/s | Change | Original committed/block | Adapted committed/block |
|---|---:|---:|---:|---:|---:|
| gsm8k | 178.71 | 178.39 | -0.18% | 6.29 | 6.29 |
| math500 | 214.40 | 217.06 | +1.24% | 7.86 | 7.86 |
| humaneval | 189.53 | 191.01 | +0.78% | 6.80 | 6.80 |
| mbpp | 160.45 | 161.34 | +0.55% | 5.78 | 5.78 |
| mt-bench | 96.49 | 95.98 | -0.53% | 4.18 | 4.18 |

Across this sampled workload mix: 146.94 → 147.12 full tok/s (+0.12%).

Changes compare original DFlash against adapted DFlash, not AR against DFlash. One timed run per prompt: intervals bootstrap workload conversations, not repeated-timing noise. Small differences need repeated timings. MT-Bench second turns use each run's speculative first-turn history; same-input counts disclose differences. Merging into BF16 weights can differ numerically from unmerged PEFT inference. These are speed checks, not quality certification.
