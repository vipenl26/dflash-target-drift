# Original versus continued LoRA DFlash speed

| Dataset | Original full tok/s | Adapted full tok/s | Change | Original committed/block | Adapted committed/block |
|---|---:|---:|---:|---:|---:|
| gsm8k | 163.72 | 162.78 | -0.57% | 6.29 | 6.31 |
| math500 | 196.88 | 203.16 | +3.19% | 7.86 | 7.83 |
| humaneval | 175.19 | 180.06 | +2.78% | 6.80 | 6.83 |
| mbpp | 146.64 | 152.01 | +3.66% | 5.78 | 5.72 |
| mt-bench | 85.01 | 95.00 | +11.75% | 4.18 | 4.22 |

Across this sampled workload mix: 132.44 → 140.94 full tok/s (+6.42%).

Changes compare original DFlash against adapted DFlash, not AR against DFlash. One timed run per prompt: intervals bootstrap workload conversations, not repeated-timing noise. Small differences need repeated timings. MT-Bench second turns use each run's speculative first-turn history; same-input counts disclose differences. Merging into BF16 weights can differ numerically from unmerged PEFT inference. These are speed checks, not quality certification.
