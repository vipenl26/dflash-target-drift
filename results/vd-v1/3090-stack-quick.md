# Quick 3090 speed check: AUF drafter + delta-4 rule (29 October 2026)

Run: 2026-10-29 06:59 to 07:29 UTC (12:29 to 12:59 IST), local RTX 3090, exclusive gate open, 0 of 576 calls contaminated.
Command: scripts/ov_b2_speed.py --spec results/vd-v1/3090-stack-quick-spec.json --arms strict delta-4 auf-delta4
--passes 1 --ar-passes 0 --exclusive (official 5 sets x 32 prompts, MT-Bench 2 turns, cap 2048).
Drafter: co-align-v1 drafter-auf checkpoint-006280, copied from praj (sha256 ff7ca834...1495, same on both sides).
Records: results/vd-v1-3090-stack-quick/records.jsonl. Log: results/vd-v1/stack-quick-logs/run.log.

| Arm | tok/s | tok/round | tokens | seconds |
|---|---:|---:|---:|---:|
| strict | 149.6 | 5.221 | 92,213 | 616.5 |
| delta-4 | 164.1 | 5.755 | 94,430 | 575.5 |
| auf-delta4 | 173.9 | 6.107 | 91,524 | 526.4 |

Throughput ratios (sum tokens / sum seconds; 95 % paired bootstrap over prompts, stratified by set, 4,000 resamples, seed 0):

| Pair | Ratio | Interval | GSM8K | MATH-500 | HumanEval | MBPP | MT-Bench |
|---|---|---|---:|---:|---:|---:|---:|
| delta-4 / strict | x1.097 | [1.064, 1.132] | 1.070 | 1.157 | 1.106 | 1.147 | 1.058 |
| auf-delta4 / strict | x1.162 | [1.127, 1.202] | 1.251 | 1.159 | 1.211 | 1.177 | 1.154 |
| auf-delta4 / delta-4 | x1.060 | [1.023, 1.100] | 1.169 | 1.002 | 1.095 | 1.026 | 1.090 |

Limits: 1 timed pass (the D4 protocol uses 3); no ar arm, no hook-strict identity check; auf-delta4 accuracy is not
measured on the 3090 (praj full set: -0.58 pts [-1.65, +0.49]). delta-4/strict here (x1.097) agrees with the
3-pass 3090 run (x1.098), so the single pass looks consistent. Absolute tok/s is about 4 % below the 28 Oct run
(strict 149.6 vs 156.2); ratios are within the same run only.
