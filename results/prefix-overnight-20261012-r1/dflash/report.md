# Adapted Qwen3-4B + DFlash speed check

Official upstream evaluator at commit `94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756`.
NVIDIA GeForce RTX 3090, BF16, SDPA, batch size 1, greedy, thinking disabled; 32 seeded prompts per dataset, 512-token output cap.

| Dataset | AR decode tok/s | DFlash decode tok/s | Decode speedup | Full throughput speedup | Mean committed tokens / verification | Exact matching turns |
|---|---:|---:|---:|---:|---:|---:|
| gsm8k | 39.14 | 184.50 | 4.71× | 4.58× | 6.29 | 17/32 |
| math500 | 38.93 | 222.17 | 5.71× | 5.59× | 7.86 | 9/32 |
| humaneval | 38.85 | 193.54 | 4.98× | 4.94× | 6.80 | 10/32 |
| mbpp | 39.12 | 165.38 | 4.23× | 4.14× | 5.78 | 10/32 |
| mt-bench | 39.23 | 98.46 | 2.51× | 2.48× | 4.18 | 23/64 |

The official decode timer excludes target prefill and the first draft prefill. Full throughput includes the complete generation call. Acceptance length includes one target-provided token, and the upstream terminal block may extend beyond the output cap. Interior acceptance statistics exclude the last block of every response.

MT-Bench uses both turns of each of its 32 selected conversations. Second turns use speculative first-turn responses, following the upstream evaluator.

These are speed/acceptance measurements, not task accuracy or coding pass@1. Exact output mismatches are retained. A preflight diagnostic found BF16 score quantization changing a punctuation-token tie between one-token and block verification.

Per-turn outputs, token counts, timings, peak memory and histograms are in each dataset JSON. Additional metrics are in metrics.csv.

Adapter: `/home/harsha/viplol/models/target-drift/prefix-overnight-20261012-r1/checkpoint-000000`.
PEFT safe_merge into BF16 target weights in memory before timing; no PEFT layers during decoding.
