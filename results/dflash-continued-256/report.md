# Adapted Qwen3-4B + DFlash speed check

Official upstream evaluator at commit `94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756`.
NVIDIA GeForce RTX 3090, BF16, SDPA, batch size 1, greedy, thinking disabled; 32 seeded prompts per dataset, 512-token output cap.

| Dataset | AR decode tok/s | DFlash decode tok/s | Decode speedup | Full throughput speedup | Mean committed tokens / verification | Exact matching turns |
|---|---:|---:|---:|---:|---:|---:|
| gsm8k | 38.85 | 181.52 | 4.67× | 4.55× | 6.24 | 14/32 |
| math500 | 38.84 | 222.93 | 5.74× | 5.61× | 7.94 | 9/32 |
| humaneval | 38.41 | 189.27 | 4.93× | 4.89× | 6.69 | 10/32 |
| mbpp | 39.01 | 165.45 | 4.24× | 4.11× | 5.78 | 11/32 |
| mt-bench | 39.46 | 98.91 | 2.51× | 2.49× | 4.18 | 25/64 |

The official decode timer excludes target prefill and the first draft prefill. Full throughput includes the complete generation call. Acceptance length includes one target-provided token, and the upstream terminal block may extend beyond the output cap. Interior acceptance statistics exclude the last block of every response.

MT-Bench uses both turns of each of its 32 selected conversations. Second turns use speculative first-turn responses, following the upstream evaluator.

These are speed/acceptance measurements, not task accuracy or coding pass@1. Exact output mismatches are retained. A preflight diagnostic found BF16 score quantization changing a punctuation-token tie between one-token and block verification.

Per-turn outputs, token counts, timings, peak memory and histograms are in each dataset JSON. Additional metrics are in metrics.csv.

Adapter: `/home/harsha/viplol/models/target-drift/margin-kl-continued-256`.
PEFT safe_merge into BF16 target weights in memory before timing; no PEFT layers during decoding.

The first process completed GSM8K, MATH-500 and HumanEval, then ran out of memory while loading MBPP before timing it. MBPP and MT-Bench were run in fresh isolated processes with identical warmup and decoder settings. Raw peak allocated memory can include resident models from earlier datasets; it must not be interpreted as a per-model memory comparison.
