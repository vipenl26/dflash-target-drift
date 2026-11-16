# Original Qwen3-4B + DFlash baseline

Official upstream evaluator at commit `94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756`.
RTX 3090, BF16, SDPA, batch size 1, greedy, thinking disabled; 32 seeded prompts per dataset, 512-token output cap.

| Dataset | AR decode tok/s | DFlash decode tok/s | Decode speedup | Full throughput speedup | Mean committed tokens / verification | Exact matching turns |
|---|---:|---:|---:|---:|---:|---:|
| gsm8k | 39.23 | 184.92 | 4.71× | 4.57× | 6.29 | 17/32 |
| math500 | 38.33 | 219.49 | 5.73× | 5.61× | 7.86 | 9/32 |
| humaneval | 38.42 | 192.05 | 5.00× | 4.95× | 6.80 | 10/32 |
| mbpp | 38.73 | 164.51 | 4.25× | 4.16× | 5.78 | 10/32 |
| mt-bench | 39.42 | 99.04 | 2.51× | 2.48× | 4.18 | 23/64 |

The official decode timer excludes target prefill and the first draft prefill. Full throughput includes the complete generation call. Acceptance length includes one target-provided token, and the upstream terminal block may extend beyond the output cap. Interior acceptance statistics exclude the last block of every response.

MT-Bench uses both turns of each of its 32 selected conversations. Second turns use speculative first-turn responses, following the upstream evaluator.

These are speed/acceptance measurements, not task accuracy or coding pass@1. Exact output mismatches are retained. A preflight diagnostic found BF16 score quantization changing a punctuation-token tie between one-token and block verification.

Per-turn outputs, token counts, timings, peak memory and histograms are in each dataset JSON. Additional metrics are in metrics.csv.
