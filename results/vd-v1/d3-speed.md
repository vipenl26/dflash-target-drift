# vd-v1 D3 speed: hook-strict, delta-4, judge-A_v, judge-B_v, omega-rank against strict DFlash (FINAL)

Generated: 2026-10-28 08:44:15 UTC (2026-10-28 14:14:15 IST).

Status: **FINAL**. The run is complete. No timed call is contaminated.

## How to read

- One unit is one prompt. For MT-Bench, one unit is both turns together.
- For each prompt and arm, the time is the median over the passes.
- Throughput ratio = (sum of tokens / sum of time) of one arm, divided by the same for the other arm. A value above 1 means that the first arm makes tokens faster.
- The interval is a 95 % paired bootstrap interval over prompts, stratified by set (10,000 resamples, seed 0).
- `strict` is the official DFlash decoder. `hook-strict` is the hook decoder with admission off; it must give the same tokens as `strict`. `delta-4` is the hook decoder with delta-4-k1-m2-ledger. `ar` is the target alone (block size 1). Judge arms (`judge-A_v`, `judge-B_v`, `omega-rank`) are the hook decoder with a judge from configs/vd-v1 and the D1 token classes; `omega-rank` is a post-hoc control.
- All times come from this run only. Every start of the run passed the exclusive gate.

## Run

- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition. Host: prajna.iiit.ac.in.
- Timed calls: 2026-10-28 07:20:37 UTC (2026-10-28 12:50:37 IST) to 2026-10-28 08:42:26 UTC (2026-10-28 14:12:26 IST) (1.36 h).
- Calls: 3456 of 3456 scheduled. Complete prompts: 160 of 160.
- Settings: 3 passes, ar in 0 pass(es), cap 2048 new tokens, warm-up 2048 tokens on 3 prompts outside the timed set.
- GPU state during the timed calls (407 watcher samples): SM clock 2362 / 2422 / 2422 MHz (min / median / max), temperature max 47 C, host load max 6.12.

## Primary result

delta-4 / strict throughput ratio: **x1.085 [1.059, 1.113]** over 160 prompts.

| Comparison | All sets | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|---|
| Throughput delta-4 / strict (primary) | x1.085 [1.059, 1.113] | x1.116 [1.077, 1.161] | x1.115 [1.076, 1.157] | x1.139 [1.089, 1.199] | x1.139 [1.094, 1.185] | x1.057 [1.011, 1.099] |
| Throughput hook-strict / strict (hook overhead) | x0.995 [0.995, 0.995] | x0.995 [0.994, 0.996] | x0.995 [0.994, 0.995] | x0.995 [0.994, 0.995] | x0.995 [0.994, 0.996] | x0.995 [0.995, 0.995] |
| Throughput delta-4 / hook-strict (same implementation) | x1.091 [1.064, 1.118] | x1.122 [1.083, 1.167] | x1.121 [1.082, 1.164] | x1.146 [1.095, 1.205] | x1.145 [1.099, 1.191] | x1.063 [1.017, 1.105] |
| Wall time delta-4 / strict (includes length change) | x0.898 [0.853, 0.941] | x1.016 [0.847, 1.252] | x0.861 [0.783, 0.927] | x0.767 [0.612, 0.914] | x0.854 [0.796, 0.917] | x0.938 [0.881, 0.991] |
| Output tokens delta-4 / strict | x0.974 [0.918, 1.029] | x1.134 [0.962, 1.395] | x0.960 [0.882, 1.037] | x0.873 [0.695, 1.033] | x0.973 [0.922, 1.026] | x0.991 [0.916, 1.061] |

## Each arm against strict

Throughput ratio arm / strict, with the paired bootstrap of the primary result.

| Comparison | All sets | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|---|
| Throughput hook-strict / strict | x0.995 [0.995, 0.995] | x0.995 [0.994, 0.996] | x0.995 [0.994, 0.995] | x0.995 [0.994, 0.995] | x0.995 [0.994, 0.996] | x0.995 [0.995, 0.995] |
| Throughput delta-4 / strict | x1.085 [1.059, 1.113] | x1.116 [1.077, 1.161] | x1.115 [1.076, 1.157] | x1.139 [1.089, 1.199] | x1.139 [1.094, 1.185] | x1.057 [1.011, 1.099] |
| Throughput judge-A_v / strict | x1.111 [1.068, 1.164] | x1.144 [1.098, 1.186] | x1.124 [1.087, 1.160] | x1.108 [1.058, 1.170] | x1.144 [1.107, 1.181] | x1.157 [1.041, 1.348] |
| Throughput judge-B_v / strict | x1.077 [1.047, 1.107] | x1.086 [1.046, 1.134] | x1.107 [1.059, 1.154] | x1.101 [1.043, 1.160] | x1.102 [1.063, 1.145] | x1.072 [1.042, 1.110] |
| Throughput omega-rank / strict | x1.092 [1.062, 1.124] | x1.087 [1.041, 1.144] | x1.133 [1.090, 1.179] | x1.137 [1.084, 1.195] | x1.156 [1.108, 1.204] | x1.096 [1.065, 1.131] |

## Judge arms against delta-4

Throughput ratio and wall-time ratio judge arm / delta-4 (the best fixed rule), same bootstrap. A throughput ratio above 1 means that the judge arm makes tokens faster than delta-4; the wall-time ratio also contains the change in output length.

| Comparison | All sets | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|---|
| Throughput judge-A_v / delta-4 | x1.024 [0.985, 1.069] | x1.025 [0.986, 1.058] | x1.009 [0.959, 1.057] | x0.973 [0.943, 1.004] | x1.004 [0.972, 1.033] | x1.094 [0.991, 1.262] |
| Wall time judge-A_v / delta-4 | x1.008 [0.950, 1.073] | x0.812 [0.639, 0.984] | x1.004 [0.881, 1.154] | x1.046 [0.976, 1.135] | x1.093 [0.991, 1.221] | x1.026 [0.947, 1.137] |
| Throughput judge-B_v / delta-4 | x0.993 [0.960, 1.026] | x0.973 [0.955, 0.998] | x0.993 [0.932, 1.054] | x0.966 [0.920, 1.020] | x0.967 [0.926, 1.003] | x1.014 [0.977, 1.059] |
| Wall time judge-B_v / delta-4 | x1.011 [0.970, 1.057] | x1.019 [0.981, 1.052] | x0.969 [0.850, 1.101] | x1.138 [1.002, 1.368] | x1.037 [0.981, 1.096] | x0.995 [0.949, 1.050] |
| Throughput omega-rank / delta-4 | x1.007 [0.977, 1.037] | x0.974 [0.944, 1.011] | x1.016 [0.966, 1.070] | x0.998 [0.966, 1.036] | x1.014 [0.986, 1.039] | x1.037 [0.996, 1.086] |
| Wall time omega-rank / delta-4 | x0.992 [0.952, 1.034] | x0.908 [0.817, 0.997] | x0.985 [0.895, 1.098] | x0.964 [0.904, 1.021] | x1.011 [0.968, 1.059] | x1.015 [0.953, 1.083] |

## Judge time (gate 5)

The judge's own time inside the timed calls: block_features and the judge, between two perf_counter reads in the hook (admission.AdmissionHook), summed over all passes. Share = judge seconds / timed decoder seconds of the arm; gate 5 asks at most 2 %. Extra ms/round = the arm's ms per round minus the delta-4 ms per round (medians over passes): a second estimate that also holds other differences between the arms (path, length).

| Arm | Judge calls | Calls/round | ms/call | Judge ms/round | Arm ms/round | Share of time | Gate 5 | Extra ms/round vs delta-4 |
|---|---|---|---|---|---|---|---|---|
| judge-A_v | 7524 | 0.156 | 0.217 | 0.034 | 16.47 | 0.21 % | yes | +0.105 |
| judge-B_v | 7632 | 0.158 | 0.337 | 0.053 | 16.41 | 0.32 % | yes | +0.046 |
| omega-rank | 8601 | 0.181 | 0.131 | 0.024 | 16.42 | 0.14 % | yes | +0.054 |

## Arms

| Arm | Prompts | Turns | Tokens | Seconds | Tokens/s | Rounds | Tokens/round | Committed/round | ms/round | Mean TTFT ms | Official decode tok/s | Admissions/100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| strict | 160 | 192 | 94244 | 291.4 | 323.4 | 17972 | 5.244 | 5.255 | 16.21 | 14.2 | 312.1 |  |
| hook-strict | 160 | 192 | 94244 | 292.9 | 321.8 | 17972 | 5.244 | 5.255 | 16.30 | 14.2 | 310.3 | 0.00 |
| delta-4 | 160 | 192 | 91791 | 261.6 | 350.9 | 15989 | 5.741 | 5.755 | 16.36 | 14.1 | 343.4 | 2.33 |
| judge-A_v | 160 | 192 | 94760 | 263.7 | 359.3 | 16028 | 5.912 | 5.927 | 16.45 | 14.4 | 352.1 | 2.23 |
| judge-B_v | 160 | 192 | 92163 | 264.5 | 348.5 | 16136 | 5.712 | 5.724 | 16.39 | 14.2 | 344.1 | 2.30 |
| omega-rank | 160 | 192 | 91672 | 259.5 | 353.3 | 15823 | 5.794 | 5.805 | 16.40 | 14.4 | 348.3 | 2.36 |

Tokens/round = output tokens / verifier rounds. Committed/round = mean acceptance length (the last round can go past the cap or the stop token).

## Gain from tokens per round: prediction and measurement

- Tokens per round predict x1.095 (time per round the same). Committed tokens per round: x1.095. Rounds: x0.890.
- The run measures x1.085. Measured / predicted = 0.991.
- Time per round, delta-4 / strict: x1.009. hook-strict / strict: x1.005.

## Speedup against ar

No ar arm in this run (--ar-passes 0).

## Checks

- hook-strict equals strict on 576 of 576 calls.
- Outputs that differ between passes: 0 of 1152 (arm, prompt, turn).
- Agreement with the cap-2048 full-set outputs (first min(len) tokens; exact = same length too):
  - strict/gsm8k: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - strict/math500: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - strict/humaneval: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - strict/mbpp: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - delta-4/gsm8k: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - delta-4/math500: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - delta-4/humaneval: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - delta-4/mbpp: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - judge-A_v/gsm8k: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - judge-A_v/math500: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - judge-A_v/humaneval: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - judge-A_v/mbpp: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - judge-B_v/gsm8k: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - judge-B_v/math500: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - judge-B_v/humaneval: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - judge-B_v/mbpp: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - omega-rank/gsm8k: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - omega-rank/math500: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - omega-rank/humaneval: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - omega-rank/mbpp: 96 of 96 agree, 96 exact (0 calls without a full-set line)
- MT-Bench turn 2 (strict, pass 0): the input equals the cap-512 reference on 21 of 21 prompts whose reference turn 1 stopped before its cap.
- Pass-to-pass throughput (tok/s per pass): strict [323.3, 322.4, 322.9] (spread 0.29 %); hook-strict [321.2, 321.1, 321.4] (spread 0.08 %); delta-4 [351.0, 349.7, 350.5] (spread 0.37 %); judge-A_v [359.6, 358.5, 359.1] (spread 0.32 %); judge-B_v [348.5, 347.8, 348.0] (spread 0.20 %); omega-rank [353.4, 352.9, 352.6] (spread 0.22 %). delta-4 / strict per pass: [1.0854, 1.0847, 1.0853]. Median per-prompt CV of strict time: 0.25 %.
- Contamination: 0 calls in 0 prompts. Watcher: 414 samples, 0 failed readings, largest gap 12.1 s; nvidia-smi listed this process in 412 of 412 samples after the model load. Starts: 1 (1 with the exclusive gate).

## Limits

- The hook runs as admission.py implements it (a full-vocabulary log_softmax on 16 positions, two host syncs and per-admission records in each round). A faster hook can change the result.
- The run uses batch size 1, greedy decoding, the Transformers backend with sdpa attention, one GPU type and one host. Other backends (SGLang, vLLM) and batch sizes can give other ratios.
- The watcher calls nvidia-smi every few seconds. This adds a small load in all arms. The arm order rotation spreads it and any slow drift equally over the arms.
- Other users share the host CPUs. The gate and the watcher check the load average, but a short load peak between two samples can go unseen.
- 32 prompts per set give wide per-set intervals. The pooled interval is the main result.
- delta-4 changes the output (admissions). Its throughput uses its own output tokens; the wall-time ratio shows the effect of the length change.
