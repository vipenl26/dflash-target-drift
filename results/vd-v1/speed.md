# vd-v1 D4 speed: delta-4-k1-m2-ledger against strict DFlash (FINAL)

Generated: 2026-10-27 15:20:54 UTC (2026-10-27 20:50:54 IST).

Status: **FINAL**. The run is complete. No timed call is contaminated.

## How to read

- One unit is one prompt. For MT-Bench, one unit is both turns together.
- For each prompt and arm, the time is the median over the passes.
- Throughput ratio = (sum of tokens / sum of time) of one arm, divided by the same for the other arm. A value above 1 means that the first arm makes tokens faster.
- The interval is a 95 % paired bootstrap interval over prompts, stratified by set (10,000 resamples, seed 0).
- `strict` is the official DFlash decoder. `hook-strict` is the hook decoder with admission off; it must give the same tokens as `strict`. `delta-4` is the hook decoder with delta-4-k1-m2-ledger. `ar` is the target alone (block size 1).
- All times come from this run only. Every start of the run passed the exclusive gate.

## Run

- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition. Host: prajna.iiit.ac.in.
- Timed calls: 2026-10-27 14:21:04 UTC (2026-10-27 19:51:04 IST) to 2026-10-27 15:19:46 UTC (2026-10-27 20:49:46 IST) (0.98 h).
- Calls: 1920 of 1920 scheduled. Complete prompts: 160 of 160.
- Settings: 3 passes, ar in 1 pass(es), cap 2048 new tokens, warm-up 2048 tokens on 3 prompts outside the timed set.
- GPU state during the timed calls (292 watcher samples): SM clock 2407 / 2422 / 2422 MHz (min / median / max), temperature max 49 C, host load max 6.82.

## Primary result

delta-4 / strict throughput ratio: **x1.085 [1.059, 1.113]** over 160 prompts.

| Comparison | All sets | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|---|
| Throughput delta-4 / strict (primary) | x1.085 [1.059, 1.113] | x1.116 [1.078, 1.160] | x1.115 [1.076, 1.158] | x1.141 [1.090, 1.200] | x1.139 [1.094, 1.185] | x1.058 [1.012, 1.100] |
| Throughput hook-strict / strict (hook overhead) | x0.995 [0.994, 0.995] | x0.995 [0.994, 0.996] | x0.995 [0.994, 0.995] | x0.995 [0.994, 0.996] | x0.995 [0.995, 0.996] | x0.995 [0.994, 0.995] |
| Throughput delta-4 / hook-strict (same implementation) | x1.091 [1.065, 1.119] | x1.122 [1.083, 1.166] | x1.121 [1.082, 1.164] | x1.146 [1.096, 1.206] | x1.145 [1.099, 1.191] | x1.063 [1.018, 1.105] |
| Wall time delta-4 / strict (includes length change) | x0.897 [0.853, 0.941] | x1.016 [0.846, 1.254] | x0.861 [0.783, 0.927] | x0.766 [0.611, 0.913] | x0.854 [0.796, 0.917] | x0.937 [0.881, 0.990] |
| Output tokens delta-4 / strict | x0.974 [0.918, 1.029] | x1.134 [0.962, 1.395] | x0.960 [0.882, 1.037] | x0.873 [0.695, 1.033] | x0.973 [0.922, 1.026] | x0.991 [0.916, 1.061] |

## Arms

| Arm | Prompts | Turns | Tokens | Seconds | Tokens/s | Rounds | Tokens/round | Committed/round | ms/round | Mean TTFT ms | Official decode tok/s | Admissions/100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar | 160 | 192 | 92829 | 993.1 | 93.5 | 92644 | 1.002 | 1.000 | 10.72 | 13.8 | 93.5 |  |
| strict | 160 | 192 | 94244 | 289.9 | 325.1 | 17972 | 5.244 | 5.255 | 16.13 | 14.1 | 314.2 |  |
| hook-strict | 160 | 192 | 94244 | 291.4 | 323.4 | 17972 | 5.244 | 5.255 | 16.22 | 14.1 | 312.6 | 0.00 |
| delta-4 | 160 | 192 | 91791 | 260.2 | 352.8 | 15989 | 5.741 | 5.755 | 16.27 | 14.0 | 345.9 | 2.33 |

Tokens/round = output tokens / verifier rounds. Committed/round = mean acceptance length (the last round can go past the cap or the stop token).

## Gain from tokens per round: prediction and measurement

- Tokens per round predict x1.095 (time per round the same). Committed tokens per round: x1.095. Rounds: x0.890.
- The run measures x1.085. Measured / predicted = 0.991.
- Time per round, delta-4 / strict: x1.009. hook-strict / strict: x1.005.

## Speedup against ar

Official decode speedup = mean ar TPOT / mean arm TPOT over turns (the official formula; TPOT has no prefill). Full wall-time speedup = sum of ar time / sum of arm time. MT-Bench turn 2 of ar reads the strict answer of turn 1 (as in the official loop).

| Arm | Set | Official decode speedup (mean TPOT) | Full wall-time speedup | Throughput speedup |
|---|---|---|---|---|
| strict | all | x3.360 | x3.426 | x3.478 |
| strict | gsm8k | x4.344 | x4.052 | x4.186 |
| strict | math500 | x5.362 | x5.269 | x5.227 |
| strict | humaneval | x4.565 | x4.123 | x4.556 |
| strict | mbpp | x3.896 | x3.864 | x3.784 |
| strict | mt-bench | x2.232 | x2.145 | x2.149 |
| delta-4 | all | x3.699 | x3.817 | x3.775 |
| delta-4 | gsm8k | x4.910 | x3.987 | x4.670 |
| delta-4 | math500 | x6.037 | x6.117 | x5.828 |
| delta-4 | humaneval | x5.227 | x5.385 | x5.197 |
| delta-4 | mbpp | x4.414 | x4.524 | x4.311 |
| delta-4 | mt-bench | x2.387 | x2.288 | x2.273 |

## Checks

- hook-strict equals strict on 576 of 576 calls.
- Outputs that differ between passes: 0 of 768 (arm, prompt, turn).
- Agreement with the cap-2048 full-set outputs (first min(len) tokens; exact = same length too):
  - strict/gsm8k: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - strict/math500: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - strict/humaneval: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - strict/mbpp: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - delta-4/gsm8k: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - delta-4/math500: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - delta-4/humaneval: 96 of 96 agree, 96 exact (0 calls without a full-set line)
  - delta-4/mbpp: 96 of 96 agree, 96 exact (0 calls without a full-set line)
- MT-Bench turn 2 (strict, pass 0): the input equals the cap-512 reference on 21 of 21 prompts whose reference turn 1 stopped before its cap.
- Pass-to-pass throughput (tok/s per pass): strict [325.1, 324.6, 324.7] (spread 0.17 %); hook-strict [323.4, 322.9, 322.8] (spread 0.16 %); delta-4 [352.8, 352.1, 352.0] (spread 0.22 %). delta-4 / strict per pass: [1.085, 1.0848, 1.0841]. Median per-prompt CV of strict time: 0.25 %.
- Contamination: 0 calls in 0 prompts. Watcher: 298 samples, 0 failed readings, largest gap 12.0 s; nvidia-smi listed this process in 296 of 296 samples after the model load. Starts: 1 (1 with the exclusive gate).

## Limits

- The hook runs as admission.py implements it (a full-vocabulary log_softmax on 16 positions, two host syncs and per-admission records in each round). A faster hook can change the result.
- The run uses batch size 1, greedy decoding, the Transformers backend with sdpa attention, one GPU type and one host. Other backends (SGLang, vLLM) and batch sizes can give other ratios.
- The watcher calls nvidia-smi every few seconds. This adds a small load in all arms. The arm order rotation spreads it and any slow drift equally over the arms.
- Other users share the host CPUs. The gate and the watcher check the load average, but a short load peak between two samples can go unseen.
- 32 prompts per set give wide per-set intervals. The pooled interval is the main result.
- delta-4 changes the output (admissions). Its throughput uses its own output tokens; the wall-time ratio shows the effect of the length change.
