# vd-v1 D4 speed: delta-4-k1-m2-ledger against strict DFlash (FINAL)

Generated: 2026-10-28 19:08:30 UTC (2026-10-29 00:38:30 IST).

Status: **FINAL**. The run is complete. No timed call is contaminated.

## How to read

- One unit is one prompt. For MT-Bench, one unit is both turns together.
- For each prompt and arm, the time is the median over the passes.
- Throughput ratio = (sum of tokens / sum of time) of one arm, divided by the same for the other arm. A value above 1 means that the first arm makes tokens faster.
- The interval is a 95 % paired bootstrap interval over prompts, stratified by set (10,000 resamples, seed 0).
- `strict` is the official DFlash decoder. `hook-strict` is the hook decoder with admission off; it must give the same tokens as `strict`. `delta-4` is the hook decoder with delta-4-k1-m2-ledger. `ar` is the target alone (block size 1).
- All times come from this run only. Every start of the run passed the exclusive gate.

## Run

- GPU: NVIDIA GeForce RTX 3090. Host: friday.
- Timed calls: 2026-10-28 17:01:04 UTC (2026-10-28 22:31:04 IST) to 2026-10-28 19:06:58 UTC (2026-10-29 00:36:58 IST) (2.10 h).
- Calls: 1920 of 1920 scheduled. Complete prompts: 160 of 160.
- Settings: 3 passes, ar in 1 pass(es), cap 2048 new tokens, warm-up 2048 tokens on 3 prompts outside the timed set.
- GPU state during the timed calls (627 watcher samples): SM clock 1890 / 1935 / 1950 MHz (min / median / max), temperature max 69 C, host load max 1.70.

## Primary result

delta-4 / strict throughput ratio: **x1.098 [1.065, 1.134]** over 160 prompts.

| Comparison | All sets | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|---|
| Throughput delta-4 / strict (primary) | x1.098 [1.065, 1.134] | x1.071 [1.016, 1.139] | x1.158 [1.105, 1.214] | x1.109 [1.066, 1.160] | x1.142 [1.095, 1.188] | x1.060 [1.020, 1.099] |
| Throughput hook-strict / strict (hook overhead) | x0.997 [0.996, 0.998] | x0.995 [0.991, 0.998] | x0.999 [0.996, 1.002] | x0.997 [0.995, 0.999] | x0.996 [0.993, 0.998] | x0.997 [0.996, 0.997] |
| Throughput delta-4 / hook-strict (same implementation) | x1.101 [1.069, 1.138] | x1.076 [1.023, 1.144] | x1.159 [1.107, 1.213] | x1.112 [1.070, 1.164] | x1.147 [1.098, 1.195] | x1.063 [1.023, 1.102] |
| Wall time delta-4 / strict (includes length change) | x0.933 [0.885, 0.987] | x1.047 [0.851, 1.348] | x0.902 [0.760, 1.078] | x0.875 [0.803, 0.943] | x0.855 [0.788, 0.928] | x0.957 [0.915, 1.009] |
| Output tokens delta-4 / strict | x1.024 [0.961, 1.099] | x1.121 [0.953, 1.376] | x1.044 [0.885, 1.253] | x0.970 [0.881, 1.045] | x0.976 [0.918, 1.046] | x1.014 [0.973, 1.063] |

## Arms

| Arm | Prompts | Turns | Tokens | Seconds | Tokens/s | Rounds | Tokens/round | Committed/round | ms/round | Mean TTFT ms | Official decode tok/s | Admissions/100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar | 160 | 192 | 92905 | 2354.3 | 39.5 | 92717 | 1.002 | 1.000 | 25.39 | 39.2 | 39.7 |  |
| strict | 160 | 192 | 92213 | 590.3 | 156.2 | 17662 | 5.221 | 5.231 | 33.42 | 39.7 | 148.9 |  |
| hook-strict | 160 | 192 | 92213 | 592.2 | 155.7 | 17662 | 5.221 | 5.231 | 33.53 | 39.7 | 148.3 | 0.00 |
| delta-4 | 160 | 192 | 94430 | 550.6 | 171.5 | 16408 | 5.755 | 5.766 | 33.56 | 40.3 | 163.7 | 2.33 |

Tokens/round = output tokens / verifier rounds. Committed/round = mean acceptance length (the last round can go past the cap or the stop token).

## Gain from tokens per round: prediction and measurement

- Tokens per round predict x1.102 (time per round the same). Committed tokens per round: x1.102. Rounds: x0.929.
- The run measures x1.098. Measured / predicted = 0.996.
- Time per round, delta-4 / strict: x1.004. hook-strict / strict: x1.003.

## Speedup against ar

Official decode speedup = mean ar TPOT / mean arm TPOT over turns (the official formula; TPOT has no prefill). Full wall-time speedup = sum of ar time / sum of arm time. MT-Bench turn 2 of ar reads the strict answer of turn 1 (as in the official loop).

| Arm | Set | Official decode speedup (mean TPOT) | Full wall-time speedup | Throughput speedup |
|---|---|---|---|---|
| strict | all | x3.749 | x3.988 | x3.958 |
| strict | gsm8k | x4.723 | x4.532 | x4.573 |
| strict | math500 | x6.020 | x6.205 | x6.057 |
| strict | humaneval | x5.039 | x5.336 | x5.010 |
| strict | mbpp | x4.235 | x4.272 | x4.128 |
| strict | mt-bench | x2.534 | x2.447 | x2.561 |
| delta-4 | all | x4.124 | x4.276 | x4.346 |
| delta-4 | gsm8k | x5.253 | x4.331 | x4.896 |
| delta-4 | math500 | x6.955 | x6.883 | x7.014 |
| delta-4 | humaneval | x5.647 | x6.102 | x5.554 |
| delta-4 | mbpp | x4.814 | x4.999 | x4.713 |
| delta-4 | mt-bench | x2.712 | x2.556 | x2.714 |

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
- Pass-to-pass throughput (tok/s per pass): strict [156.5, 156.2, 156.0] (spread 0.32 %); hook-strict [156.1, 155.8, 155.4] (spread 0.48 %); delta-4 [171.8, 171.6, 171.2] (spread 0.34 %). delta-4 / strict per pass: [1.0978, 1.0979, 1.0976]. Median per-prompt CV of strict time: 0.46 %.
- Contamination: 0 calls in 0 prompts. Watcher: 637 samples, 0 failed readings, largest gap 12.1 s; nvidia-smi listed this process in 635 of 635 samples after the model load. Starts: 1 (1 with the exclusive gate).

## Limits

- The hook runs as admission.py implements it (a full-vocabulary log_softmax on 16 positions, two host syncs and per-admission records in each round). A faster hook can change the result.
- The run uses batch size 1, greedy decoding, the Transformers backend with sdpa attention, one GPU type and one host. Other backends (SGLang, vLLM) and batch sizes can give other ratios.
- The watcher calls nvidia-smi every few seconds. This adds a small load in all arms. The arm order rotation spreads it and any slow drift equally over the arms.
- Other users share the host CPUs. The gate and the watcher check the load average, but a short load peak between two samples can go unseen.
- 32 prompts per set give wide per-set intervals. The pooled interval is the main result.
- delta-4 changes the output (admissions). Its throughput uses its own output tokens; the wall-time ratio shows the effect of the length change.
