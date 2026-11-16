# vd-v1 D4 speed: delta-4-k1-m2-ledger against strict DFlash (FINAL)

Generated: 2026-10-27 15:20:55 UTC (2026-10-27 20:50:55 IST).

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
- Timed calls: 2026-10-27 14:17:45 UTC (2026-10-27 19:47:45 IST) to 2026-10-27 14:19:39 UTC (2026-10-27 19:49:39 IST) (0.03 h).
- Calls: 48 of 48 scheduled. Complete prompts: 10 of 10.
- Settings: 1 passes, ar in 1 pass(es), cap 2048 new tokens, warm-up 2048 tokens on 3 prompts outside the timed set.
- GPU state during the timed calls (10 watcher samples): SM clock 2332 / 2422 / 2422 MHz (min / median / max), temperature max 44 C, host load max 4.06.

## Primary result

delta-4 / strict throughput ratio: **x1.132 [1.083, 1.235]** over 10 prompts.

| Comparison | All sets | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|---|
| Throughput delta-4 / strict (primary) | x1.132 [1.083, 1.235] | x1.251 [1.075, 1.423] | x1.184 [1.149, 1.186] | x1.263 [1.243, 1.293] | x1.341 [1.157, 1.500] | x1.014 [0.940, 1.019] |
| Throughput hook-strict / strict (hook overhead) | x0.993 [0.992, 0.994] | x0.997 [0.994, 0.999] | x0.993 [0.992, 0.994] | x0.995 [0.993, 0.997] | x0.999 [0.999, 1.000] | x0.989 [0.963, 0.991] |
| Throughput delta-4 / hook-strict (same implementation) | x1.140 [1.091, 1.243] | x1.255 [1.082, 1.424] | x1.191 [1.159, 1.192] | x1.270 [1.252, 1.297] | x1.342 [1.157, 1.501] | x1.026 [0.975, 1.029] |
| Wall time delta-4 / strict (includes length change) | x0.773 [0.647, 0.870] | x0.730 [0.663, 0.816] | x0.697 [0.598, 0.944] | x0.655 [0.617, 0.705] | x0.767 [0.759, 0.773] | x0.917 [0.904, 0.918] |
| Output tokens delta-4 / strict | x0.875 [0.766, 1.000] | x0.914 [0.878, 0.944] | x0.825 [0.709, 1.084] | x0.827 [0.768, 0.912] | x1.028 [0.878, 1.159] | x0.930 [0.849, 0.935] |

## Arms

| Arm | Prompts | Turns | Tokens | Seconds | Tokens/s | Rounds | Tokens/round | Committed/round | ms/round | Mean TTFT ms | Official decode tok/s | Admissions/100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar | 10 | 12 | 6470 | 69.9 | 92.5 | 6459 | 1.002 | 1.000 | 10.83 | 14.2 | 92.6 |  |
| strict | 10 | 12 | 6421 | 16.1 | 400.1 | 977 | 6.572 | 6.583 | 16.43 | 14.6 | 381.0 |  |
| hook-strict | 10 | 12 | 6421 | 16.2 | 397.2 | 977 | 6.572 | 6.583 | 16.55 | 15.2 | 378.6 | 0.00 |
| delta-4 | 10 | 12 | 5616 | 12.4 | 452.8 | 756 | 7.429 | 7.446 | 16.41 | 14.8 | 437.7 | 2.26 |

Tokens/round = output tokens / verifier rounds. Committed/round = mean acceptance length (the last round can go past the cap or the stop token).

## Gain from tokens per round: prediction and measurement

- Tokens per round predict x1.130 (time per round the same). Committed tokens per round: x1.131. Rounds: x0.774.
- The run measures x1.132. Measured / predicted = 1.001.
- Time per round, delta-4 / strict: x0.999. hook-strict / strict: x1.007.

## Speedup against ar

Official decode speedup = mean ar TPOT / mean arm TPOT over turns (the official formula; TPOT has no prefill). Full wall-time speedup = sum of ar time / sum of arm time. MT-Bench turn 2 of ar reads the strict answer of turn 1 (as in the official loop).

| Arm | Set | Official decode speedup (mean TPOT) | Full wall-time speedup | Throughput speedup |
|---|---|---|---|---|
| strict | all | x4.113 | x4.357 | x4.324 |
| strict | gsm8k | x4.648 | x4.538 | x4.528 |
| strict | math500 | x5.507 | x5.364 | x5.364 |
| strict | humaneval | x3.839 | x3.810 | x3.806 |
| strict | mbpp | x3.868 | x4.696 | x3.780 |
| strict | mt-bench | x3.678 | x3.351 | x3.479 |
| delta-4 | all | x4.725 | x5.638 | x4.894 |
| delta-4 | gsm8k | x5.785 | x6.214 | x5.666 |
| delta-4 | math500 | x6.443 | x7.695 | x6.350 |
| delta-4 | humaneval | x4.909 | x5.820 | x4.808 |
| delta-4 | mbpp | x5.113 | x6.124 | x5.069 |
| delta-4 | mt-bench | x3.676 | x3.655 | x3.528 |

## Checks

- hook-strict equals strict on 12 of 12 calls.
- Outputs that differ between passes: 0 of 48 (arm, prompt, turn).
- Agreement with the cap-2048 full-set outputs (first min(len) tokens; exact = same length too):
  - strict/gsm8k: 2 of 2 agree, 2 exact (0 calls without a full-set line)
  - strict/math500: 2 of 2 agree, 2 exact (0 calls without a full-set line)
  - strict/humaneval: 2 of 2 agree, 2 exact (0 calls without a full-set line)
  - strict/mbpp: 2 of 2 agree, 2 exact (0 calls without a full-set line)
  - delta-4/gsm8k: 2 of 2 agree, 2 exact (0 calls without a full-set line)
  - delta-4/math500: 2 of 2 agree, 2 exact (0 calls without a full-set line)
  - delta-4/humaneval: 2 of 2 agree, 2 exact (0 calls without a full-set line)
  - delta-4/mbpp: 2 of 2 agree, 2 exact (0 calls without a full-set line)
- MT-Bench turn 2 (strict, pass 0): the input equals the cap-512 reference on 1 of 1 prompts whose reference turn 1 stopped before its cap.
- Pass-to-pass throughput (tok/s per pass): strict [400.1] (spread 0.00 %); hook-strict [397.2] (spread 0.00 %); delta-4 [452.8] (spread 0.00 %). delta-4 / strict per pass: [1.1319].
- Contamination: 0 calls in 0 prompts. Watcher: 16 samples, 0 failed readings, largest gap 12.0 s; nvidia-smi listed this process in 14 of 14 samples after the model load. Starts: 1 (1 with the exclusive gate).

## Limits

- The hook runs as admission.py implements it (a full-vocabulary log_softmax on 16 positions, two host syncs and per-admission records in each round). A faster hook can change the result.
- The run uses batch size 1, greedy decoding, the Transformers backend with sdpa attention, one GPU type and one host. Other backends (SGLang, vLLM) and batch sizes can give other ratios.
- The watcher calls nvidia-smi every few seconds. This adds a small load in all arms. The arm order rotation spreads it and any slow drift equally over the arms.
- Other users share the host CPUs. The gate and the watcher check the load average, but a short load peak between two samples can go unseen.
- 32 prompts per set give wide per-set intervals. The pooled interval is the main result.
- delta-4 changes the output (admissions). Its throughput uses its own output tokens; the wall-time ratio shows the effect of the length change.
