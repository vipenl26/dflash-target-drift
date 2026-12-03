# DSpark drafter with a relaxed rule on the RTX 3090, against AUF + delta-4

Generated 2026-11-30 04:56:43 IST.

The official DSpark drafter (verify block 8) with a relaxed accept rule at decode time, base target Qwen3-4B: is dspark-g4 (gap-4 rule sweep-g4-p30) or dspark-d4 (delta-4 rule) faster than the best stack auf-delta4 (AUF drafter + delta-4; x1.163 speed against DFlash strict, -0.22 points), with accuracy not more than 1.0 point below DFlash strict?

Full sets: complete. Speed run: `dspark-relax-3090-speed` FINAL. Accuracy: graded.

## Verdict (pre-registered decision rule)

Rule (written in the README before the run): PASS for an arm when all three hold: (a) speed against auf-delta4 (same process): the lower end of the 95 % throughput interval is above x1.00 AND the wall-time ratio is below x1.00; (b) accuracy against DFlash strict (paired, full sets): the change is -1.0 points or more AND the lower end of its 95 % interval is -2.0 points or more; (c) no set is below -3.0 points against DFlash strict. Else FAIL, with the reason. NO VERDICT when a number is missing and no part has failed.

- **dspark-g4: FAIL**.
  - (a) speed against auf-delta4: throughput x1.063 [0.991, 1.135], wall time x0.928 -> NOT met.
  - (b) accuracy against strict: +0.09 points [-1.03, +1.25] (2240 prompts) -> met.
  - (c) per set against strict: gsm8k -0.23, math500 +0.00, humaneval +0.00, mbpp +1.95 -> met.
  - Reason: (a) speed against auf-delta4: throughput x1.063 [0.991, 1.135] (lower end must be above x1.00), wall time x0.928 (must be below x1.00).
- **dspark-d4: FAIL**.
  - (a) speed against auf-delta4: throughput x0.914 [0.869, 0.959], wall time x1.095 -> NOT met.
  - (b) accuracy against strict: +0.00 points [-1.07, +1.12] (2240 prompts) -> met.
  - (c) per set against strict: gsm8k -0.68, math500 +1.20, humaneval -1.22, mbpp +1.95 -> met.
  - Reason: (a) speed against auf-delta4: throughput x0.914 [0.869, 0.959] (lower end must be above x1.00), wall time x1.095 (must be below x1.00).

- Reference (not a verdict): the bar auf-delta4 against strict: -0.22 points [-1.38, +0.94]; per set gsm8k -0.45, math500 +1.00, humaneval -4.88, mbpp +1.56; the bar itself does NOT meet (c): humaneval -4.88.

## Headline pairs (number first)

### dspark-g4 / auf-delta4 (the main question: DSpark + gap-4 rule against the best stack)

- **Speed: throughput x1.063** [0.991, 1.135], p = 0.086; **wall time x0.928** [0.858, 1.012]; tokens per round x1.081 [1.005, 1.156] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy +0.31 points** [-0.85, +1.43]: 85.27 % against 84.96 %, 2240 paired prompts; 89 pass only with dspark-g4, 82 only with auf-delta4; McNemar p = 0.646.
- **Tokens per round x0.888** [0.879, 0.897], p < 0.0002: 7.352 against 8.277 accepted tokens per verifier round (2240 paired prompts). Clear acceptance down (worse).
- **Verifier rounds x1.136** [1.116, 1.156], p < 0.0002 = answer length x1.009 x acceptance x1.126. Output length x1.009 [0.993, 1.025], p = 0.274.
- Length-matched prompts (both completed, length within 10 %, 1157 prompts): tokens per round x0.897 [0.887, 0.907], rounds x1.111 [1.098, 1.125].
- Identical outputs: 1 of 2240 prompts.
- Loops (32-gram rule) and cap hits: dspark-g4 17 loops, 60 cap hits; auf-delta4 12 loops, 59 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: dspark-g4 4.83 %, auf-delta4 2.27 %.

### dspark-d4 / auf-delta4 (the main question: DSpark + delta-4 rule against the best stack)

- **Speed: throughput x0.914** [0.869, 0.959], p = 0.0002; **wall time x1.095** [1.035, 1.161]; tokens per round x0.927 [0.880, 0.973] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy +0.22 points** [-0.85, +1.34]: 85.18 % against 84.96 %, 2240 paired prompts; 80 pass only with dspark-d4, 75 only with auf-delta4; McNemar p = 0.748.
- **Tokens per round x0.829** [0.822, 0.836], p < 0.0002: 6.862 against 8.277 accepted tokens per verifier round (2240 paired prompts). Clear acceptance down (worse).
- **Verifier rounds x1.220** [1.199, 1.241], p < 0.0002 = answer length x1.011 x acceptance x1.206. Output length x1.011 [0.995, 1.028], p = 0.179.
- Length-matched prompts (both completed, length within 10 %, 1210 prompts): tokens per round x0.837 [0.829, 0.846], rounds x1.189 [1.177, 1.201].
- Identical outputs: 2 of 2240 prompts.
- Loops (32-gram rule) and cap hits: dspark-d4 13 loops, 60 cap hits; auf-delta4 12 loops, 59 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: dspark-d4 2.16 %, auf-delta4 2.27 %.

### dspark-g4 / strict (against the lossless DFlash baseline)

- **Speed: throughput x1.236** [1.152, 1.320], p < 0.0002; **wall time x0.792** [0.733, 0.860]; tokens per round x1.264 [1.177, 1.351] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy +0.09 points** [-1.03, +1.25]: 85.27 % against 85.18 %, 2240 paired prompts; 83 pass only with dspark-g4, 81 only with strict; McNemar p = 0.938.
- **Tokens per round x1.085** [1.075, 1.096], p < 0.0002: 7.352 against 6.773 accepted tokens per verifier round (2240 paired prompts). Clear acceptance up.
- **Verifier rounds x0.917** [0.900, 0.933], p < 0.0002 = answer length x0.995 x acceptance x0.921. Output length x0.995 [0.979, 1.012], p = 0.584.
- Length-matched prompts (both completed, length within 10 %, 1233 prompts): tokens per round x1.100 [1.088, 1.112], rounds x0.906 [0.895, 0.916].
- Identical outputs: 5 of 2240 prompts.
- Loops (32-gram rule) and cap hits: dspark-g4 17 loops, 60 cap hits; strict 11 loops, 67 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: dspark-g4 4.83 %, strict 0.00 %.

### dspark-d4 / strict (against the lossless DFlash baseline)

- **Speed: throughput x1.063** [1.012, 1.115], p = 0.0134; **wall time x0.935** [0.883, 0.994]; tokens per round x1.084 [1.031, 1.137] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy +0.00 points** [-1.07, +1.12]: 85.18 % against 85.18 %, 2240 paired prompts; 78 pass only with dspark-d4, 78 only with strict; McNemar p = 1.
- **Tokens per round x1.013** [1.004, 1.022], p = 0.0028: 6.862 against 6.773 accepted tokens per verifier round (2240 paired prompts). Clear acceptance up.
- **Verifier rounds x0.984** [0.967, 1.001], p = 0.0604 = answer length x0.997 x acceptance x0.987. Output length x0.997 [0.982, 1.013], p = 0.75.
- Length-matched prompts (both completed, length within 10 %, 1308 prompts): tokens per round x1.048 [1.038, 1.058], rounds x0.948 [0.938, 0.957].
- Identical outputs: 10 of 2240 prompts.
- Loops (32-gram rule) and cap hits: dspark-d4 13 loops, 60 cap hits; strict 11 loops, 67 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: dspark-d4 2.16 %, strict 0.00 %.

### auf-delta4 / strict (the bar: must give about x1.163 speed and -0.22 points again)

- **Speed: throughput x1.163** [1.126, 1.200], p < 0.0002; **wall time x0.853** [0.818, 0.891]; tokens per round x1.170 [1.133, 1.207] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy -0.22 points** [-1.38, +0.94]: 84.96 % against 85.18 %, 2240 paired prompts; 83 pass only with auf-delta4, 88 only with strict; McNemar p = 0.76.
- **Tokens per round x1.222** [1.213, 1.232], p < 0.0002: 8.277 against 6.773 accepted tokens per verifier round (2240 paired prompts). Clear acceptance up.
- **Verifier rounds x0.807** [0.794, 0.819], p < 0.0002 = answer length x0.986 x acceptance x0.818. Output length x0.986 [0.971, 1.002], p = 0.096.
- Length-matched prompts (both completed, length within 10 %, 1264 prompts): tokens per round x1.231 [1.223, 1.239], rounds x0.809 [0.803, 0.815].
- Identical outputs: 3 of 2240 prompts.
- Loops (32-gram rule) and cap hits: auf-delta4 12 loops, 59 cap hits; strict 11 loops, 67 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: auf-delta4 2.27 %, strict 0.00 %.

### dspark-g4 / dspark-base-strict (rule effect: same DSpark drafter, other rule)

- **Speed: throughput x1.273** [1.233, 1.314], p < 0.0002; **wall time x0.755** [0.709, 0.805]; tokens per round x1.283 [1.242, 1.325] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy -0.40 points** [-1.52, +0.76]: 85.27 % against 85.67 %, 2240 paired prompts; 80 pass only with dspark-g4, 89 only with dspark-base-strict; McNemar p = 0.538.
- **Tokens per round x1.188** [1.182, 1.193], p < 0.0002: 7.352 against 6.190 accepted tokens per verifier round (2240 paired prompts). Clear acceptance up.
- **Verifier rounds x0.842** [0.828, 0.856], p < 0.0002 = answer length x1.000 x acceptance x0.842. Output length x1.000 [0.983, 1.017], p = 0.999.
- Length-matched prompts (both completed, length within 10 %, 1224 prompts): tokens per round x1.162 [1.155, 1.168], rounds x0.856 [0.850, 0.861].
- Identical outputs: 4 of 2240 prompts.
- Loops (32-gram rule) and cap hits: dspark-g4 17 loops, 60 cap hits; dspark-base-strict 11 loops, 57 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: dspark-g4 4.83 %, dspark-base-strict 0.00 %.

### dspark-d4 / dspark-base-strict (rule effect: same DSpark drafter, other rule)

- **Speed: throughput x1.095** [1.076, 1.112], p < 0.0002; **wall time x0.891** [0.854, 0.926]; tokens per round x1.100 [1.081, 1.117] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy -0.49 points** [-1.61, +0.62]: 85.18 % against 85.67 %, 2240 paired prompts; 76 pass only with dspark-d4, 87 only with dspark-base-strict; McNemar p = 0.434.
- **Tokens per round x1.109** [1.104, 1.113], p < 0.0002: 6.862 against 6.190 accepted tokens per verifier round (2240 paired prompts). Clear acceptance up.
- **Verifier rounds x0.904** [0.890, 0.918], p < 0.0002 = answer length x1.002 x acceptance x0.902. Output length x1.002 [0.987, 1.017], p = 0.769.
- Length-matched prompts (both completed, length within 10 %, 1316 prompts): tokens per round x1.100 [1.096, 1.105], rounds x0.905 [0.900, 0.910].
- Identical outputs: 10 of 2240 prompts.
- Loops (32-gram rule) and cap hits: dspark-d4 13 loops, 60 cap hits; dspark-base-strict 11 loops, 57 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: dspark-d4 2.16 %, dspark-base-strict 0.00 %.

### dspark-d4 / delta-4-k1-m2-ledger (drafter effect: same delta-4 rule, DSpark against DFlash)

- **Speed: throughput x0.970** [0.918, 1.020], p = 0.24; **wall time x1.001** [0.934, 1.073]; tokens per round x0.984 [0.931, 1.035] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy +0.85 points** [-0.27, +2.01]: 85.18 % against 84.33 %, 2240 paired prompts; 95 pass only with dspark-d4, 76 only with delta-4-k1-m2-ledger; McNemar p = 0.168.
- **Tokens per round x0.895** [0.887, 0.904], p < 0.0002: 6.862 against 7.665 accepted tokens per verifier round (2240 paired prompts). Clear acceptance down (worse).
- **Verifier rounds x1.135** [1.115, 1.156], p < 0.0002 = answer length x1.016 x acceptance x1.117. Output length x1.017 [1.000, 1.033], p = 0.0466.
- Length-matched prompts (both completed, length within 10 %, 1207 prompts): tokens per round x0.917 [0.908, 0.926], rounds x1.090 [1.079, 1.101].
- Identical outputs: 3 of 2240 prompts.
- Loops (32-gram rule) and cap hits: dspark-d4 13 loops, 60 cap hits; delta-4-k1-m2-ledger 10 loops, 60 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: dspark-d4 2.16 %, delta-4-k1-m2-ledger 2.22 %.

### dspark-g4 / dspark-d4 (gap-4 rule against delta-4 rule, same DSpark drafter)

- **Speed: throughput x1.162** [1.131, 1.195], p < 0.0002; **wall time x0.847** [0.796, 0.900]; tokens per round x1.166 [1.134, 1.199] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy +0.09 points** [-0.94, +1.16]: 85.27 % against 85.18 %, 2240 paired prompts; 71 pass only with dspark-g4, 69 only with dspark-d4; McNemar p = 0.933.
- **Tokens per round x1.071** [1.067, 1.076], p < 0.0002: 7.352 against 6.862 accepted tokens per verifier round (2240 paired prompts). Clear acceptance up.
- **Verifier rounds x0.931** [0.916, 0.947], p < 0.0002 = answer length x0.998 x acceptance x0.933. Output length x0.998 [0.981, 1.014], p = 0.806.
- Length-matched prompts (both completed, length within 10 %, 1398 prompts): tokens per round x1.051 [1.047, 1.056], rounds x0.949 [0.944, 0.954].
- Identical outputs: 130 of 2240 prompts.
- Loops (32-gram rule) and cap hits: dspark-g4 17 loops, 60 cap hits; dspark-d4 13 loops, 60 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: dspark-g4 4.83 %, dspark-d4 2.16 %.

## Per arm (full sets, cap 2048)

| Arm | Drafter | Rule | Run started | Set | Prompts | Accuracy | Tokens per round | Mean rounds | Mean output tokens | Cap hits | Loops | Drafter-only share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| strict | DFlash | strict | 2026-10-28 20:30 IST | gsm8k | 1319 | 92.04 % (1214/1319) | 6.246 | 48.6 | 302.5 | 2 | 2 | 0.00 % |
| strict | DFlash | strict | 2026-10-28 20:30 IST | math500 | 500 | 78.80 % (394/500) | 7.778 | 101.9 | 790.8 | 62 | 6 | 0.00 % |
| strict | DFlash | strict | 2026-10-28 20:30 IST | humaneval | 164 | 85.37 % (140/164) | 6.438 | 68.4 | 439.2 | 0 | 0 | 0.00 % |
| strict | DFlash | strict | 2026-10-28 20:30 IST | mbpp | 257 | 62.26 % (160/257) | 5.853 | 57.6 | 336.4 | 3 | 3 | 0.00 % |
| strict | DFlash | strict | 2026-10-28 20:30 IST | pooled | 2240 | 85.18 % (1908/2240) | 6.773 | 63.0 | 425.4 | 67 | 11 | 0.00 % |
| delta-4-k1-m2-ledger | DFlash | delta-4-k1-m2-ledger | 2026-10-28 20:30 IST | gsm8k | 1319 | 91.05 % (1201/1319) | 6.999 | 42.7 | 297.9 | 1 | 1 | 2.35 % |
| delta-4-k1-m2-ledger | DFlash | delta-4-k1-m2-ledger | 2026-10-28 20:30 IST | math500 | 500 | 78.80 % (394/500) | 8.908 | 88.4 | 786.0 | 58 | 8 | 2.04 % |
| delta-4-k1-m2-ledger | DFlash | delta-4-k1-m2-ledger | 2026-10-28 20:30 IST | humaneval | 164 | 82.32 % (135/164) | 7.392 | 56.8 | 419.0 | 0 | 0 | 2.19 % |
| delta-4-k1-m2-ledger | DFlash | delta-4-k1-m2-ledger | 2026-10-28 20:30 IST | mbpp | 257 | 61.87 % (159/257) | 6.469 | 48.3 | 311.6 | 1 | 1 | 2.49 % |
| delta-4-k1-m2-ledger | DFlash | delta-4-k1-m2-ledger | 2026-10-28 20:30 IST | pooled | 2240 | 84.33 % (1889/2240) | 7.665 | 54.6 | 417.3 | 60 | 10 | 2.22 % |
| auf-delta4 | AUF | delta-4-k1-m2-ledger | 2026-11-13 20:11 IST | gsm8k | 1319 | 91.58 % (1208/1319) | 7.877 | 38.1 | 299.8 | 1 | 1 | 2.33 % |
| auf-delta4 | AUF | delta-4-k1-m2-ledger | 2026-11-13 20:11 IST | math500 | 500 | 79.80 % (399/500) | 9.284 | 84.9 | 786.8 | 57 | 10 | 2.14 % |
| auf-delta4 | AUF | delta-4-k1-m2-ledger | 2026-11-13 20:11 IST | humaneval | 164 | 80.49 % (132/164) | 7.779 | 55.6 | 431.4 | 1 | 1 | 2.25 % |
| auf-delta4 | AUF | delta-4-k1-m2-ledger | 2026-11-13 20:11 IST | mbpp | 257 | 63.81 % (164/257) | 6.763 | 46.4 | 312.7 | 0 | 0 | 2.61 % |
| auf-delta4 | AUF | delta-4-k1-m2-ledger | 2026-11-13 20:11 IST | pooled | 2240 | 84.96 % (1903/2240) | 8.277 | 50.8 | 419.6 | 59 | 12 | 2.27 % |
| dspark-base-strict | DSpark | strict | 2026-11-28 15:50 IST | gsm8k | 1319 | 92.04 % (1214/1319) | 6.396 | 47.2 | 301.6 | 1 | 0 | 0.00 % |
| dspark-base-strict | DSpark | strict | 2026-11-28 15:50 IST | math500 | 500 | 80.80 % (404/500) | 6.271 | 124.5 | 779.9 | 52 | 7 | 0.00 % |
| dspark-base-strict | DSpark | strict | 2026-11-28 15:50 IST | humaneval | 164 | 86.59 % (142/164) | 5.727 | 76.9 | 439.6 | 1 | 1 | 0.00 % |
| dspark-base-strict | DSpark | strict | 2026-11-28 15:50 IST | mbpp | 257 | 61.87 % (159/257) | 5.452 | 63.4 | 344.9 | 3 | 3 | 0.00 % |
| dspark-base-strict | DSpark | strict | 2026-11-28 15:50 IST | pooled | 2240 | 85.67 % (1919/2240) | 6.190 | 68.5 | 423.4 | 57 | 11 | 0.00 % |
| dspark-g4 | DSpark | sweep-g4-p30 | 2026-11-29 23:26 IST | gsm8k | 1319 | 91.81 % (1211/1319) | 7.472 | 40.5 | 301.8 | 2 | 2 | 4.27 % |
| dspark-g4 | DSpark | sweep-g4-p30 | 2026-11-29 23:26 IST | math500 | 500 | 78.80 % (394/500) | 7.477 | 105.7 | 789.4 | 55 | 12 | 5.07 % |
| dspark-g4 | DSpark | sweep-g4-p30 | 2026-11-29 23:26 IST | humaneval | 164 | 85.37 % (140/164) | 7.003 | 60.4 | 422.3 | 0 | 0 | 5.40 % |
| dspark-g4 | DSpark | sweep-g4-p30 | 2026-11-29 23:26 IST | mbpp | 257 | 64.20 % (165/257) | 6.622 | 50.9 | 336.5 | 3 | 3 | 5.84 % |
| dspark-g4 | DSpark | sweep-g4-p30 | 2026-11-29 23:26 IST | pooled | 2240 | 85.27 % (1910/2240) | 7.352 | 57.7 | 423.4 | 60 | 17 | 4.83 % |
| dspark-d4 | DSpark | delta-4-k1-m2-ledger | 2026-11-29 23:26 IST | gsm8k | 1319 | 91.36 % (1205/1319) | 7.040 | 43.0 | 302.4 | 1 | 0 | 2.11 % |
| dspark-d4 | DSpark | delta-4-k1-m2-ledger | 2026-11-29 23:26 IST | math500 | 500 | 80.00 % (400/500) | 6.969 | 113.9 | 792.8 | 56 | 10 | 2.07 % |
| dspark-d4 | DSpark | delta-4-k1-m2-ledger | 2026-11-29 23:26 IST | humaneval | 164 | 84.15 % (138/164) | 6.419 | 65.2 | 417.4 | 0 | 0 | 2.42 % |
| dspark-d4 | DSpark | delta-4-k1-m2-ledger | 2026-11-29 23:26 IST | mbpp | 257 | 64.20 % (165/257) | 6.061 | 55.8 | 337.5 | 3 | 3 | 2.57 % |
| dspark-d4 | DSpark | delta-4-k1-m2-ledger | 2026-11-29 23:26 IST | pooled | 2240 | 85.18 % (1908/2240) | 6.862 | 61.9 | 424.3 | 60 | 13 | 2.16 % |

## Per set (full sets)

### dspark-g4 / auf-delta4

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | +0.23 [-1.06, +1.52] | 0.822 | x0.948 [0.938, 0.959] | < 0.0002 | x1.061 [1.041, 1.082] | x1.007 [0.989, 1.025] | 0/1319 |
| math500 | 500 | -1.00 [-3.80, +1.80] | 0.576 | x0.805 [0.790, 0.822] | < 0.0002 | x1.245 [1.200, 1.290] | x1.003 [0.973, 1.033] | 1/500 |
| humaneval | 164 | +4.88 [+0.00, +9.76] | 0.0768 | x0.900 [0.872, 0.928] | < 0.0002 | x1.087 [1.032, 1.140] | x0.979 [0.920, 1.027] | 0/164 |
| mbpp | 257 | +0.39 [-3.50, +4.28] | 1 | x0.979 [0.953, 1.006] | 0.13 | x1.099 [1.033, 1.176] | x1.076 [1.004, 1.163] | 0/257 |
| pooled | 2240 | +0.31 [-0.85, +1.43] | 0.646 | x0.888 [0.879, 0.897] | < 0.0002 | x1.136 [1.116, 1.156] | x1.009 [0.993, 1.025] | 1/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x0.888 [0.879, 0.897], rounds x1.136; both_completed 2162 prompts, tokens per round x0.905 [0.896, 0.913], rounds x1.113; similar_length 1157 prompts, tokens per round x0.897 [0.887, 0.907], rounds x1.111; identical_outputs 1 prompts, tokens per round x0.680 [0.680, 0.680], rounds x1.462.

### dspark-d4 / auf-delta4

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | -0.23 [-1.44, +0.99] | 0.807 | x0.894 [0.885, 0.902] | < 0.0002 | x1.129 [1.108, 1.149] | x1.009 [0.993, 1.024] | 0/1319 |
| math500 | 500 | +0.20 [-2.60, +3.00] | 1 | x0.751 [0.738, 0.764] | < 0.0002 | x1.342 [1.298, 1.386] | x1.008 [0.977, 1.039] | 2/500 |
| humaneval | 164 | +3.66 [-1.83, +9.15] | 0.263 | x0.825 [0.800, 0.849] | < 0.0002 | x1.173 [1.112, 1.233] | x0.968 [0.911, 1.014] | 0/164 |
| mbpp | 257 | +0.39 [-2.72, +3.50] | 1 | x0.896 [0.873, 0.920] | < 0.0002 | x1.204 [1.131, 1.289] | x1.079 [1.001, 1.171] | 0/257 |
| pooled | 2240 | +0.22 [-0.85, +1.34] | 0.748 | x0.829 [0.822, 0.836] | < 0.0002 | x1.220 [1.199, 1.241] | x1.011 [0.995, 1.028] | 2/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x0.829 [0.822, 0.836], rounds x1.220; both_completed 2159 prompts, tokens per round x0.846 [0.839, 0.853], rounds x1.190; similar_length 1210 prompts, tokens per round x0.837 [0.829, 0.846], rounds x1.189; identical_outputs 2 prompts, tokens per round x0.727 [0.680, 0.759], rounds x1.371.

### dspark-g4 / strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | -0.23 [-1.59, +1.06] | 0.822 | x1.196 [1.184, 1.208] | < 0.0002 | x0.834 [0.818, 0.850] | x0.998 [0.979, 1.017] | 3/1319 |
| math500 | 500 | +0.00 [-3.00, +3.00] | 1 | x0.961 [0.943, 0.979] | < 0.0002 | x1.038 [1.003, 1.074] | x0.998 [0.970, 1.028] | 2/500 |
| humaneval | 164 | +0.00 [-4.27, +4.27] | 1 | x1.088 [1.057, 1.120] | < 0.0002 | x0.884 [0.835, 0.934] | x0.961 [0.914, 1.007] | 0/164 |
| mbpp | 257 | +1.95 [-1.17, +5.06] | 0.332 | x1.132 [1.087, 1.173] | < 0.0002 | x0.883 [0.825, 0.945] | x1.000 [0.915, 1.092] | 0/257 |
| pooled | 2240 | +0.09 [-1.03, +1.25] | 0.938 | x1.085 [1.075, 1.096] | < 0.0002 | x0.917 [0.900, 0.933] | x0.995 [0.979, 1.012] | 5/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x1.085 [1.075, 1.096], rounds x0.917; both_completed 2153 prompts, tokens per round x1.112 [1.102, 1.122], rounds x0.903; similar_length 1233 prompts, tokens per round x1.100 [1.088, 1.112], rounds x0.906; identical_outputs 5 prompts, tokens per round x0.883 [0.812, 0.981], rounds x1.133.

### dspark-d4 / strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | -0.68 [-1.90, +0.53] | 0.328 | x1.127 [1.117, 1.137] | < 0.0002 | x0.886 [0.870, 0.903] | x1.000 [0.981, 1.018] | 7/1319 |
| math500 | 500 | +1.20 [-1.60, +4.00] | 0.488 | x0.896 [0.882, 0.910] | < 0.0002 | x1.118 [1.083, 1.156] | x1.003 [0.975, 1.032] | 3/500 |
| humaneval | 164 | -1.22 [-6.10, +3.66] | 0.804 | x0.997 [0.974, 1.020] | 0.774 | x0.953 [0.905, 1.004] | x0.950 [0.907, 0.992] | 0/164 |
| mbpp | 257 | +1.95 [-1.56, +5.45] | 0.383 | x1.036 [1.004, 1.067] | 0.0286 | x0.968 [0.910, 1.030] | x1.003 [0.932, 1.080] | 0/257 |
| pooled | 2240 | +0.00 [-1.07, +1.12] | 1 | x1.013 [1.004, 1.022] | 0.0028 | x0.984 [0.967, 1.001] | x0.997 [0.982, 1.013] | 10/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x1.013 [1.004, 1.022], rounds x0.984; both_completed 2154 prompts, tokens per round x1.041 [1.032, 1.049], rounds x0.959; similar_length 1308 prompts, tokens per round x1.048 [1.038, 1.058], rounds x0.948; identical_outputs 10 prompts, tokens per round x0.909 [0.847, 0.980], rounds x1.099.

### auf-delta4 / strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | -0.45 [-1.74, +0.83] | 0.556 | x1.261 [1.248, 1.273] | < 0.0002 | x0.785 [0.772, 0.799] | x0.991 [0.974, 1.008] | 0/1319 |
| math500 | 500 | +1.00 [-2.00, +4.00] | 0.59 | x1.194 [1.176, 1.211] | < 0.0002 | x0.833 [0.807, 0.861] | x0.995 [0.965, 1.027] | 1/500 |
| humaneval | 164 | -4.88 [-10.37, +0.61] | 0.115 | x1.208 [1.172, 1.248] | < 0.0002 | x0.813 [0.767, 0.863] | x0.982 [0.927, 1.049] | 0/164 |
| mbpp | 257 | +1.56 [-2.33, +5.06] | 0.541 | x1.156 [1.121, 1.185] | < 0.0002 | x0.804 [0.766, 0.840] | x0.929 [0.875, 0.980] | 2/257 |
| pooled | 2240 | -0.22 [-1.38, +0.94] | 0.76 | x1.222 [1.213, 1.232] | < 0.0002 | x0.807 [0.794, 0.819] | x0.986 [0.971, 1.002] | 3/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x1.222 [1.213, 1.232], rounds x0.807; both_completed 2157 prompts, tokens per round x1.228 [1.220, 1.236], rounds x0.808; similar_length 1264 prompts, tokens per round x1.231 [1.223, 1.239], rounds x0.809; identical_outputs 3 prompts, tokens per round x1.077 [1.054, 1.098], rounds x0.929.

### dspark-g4 / dspark-base-strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | -0.23 [-1.52, +1.06] | 0.82 | x1.168 [1.162, 1.175] | < 0.0002 | x0.857 [0.842, 0.872] | x1.001 [0.985, 1.018] | 2/1319 |
| math500 | 500 | -2.00 [-5.00, +1.00] | 0.245 | x1.192 [1.182, 1.203] | < 0.0002 | x0.849 [0.823, 0.876] | x1.012 [0.982, 1.042] | 2/500 |
| humaneval | 164 | -1.22 [-5.49, +3.05] | 0.791 | x1.223 [1.202, 1.243] | < 0.0002 | x0.785 [0.740, 0.829] | x0.961 [0.900, 1.015] | 0/164 |
| mbpp | 257 | +2.33 [-0.78, +5.84] | 0.238 | x1.215 [1.186, 1.244] | < 0.0002 | x0.803 [0.748, 0.862] | x0.976 [0.894, 1.064] | 0/257 |
| pooled | 2240 | -0.40 [-1.52, +0.76] | 0.538 | x1.188 [1.182, 1.193] | < 0.0002 | x0.842 [0.828, 0.856] | x1.000 [0.983, 1.017] | 4/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x1.188 [1.182, 1.193], rounds x0.842; both_completed 2157 prompts, tokens per round x1.180 [1.175, 1.186], rounds x0.849; similar_length 1224 prompts, tokens per round x1.162 [1.155, 1.168], rounds x0.856; identical_outputs 4 prompts, tokens per round x1.000 [1.000, 1.000], rounds x1.000.

### dspark-d4 / dspark-base-strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | -0.68 [-1.90, +0.53] | 0.336 | x1.101 [1.096, 1.106] | < 0.0002 | x0.911 [0.895, 0.927] | x1.003 [0.987, 1.018] | 7/1319 |
| math500 | 500 | -0.80 [-3.60, +2.00] | 0.678 | x1.111 [1.103, 1.119] | < 0.0002 | x0.915 [0.890, 0.941] | x1.017 [0.991, 1.044] | 3/500 |
| humaneval | 164 | -2.44 [-7.93, +3.05] | 0.503 | x1.121 [1.101, 1.139] | < 0.0002 | x0.847 [0.799, 0.894] | x0.950 [0.891, 1.002] | 0/164 |
| mbpp | 257 | +2.33 [-1.17, +5.84] | 0.286 | x1.112 [1.087, 1.137] | < 0.0002 | x0.880 [0.832, 0.934] | x0.979 [0.911, 1.053] | 0/257 |
| pooled | 2240 | -0.49 [-1.61, +0.62] | 0.434 | x1.109 [1.104, 1.113] | < 0.0002 | x0.904 [0.890, 0.918] | x1.002 [0.987, 1.017] | 10/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x1.109 [1.104, 1.113], rounds x0.904; both_completed 2163 prompts, tokens per round x1.106 [1.102, 1.110], rounds x0.903; similar_length 1316 prompts, tokens per round x1.100 [1.096, 1.105], rounds x0.905; identical_outputs 10 prompts, tokens per round x1.000 [1.000, 1.000], rounds x1.000.

### dspark-d4 / delta-4-k1-m2-ledger

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | +0.30 [-0.91, +1.52] | 0.716 | x1.006 [0.996, 1.016] | 0.249 | x1.008 [0.987, 1.028] | x1.015 [1.000, 1.029] | 1/1319 |
| math500 | 500 | +1.20 [-1.80, +4.20] | 0.519 | x0.782 [0.769, 0.796] | < 0.0002 | x1.289 [1.244, 1.334] | x1.009 [0.978, 1.041] | 1/500 |
| humaneval | 164 | +1.83 [-3.66, +7.32] | 0.678 | x0.868 [0.848, 0.889] | < 0.0002 | x1.147 [1.100, 1.195] | x0.996 [0.967, 1.026] | 0/164 |
| mbpp | 257 | +2.33 [-1.17, +5.84] | 0.263 | x0.937 [0.906, 0.966] | < 0.0002 | x1.156 [1.085, 1.236] | x1.083 [0.998, 1.177] | 1/257 |
| pooled | 2240 | +0.85 [-0.27, +2.01] | 0.168 | x0.895 [0.887, 0.904] | < 0.0002 | x1.135 [1.115, 1.156] | x1.017 [1.000, 1.033] | 3/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x0.895 [0.887, 0.904], rounds x1.135; both_completed 2161 prompts, tokens per round x0.922 [0.914, 0.929], rounds x1.106; similar_length 1207 prompts, tokens per round x0.917 [0.908, 0.926], rounds x1.090; identical_outputs 3 prompts, tokens per round x0.877 [0.877, 0.877], rounds x1.143.

### dspark-g4 / dspark-d4

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | +0.45 [-0.76, +1.67] | 0.539 | x1.061 [1.056, 1.067] | < 0.0002 | x0.940 [0.923, 0.958] | x0.998 [0.981, 1.015] | 93/1319 |
| math500 | 500 | -1.20 [-4.00, +1.40] | 0.461 | x1.073 [1.066, 1.080] | < 0.0002 | x0.928 [0.898, 0.957] | x0.996 [0.965, 1.026] | 21/500 |
| humaneval | 164 | +1.22 [-2.44, +4.88] | 0.754 | x1.091 [1.076, 1.107] | < 0.0002 | x0.927 [0.893, 0.962] | x1.012 [0.976, 1.048] | 1/164 |
| mbpp | 257 | +0.00 [-3.11, +3.11] | 1 | x1.093 [1.071, 1.115] | < 0.0002 | x0.912 [0.854, 0.974] | x0.997 [0.922, 1.077] | 15/257 |
| pooled | 2240 | +0.09 [-0.94, +1.16] | 0.933 | x1.071 [1.067, 1.076] | < 0.0002 | x0.931 [0.916, 0.947] | x0.998 [0.981, 1.014] | 130/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x1.071 [1.067, 1.076], rounds x0.931; both_completed 2159 prompts, tokens per round x1.068 [1.064, 1.072], rounds x0.940; similar_length 1398 prompts, tokens per round x1.051 [1.047, 1.056], rounds x0.949; identical_outputs 130 prompts, tokens per round x1.000 [1.000, 1.000], rounds x1.000.

### dspark-base-strict / strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | +0.00 [-0.68, +0.76] | 1 | x1.024 [1.015, 1.032] | < 0.0002 | x0.973 [0.961, 0.985] | x0.997 [0.984, 1.008] | 690/1319 |
| math500 | 500 | +2.00 [+0.00, +4.00] | 0.0872 | x0.806 [0.795, 0.818] | < 0.0002 | x1.222 [1.194, 1.252] | x0.986 [0.967, 1.008] | 129/500 |
| humaneval | 164 | +1.22 [-1.83, +4.27] | 0.688 | x0.890 [0.869, 0.912] | < 0.0002 | x1.125 [1.073, 1.186] | x1.001 [0.955, 1.061] | 60/164 |
| mbpp | 257 | -0.39 [-1.56, +0.78] | 1 | x0.931 [0.907, 0.957] | < 0.0002 | x1.100 [1.053, 1.154] | x1.025 [0.973, 1.090] | 96/257 |
| pooled | 2240 | +0.49 [-0.18, +1.16] | 0.2 | x0.914 [0.906, 0.922] | < 0.0002 | x1.088 [1.075, 1.102] | x0.995 [0.983, 1.008] | 975/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x0.914 [0.906, 0.922], rounds x1.088; both_completed 2159 prompts, tokens per round x0.941 [0.934, 0.947], rounds x1.059; similar_length 1942 prompts, tokens per round x0.946 [0.939, 0.953], rounds x1.054; identical_outputs 975 prompts, tokens per round x0.959 [0.948, 0.970], rounds x1.042.

### delta-4-k1-m2-ledger / strict

| Set | Prompts | Accuracy change (points) [95 % CI] | McNemar p | Tokens per round [95 % CI] | p | Rounds [95 % CI] | Length [95 % CI] | Identical |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 1319 | -0.99 [-2.27, +0.30] | 0.165 | x1.120 [1.109, 1.131] | < 0.0002 | x0.879 [0.863, 0.896] | x0.985 [0.968, 1.002] | 2/1319 |
| math500 | 500 | +0.00 [-3.00, +3.00] | 1 | x1.145 [1.129, 1.161] | < 0.0002 | x0.868 [0.839, 0.898] | x0.994 [0.963, 1.026] | 2/500 |
| humaneval | 164 | -3.05 [-7.93, +1.83] | 0.332 | x1.148 [1.122, 1.175] | < 0.0002 | x0.831 [0.791, 0.869] | x0.954 [0.918, 0.989] | 0/164 |
| mbpp | 257 | -0.39 [-3.89, +3.11] | 1 | x1.105 [1.062, 1.151] | < 0.0002 | x0.838 [0.796, 0.881] | x0.926 [0.856, 1.003] | 3/257 |
| pooled | 2240 | -0.85 [-1.96, +0.31] | 0.166 | x1.132 [1.123, 1.141] | < 0.0002 | x0.867 [0.852, 0.881] | x0.981 [0.964, 0.997] | 7/2240 |

Subsets (pooled): all 2240 prompts, tokens per round x1.132 [1.123, 1.141], rounds x0.867; both_completed 2154 prompts, tokens per round x1.129 [1.122, 1.136], rounds x0.869; similar_length 1268 prompts, tokens per round x1.128 [1.121, 1.136], rounds x0.880; identical_outputs 7 prompts, tokens per round x1.000 [1.000, 1.000], rounds x1.000.

## Speed (official 5 sets x 32 prompts, one process, exclusive GPU window, median over passes per prompt)

- `dspark-relax-3090-speed`: status FINAL; 2026-11-30 02:08:18 IST to 2026-11-30 04:56:14 IST (2.80 h); 3456/3456 calls; passes 3; clean prompts 160/160; contaminated calls 0; GPU NVIDIA GeForce RTX 3090.
- Speed arms and their full-set labels: strict = strict, delta-4 = delta-4-k1-m2-ledger, auf-delta4 = auf-delta4, dspark-base = dspark-base-strict, dspark-g4 = dspark-g4, dspark-d4 = dspark-d4.

| Pair (speed names) | Prompts | Throughput [95 % CI] | p | Wall time [95 % CI] | Length | Tokens per round [95 % CI] |
|---|---|---|---|---|---|---|
| dspark-g4 / auf-delta4 | 160 | x1.063 [0.991, 1.135] | 0.086 | x0.928 [0.858, 1.012] | x0.987 | x1.081 [1.005, 1.156] |
| dspark-d4 / auf-delta4 | 160 | x0.914 [0.869, 0.959] | 0.0002 | x1.095 [1.035, 1.161] | x1.002 | x0.927 [0.880, 0.973] |
| dspark-g4 / strict | 160 | x1.236 [1.152, 1.320] | < 0.0002 | x0.792 [0.733, 0.860] | x0.979 | x1.264 [1.177, 1.351] |
| dspark-d4 / strict | 160 | x1.063 [1.012, 1.115] | 0.0134 | x0.935 [0.883, 0.994] | x0.994 | x1.084 [1.031, 1.137] |
| auf-delta4 / strict | 160 | x1.163 [1.126, 1.200] | < 0.0002 | x0.853 [0.818, 0.891] | x0.993 | x1.170 [1.133, 1.207] |
| dspark-g4 / dspark-base | 160 | x1.273 [1.233, 1.314] | < 0.0002 | x0.755 [0.709, 0.805] | x0.961 | x1.283 [1.242, 1.325] |
| dspark-d4 / dspark-base | 160 | x1.095 [1.076, 1.112] | < 0.0002 | x0.891 [0.854, 0.926] | x0.976 | x1.100 [1.081, 1.117] |
| dspark-d4 / delta-4 | 160 | x0.970 [0.918, 1.020] | 0.24 | x1.001 [0.934, 1.073] | x0.971 | x0.984 [0.931, 1.035] |
| dspark-g4 / dspark-d4 | 160 | x1.162 [1.131, 1.195] | < 0.0002 | x0.847 [0.796, 0.900] | x0.985 | x1.166 [1.134, 1.199] |
| dspark-base / strict | 160 | x0.971 [0.927, 1.015] | 0.197 | x1.049 [0.993, 1.117] | x1.019 | x0.985 [0.940, 1.031] |
| delta-4 / strict | 160 | x1.097 [1.064, 1.133] | < 0.0002 | x0.934 [0.886, 0.988] | x1.024 | x1.102 [1.069, 1.138] |

Throughput per set:

| Pair | gsm8k | math500 | humaneval | mbpp | mt-bench |
|---|---|---|---|---|---|
| dspark-g4 / auf-delta4 | x0.968 [0.919, 1.022] | x0.797 [0.737, 0.869] | x0.860 [0.786, 0.942] | x0.988 [0.937, 1.040] | x1.387 [1.242, 1.515] |
| dspark-d4 / auf-delta4 | x0.919 [0.878, 0.962] | x0.725 [0.678, 0.781] | x0.802 [0.735, 0.869] | x0.889 [0.844, 0.934] | x1.061 [0.979, 1.139] |
| dspark-g4 / strict | x1.211 [1.160, 1.259] | x0.925 [0.852, 1.001] | x1.039 [0.977, 1.103] | x1.164 [1.114, 1.211] | x1.601 [1.408, 1.764] |
| dspark-d4 / strict | x1.150 [1.108, 1.189] | x0.840 [0.791, 0.894] | x0.970 [0.925, 1.018] | x1.047 [1.017, 1.079] | x1.225 [1.108, 1.321] |
| auf-delta4 / strict | x1.251 [1.211, 1.294] | x1.160 [1.095, 1.223] | x1.209 [1.114, 1.322] | x1.179 [1.125, 1.235] | x1.154 [1.103, 1.204] |
| dspark-g4 / dspark-base | x1.170 [1.130, 1.213] | x1.186 [1.154, 1.215] | x1.191 [1.134, 1.251] | x1.236 [1.200, 1.274] | x1.454 [1.365, 1.528] |
| dspark-d4 / dspark-base | x1.111 [1.078, 1.148] | x1.078 [1.059, 1.097] | x1.112 [1.055, 1.165] | x1.112 [1.087, 1.140] | x1.113 [1.077, 1.145] |
| dspark-d4 / delta-4 | x1.071 [0.992, 1.143] | x0.727 [0.689, 0.772] | x0.876 [0.828, 0.925] | x0.915 [0.873, 0.961] | x1.158 [1.057, 1.244] |
| dspark-g4 / dspark-d4 | x1.054 [1.028, 1.079] | x1.100 [1.070, 1.128] | x1.071 [1.043, 1.101] | x1.112 [1.078, 1.143] | x1.307 [1.243, 1.362] |
| dspark-base / strict | x1.035 [1.000, 1.069] | x0.780 [0.732, 0.829] | x0.872 [0.821, 0.932] | x0.942 [0.912, 0.971] | x1.101 [1.009, 1.177] |
| delta-4 / strict | x1.073 [1.019, 1.142] | x1.156 [1.105, 1.210] | x1.107 [1.063, 1.162] | x1.145 [1.097, 1.192] | x1.057 [1.017, 1.096] |

| Arm | Tokens per second | Tokens per round (committed / rounds) | ms per round | Admissions per 100 tokens (pass 0) |
|---|---|---|---|---|
| strict | 152.8 | 5.231 | 34.2 | - |
| delta-4 | 167.6 | 5.766 | 34.3 | 2.33 |
| auf-delta4 | 177.8 | 6.121 | 34.4 | 2.40 |
| dspark-base | 148.4 | 5.155 | 34.7 | - |
| dspark-g4 | 189.0 | 6.614 | 34.9 | 7.23 |
| dspark-d4 | 162.5 | 5.671 | 34.8 | 2.43 |

Determinism: speed outputs (first turns, cap 2048) against the full-set outputs of the same prompt (exact / found):
- strict 384/384; delta-4 384/384; auf-delta4 384/384; dspark-base 384/384; dspark-g4 384/384; dspark-d4 384/384.
- Per set: strict/gsm8k 96/96; strict/math500 96/96; strict/humaneval 96/96; strict/mbpp 96/96; delta-4/gsm8k 96/96; delta-4/math500 96/96; delta-4/humaneval 96/96; delta-4/mbpp 96/96; auf-delta4/gsm8k 96/96; auf-delta4/math500 96/96; auf-delta4/humaneval 96/96; auf-delta4/mbpp 96/96; dspark-base/gsm8k 96/96; dspark-base/math500 96/96; dspark-base/humaneval 96/96; dspark-base/mbpp 96/96; dspark-g4/gsm8k 96/96; dspark-g4/math500 96/96; dspark-g4/humaneval 96/96; dspark-g4/mbpp 96/96; dspark-d4/gsm8k 96/96; dspark-d4/math500 96/96; dspark-d4/humaneval 96/96; dspark-d4/mbpp 96/96.

## Notes

- BF16 near-ties: DSpark and DFlash verify different block widths (8 against 16), thus the BF16 rounding differs and greedy outputs can go another way at a near-tie of the two best target tokens. Here dspark-base-strict and DFlash strict give identical outputs on 975 of 2240 prompts, although both are the greedy output of the same target. Thus accuracy pairs across drafters are paired by prompt, not by token; a small accuracy difference between drafters can come from these near-ties alone (dspark-base-strict against strict shows the size).

### dspark-base-strict / strict (DSpark strict against DFlash strict, both lossless)

- **Speed: throughput x0.971** [0.927, 1.015], p = 0.197; **wall time x1.049** [0.993, 1.117]; tokens per round x0.985 [0.940, 1.031] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy +0.49 points** [-0.18, +1.16]: 85.67 % against 85.18 %, 2240 paired prompts; 36 pass only with dspark-base-strict, 25 only with strict; McNemar p = 0.2.
- **Tokens per round x0.914** [0.906, 0.922], p < 0.0002: 6.190 against 6.773 accepted tokens per verifier round (2240 paired prompts). Clear acceptance down (worse).
- **Verifier rounds x1.088** [1.075, 1.102], p < 0.0002 = answer length x0.995 x acceptance x1.094. Output length x0.995 [0.983, 1.008], p = 0.438.
- Length-matched prompts (both completed, length within 10 %, 1942 prompts): tokens per round x0.946 [0.939, 0.953], rounds x1.054 [1.046, 1.061].
- Identical outputs: 975 of 2240 prompts.
- Loops (32-gram rule) and cap hits: dspark-base-strict 11 loops, 57 cap hits; strict 11 loops, 67 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: dspark-base-strict 0.00 %, strict 0.00 %.

### delta-4-k1-m2-ledger / strict (DFlash delta-4 against DFlash strict, the 28 Oct result)

- **Speed: throughput x1.097** [1.064, 1.133], p < 0.0002; **wall time x0.934** [0.886, 0.988]; tokens per round x1.102 [1.069, 1.138] (same process `dspark-relax-3090-speed`, 160 clean prompts, 3 passes, status FINAL).
- **Accuracy -0.85 points** [-1.96, +0.31]: 84.33 % against 85.18 %, 2240 paired prompts; 75 pass only with delta-4-k1-m2-ledger, 94 only with strict; McNemar p = 0.166.
- **Tokens per round x1.132** [1.123, 1.141], p < 0.0002: 7.665 against 6.773 accepted tokens per verifier round (2240 paired prompts). Clear acceptance up.
- **Verifier rounds x0.867** [0.852, 0.881], p < 0.0002 = answer length x0.981 x acceptance x0.884. Output length x0.981 [0.964, 0.997], p = 0.022.
- Length-matched prompts (both completed, length within 10 %, 1268 prompts): tokens per round x1.128 [1.121, 1.136], rounds x0.880 [0.874, 0.887].
- Identical outputs: 7 of 2240 prompts.
- Loops (32-gram rule) and cap hits: delta-4-k1-m2-ledger 10 loops, 60 cap hits; strict 11 loops, 67 cap hits (of 2240 and 2240 prompts).
- Drafter-only tokens (admitted mismatches) per output token: delta-4-k1-m2-ledger 2.22 %, strict 0.00 %.

## Checks

- Smoke (2 prompts per set): dspark-g4 (sweep-g4-p30): 8 prompts, 2786 output tokens, 140 admissions = 5.03 % of the output tokens; ledger: 0 records above the limit (largest use 0.19 of the allowed count); dspark-d4 (delta-4-k1-m2-ledger): 8 prompts, 2998 output tokens, 75 admissions = 2.50 % of the output tokens; ledger: 0 records above the limit (largest use 1.00 of the allowed count).
- Grader: 2026-11-30 04:56 IST; grader errors 0; missing 0.

## How to read

- Throughput = output tokens per second, ratio of sums over the clean prompts (median over passes per prompt). Wall time = summed decode seconds (below x1 = less time). A shorter answer lowers the wall time without a higher throughput; the rule needs both.
- Tokens per round = committed tokens / verifier rounds (the current token + accepted drafts; at most 8 with DSpark, 16 with DFlash and AUF). Rounds ratio = answer length x acceptance (1 / tokens-per-round ratio).
- Intervals: 95 % paired bootstrap (10,000 resamples, seed 0), stratified by set. p (ratios): two-sided bootstrap p from the same resamples. Accuracy p: exact McNemar.
- Drafter-only share = admitted draft tokens that are not the target argmax, per output token.
- Loops: last 512 output tokens with a distinct 32-gram ratio below 0.5 (dflash_free_budget.is_loop). Cap hits: outputs without a stop token at 2048 tokens.
- The DSpark strict speed arm uses the plain DSpark loop (no hook); the full sets use the hook for all arms (the strict hook gives the same outputs).

## Inputs

- grades_json: `/home/vipen/Documents/viplol/target-drift/results/dspark-relax-3090/dspark-relax-fullset-correctness.json`
- speed_dir: `/home/vipen/Documents/viplol/target-drift/results/dspark-relax-3090-speed`
- smoke_dir: `/home/vipen/Documents/viplol/target-drift/results/dspark-relax-3090-fullset-smoke`
- strict: DFlash, strict, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset` (started 2026-10-28 20:30 IST)
- delta-4-k1-m2-ledger: DFlash, delta-4-k1-m2-ledger, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset` (started 2026-10-28 20:30 IST)
- auf-delta4: AUF, delta-4-k1-m2-ledger, `/home/vipen/Documents/viplol/target-drift/results/stack-3090-fullset` (started 2026-11-13 20:11 IST)
- dspark-base-strict: DSpark, strict, `/home/vipen/Documents/viplol/target-drift/results/dspark-g4-3090-fullset` (started 2026-11-28 15:50 IST)
- dspark-g4: DSpark, sweep-g4-p30, `/home/vipen/Documents/viplol/target-drift/results/dspark-relax-3090-fullset` (started 2026-11-29 23:26 IST)
- dspark-d4: DSpark, delta-4-k1-m2-ledger, `/home/vipen/Documents/viplol/target-drift/results/dspark-relax-3090-fullset` (started 2026-11-29 23:26 IST)
