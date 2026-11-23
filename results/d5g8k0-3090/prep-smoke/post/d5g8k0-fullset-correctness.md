# vd-v1 full-set correctness: do the admission rules keep answers correct?

Generated 2026-11-19 20:33 UTC / 2026-11-20 02:03 IST by `scripts/vd_v1_fullset_grade.py`.

- Run directory: `/home/vipen/Documents/viplol/target-drift/results/d5g8k0-3090/prep-smoke/fullset`. Strict arm: `strict`. Rule arms: `d5g8k0-strict`.
- Arms in the manifest: -. max_new_tokens (cap): unknown (no manifest value).
- Arms from a second run directory, `/home/vipen/Documents/viplol/target-drift/results/vd-v1-3090-fullset`: `strict`. The two manifests agree on the decoding settings, the models, the vendored decoder and the dataset revisions; other differences: a manifest is missing (--allow-partial).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Sets: gsm8k (1319), math500 (500), humaneval (164), mbpp (257).
- Graded outputs: 2248 (2248 unique gradings; identical outputs for the same prompt are graded once). Grader errors: 0.
- Math: last `\boxed{}` answer (`scripts/answer_grading.py`); no answer = fail. Code: `scripts/code_grading.py` in the bwrap sandbox.
- Timing (`seconds`) is not reported here: speed results come only from exclusive GPU windows.

## How to read

Each rule arm is compared with the strict arm on the same prompts (paired). diff = rule - strict in points. A pass/fail change on one prompt is a discordant prompt; the McNemar test uses only these. Pooled over up to 8 paired prompts, with the largest discordance rate seen here (0.0%), the approximate minimum difference detectable with 80% power at alpha 0.05 is 2.8 x sqrt(0.000/8) = 0.0 points (section 3 gives it per rule). A confidence interval that includes 0 does not show that a rule is safe. Only the lower bound limits the possible loss; section 4 compares it with margins of 1, 2 and 3 points. An output that reaches no stop token within the cap is cut. A cut output passes only if a correct answer (or working code) appears before the cut, so long outputs can fail for length alone. The "both completed" tables remove cut outputs, but the selection then depends on the outputs of both arms. Efficiency ratios above 1 for tokens per round, and below 1 for rounds, favour the rule; the length ratio shows if the rule changes the output length, which also changes the rounds. Section 6 checks that the full-set run reproduces the earlier 32-prompt outputs; a mismatch points to non-determinism or a changed setup, not to a grading error.

## 1. Coverage

Cells: prompts present / set size, then completed outputs (a stop token within the cap of unknown (no manifest value) tokens) in brackets.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1319/1319 [1317] | 500/500 [438] | 164/164 [164] | 257/257 [254] | 2240/2240 [2173] |
| d5g8k0-strict | 2/1319 [2] | 2/500 [2] | 2/164 [2] | 2/257 [2] | 8/2240 [8] |

Input lines per arm and set: lines read, broken lines (dropped), duplicate lines (the last one kept; "differ" = the dropped copy had other output ids), records whose `completed` flag differs from the stop-token check, records whose efficiency fields disagree with their acceptance lengths.

| arm | set | shard files | lines | broken | duplicates (differ) | completed flag differs | metrics mismatch |
|---|---|---:|---:|---:|---:|---:|---:|
| strict | gsm8k | 2 | 1319 | 0 | 0 (0) | 0 | 0 |
| strict | math500 | 2 | 500 | 0 | 0 (0) | 0 | 0 |
| strict | humaneval | 2 | 164 | 0 | 0 (0) | 0 | 0 |
| strict | mbpp | 2 | 257 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | gsm8k | 1 | 2 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | math500 | 1 | 2 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | humaneval | 1 | 2 | 0 | 0 (0) | 0 | 0 |
| d5g8k0-strict | mbpp | 1 | 2 | 0 | 0 (0) | 0 | 0 |

Pairing with `strict`: paired = prompts in both arms (all comparisons use only these); rule only / strict only = prompts dropped because the other arm lacks them.

| rule | set | paired | rule only (dropped) | strict only (dropped) | both completed |
|---|---|---:|---:|---:|---:|
| d5g8k0-strict | gsm8k | 2 | 0 | 1317 | 2 |
| d5g8k0-strict | math500 | 2 | 0 | 498 | 2 |
| d5g8k0-strict | humaneval | 2 | 0 | 162 | 2 |
| d5g8k0-strict | mbpp | 2 | 0 | 255 | 2 |
| d5g8k0-strict | **pooled** | 8 | 0 | 2232 | 8 |

## 2. Accuracy per arm and set

Cells: passed/n (accuracy) over all prompts that the arm holds. Arms with different coverage hold different prompts; section 3 compares paired prompts only.

| arm | gsm8k | math500 | humaneval | mbpp | pooled |
|---|---:|---:|---:|---:|---:|
| strict | 1214/1319 (92.0%) | 394/500 (78.8%) | 140/164 (85.4%) | 160/257 (62.3%) | 1908/2240 (85.2%) |
| d5g8k0-strict | 2/2 (100.0%) | 2/2 (100.0%) | 1/2 (50.0%) | 1/2 (50.0%) | 6/8 (75.0%) |

Grade status counts:

| arm | set | statuses |
|---|---|---|
| strict | gsm8k | correct: 1214, no-answer: 2, unparsed: 3, wrong: 100 |
| strict | math500 | correct: 394, no-answer: 60, wrong: 46 |
| strict | humaneval | failed: 24, passed: 140 |
| strict | mbpp | failed: 96, no-code: 1, passed: 160 |
| d5g8k0-strict | gsm8k | correct: 2 |
| d5g8k0-strict | math500 | correct: 2 |
| d5g8k0-strict | humaneval | failed: 1, passed: 1 |
| d5g8k0-strict | mbpp | failed: 1, passed: 1 |

## 3. Main comparison: each rule vs strict (paired)

diff = rule - strict, in points. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). McNemar: exact two-sided test on the discordant counts.

### d5g8k0-strict: all paired prompts

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 2 | 2 (100.0%) | 2 (100.0%) | +0.0 | [+0.0, +0.0] | 2 | 0 | 0 | 0 | 1.000 |
| math500 | 2 | 2 (100.0%) | 2 (100.0%) | +0.0 | [+0.0, +0.0] | 2 | 0 | 0 | 0 | 1.000 |
| humaneval | 2 | 1 (50.0%) | 1 (50.0%) | +0.0 | [+0.0, +0.0] | 1 | 0 | 0 | 1 | 1.000 |
| mbpp | 2 | 1 (50.0%) | 1 (50.0%) | +0.0 | [+0.0, +0.0] | 1 | 0 | 0 | 1 | 1.000 |
| **pooled** | 8 | 6 (75.0%) | 6 (75.0%) | +0.0 | [+0.0, +0.0] | 6 | 0 | 0 | 2 | 1.000 |

### d5g8k0-strict: paired prompts where both outputs completed

| set | n | rule | strict | diff (pts) | 95% CI (pts) | both | rule only | strict only | neither | McNemar p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gsm8k | 2 | 2 (100.0%) | 2 (100.0%) | +0.0 | [+0.0, +0.0] | 2 | 0 | 0 | 0 | 1.000 |
| math500 | 2 | 2 (100.0%) | 2 (100.0%) | +0.0 | [+0.0, +0.0] | 2 | 0 | 0 | 0 | 1.000 |
| humaneval | 2 | 1 (50.0%) | 1 (50.0%) | +0.0 | [+0.0, +0.0] | 1 | 0 | 0 | 1 | 1.000 |
| mbpp | 2 | 1 (50.0%) | 1 (50.0%) | +0.0 | [+0.0, +0.0] | 1 | 0 | 0 | 1 | 1.000 |
| **pooled** | 8 | 6 (75.0%) | 6 (75.0%) | +0.0 | [+0.0, +0.0] | 6 | 0 | 0 | 2 | 1.000 |

Minimum detectable difference (pooled, all paired prompts; 80% power, alpha 0.05, approximation 2.8 x sqrt(q/n) with q = observed discordance rate):

- d5g8k0-strict: q = 0.0% (0 of 8), MDE = 0.0 points.

## 4. Non-inferiority reading

Is the lower 95% bound of the pooled difference (rule - strict) strictly above -1, -2 and -3 points? "yes" excludes a loss of that size at the 95% level (two-sided interval, so 97.5% one-sided). The report gives all three margins and does not select one.

| rule | prompts | n | diff (pts) | 95% CI (pts) | above -1 | above -2 | above -3 |
|---|---|---:|---:|---|---|---|---|
| d5g8k0-strict | all paired | 8 | +0.0 | [+0.0, +0.0] | yes | yes | yes |
| d5g8k0-strict | both completed | 8 | +0.0 | [+0.0, +0.0] | yes | yes | yes |

## 5. Efficiency on the paired prompts

Ratios are rule over strict, pooled by sums (never means of means). tokens/round = sum of committed tokens / sum of verifier rounds. rounds ratio = sum of rule rounds / sum of strict rounds. length ratio = sum of rule output tokens / sum of strict output tokens. 95% CI: paired percentile bootstrap over prompts (10,000 resamples, seed 0; pooled: stratified by set). adm/100 = rule admissions per 100 committed tokens; mean omega is weighted by admissions; KL-eq/token is weighted by committed tokens.

### d5g8k0-strict

| set | n | tok/round strict | tok/round rule | tok/round ratio [95% CI] | rounds ratio [95% CI] | length ratio [95% CI] | adm/100 | mean omega | KL-eq/token |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| gsm8k | 2 | 5.481 | 4.711 | x0.860 [0.829, 0.860] | x1.260 [0.853, 1.581] | x1.083 [0.705, 1.348] | 0.00 | - | 0.00000 |
| math500 | 2 | 8.562 | 8.866 | x1.036 [0.997, 1.036] | x1.050 [0.943, 1.132] | x1.087 [0.941, 1.169] | 0.00 | - | 0.00000 |
| humaneval | 2 | 5.719 | 5.951 | x1.041 [0.966, 1.173] | x1.116 [0.890, 1.342] | x1.162 [1.045, 1.297] | 0.00 | - | 0.00000 |
| mbpp | 2 | 5.825 | 5.518 | x0.947 [0.910, 1.005] | x1.068 [0.843, 1.288] | x1.015 [0.766, 1.303] | 0.00 | - | 0.00000 |
| **pooled** | 8 | 6.472 | 6.358 | x0.982 [0.932, 1.044] | x1.112 [0.958, 1.255] | x1.093 [0.962, 1.205] | 0.00 | - | 0.00000 |

Strict admissions on these prompts: 0 (expected 0).

## 6. Consistency with the earlier 32-prompt runs

For prompts whose input hash is in the earlier run of the same arm, the first min(cap, length) tokens of the full-set output must equal the earlier output (cap = the earlier max_new_tokens). Cells: matches / compared (earlier prompts). A mismatch does not stop the script.

No earlier run was compared.

## 7. Discordant prompts (rule vs strict)

Paired prompts where the rule and strict outputs differ in pass/fail. Completed: strict / rule.

### d5g8k0-strict (0: 0 rule only, 0 strict only)

None.
