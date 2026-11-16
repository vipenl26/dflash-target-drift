# Q4 task 2: rollback signal after an admission (D1 branches)

Generated 2026-10-28 21:57 UTC / 2026-10-29 03:27 IST. Script `scripts/ov_cpu_rollback.py`. CPU only; target entropy and margin from 3090 forward passes (`scripts/ov_cpu_target_stats.py`).

## What the data hold

- Branch fields: acceptance_lengths, admitted, cid, completed, domain, gap, incl_prob, offset, omega, output_ids, output_tokens, prefix_identical, prompt_id, round, seconds, start, t, tier.
- Present: acceptance length of every round of the branch, so the acceptance length of the round after the admission (and a "balk" = acceptance length 1) is exact.
- Missing: the per-round verifier fields of the branch (record key "rounds": exact, gaps, gap_first, omega_first). Only the strict recordings have them. Thus the gap of the rejected draft token at the first position of the next round is not on disk. It needs the drafter proposal, so a teacher-forced target pass cannot rebuild it.
- Rebuilt: target entropy and margin at the next round's offsets (3090 forward passes, approximate numerics).
- Rows: 10212 branches; missing: {'no_next_round': 232, 'no_stats': 232}.

## Harm after a balk (strict-pass branches)

- Strict-pass branches with a next round: 7545. The next round balks after 10.6% of these admissions.
- Harm rate after a balk: 1.63% (13 events); after no balk: 1.39% (94 events). Difference +0.24 pts [-0.61, +1.14].
- All branches (descriptive, paired by branch): balk rate after an admission 11.3% against 12.2% in the strict decode at the same round index; mean acceptance of the next round 6.64 against 6.16. An admission does not make the next round balk more often.

## Single features (direction fixed before the analysis)

| Feature | Known | n | Harm events | AUC [95% CI] | AUC, IPW | Within-prompt AUC [95% CI] |
|---|---|---:|---:|---|---:|---|
| next_balk | next round | 9980 | 107 | 0.504 [0.475, 0.537] | 0.489 | 0.527 [0.489, 0.564] |
| next_acc | next round | 9980 | 107 | 0.525 [0.468, 0.585] | 0.468 | 0.557 [0.487, 0.619] |
| next2_acc_mean | next round | 9980 | 107 | 0.488 [0.434, 0.545] | 0.414 | 0.510 [0.454, 0.563] |
| next_first_entropy | next round | 9980 | 107 | 0.594 [0.543, 0.647] | 0.587 | 0.538 [0.469, 0.605] |
| next_first_margin | next round | 9980 | 107 | 0.602 [0.553, 0.650] | 0.591 | 0.544 [0.480, 0.605] |
| next_round_entropy_mean | next round | 9980 | 107 | 0.567 [0.513, 0.618] | 0.533 | 0.524 [0.458, 0.587] |
| next_round_margin_min | next round | 9980 | 107 | 0.520 [0.468, 0.571] | 0.538 | 0.463 [0.409, 0.518] |
| gap | admission | 10212 | 107 | 0.551 [0.506, 0.595] | 0.494 | 0.545 [0.482, 0.607] |
| entropy | admission | 10212 | 107 | 0.549 [0.492, 0.607] | 0.541 | 0.490 [0.432, 0.553] |
| p_argmax | admission | 10212 | 107 | 0.515 [0.464, 0.566] | 0.513 | 0.483 [0.426, 0.542] |
| omega | admission | 10212 | 107 | 0.544 [0.490, 0.595] | 0.591 | 0.534 [0.459, 0.608] |
| logp_c | admission | 10212 | 107 | 0.558 [0.512, 0.602] | 0.480 | 0.540 [0.470, 0.607] |
| kl_eq | admission | 10212 | 107 | 0.536 [0.493, 0.578] | 0.494 | 0.545 [0.487, 0.599] |
| position | admission | 10212 | 107 | 0.491 [0.443, 0.539] | 0.533 | 0.515 [0.462, 0.571] |

## Models (logistic, 5 folds grouped by prompt)

| Model | AUC, all branches [95% CI] | AUC, strict-pass branches [95% CI] | Within-prompt AUC [95% CI] | Strict-pass AUC per domain (events) |
|---|---|---|---|---|
| A: admission time | 0.543 [0.487, 0.595] | 0.557 [0.503, 0.610] | 0.458 [0.390, 0.529] | gsm8k 0.595 (24); math 0.557 (65); mbpp 0.419 (18) |
| N: next round | 0.599 [0.552, 0.646] | 0.614 [0.566, 0.660] | 0.481 [0.422, 0.540] | gsm8k 0.582 (24); math 0.593 (65); mbpp 0.548 (18) |
| A + N | 0.594 [0.537, 0.646] | 0.611 [0.557, 0.662] | 0.450 [0.386, 0.509] | gsm8k 0.618 (24); math 0.597 (65); mbpp 0.448 (18) |

## Reading

Pooled AUC of the next-round model 0.599 [0.552, 0.646] is above 0.5, but this comes from differences between prompts and domains (the prompt property of task 1), not from the admission. Within-prompt AUC: admission-time model 0.458, next-round model 0.481, both 0.450 (lift -0.008). Best single next-round feature, within prompt: 0.557. No next-round model has a within-prompt lower bound above 0.5: the next round does not tell which admission harms. A rollback rule has no signal to act on in these data.

## What a data collection for the missing field would need

- Field to add to each branch line: the round records of rounds r + 1 and r + 2 (exact, gaps, gap_first, omega_first), as the strict recordings already store them. The branch must be decoded again from the prompt start (the bf16 path must equal the strict path), with the recording hook on, and it can stop after round r + 2.
- All 10,212 branches: 2,486,743 decoded tokens, about 1.58 h at the D1 rate (D1 rate 436.5 tokens/s for 3 processes on praj (section 21.1)).
- Only the 7,730 branches of strict-pass prompts (harm is possible only there): 1,644,679 tokens, about 1.05 h. A one-hour budget covers about 96% of them.
- Expected value: low. The acceptance length of the next round (exact) and the target entropy and margin (rebuilt) give no within-prompt signal, so the missing drafter-side gap is unlikely to change the result.

