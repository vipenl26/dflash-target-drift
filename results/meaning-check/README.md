# meaning-check: does a "same meaning" drafter token give speed or safety?

Status: **prepared 30 Nov 2026 (IST); judge run on friday (user: "run on friday itself", 30 Nov 2026).**
Background: catalog section 29 (29 Nov). Idea of the user: the target writes "a huge city", the drafter writes
"a big city"; the meaning is the same, so accept the drafter token.

## What already exists (no new decode is necessary for gaps up to 8 nats)

D1 (vd-v1 proposal section 20, praj, 27 Oct 2026) forced ONE drafter token into the strict DFlash decode at a
mismatch (gap at most 8 nats, omega >= 1) and decoded again from the prompt start: 10,212 branches on 1,254 training
prompts (GSM8K 600, MATH 400, MBPP 254), graded (d_correct, value_k8, d_rounds_total). `results/vd-v1-d1` keeps the
strict and the branch output of every branch. Only a meaning label is missing.

## Steps

1. `scripts/meaning_pairs.py` (CPU): for each branch, the text before the change (from the line start) and the two
   continuations to the end of the line: A = strict, B = branch. 10,212 rows, all prefix-identical, tokens agree with
   d1-labels -> `pairs.jsonl`.
2. Hand labels (Claude, one rater): 100 rows (seed 1; 60 of tier 3, 40 of tiers 0-2) -> `hand-labels-d1.json`.
   Tier 3: 40 of 60 same; tiers 0-2: 33 of 40 same. A renamed variable or name counts as different (4 rows).
3. `scripts/meaning_judge.py` (friday GPU): Qwen3-4B (official checkpoint) as judge, thinking off, one forward pass,
   score = logit("Same") - logit("Different") -> `judge.jsonl`.
4. `scripts/meaning_report.py` (CPU): judge against the hand labels; per tier the share judged same, harm rate, net
   change in correctness and value_k8 for same and different (weights 1 / incl_prob, bootstrap over prompts)
   -> `report.json`, `report.md`.

## Ceiling for speed (computed BEFORE the judge run)

- D1 records: candidates per 100 output tokens by gap tier: 1.35 (0-1 nats), 0.77 (1-2), 0.70 (2-4), 0.51 (4-8).
  delta-4 admits 2.23 per 100 tokens and cuts rounds to x0.866. If 2/3 of the tier-3 candidates keep the meaning
  (hand labels), a meaning gate adds about 0.34 admissions per 100 tokens: about 2 % fewer rounds.
- Block-replay cache (catalog section 29), now with the real drafter tail after the admitted token (omega): big-gap
  word misses, 4-8 nats: 672, omega >= 1 in 33 %, mean 1 + omega 1.76, same share 14 of 25 -> x1.012; above 8 nats:
  1,664, omega >= 1 in 24 %, same share 6 of 35 -> x1.008. Total x1.020 tokens per round.
- The x1.073 of catalog section 29 assumed that the drafter tail after each admitted token is accepted like in a
  normal round. It is not: after a big-gap mismatch the next drafter token is wrong in 67 to 76 % of cases. The
  correct ceiling is about +2 %.

## Decision rule (written before the judge run)

- Speed: NO-GO already. The ceiling (about +2 % tokens per round with a perfect and free meaning check) is below the
  3 % bar of D3 (O1). The judge run does not change this.
- J (judge valid): AUC at least 0.80 against the 100 hand labels. Else the judge labels are not used for S.
- S (new safety signal): harm rate of judged-different minus judged-same admissions, all tiers, with a 95 % interval
  above 0. If S holds inside the delta-4 range (tiers 0-2) too, a follow-up can test "delta-4 without the
  different-meaning admissions" for a smaller accuracy loss (new approval). D2 found no safety signal in the scalar
  and hidden-state features (within-prompt harm AUC 0.505 and 0.447).
- Power: D1 has only 107 harm events (25, 19, 37, 26 per tier). A difference smaller than about 1 point of harm rate
  cannot be resolved.

## Commands

- `python scripts/meaning_pairs.py`
- judge, launched 30 Nov 2026 01:16 IST on friday, next to the DSpark full-set stage (not timed), 12.6 GB free:
  `HF_HUB_OFFLINE=1 python -u scripts/meaning_judge.py >> results/meaning-check/logs/judge.log 2>&1`
  Smoke (subagent, 64 rows): 20.1 rows/s, peak 8.27 GiB; "Same" = token 19198, "Different" = token 69123. The script
  stops when the DSpark chain log shows the exclusive gate or the speed stage, and caps its memory at 10 GiB.
  bf16 batch effects move scores by up to 1.75 (mean 0.51) between batch sizes; scores near 0 can change sign.
- `python scripts/meaning_report.py`

## Result (30 Nov 2026, 01:16 to 01:23 IST; report 01:25 IST)

Judge run: 10,212 rows in 417 s (24.5 rows/s), peak 8.29 GiB, exit 0. The DSpark full-set stage ran next to it
(not timed). Files: `judge.jsonl`, `report.json` / `report.md` (threshold 0, pre-registered),
`report-calibrated.json` / `.md` (threshold -12.875, chosen AFTER the results so that the judge calls 73 of the 100
hand rows same, like the hand labels; secondary only).

- J (judge valid): AUC 0.805 against the 100 hand labels: **passes, by a small margin**. At threshold 0 the judge is
  strict: 34 of 100 same against 73 by hand (accuracy 0.59; 0.78 at the matched threshold).
- Share judged same, threshold 0: 28, 26, 27, 22 % in tiers 0 to 3 (matched threshold: 76, 74, 71, 67 %).
- S (safety signal), threshold 0: harm rate different minus same, all tiers, +1.2 points [-1.0, +2.9]; tiers 0-2
  +1.6 [-0.3, +3.4]. The interval includes 0: **S fails**. At the matched threshold the difference is -0.2
  [-2.0, +1.5]: no sign of a signal. Net change in correctness: different minus same -1.2 points [-3.0, +0.6]
  (threshold 0), -0.4 [-1.9, +1.2] (matched).
- Tier 3 (4-8 nats) judged same against the delta-4 range: harm rate -0.1 points [-2.1, +2.2] (threshold 0), -1.1
  [-2.1, 0.0] (matched); value_k8 lower by 1.8 [0.6, 2.9] and 1.2 [0.2, 2.2] tokens.
- Robust at both thresholds: a different-meaning admission gives MORE tokens in the next 8 rounds than a same-meaning
  one: value_k8 +1.27 [+0.29, +2.09] (threshold 0), +1.17 [+0.20, +2.21] (matched). A meaning gate would keep the
  admissions with the smaller value. A likely reason (not checked): after a different word, the text follows the
  drafter's own path, which the drafter predicts well.

## Verdict

NO-GO for a meaning gate. (1) Speed ceiling about +2 % tokens per round with a perfect and free check (below the 3 %
bar). (2) "Same meaning" does not predict harm (S fails; like D2, section 21 of the vd-v1 proposal). (3) Same-meaning
admissions give fewer tokens than different-meaning ones. The losses of the relaxed rule stay a property of the prompt,
not of the meaning of the admitted word. Limits: one judge (Qwen3-4B, AUC 0.805) and one hand rater; 107 harm events
in D1; gaps above 8 nats and omega 0 are not in D1 (they have the lowest value by the ceiling estimate).
