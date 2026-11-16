# Q4 CPU summary (agent A), 2026-10-28 22:16 UTC / 2026-10-29 03:46 IST

1. Inputs: the existing praj and 3090 full sets (2240 prompts each) and the D1 branches (10,212). No praj job. The 3090 did forward passes only: 2026-10-28 21:43 UTC / 2026-10-29 03:13 IST to 2026-10-28 21:53 UTC / 2026-10-29 03:23 IST, 10 min (plus a 0.5 min smoke test just before).
2. Harm is a prompt property. 41 prompts lose on both GPUs; 3.7 are expected by chance (odds ratio 34 [21, 56]).
3. D1 agrees: 29 prompts have 2 or more harm branches; 6.8 are expected by chance (p 0.0002).
4. Task 1 verdict: NO-GO. The best full-set AUC for harm is 0.637 [0.594, 0.679] (strict-K K=1, approximate). The best exact gate gets 0.612 [0.567, 0.658] (prompt). The rule needs 0.65.
5. The same scores also predict gains (gain AUC 0.60 to 0.66). Thus a gate removes about as many gains as losses: at 10% gated, 26 to 39 harms avoided and 24 to 32 gains lost.
6. No exact gate keeps 70% of the round cut and recovers 50% of the loss. Cells that meet it on point values: strict-K K=4 at 10% (kept 83%, 31% pessimistic; recovered 52% [0%, 343%]). These are approximate or noisy.
7. On D1 the multi-branch label is predictable (AUC 0.70 to 0.76). A D1-trained gate gets only 0.57 to 0.60 on the full sets. One decode is a noisy sample of fragility: even the other-GPU flip (not causal) gets only 0.73 to 0.74.
8. Power: about 90 harm events per GPU, and a net loss of only 10 (praj) and 19 (3090) prompts. The "loss recovered" ratio has an interval wider than +-100 points.
9. Task 2 is partly possible. The branches hold the next-round acceptance length (exact). The target entropy and margin were rebuilt on the 3090. The drafter-side gap of a balked next round is missing: branch lines have no per-round "rounds" field.
10. Rollback: no signal. Within-prompt AUC is 0.481 [0.422, 0.540] for the next-round features and 0.458 [0.390, 0.529] at admission time. Harm after a balk is 1.63%, after no balk 1.39% (difference +0.24 pts [-0.61, +1.14]).
11. The missing gap needs about 1.05 h of praj decoding (strict-pass branches, stop after round r + 2). Its expected value is low.
12. Task 3: after the last box, math has few rounds left. On delta-4 outputs the extra round cut is at most 1.8% to 1.9% (GSM8K) and 0.2% to 0.3% (MATH-500).
13. Code has a long tail after the answer. Extra cut on delta-4 outputs (upper bound, same length): HumanEval 10.3% [8.7%, 12.0%] (praj) and 9.8% (3090); MBPP 16.7% [15.5%, 18.0%] and 17.1%. Measured from the graded block it is 21% to 29%.
14. Task 3 verdict: recommend an online free-acceptance arm, on code only. Use the end of the graded block (known online, safe for the grade). Report the quality of the text after the answer, because it becomes unverified drafter text.
15. Files: fragility.{json,md}, fragility-oof.json, rollback.{json,md}, post-answer.{json,md}, target-stats/, this file. Scripts: scripts/ov_cpu_*.py. Tests: tests/test_ov_cpu.py.
