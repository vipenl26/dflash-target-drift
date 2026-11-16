# Initial margin + KL LoRA pilot

Checkpoint: `/home/harsha/viplol/models/target-drift/margin-kl-pilot`

| Task | Metric | Original (%) | Adapted (%) | Change (pp) |
|---|---|---:|---:|---:|
| arc_challenge | acc,none | 34.38 | 34.38 | +0.00 |
| arc_challenge | acc_norm,none | 34.38 | 34.38 | +0.00 |
| hellaswag | acc,none | 37.50 | 37.50 | +0.00 |
| hellaswag | acc_norm,none | 46.88 | 46.88 | +0.00 |
| winogrande | acc,none | 53.12 | 53.12 | +0.00 |
| gsm8k | exact_match,strict-match | 56.25 | 56.25 | +0.00 |
| gsm8k | exact_match,flexible-extract | 84.38 | 87.50 | +3.12 |

Matched 32-example diagnostics only. A single changed correct answer is 3.125 percentage points. These runs cannot establish the 1 pp full-benchmark budget. Adapted-model speed has not been measured.

Rejection validation and per-domain distribution drift are in summary.json; per-example outputs remain in the source JSONs.
