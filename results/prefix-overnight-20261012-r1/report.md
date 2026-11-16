# Overnight prefix-loss experiment: prefix-overnight-20261012-r1

Started: 2026-10-11T20:29:00.732527+00:00. Deadline: 2026-10-12T04:29:00.732527+00:00.
Training stage: training-complete; steps: 12000; stop reason: optimizer-step-limit.
Selected adapter: `/home/harsha/viplol/models/target-drift/prefix-overnight-20261012-r1/checkpoint-000000`.

Fresh original Qwen3-4B initialization; frozen DFlash; rank-8 target LoRA in layers 34–35. Full-block prefix alignment plus per-domain mean and upper-tail KL constraints. Train-only prompts are disjoint from fixed validation prompt groups and prior pilot prompts.

Checkpoint selection uses fixed-block heldout acceptance within measured KL budgets. It does not certify task quality, deployment readiness, or speed improvement.

Fixed-block heldout mean accepted draft tokens: 3.5208 → 3.5208.

| Job | Status | Log |
|---|---|---|
| training | complete | training.log |
| distribution-drift | complete | distribution-drift.log |
| base-quality | complete | base-quality.log |
| adapted-quality | complete | adapted-quality.log |
| dflash-speed | complete | dflash-speed.log |
| dflash-report | complete | dflash-report.log |
| dflash-comparison | complete | dflash-comparison.log |

See `quality-diagnostic.json`, `distribution-drift.json`, and `dflash/comparison.md` when those jobs completed. Limited quality samples cannot establish the ≤1 percentage-point budget. All checkpoints remain experimental.

Detailed checkpoint and evaluation interpretation: `../../docs/prefix-overnight-results-2026-10-12.md`. No trained checkpoint met every measured KL budget; quality and speed jobs evaluated checkpoint 000000.
