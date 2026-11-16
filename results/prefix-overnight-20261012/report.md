# Overnight prefix-loss experiment: prefix-overnight-20261012

Started: 2026-10-11T20:28:15.576852+00:00. Deadline: 2026-10-12T04:28:15.576852+00:00.
Training stage: preparing-data; steps: 0; stop reason: not recorded.
Selected adapter: `None`.

Fresh original Qwen3-4B initialization; frozen DFlash; rank-8 target LoRA in layers 34–35. Full-block prefix alignment plus per-domain mean and upper-tail KL constraints. Train-only prompts are disjoint from fixed validation prompt groups and prior pilot prompts.

Checkpoint selection uses fixed-block heldout acceptance within measured KL budgets. It does not certify task quality, deployment readiness, or speed improvement.


| Job | Status | Log |
|---|---|---|
| training | failed | training.log |

See `quality-diagnostic.json`, `distribution-drift.json`, and `dflash/comparison.md` when those jobs completed. Limited quality samples cannot establish the ≤1 percentage-point budget. All checkpoints remain experimental.
