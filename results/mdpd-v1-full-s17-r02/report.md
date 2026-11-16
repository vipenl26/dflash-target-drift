# MDPD overnight run: mdpd-v1-full-s17-r02

Created (UTC): 2026-10-16T22:08:45.771445+00:00.
Training status: stopped-diagnostic.
Stop reason: insufficient-checked-blocks.
Selected adapter: /home/vipen/Documents/viplol/models/target-drift/mdpd-v1-full-s17-r02/base-zero-adapter.

The target has rank-8 LoRA on layers 34 and 35. The original target and DFlash drafter stay fixed.
Edits need completed math-answer checks or isolated code tests. General-language examples supply preservation anchors.
The fitting test compares hinge, cross-entropy, and projected teachers at two learning rates.
A larger collection starts only if projected teachers pass the fitting test.

## Token counts

```json
{
  "censored_blocks_excluded": 465,
  "rollout_output_tokens": 33090,
  "rollout_draft_proposals": 108900,
  "rollout_prompts": 144,
  "development_output_tokens": 3879,
  "candidate_blocks_scored": 1306,
  "continuation_output_tokens": 12144,
  "continuation_pairs_checked": 34,
  "continuation_pairs_passed": 21
}
```

## Jobs

| Job | Status | Log |
|---|---|---|
| gpu-smoke | complete | gpu-smoke.log |
| training | complete | training.log |
| distribution-drift | failed | distribution-drift.log |
| base-speed-r0 | skipped-deadline-or-stop |  |
| adapted-speed-r0 | skipped-deadline-or-stop |  |
| adapted-speed-r1 | skipped-deadline-or-stop |  |
| base-speed-r1 | skipped-deadline-or-stop |  |
| base-speed-r2 | skipped-deadline-or-stop |  |
| adapted-speed-r2 | skipped-deadline-or-stop |  |
| base-functional | skipped-deadline-or-stop |  |
| adapted-functional | skipped-deadline-or-stop |  |
| base-quality | skipped-deadline-or-stop |  |
| adapted-quality | skipped-deadline-or-stop |  |

## Comparisons

```json
{
  "speed": {}
}
```

See the JSON/JSONL records for prompts, proposals, answer checks, projection costs, gradients, rollbacks, and development results.
Final quality checks are diagnostics. They do not certify the proposed one-percentage-point budget.
Any zero-step selection must be reported as a fallback, with no trained-model speed or quality claim.

## Data continuation

The initial collection has 21 checked blocks. Attempt r03 reuses all valid r02 collection data and fixed validation/monitor sets, and collects more candidates before fitting. Final r02 diagnostics were stopped for this continuation. No MDPD optimizer step ran in r02.
