# MDPD overnight run: mdpd-v1-full-s17-r01

Created (UTC): 2026-10-16T21:57:43.898963+00:00.
Training status: collecting.
Stop reason: not recorded.
Selected adapter: /home/vipen/Documents/viplol/models/target-drift/mdpd-v1-full-s17-r01/base-zero-adapter.

The target has rank-8 LoRA on layers 34 and 35. The original target and DFlash drafter stay fixed.
Edits need completed math-answer checks or isolated code tests. General-language examples supply preservation anchors.
The fitting test compares hinge, cross-entropy, and projected teachers at two learning rates.
A larger collection starts only if projected teachers pass the fitting test.

## Token counts

```json
{
  "censored_blocks_excluded": 174,
  "rollout_output_tokens": 10919,
  "rollout_draft_proposals": 34665,
  "rollout_prompts": 49,
  "development_output_tokens": 3911,
  "candidate_blocks_scored": 24,
  "continuation_output_tokens": 327,
  "continuation_pairs_checked": 1,
  "continuation_pairs_passed": 1
}
```

## Jobs

| Job | Status | Log |
|---|---|---|
| gpu-smoke | complete | gpu-smoke.log |
| training | failed | training.log |
| distribution-drift | skipped-deadline-or-stop |  |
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

## Controlled stop

Stopped before any MDPD optimizer step. MBPP prompts omitted required function names; restart r02 supplies function signatures without solution bodies.
All records are preserved. This attempt supplies no MDPD training or speed result.
