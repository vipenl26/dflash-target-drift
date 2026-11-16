# MDPD overnight run: mdpd-v1-full-s17-r03

The [complete final report](/home/vipen/Documents/viplol/target-drift/results/mdpd-v1-full-s17-r03/final-report.md)
adds merged-model checks, completed functional checks, full WinoGrande, and audited counts.
The original overnight record below is kept for the run history.

Created (UTC): 2026-10-16T22:30:58.957609+00:00.
Training status: stopped-no-candidates.
Stop reason: insufficient-fresh-and-rechecked-replay-blocks.
Selected adapter: /home/vipen/Documents/viplol/models/target-drift/mdpd-v1-full-s17-r03/cycle-01.

Data continuation from mdpd-v1-full-s17-r02. Token counters include inherited collection; those tokens were not generated again.

The target has rank-8 LoRA on layers 34 and 35. The original target and DFlash drafter stay fixed.
Edits need completed math-answer checks or isolated code tests. General-language examples supply preservation anchors.
The fitting test compares hinge, cross-entropy, and projected teachers at two learning rates.
A larger collection starts only if projected teachers pass the fitting test.

## Token counts

```json
{
  "censored_blocks_excluded": 1912,
  "rollout_output_tokens": 145726,
  "rollout_draft_proposals": 512940,
  "rollout_prompts": 596,
  "development_output_tokens": 11605,
  "candidate_blocks_scored": 7416,
  "continuation_output_tokens": 100207,
  "continuation_pairs_checked": 311,
  "continuation_pairs_passed": 260,
  "teacher_conflicts_excluded": 0
}
```

## Jobs

| Job | Status | Log |
|---|---|---|
| gpu-smoke | complete | gpu-smoke.log |
| training | complete | training.log |
| distribution-drift | complete | distribution-drift.log |
| base-speed-r0 | complete | base-speed-r0.log |
| adapted-speed-r0 | complete | adapted-speed-r0.log |
| adapted-speed-r1 | complete | adapted-speed-r1.log |
| base-speed-r1 | complete | base-speed-r1.log |
| base-speed-r2 | complete | base-speed-r2.log |
| adapted-speed-r2 | complete | adapted-speed-r2.log |
| base-functional | timed-out | base-functional.log |
| adapted-functional | timed-out | adapted-functional.log |
| base-quality | complete | base-quality.log |
| adapted-quality | complete | adapted-quality.log |

## Comparisons

```json
{
  "fitting_passed": true,
  "fitting": [
    {
      "variant": "hinge",
      "learning_rate": 1e-05,
      "gain": 0.045454545454545414,
      "merged_accepted": 2.090909090909091,
      "monitor_feasible": true
    },
    {
      "variant": "ce",
      "learning_rate": 1e-05,
      "gain": 0.18181818181818166,
      "merged_accepted": 1.9545454545454546,
      "monitor_feasible": true
    },
    {
      "variant": "project",
      "learning_rate": 1e-05,
      "gain": 0.11363636363636376,
      "merged_accepted": 2.0681818181818183,
      "monitor_feasible": true
    },
    {
      "variant": "hinge",
      "learning_rate": 3e-05,
      "gain": 0.6590909090909092,
      "merged_accepted": 2.4318181818181817,
      "monitor_feasible": true
    },
    {
      "variant": "ce",
      "learning_rate": 3e-05,
      "gain": 0.6590909090909092,
      "merged_accepted": 2.3636363636363638,
      "monitor_feasible": true
    },
    {
      "variant": "project",
      "learning_rate": 3e-05,
      "gain": 0.6136363636363638,
      "merged_accepted": 2.340909090909091,
      "monitor_feasible": true
    }
  ],
  "functional_quality_diagnostic": {
    "math": {
      "paired_examples": 64,
      "base_accuracy": 0.9375,
      "adapted_accuracy": 0.953125,
      "delta_pp": 1.5625,
      "paired_bootstrap_95_interval_pp": [
        0.0,
        4.6875
      ],
      "regressions": 0,
      "base_complete": false,
      "adapted_complete": false
    },
    "code": {
      "paired_examples": 55,
      "base_accuracy": 0.5454545454545454,
      "adapted_accuracy": 0.5454545454545454,
      "delta_pp": 0.0,
      "paired_bootstrap_95_interval_pp": [
        0.0,
        0.0
      ],
      "regressions": 0,
      "base_complete": false,
      "adapted_complete": false
    }
  },
  "speed": {
    "base": {
      "spec_tokens_per_second": 73.30452420581766,
      "timed_runs": 24,
      "repeats_completed": 3,
      "exact_ar_spec_matches": 9,
      "spec_output_tokens": 6483,
      "workload_ids": [
        "gsm8k:0",
        "gsm8k:1",
        "gsm8k:2",
        "mbpp:0",
        "mbpp:1",
        "mbpp:2",
        "mt-bench:0:turn1",
        "mt-bench:1:turn1"
      ]
    },
    "adapted": {
      "spec_tokens_per_second": 73.74758595336493,
      "timed_runs": 24,
      "repeats_completed": 3,
      "exact_ar_spec_matches": 6,
      "spec_output_tokens": 6480,
      "workload_ids": [
        "gsm8k:0",
        "gsm8k:1",
        "gsm8k:2",
        "mbpp:0",
        "mbpp:1",
        "mbpp:2",
        "mt-bench:0:turn1",
        "mt-bench:1:turn1"
      ]
    },
    "adapted_over_base_throughput_ratio": 1.006044125548149,
    "same_workload_ids": true
  }
}
```

See the JSON/JSONL records for prompts, proposals, answer checks, projection costs, gradients, rollbacks, and development results.
Final quality checks are diagnostics. They do not certify the proposed one-percentage-point budget.
Any zero-step selection must be reported as a fallback, with no trained-model speed or quality claim.
