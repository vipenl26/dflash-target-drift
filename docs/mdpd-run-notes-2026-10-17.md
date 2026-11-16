# MDPD run record: 17 October 2026

CURRENT: `mdpd-v1-full-s17-r03` finished training at 05:52:53 IST and final
overnight diagnostics at 07:13:03 IST. No training job remains active.
The agent reached its usage limit while the independent runner continued.
The user then requested continuation. Follow-up checks started after 14:13 IST:
zero-step and selected merged drift, completion of partial functional tests,
full paired WinoGrande, and a merged 64-example task harness. These are outside
the original overnight window; no further model update is planned.

Training ran 64 steps. Cycle 1 (step 32) stayed selected because cycle 2 tied its
fixed validation score: 4.597222, compared with the original 4.555556.
Both cycles passed measured drift budgets and retained development correctness.
The next refresh supplied only 31 checked blocks, below the required 32.
Rollout counters are final: 145,726 committed target response tokens, 512,940
draft proposals, 100,207 continuation tokens, and 11,605 development tokens.
All follow-up checks finished at 14:31:47 IST. The GPU has no compute job.
Both functional checks are complete: math 60/64 -> 61/64, code 36/64 -> 36/64.
All original partial records were reused without change. Full merged WinoGrande
is 707/1,267 for both models, with five improvements and five regressions.
The merged 64-example harness has unchanged ARC, HellaSwag, WinoGrande, and
strict GSM8K scores; flexible GSM8K rises from 51/64 to 52/64.
The earlier unmerged WinoGrande deficit is absent after merging on the same
64 examples; the full sample alone does not explain that difference.
Full ARC, HellaSwag, GSM8K, and MBPP remain outside the completed coverage.
The final report was built, its paired model inputs/settings were checked,
and all 34 CPU tests passed again. The selected merged adapter passed
64-context/9,242-token drift checks:
mean KL 0.000218488 and top-10% mean KL 0.001556519; every domain passed.
All 12 short paired generations matched. The zero-step check gave exact zero KL.
The small repeated speed check measured 73.305 -> 73.748 tokens/s (+0.6%).
Exact AR/spec matches were only 9/24 base and 6/24 adapted. No useful speed gain
or complete task-quality certification is established. Full records are in
followup/. Final report: results/mdpd-v1-full-s17-r03/final-report.md.

The following paragraphs are the earlier progress record, retained as history.
At that time, `mdpd-v1-full-s17-r03` was the active continuation. Runner PID 109624.
Main worker PID: 109778. As of about 04:14 IST, the fitting gate passed and
the 500-prompt pool is being collected. All six 32-step fitting controls ran.
The chosen projected-teacher LR is 3e-5. Its 44-block fitting diagnostic gained
0.613636 tokens/block unmerged, and 0.386364 after BF16 merging; monitor budgets
passed. The same diagnostic baseline is 1.954545. The 44 blocks comprise 32
selected training blocks (29 math, 3 code) plus 12 general monitor blocks.
The initial fitting set required 115 training responses, plus 48 validation and
monitor responses. Before expansion, counters were 37,551 rollout output tokens,
17,290 continuation tokens, and 3,879 development tokens. There were 50 paired
continuation checks, of which 32 passed. Counters include inherited r02 data.
The actual fixed validation baseline is 4.555556 tokens/block on 72 blocks;
do not confuse it with the fitting-diagnostic baseline of 1.954545.
Full-pilot parameters are reset to the immutable original target after controls;
the optimizer step counter resets to zero. The six controls are separate trials.
Use `artifacts/mdpd-v1-full-s17-r03-status.json` and the matching
`-training-status.json` for live state. Config: `configs/mdpd-overnight-r03.json`.
The 11:39:47 IST deadline from r02 is retained through `absolute_deadline_unix`.
The r02 records below are history, not the current process.

FINAL FOLLOW-UP REQUIRED: `evaluate_drift.py` now samples contexts round-robin
by domain (64 means 22 code, 21 language, 21 math), records pooled top-10% token
KL tails, and accepts `--merge-adapter`. The normal runner calls it without this
flag, so after the runner releases the GPU, run an additional merged drift check
on the selected adapter. First use the zero-step adapter with a small limit to
verify zero KL and no flips; then run the selected adapter with limit 64,
generation-limit 12. Use host access and the viplol Python. The flag loads a
second immutable original 4B model for the reference, so it uses about 16 GB of
model memory and must run alone on the GPU. Disabling adapters after merging
would unmerge them and invalidate a merged drift check. Record this additional
result in the final report. Use the existing deadline. Functional task checks
also use merged BF16; the quality harness uses unmerged PEFT. The evaluator saves
its actual source SHA-256 so these post-training checks have separate provenance.

If a trained adapter is selected with a held-out gain and time remains after
the runner's small diagnostics, use the remaining overnight budget for broader
paired task-quality checks before claiming success. Prefer the full declared
quality suites and the full MBPP test set, with merged BF16 where possible.
Keep the absolute 11:39:47 IST deadline. The existing 64-example diagnostics
cannot establish the one-percentage-point budget. Do not repeat broad suites
for a zero-step fallback: that supplies no trained-model improvement to approve.
If a deadline prevents full checks, report the missing evidence explicitly.
`evaluate_quality.py` now accepts `--merge-adapter` for this broader check.
Its implementation follows the locally installed HFLM 0.4.13 model property
and `_model` storage. It merges the actual generation model in memory and records
the inference mode and evaluator source hash. The existing runner does not pass
the flag, so its small harness diagnostics remain unmerged; do not relabel them.
There are no existing full quality results to reuse: prior files have limits
4, 32, or 64. Full per-task pairs can use `--tasks arc_challenge`, `winogrande`,
`hellaswag`, and `gsm8k`, with no `--limit`; adapted full checks can pass
`--adapter PATH --merge-adapter`. `compare_quality.py` rejects limited runs and
checks point estimates only. Add paired uncertainty from saved samples when
reporting full results. The functional script now accepts `--domains code`, so
`--domains code --limit 257` evaluates the full MBPP test set without repeating
math. Its default remains both math and code for the existing runner.

R02 collected all 144 initial responses (48 development/monitor plus 96 training),
33,090 rollout output tokens, 12,144 continuation tokens, and 3,879 development
answer tokens. It scored 1,306 blocks, checked 34 answer pairs, and kept 21 blocks
(19 math, 2 code). It stopped before fitting because 32 checked blocks are needed.
We stopped its baseline-only final diagnostics and launched r03. No MDPD
optimizer step ran in r02. The valid r02 data, anchors, fixed validation/monitor
blocks, and quality baseline are reused. R03 counters include those inherited
counts. Do not add r02 and r03 counters together as if all were new generation.

R03 can collect extra math/code training prompts, to a maximum of 160 diagnostic
training prompts, until it has 32 checked blocks. It then runs the original
fitting gate. `bootstrap_from_run` is permitted only for a parent with step 0
and stop reason `insufficient-checked-blocks`. Partition preservation and refusal
to inherit trained parents are tested. All 34 tests pass. The default config is
still r02; use the explicit r03 config for the current continuation.

The user authorized rollouts and the MDPD plan when the GPU is free, an overnight
run, an active agent, and a complete report. Keep the agent active until the run
and diagnostics finish. Use live JSON records for current state.

The user updated `AGENTS.md`. Models are in
`/home/vipen/Documents/viplol/models`. Data are in
`/home/vipen/Documents/viplol/data`. The `viplol` Python is
`/home/vipen/.conda/envs/viplol/bin/python`. The sandbox cannot access CUDA;
host GPU commands and jobs require `require_escalated` tool calls.

The earlier GPU job was PID 97143, a fat-ReLU sweep in another project.
It finished at about 03:29 IST. We did not stop or change it.

Attempt `mdpd-v1-full-s17-r01` passed its disposable GPU smoke check and collected
48 development/monitor responses plus one training response. It stopped before
any MDPD optimizer step. MBPP prompts did not name the functions expected by
the tests, so some correct algorithms failed with a different function name.
Records are preserved. See `artifacts/mdpd-protocol-correction.json`.

Attempt `mdpd-v1-full-s17-r02` supplies the function signatures from reference
code, with each function body replaced by `pass`. No solution body is supplied.
Training and functional evaluation use this prompt rule. All 33 CPU tests pass.
Signature extraction passed for all 377 cached MBPP train/test records. The
four model weight SHA-256 values match the previous setup records.

The r02 runner PID is 107459. The main training worker PID is 107614.
It started at 03:39:47 IST. Its eight-hour deadline is 11:39:47 IST; the training
deadline is 10:09:47 IST. These are upper limits. A failed fitting test, a quality
regression, failed drift retries, or two cycles without improvement can stop
training earlier. The run then performs final diagnostics.

Live runner status: `artifacts/mdpd-v1-full-s17-r02-status.json`.
Live worker status: `artifacts/mdpd-v1-full-s17-r02-training-status.json`.
Logs and reports: `results/mdpd-v1-full-s17-r02`.
Models: `/home/vipen/Documents/viplol/models/target-drift/mdpd-v1-full-s17-r02`.
Data: `/home/vipen/Documents/viplol/data/target-drift/mdpd-v1-full-s17-r02`.
The matching path under `checkpoints` is a symbolic link.

The runner waits for three checks with no compute process, GPU use below 5%,
and memory use below 1,500 MiB. It runs a disposable GPU update first. Then it
collects 24 validation and 24 monitor responses, measures the original target,
and collects 96 initial training responses. Candidate checks generate both
ordinary and forced-prefix completions with the original target. Both must pass
numeric math-answer checks or isolated MBPP training tests. General-language
examples supply preservation anchors, with no unchecked edits.

The fitting test needs 32 checked blocks. It compares hinge, CE, and projected
teacher KL at learning rates 1e-5 and 3e-5 for 32 steps each. It checks BF16 merged
decisions and reloads original base tensors after merge tests. A projected
teacher trial must improve fitting acceptance, retain that gain after merge,
and meet monitor drift limits before the larger pilot can start.

The pilot has 240 math, 64 code, and 196 general training prompts, for 500 total.
It starts from the original target. It uses 32-step cycles, drift rollback and
learning-rate reduction, a consistent teacher at each exact prefix, checked
fresh rollouts, and rechecked replay. Prior validation/monitor prompt groups
are excluded. Prior training groups may be reused.

Final diagnostics run distribution drift, repeated alternating base/adapted
timings on a fixed workload across three domains, math/code functional checks,
and the existing quality harness, subject to the deadline. Functional checks
use the merged BF16 adapter, matching the timing model. The quality harness
and drift script use unmerged PEFT inference. Report that distinction.
Small samples do not establish the one-percentage-point quality limit.
If the zero-step adapter is selected, say so and make no trained-model gain claim.

Current implementation files: `scripts/mdpd.py`, `scripts/mdpd_checks.py`,
`scripts/mdpd_training.py`, `scripts/mdpd_functional_eval.py`,
`scripts/run_mdpd_overnight.py`, and `configs/mdpd-overnight.json`.
`scripts/common.py` uses the updated paths and permits explicit environment
overrides. `scripts/download_models.py` keeps pinned revisions but uses the
current model root. `scripts/benchmark_speculation.py` accepts an optional
fixed prompts file. Existing tests plus new MDPD tests pass.

The final report must cover r01's controlled stop, r02's actual stages, token
counts, candidate yield, fitting comparisons, drift, task quality, speed,
checkpoints, failures or skipped jobs, and limits on conclusions. Do not claim
that all stages ran if a gate stopped the larger run.
