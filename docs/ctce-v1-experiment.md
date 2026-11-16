# CTCE-v1: Complete experiment and coding instructions

Date: 18 October 2026. Hardware plan revised: 19 October 2026.
Experiment: **Checked-Token CE Distillation (CTCE)**.
Protocol ID: `ctce-v1`. Proposed first run: `ctce-v1-s17-r01`.
Status: implementation specification. No CTCE training has been started.
Hardware: H100s are unavailable. Current GPU access is not yet confirmed.
Scope: non-thinking, target-only LoRA distillation with a frozen DFlash drafter.

**Active plan: `ctce-lite-v1`, described in section 17.** Use that section's
single-GPU diagnostic settings in place of the large-run hardware, batch,
data-volume, update-count, and cost settings below. The original H100 plan is
retained as a future scale-up reference. Do not launch it by default. The exact
loss, data isolation, immutable reference, and decoder checks still apply.

This is the primary, self-contained handoff for this experiment. It combines
experiment design, implementation requirements, machine setup, storage,
benchmarking, and cost estimates. The earlier CTCE and storage documents are
superseded for this handoff. Source code and input data remain separate files.

Writing rule: use short, direct instructions consistent with ASD-STE100.
Use the `viplol` Conda environment. Preserve existing experiments and their data.

## Contents

1. Required outcome
2. Environment, storage, and existing code
3. Fixed model and training settings
4. Exact loss
5. Training data and checked labels
6. Persistent replay and refresh
7. H100 execution design
8. Decoder correctness gate
9. Training stages and intermediate benchmarks
10. Final benchmarking and success criteria
11. Modules, interfaces, and resume
12. Required tests
13. H100 hours and calibration
14. Disk space, portable paths, and server transfer
15. Pinned model and environment definitions
16. Implementation invariants and delivery checklist
17. Active plan without H100s: CTCE-Lite

## Experiment hypothesis and prior evidence

Hypothesis: checked draft labels can move near-tie target decisions toward the
frozen drafter. An offline CE warm start can establish these decisions. Replay
can retain them as fresh rollouts move to the adapted target. Original-target
KL on protected contexts can limit unwanted drift. Increased held-out prefix
acceptance may then increase speculative throughput. Each part needs testing.

The latest local report, `results/mdpd-v1-full-s17-r03/final-report.md`, records
64 MDPD training steps and selects step 32. Fixed validation acceptance changed
from 4.555556 to 4.597222 tokens/block: three additional tokens in 72 blocks.
An eight-prompt timing test measured +0.604%, with an interval that included no
gain. AR/spec outputs did not always match. Full per-task quality preservation
was not established. These results do not establish an MDPD speed benefit.

In its small fitting control at LR 3e-5, CE achieved 2.363636 merged accepted
tokens/block; the projected teacher achieved 2.340909. Their pooled merged KL
values were 0.00036742 and 0.00032313. This is not a held-out comparison at equal
drift. It supports testing CE as a simple control, not claiming CE is superior.

Here, “vanilla checked-token CE” names the hard-label edit term. The complete
training objective also has two KL preservation terms. It is not unrestricted
imitation of all drafter tokens. MDPD uses a constrained soft teacher to change
selected decisions with limited distribution movement. CE pushes the checked
label toward probability one and has no automatic stop at a decision boundary.
Use merged drift and held-out quality checks to control that risk.

Non-thinking means `enable_thinking=False` in every model prompt. No separate
thinking model or hidden reasoning teacher is part of this experiment.

## 1. Required outcome

Implement and run a complete target-only distillation experiment. Use a checked
draft-token cross-entropy loss, an offline warm start, and continued training on
refreshed rollouts. Run development benchmarks between training stages. Finish
with paired quality and speed tests and a report, even if no checkpoint improves.

Use **non-thinking mode throughout**. Keep DFlash frozen. Do not change this run
to MDPD, a mixed soft teacher, joint drafter training, or thinking mode.

In this protocol, warm start means:

1. Initialize a new LoRA adapter on the immutable original Qwen3-4B.
2. Train CE on a fixed pool of checked draft edits for 128 optimizer steps.
3. Continue from those exact weights and optimizer state on refreshed data.

The later stage also uses CE. There is no transition to MDPD. The original
target and the saved MDPD adapter are evaluation controls, not initial weights.
Starting from the MDPD adapter would require a separate, labelled experiment.

## 2. Environment, storage, and existing code

Read the current `AGENTS.md` before implementation. Use the `viplol` Conda
environment. The present machine uses these roots:

- Models: `/home/vipen/Documents/viplol/models`.
- Data: `/home/vipen/Documents/viplol/data`.
- Run data: `/home/vipen/Documents/viplol/data/target-drift/ctce-v1-s17-r01`.
- Run models: `/home/vipen/Documents/viplol/models/target-drift/ctce-v1-s17-r01`.
- Reports: `results/ctce-v1-s17-r01` in this repository.

On the H100 machine, set storage through `workspace.local.json` or the
`TD_STORAGE`, `TD_MODELS`, and `TD_DATA` variables. Reuse
`scripts/workspace_paths.py` and `scripts/common.py`; do not copy host paths
into new modules. `TD_DATA` points to the project data directory itself.
Record resolved paths, but use relative artifact references in resumable state.
Do not silently download weights or data into the repository or home cache.
Do not assume the local Conda executable path exists on the H100 host.

Reserve **150 GiB of free disk space** for one complete run. This is an
estimate, including installation, datasets, rollouts, and benchmark outputs.
Share model files across the 4–8 GPU workers. Do not persist full-vocabulary
logits by default. Section 14 gives the measured current size, storage budget,
path settings, and transfer commands. Section 15 contains the dependency pins.

Inspect these files before adding code:

| Existing file | Reuse or inspect |
|---|---|
| `scripts/mdpd_training.py` | Collection, reference scoring, CE fitting control, checkpointing, and drift checks. Its current full pilot hard-codes projection and resets fitting weights. |
| `scripts/mdpd_checks.py` | Numeric answer parser, code interface construction, and isolated code tests. |
| `scripts/speculation.py` | Exact block records, causal prefixes, and cache handling. |
| `scripts/benchmark_speculation.py` | Paired AR/spec timing and output comparisons. Correct censored statistics before reuse. |
| `scripts/evaluate_drift.py` | Full-vocabulary reference KL and merged-adapter checks. |
| `scripts/evaluate_quality.py` | Pinned task harness and merged inference. Its current batch size is one. |
| `scripts/mdpd_functional_eval.py` | Functional checks and safe partial-result resume. |
| `scripts/common.py` | Model paths and loader. Replace hard-coded device zero in distributed paths. |
| `scripts/workspace_paths.py` | Resolve machine settings independently of experiment settings and shell working directory. |
| `scripts/manage_workspace.py` | Source packaging, path checks, link repair, and stable script launch. |

Preserve old run outputs and protocol files. Extract reusable components or add
new modules rather than changing the meaning of recorded MDPD results.

Keep the working dependency versions as the starting point. Record Python,
PyTorch, CUDA, driver, Transformers, PEFT, Accelerate, harness, attention backend,
GPU form factor, and interconnect. Pin any H100-specific dependency changes in
a separate environment lock file. Check them before collection.

## 3. Fixed model and training settings

| Setting | Initial value |
|---|---|
| Target | Qwen3-4B, pinned original revision |
| Drafter | Qwen3-4B-DFlash-b16, pinned revision |
| Decoding | Greedy; `enable_thinking=False`; no sampling |
| Draft block | 16 positions: one target anchor and 15 proposals |
| Trainable scope | LoRA on `o_proj`, `down_proj`, target layers 34 and 35 |
| LoRA | Rank 8, alpha 16, dropout 0 |
| Frozen components | Original reference, drafter, target layers 0-33, embeddings, LM head |
| Precision | BF16 model computation; FP32 loss reductions and optimizer state |
| Optimizer | AdamW; LR 3e-5; weight decay 0; betas 0.9/0.999; epsilon 1e-8 |
| LR schedule | 32-step linear warmup; cosine decay to 3e-6 at step 1,024 |
| Clip | Global gradient norm 1.0 |
| Seed | 17 |
| Update budget | 128 offline steps + at most 896 refreshed-data steps |
| Context cap | 4,096 tokens, including prompt and supplied continuation |
| Rollout cap | 1,024 new tokens, subject to the context cap |
| Checked continuation cap | 2,048 new tokens, subject to the context cap |

These are starting settings, not established optima. Assert the exact trainable
parameter names and count. The present rank-8 scope has 303,104 trainable
parameters. Verify the pinned drafter taps, currently [1, 9, 17, 25, 33].

Do not expand capacity during the main run. A rank or layer change requires a
separate run ID. Generate with no dropout and use identical chat templates for
collection, checks, and matched evaluation.

## 4. Define vanilla checked-token CE precisely

Let p0 be the original target. Let p_theta be the adapted target. For a recorded
block, x_i contains the committed context, the target anchor, and draft tokens
before proposal d_i. Select the logit row that predicts d_i, not its input row.

Each approved record has an explicit `edit_mask`. Initially select one rejected
decision per plan, at the first reachable rejection. Later proposals may add
value to the plan but are not automatically CE labels. Retain the original
edit mask when an approved edit becomes accepted in a later checkpoint.

Compute three separately normalized losses:

\[
L_{\rm CE}=-\frac{1}{|E|}\sum_{i\in E}\log p_\theta(d_i\mid x_i),
\]

\[
L_{\rm block}=\frac{1}{|P|}\sum_{i\in P}
 D_{\rm KL}(p_0(.\mid x_i)\|p_\theta(.\mid x_i)),
\]

\[
L_{\rm anchor}=\frac{1}{|A|}\sum_{x\in A}
 D_{\rm KL}(p_0(.\mid x)\|p_\theta(.\mid x)),
\qquad
\boxed{L=0.5L_{\rm CE}+0.25L_{\rm block}+0.25L_{\rm anchor}.}
\]

E contains approved edit positions. P contains valid unedited block positions.
A contains ordinary protected response prefixes, balanced across math, code,
and general language. Exclude padding, prompt-only rows, and censored positions.
Do not apply original-teacher preservation to the exact context of a persistent
approved edit. Still include those contexts in measured drift costs.

Use one consistent label for each exact token prefix. Resolve conflicting edit
labels before training; record the rejected plan and reason. Keep the original
target as reference permanently, including after warm start.

Use full-vocabulary FP32 KL. Compute logits in row chunks to control memory.
Do not renormalize a top-k teacher and call it full-vocabulary KL. If teacher
scores are cached, include the model, prefix, tokenizer, backend, and precision
hashes in the cache key and storage estimate.

CE has no label smoothing, margin cap, prefix weight, projection, or soft draft
teacher in this baseline. Stop the run or select an earlier checkpoint when
additional confidence increases drift without improving acceptance. That
behavior is handled by evaluation, not by silently changing the CE objective.

## 5. Data and the definition of checked

Build a fixed candidate pool of **10,000 training prompts** for this estimate:
5,000 math, 2,000 code, and 3,000 general-language preservation prompts.
These are prompts, not 10,000 guaranteed successful edits.

Reserve an additional 512 development prompts and 256 monitoring prompts by
whole problem group. Exclude all prior validation/monitor groups and final
benchmark problems from training. Existing training records may be reused only
with their provenance and partition intact. Record exact and normalized-text
duplicate checks across sources and splits. Preserve an untouched confirmation
set where data permit; label previously reported benchmark sets as previously
evaluated rather than claiming they are new tests.

Use GSM8K training data for the math pool if enough disjoint examples remain.
Use MBPP training data where available, but do not fabricate a 2,000-example
pool from its small training split. Add a pinned source with executable checks,
such as APPS train, and implement its function-call or stdin/stdout runner.
APPS has 5,000 training records; filter for available tests and usable context
length. Its card also identifies incomplete test coverage. Passing these tests
is a filter, not proof of program correctness.
[APPS dataset card](https://huggingface.co/datasets/codeparrot/apps).

Read pinned raw files or a supported immutable conversion when the installed
datasets version cannot execute a legacy loader. Validate the conversion and
record hashes. Do not expose reference solution bodies, hidden tests, or gold
answers in the model's prompt. Public task examples and required interfaces
are allowed. General language remains preservation-only in this protocol.

Collect actual DFlash proposals and complete block records. Start with these
candidate filters, using p0 at the exact draft prefix:

- Draft rank at most five and winner-to-draft logit gap at most 0.5.
- One changed decision in the proposed prefix.
- At least one additional accepted draft token if the edit succeeds.
- No candidate crossing EOS, an output cap, or a missing context boundary.

Check each candidate by generating two completed answers from the same prefix:
ordinary p0 continuation, and the selected forced draft prefix followed by p0.
Both must pass the available training task check. Check the entire planned
prefix, not just the changed token. Use no privileged answer context for p0.
Incomplete or truncated completions do not pass. Cache an ordinary continuation
only when its complete context and generation settings match exactly.

Use the current adapted target for rollout collection after warm start. Continue
to score eligibility and check candidates against immutable p0. Fresh adapted
task tests separately assess the actual trained model's behavior.

Execute generated code in isolated processes with network disabled and CPU,
memory, file, process, and wall-time limits. Do not run it in a training worker.
Check that the isolation method works on the H100 host before collection.

Before the main warm start, aim for at least 1,000 distinct checked blocks from
at least 250 prompts, with at least 200 code blocks. Treat these as declared
coverage gates, not statistical guarantees. If the source pool cannot meet
them, produce a yield report and a labelled small diagnostic; do not quietly
repeat a few records and call it the complete 10,000-prompt experiment.

Each record must retain prompt and source IDs, partition, domain, prefix IDs,
proposal IDs, valid/edit masks, rejection position, planned endpoint and gain,
original rank/gap, collector checkpoint, check outputs and results, completion
flags, timestamps, and content hashes. Record counts for each filter separately.

## 6. Persistent replay and refresh

Maintain two structures:

1. An append-only archive of checked labels, including solved edits.
2. An active candidate pool for current rejections.

Do not discard the archive when refreshing the active pool. If a solved edit
leaves the rejection pool, it still needs replay as a checked label. A change
in candidate usefulness alone is not a reason to relabel it back to p0.
Recheck conflicts and task evidence; record any revoked label explicitly.

After each 128-step training stage, collect at least 512 training rollouts from
the fixed pool, with extra collection when candidate yield is low. Prioritize
underrepresented prompt groups and domains. Sample up to half the edit batch
from fresh checked records and fill the rest from the persistent archive.
If fresh records are fewer, backfill with valid archive records and report the
actual fraction. Do not enforce a 32/32 quota that discards useful replay.

Log distinct prompt exposure, repetition counts, solved/new edit fractions,
and domain mix. If fresh data remain scarce and development acceptance stalls,
stop and report that condition. Do not hide it with repeated optimizer steps.

## 7. H100 execution design

The user has **4-8 H100 GPUs, 80 GB each**. SXM/PCIe and topology are not yet
confirmed. Detect them. Do not infer bandwidth or scaling from memory size.

Use one full model replica per GPU. This target and adapter do not require
tensor parallelism as the starting design. Use DDP for training, and independent
prompt shards for collection and quality evaluation. Keep phases sequential
initially so correctness and resource accounting remain simple.

For training, use a global batch of **32 edit-block/anchor pairs per update**:

| GPUs | Pairs per GPU microbatch | Accumulation | Global pairs |
|---:|---:|---:|---:|
| 4 | 2 | 4 | 32 |
| 8 | 2 | 2 | 32 |

A pair contains one edited block context and one ordinary anchor context.
Process them separately if that reduces peak memory. Keep global exposure
constant across GPU counts. Do not confuse forward microbatches with updates.

Use local-rank device placement. Never load every worker on `cuda:0`.
Replicate the immutable reference where needed; keep it under `no_grad` with
dropout off. A separate reference is simple on 80 GB cards. The drafter need
not remain resident during training-only phases. Assert that all ranks begin
with identical base and adapter weights and have disjoint sampler shards.

Normalize CE and each KL component over the intended global valid rows across
all ranks and accumulation microbatches. DDP averages gradients, so local mean
losses are not generally the correct global mean for unequal token counts.
Test the reduction against a single-process reference. Use `no_sync` or the
equivalent accumulation mechanism correctly.
[Accelerate gradient accumulation guidance](https://huggingface.co/docs/accelerate/v1.6.0/en/usage_guides/gradient_accumulation).

Use attention and logits implementations supported by the pinned DFlash/model
versions. Keep SDPA as a reference. Add a faster backend only after output,
mask, cache, and loss checks. Do not assume an optimized serving engine supports
this pinned model or that changing it preserves near-tie greedy decisions.

Use the CPU pool for code checks. Write rank-specific JSONL shards and merge
them by immutable record IDs. One coordinator writes stage and checkpoint
metadata atomically. Workers must not append to one shared mutable JSON file.

Use all available GPUs for prompt shards during generation phases. Parallel
quality jobs can share the node across separate GPUs. Single-request speed
tests require exclusive use of each measured GPU, warmup, and a recorded GPU
assignment. Pair base and adapted runs on the same GPU and alternate order.

## 8. Decoder correctness gate

The latest MDPD report did not establish exact AR/spec output agreement. Do not
assume it was only BF16 rounding. Before a long collection run:

1. Run original-target and zero-adapter controls on fixed short prompts.
2. Save the first divergent prefix and logits for every mismatch.
3. Check cache positions, masks, offsets, EOS handling, and output censoring.
4. Compare block versus single-token calculations with more stable arithmetic.
5. Require no unresolved algorithmic mismatch. Keep known precision-only
   differences explicitly recorded; the benchmark must not call them exact.

Use a validated reference verifier for collection if the fast path fails. If no
correct reference exists, stop the main run and issue a diagnostic report.
Do not relax the acceptance rule to improve the headline acceptance rate.

For each saved adapter, distinguish unmerged training inference, merged BF16
inference, and the reference target. Merge into a separate evaluation instance.
Never rely on BF16 merge/unmerge to restore original base tensors in the trainer.

## 9. Training stages and intermediate benchmarks

| Stage | Required work |
|---|---|
| Preflight | Read manifests; verify hashes and splits; run CPU tests; validate sandbox and decoder; profile the H100 node. |
| Baseline | Evaluate original target with the pinned H100 stack; cache paired development and full benchmark results. |
| Data build | Collect the 10,000-prompt pool; check candidates; build ordinary anchors and persistent labels. |
| Offline warm start, steps 1-128 | Fixed checked pool; CE plus both preservation terms; no adapter reset afterward. |
| Refreshed stages, steps 129-1,024 | Same loss and optimizer; refresh after each 128-step stage; monitor and benchmark as below. |
| Selection | Select using development acceptance, development quality, and merged drift. Freeze the selected checkpoint before final tests. |
| Final evaluation | Paired full quality tasks, functional coding, repeated speed, exactness, and final report. |

Stop at 1,024 updates or earlier if the drift/quality gates fail or there are
three consecutive 128-step stages without development improvement. The limit
defines a bounded complete experiment; it does not prove convergence. Preserve
the best eligible checkpoint, including the original model as a fallback.

### Monitoring and benchmark schedule

- **Every 32 steps:** training acceptance, loss components, gradient norms,
  clipping, unique exposure, and monitor drift. Save resumable state.
- **Every 128 steps, including warm-start completion:** score a fixed 512-block
  development set, fresh rollouts from 128 development prompts, and completed
  math/code development answers. Use equal prompt groups for paired comparisons.
- **Steps 0, 128, 512, and 1,024 when reached:** repeated speed check on 32 fixed
  development prompts, three repeats, with both base and adapted AR/spec paths.
- **At stage boundaries:** compute merged mean and pooled upper-tail KL by
  domain and source; check short paired generations. Do not select only on
  unmerged metrics when deployment uses merged weights.
- **Final selected checkpoint:** the complete final evaluation below. Reuse an
  identical previous evaluation only when model, stack, workload, and settings
  hashes match exactly.

Use the provisional mean forward-KL limit of 0.0005 nats/token and top-10% mean
limit of 0.005, separately by domain. Do not pool domains to hide a regression.
If a training-monitor gate fails, restore model, optimizer, scheduler, sampler,
and RNG state from the prior eligible stage; reduce LR and retry at most twice.
Rollback sampling must be deterministic. Log retries and count their compute.

Use the monitoring split for update control and development for selection.
Keep final quality data out of both. Small intermediate task samples are
diagnostics; do not claim they certify the one-percentage-point quality limit.

## 10. Final benchmarking and acceptance criteria

Run the original target and selected merged target with identical task versions,
prompts, decoding settings, and caps. Complete these declared suites:

- ARC-Challenge: full configured evaluation split.
- HellaSwag: full configured evaluation split.
- WinoGrande: full configured evaluation split.
- GSM8K: full test set, with a declared sufficient generation cap and saved
  strict/flexible answer filters. Do not silently compare different filters.
- MBPP: the full pinned sanitized test set, with isolated functional tests and
  saved per-example results. State the precise prompt/extraction protocol.

The existing setup expects 1,172 ARC, 10,042 HellaSwag, 1,267 WinoGrande, 1,319
GSM8K, and 257 MBPP examples. Confirm counts from the pinned manifests before
the run. If a source or task revision differs, disclose it and rebuild the
matched baseline. Training code datasets must not include these test problems.

Run final timing on at least 128 fixed, domain-balanced prompts, three paired
repeats, and a 1,024-token cap. Use single-request latency/throughput as the
primary setting. If serving throughput at concurrency 4 or 8 is measured,
report it separately. Freeze conversation histories for multi-turn workloads.

Compare original AR, original DFlash, adapted AR, and adapted DFlash. Report
accepted draft prefix length, acceptance numerator/denominator, complete-block
rate, committed tokens per target call, prefill/decode/end-to-end time, output
length, truncation, GPU memory, and exact AR/spec token agreement. Report raw
block traces separately from statistics corrected for EOS/output-cap censoring.

Use paired, prompt-clustered uncertainty for quality and speed. Timing repeats
are not independent training seeds. Report correct-to-incorrect and reverse
changes per task. A zero-width bootstrap interval from no observed changes is
not a general quality guarantee; include a suitable one-sided bound.

The success target is at least 5% higher end-to-end speculative throughput,
with the paired interval excluding no improvement, while each declared task
has at most one percentage point degradation and measured drift gates pass.
Report point-estimate compliance separately from statistical noninferiority.
An exact-decoding claim additionally requires output agreement in the declared
execution mode. A smaller or uncertain gain is a negative or inconclusive
result, not a reason to change the thresholds after the run.

The saved MDPD cycle-01 adapter can be an additional control on the same H100
workload. Do not compare its RTX 3090 timings directly with H100 measurements.
This protocol has changed data and exposure, so it is not a loss-only ablation
against the historical MDPD run.

## 11. Modules, interfaces, and resumability to implement

Suggested new modules:

- `scripts/ctce_data.py`: split manifests, source adapters, collection shards,
  candidate filters, checks, and persistent teacher archive.
- `scripts/ctce_loss.py`: masked hard-label CE and protected full-vocabulary KL.
- `scripts/train_ctce.py`: single-GPU/DDP training, warm start, refresh, monitors,
  stage checkpoints, rollback, and resume.
- `scripts/run_ctce.py`: resource-aware phase orchestration and evaluation jobs.
- `scripts/report_ctce.py`: paired metrics, costs, failures, and final report.
- `configs/ctce-h100.json`: the fixed protocol settings and hardware overrides.

Expose `--config`, `--run-name`, `--resume`, `--dry-run`, and a short smoke mode.
Add a `--profile-only` mode that cannot promote its disposable adapter. Honor
launcher `LOCAL_RANK`, `RANK`, and `WORLD_SIZE`. Keep launch commands in the
new runbook only after these entry points exist and their help output is checked.

Checkpoint model/optimizer/scheduler state, all RNG states, data cursors, sampler
state, archive version, completed jobs, and budget counters. Resume must reject
changed model, data, loss, or split identities unless explicitly forked to a new
run. Resume partial evaluations by immutable example ID and settings hashes.
Write outputs atomically and never overwrite the original weights or prior runs.

Keep the protocol configuration separate from machine storage and launcher
settings. Loss code must not read files, launch jobs, or choose devices. Data
modules must accept explicit model and storage interfaces. Orchestration must
call collection, training, and evaluation through separate entry points with
versioned manifests. Save artifact paths relative to their declared root, plus
content hashes. Resolve them on the destination instead of restoring source
host absolute paths. Save CPU-loadable state and map tensors to the selected
device at load time. Test resume after moving a run to another directory.

The final report must state whether the run finished the full protocol, stopped
at a gate, or exhausted its budget. Include the selected checkpoint, every
missing benchmark, and whether any fallback remains untrained.

## 12. Required tests

Add tests that can detect consequential errors:

1. Only approved edit rows receive CE; changing padding or unchecked labels
   cannot change CE. Empty masks have defined behavior without NaNs.
2. Logit/token alignment matches the online decoder at exact draft prefixes.
3. No p0-preservation label conflicts with a persistent approved edit context.
4. A solved edit survives refresh, and sparse fresh data can use valid replay.
5. Zero-adapter reference KL is zero within the declared arithmetic tolerance;
   the reference and drafter cannot receive parameter updates.
6. Single-process and DDP/accumulated gradients match for unequal token counts.
7. A resume or rollback reproduces the next update and data selection.
8. Final-test examples cannot enter collection, teacher checking, or replay.
9. Merge evaluation cannot modify the training base or immutable reference.
10. Code checks reject missing tests, incomplete outputs, timeouts, and interface
    errors. Both APPS input modes and MBPP interfaces have representative cases.
11. EOS and output-cap censoring give correct acceptance denominators.

Run these tests before an H100 smoke update. Then fit a small checked set and
confirm an actual greedy-decision change survives merging. Use a disposable
adapter for smoke tests. Do not count smoke updates as main-run training.

## 13. H100 hours: estimate and calibration

**Initial allocation recommendation: 40-100 H100 GPU-hours for one complete
seed, including collection, checks, training, intermediate benchmarks, and
full final evaluation.** This is an engineering estimate, not an H100 result.

| Available hardware | Planning wall time | Allocated GPU-hours if all GPUs stay reserved |
|---|---:|---:|
| 4 x H100 80 GB | 10-20 hours | 40-80 |
| 8 x H100 80 GB | 6-12 hours | 48-96 |

Eight GPUs need not halve wall time. Stage barriers, code tests, short generation
jobs, and single-request timing reduce utilization. Release or repurpose idle
workers only when the orchestration and scheduler support accurate accounting.
Do not run competing work on a GPU during its speed benchmark.

The estimate assumes the following workload, with all token counts aggregated
over the run rather than per GPU:

- 10,000 initial training prompts, up to seven refresh collections, plus held-out
  monitor/development prompts: approximately 4-8 million committed output tokens.
- Candidate checks: approximately 6-12 million continuation output tokens across
  both branches. Candidate yield and completion length are major uncertainties.
- Training: 1,024 updates x 32 pairs x two contexts x mean 1,536 input tokens,
  or approximately **100.7 million processed context tokens**. This counts
  each input context once, not each reference/student forward separately.
- Intermediate and final evaluation include generation, multiple-choice scoring,
  merged drift checks, and repeated paired timings.

Illustrative per-GPU rate assumptions are 350-650 committed tokens/s for
collection, 200-450 tokens/s for continuation generation, and 3,000-10,000
processed context tokens/s for the complete training step including reference
scoring and both loss streams. **These rates have not been measured here.**
Padding, full-vocabulary logits, backend compatibility, or CPU starvation can
make them lower. Training speed is not inferred from H100 peak FLOPS.

| Component | Estimated useful GPU-hours |
|---|---:|
| Preflight, profiling, and smoke work | 1-3 |
| Initial rollouts and refresh collections | 2-7 |
| Paired continuation generation | 4-17 |
| CE training with reference preservation | 3-10 |
| Intermediate evaluation | 2-5 |
| Full final evaluation | 4-10 |
| Checkpoint/model-load overhead | 2-4 |
| Total before contingency | 18-56 |

Rounding plus 25% contingency gives approximately 25-70 useful GPU-hours.
The 40-100 allocation range allows additional reservation time for partially
used nodes, CPU checks, and barriers. It excludes engineering/debugging time,
queue waits, large hyperparameter sweeps, and multiple independent seeds. It
also excludes an unbounded search for enough checked code examples. Failed
coverage gates must be reported rather than consuming unlimited GPU time.

For comparison, NVIDIA specifies H100 SXM with 80 GB memory; the actual form
factor and interconnect still need inspection. Hardware specifications do not
determine this pipeline's observed rates.
[NVIDIA hardware reference](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html).

### Replace the estimate before the full run

Spend the first 20-30 minutes profiling representative short, medium, and long
contexts across the node. Measure collection, paired continuations, sandbox
checks, full training updates, merged evaluation, and model load time. Include
warmup separately. Record actual throughput and a slow-case estimate.

For each GPU-bound phase use

\[
H_{\rm GPU}=\frac{N_{\rm tokens}}{3600\,r_{\rm perGPU}},
\qquad
T_{\rm wall}\approx\frac{N_{\rm tokens}}
 {3600\,r_{\rm perGPU}\,G\,\eta},
\]

where G is the number of workers and eta is measured scaling efficiency.
If throughput is already measured for the whole node, do not multiply by G
again. Use observed examples/second for CPU checks and multiple-choice jobs
when token throughput is not a useful predictor. Count reference-forward cost
in the measured training rate, not as an unexplained extra factor.

Write `cost-estimate.json` after profiling with workload counts, rate units,
scaling, GPU-hours, wall time, confidence ranges, and exclusions. Print the
revised estimate before launching the long stages. Save actual per-phase GPU
allocation intervals and token counters for the final estimate-versus-actual
comparison. Use a declared compute limit; if it expires, preserve a checkpoint
and finish the reserved reporting/evaluation work without claiming completion
of tests that were skipped.

## 14. Disk space, portable paths, and server transfer

### 14.1. Disk space

The files needed for this project use **9.16 GiB**. The current `viplol` Conda
environment uses approximately **6.9 GiB** more. Allow at least **20 GiB** to
copy the present state and install a similar environment, without a new run.

| Present files | Size |
|---|---:|
| Qwen3-4B snapshot | 7.507 GiB |
| DFlash snapshot | 1.001 GiB |
| Saved adapters and training states | 0.225 GiB |
| Project datasets and caches | 0.392 GiB |
| Reports, artifacts, local checkpoints, and source | About 0.030 GiB |
| Total, excluding the environment | 9.155 GiB |

These are logical file sizes. Links are not counted twice. Filesystem allocation
can differ. The shared data directory also has ImageNet data for other work.
Do not copy that directory in full for this experiment.

For one planned CTCE run on **4–8 H100 80 GB GPUs**, reserve **150 GiB of free
disk space** before transfer and installation. This is a storage allowance,
not a measured CTCE result. GPU memory and disk space are separate quantities.

| Planned allocation | Allowance |
|---|---:|
| Target, drafter, and existing adapters | 10 GiB |
| Environment, package downloads, and install cache | 20 GiB |
| Training datasets and dataset cache | 20 GiB |
| Rollouts, checked continuations, token records, and replay | 30 GiB |
| Development/final benchmark outputs and logs | 10 GiB |
| LoRA checkpoints, optimizer state, and resume metadata | 1 GiB |
| At most two optional merged model exports | 16 GiB |
| Temporary files and reserve | 43 GiB |
| Total | 150 GiB |

Share the immutable model files and dataset cache across workers on one node.
Do not create a complete copy for each GPU. Separate worker output shards.
For separate servers with local disks, each server needs its own model and
environment storage. Rollout and cache sizes depend on record formats, context
lengths, candidate yield, and retention. Measure these during the initial profile.

Store token IDs and compact scores. Do not save full-vocabulary logits by
default. For example, 10 million rows × 151,936 vocabulary entries × 2 bytes
requires about **2.76 TiB**, before metadata. FP32 needs twice that space.
Compute reference logits in chunks during training. Delete disposable scratch
files only after their required records are saved. Keep selected adapters,
resume states, split manifests, checks, and benchmark evidence.

Inspect current usage with:

```bash
conda run -n viplol python scripts/manage_workspace.py storage
```

This command excludes the environment and unrelated projects. It does not follow
symbolic links. Keep configured storage roots separate to avoid double counting.

### 14.2. Module boundaries

| Module or directory | Responsibility |
|---|---|
| `scripts/workspace_paths.py` | Resolve machine paths; standard library only; no downloads or directory creation. |
| `workspace.local.json` | Optional machine settings; excluded from source bundles and Git. |
| `configs/model-sources.json` | Pinned model identities, independent of installation paths. |
| `configs/dflash-source.json` | Vendored DFlash revision and file hashes; no Git executable needed at runtime. |
| `scripts/common.py` | Shared paths, model loading, JSON output, and relative checkpoint links. |
| `scripts/manage_workspace.py` | Path display, disk report, file checks, source packaging, link repair, and script launch. |
| `scripts/*loss.py`, `scripts/speculation.py` | Loss and decoding code. |
| `scripts/*training.py`, evaluation scripts | Existing experiment implementations. |
| `configs/` | Experiment settings, separate from machine storage settings. |
| `models/` and `data/` outside the repository | Large runtime inputs and model outputs. |
| Repository `results/`, `artifacts/`, `checkpoints/` | Reports, job records, and convenience links or local checkpoints. |

Keep new CTCE data, loss, training, orchestration, and reporting modules separate,
as specified in section 11 of this file.
Import the shared path resolver. Do not add usernames, host paths, fixed GPU
counts, or local Conda executable paths to experiment code.

### 14.3. Path configuration

The default layout works without a configuration file:

```text
work/
  target-drift/                 # This source tree
  models/
    Qwen3-4B/
    Qwen3-4B-DFlash-b16/
    target-drift/               # Adapter runs
  data/
    target-drift/               # Datasets, caches, and run data
```

On the present machine, these defaults match `AGENTS.md`:
`/home/vipen/Documents/viplol/models` and
`/home/vipen/Documents/viplol/data/target-drift`.

On another server, copy `workspace.example.json` to `workspace.local.json`.
Set a common storage parent, for example:

```json
{"storage": "/scratch/target-drift-work"}
```

This selects `/scratch/target-drift-work/models` and
`/scratch/target-drift-work/data/target-drift`. Independent overrides also work:

```json
{"models": "/mnt/weights", "data": "/mnt/datasets/target-drift"}
```

Resolution order for each field is: environment variable, local JSON field,
default. Variables are `TD_STORAGE`, `TD_MODELS`, and `TD_DATA`. **`TD_DATA`
names the project data directory itself**, including `target-drift` if used.
`TD_WORKSPACE_CONFIG` selects another JSON configuration file. JSON relative
paths use that file's directory. Environment relative paths use the code root.
Neither depends on the shell's current directory.

Existing `HF_HOME`, `HF_DATASETS_CACHE`, and `HF_MODULES_CACHE` environment
overrides remain effective. Remove stale overrides when moving machines.
Reports and job artifacts remain under the code root; their paths are not
independently configurable in the existing scripts.

### 14.4. Create and transfer the source bundle

From the current repository:

```bash
conda run -n viplol python scripts/manage_workspace.py bundle --output dist/target-drift-ctce-v1-source.tar.gz
```

The command refuses to replace an existing archive. Use a new filename for a
later bundle. It includes source, configuration, tests, documentation, and the
vendored DFlash code. It excludes model weights, datasets, run outputs, Git
metadata, Python caches, and machine configuration. A SHA-256 manifest detects
changed or missing source files after extraction.

Transfer that archive with the following directories when their contents are
needed. Preserve the directory structure and symbolic links.

- Required model snapshots: `models/Qwen3-4B` and `models/Qwen3-4B-DFlash-b16`.
- Saved adapters: `models/target-drift`.
- Project data: `data/target-drift`, including its manifests and cache.
- Historical results: repository `results`, `artifacts`, and `checkpoints`.

An archive containing source alone is sufficient for a fresh setup that will
download its inputs. It is not a backup of completed experiments. Do not copy
the Conda environment as the installation method; recreate it on the new host.

### 14.5. Set up the destination

Use a Linux server with a suitable NVIDIA driver. Extract the source archive
into the chosen work directory, then run these commands from `target-drift`:

```bash
conda env create -f environment.yml
conda activate viplol
python scripts/manage_workspace.py verify-bundle
python scripts/manage_workspace.py show
python scripts/manage_workspace.py relink-checkpoints
python scripts/manage_workspace.py relink-checkpoints --apply
python scripts/manage_workspace.py check
python -m unittest discover -s tests -p 'test_*.py'
```

Use the existing `viplol` environment if it already has the required packages.
`environment.yml` pins Python and the main packages; it is not a complete
transitive lock. Check the installed CUDA build and driver on the destination.
Save a resolved environment lock for the actual H100 run after its smoke tests.
The code-test sandbox also needs the Linux `bwrap` executable and usable user
namespaces. The file check does not test CUDA, the sandbox, full weight hashes,
or GPU performance.

The link command repairs only links whose model directories exist. It refuses
to replace real checkpoint directories. Relative links survive a move of the
whole default layout. Run link repair again if code and models move separately.
Old absolute paths in historical reports are provenance, not current settings.
Keep those reports unchanged.

If models or datasets were not transferred, use the existing setup scripts:

```bash
python scripts/manage_workspace.py run download_models.py
python scripts/manage_workspace.py run prepare_data.py
```

Check the displayed roots before downloading. New downloads use pinned model
identities from `configs/model-sources.json`. Historical artifact manifests
are no longer used to choose installation paths.

### 14.6. Launch and resume limits

The launcher uses the active Python interpreter and sets the working directory
to the code root. It forwards script arguments unchanged. Thus a command can
run from any shell directory, for example on a destination where the code is
installed at `/srv/work/target-drift`:

```bash
conda run -n viplol python /srv/work/target-drift/scripts/manage_workspace.py run evaluate_quality.py --limit 4 --output results/base-smoke.json
```

Run GPU smoke tests before a full experiment. The existing loaders use one
visible GPU; select it with `CUDA_VISIBLE_DEVICES`. CTCE DDP and resource
orchestration still need implementation. This path refactor does not add them.

For a new run, use a new run name and review the configuration. Historical MDPD
configurations can contain expired Unix deadlines and bootstrap run names.
Do not launch a copied historical config without checking those fields.

Copying saved states does not create training resume support. Existing prefix
and MDPD runs do not provide complete optimizer-step resume across arbitrary
phases. Use their documented continuation behavior. CTCE must save portable
relative artifact references and model/data hashes, then prove exact resume
with a test before a long run. This remains a CTCE implementation requirement.

## 15. Pinned model and environment definitions

Use these exact model identities from `configs/model-sources.json`:

```json
{
  "Qwen3-4B": {
    "repo_id": "Qwen/Qwen3-4B",
    "revision": "1cfa9a7208912126459214e8b04321603b3df60c"
  },
  "Qwen3-4B-DFlash-b16": {
    "repo_id": "z-lab/Qwen3-4B-DFlash-b16",
    "revision": "b74e3a329c4d963783143b1e970d95b002be72bd"
  }
}
```

Use vendored DFlash revision
`94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756`. File hashes are in
`configs/dflash-source.json`; the workspace check verifies them without Git.
The trainable target starts from the original model, with a zero-update LoRA
adapter. The saved MDPD adapter is an optional evaluation control only.

The starting `environment.yml` is:

```yaml
name: viplol
channels:
  - conda-forge
dependencies:
  - python=3.11
  - pip
  - pip:
      - torch==2.6.0
      - -r requirements.txt
```

The starting `requirements.txt` is:

```text
# Keep the existing torch 2.6.0+cu124 installation in the viplol environment.
transformers==4.57.6
peft==0.18.1
lm_eval[hf]==0.4.13
huggingface-hub==0.36.2
datasets==5.0.1
rich==14.3.3
loguru==0.7.3
```

Run environment creation from the code root so that the requirements path
resolves. Keep a working existing environment if it meets the requirements.
Record the actual PyTorch CUDA build, NVIDIA driver, Accelerate version, and
all resolved package versions. Do not treat this list as a complete environment
lock. Pin any H100 changes and rerun the affected correctness checks.

Existing dataset identities are recorded in the project data manifests. Resolve
and freeze revisions for added training sources before collection. The APPS
source is a proposed addition; this document does not assign it an unverified
revision or assume its adapter is implemented. Save source revision, raw-file
hashes, conversion code hash, split membership, counts, and tokenizer identity.
Reject a resume when these identities differ from the saved run.

## 16. Implementation invariants and delivery checklist

### Loss and distributed reduction

Implement the three losses as separate sums and counts. Return those sums and
counts from the loss module so tests and logs can inspect each component.
Compute log-softmax, KL, and reductions in FP32. Keep trainable LoRA parameters
and optimizer state in FP32, with BF16 autocast for supported computation.
Disable gradients on both the original reference and drafter.

For one accumulation window, let N_c be the global valid-row count for component
c across all ranks and microbatches. With standard DDP gradient averaging over
G ranks, scale each local summed loss by `weight_c * G / N_c`. Sum the window's
contributions without a second division by accumulation steps. If the framework
performs that division automatically, compensate explicitly and test the result.
Reduce detached counts before backward. Do not replace this with means of local
means. Define a zero-count component as zero without division by zero. A window
with no checked edits must not count as a successful CE update; log and refill
or stop under the declared data gate.

Chunking the KL must also control retained autograd memory. Do not compute and
retain a full `[batch, sequence, vocabulary]` tensor for every microbatch before
backward. Test peak memory with the longest permitted contexts. Match the
unchunked loss and gradients on a small fixture.

### Stage and artifact contract

Represent stage transitions explicitly:

```text
preflight -> profile -> baseline -> initial_collection -> checked_archive
          -> warm_start -> development_check
          -> [refresh -> train_128_steps -> development_check] repeated
          -> freeze_selection -> final_evaluation -> final_report
```

A failed gate writes its status, reason, last valid checkpoint, and completed
job IDs. It must not be marked as a completed successful experiment. Reserve
compute time for final evaluation and reporting. Include failed attempts and
rollback work in cost accounting.

Use a versioned run manifest with these fields:

- Protocol ID, run ID, seed, and resolved protocol configuration hash.
- Source and vendored code hashes; model/tokenizer revisions and weight hashes.
- Dataset, split, checker, prompt-template, and archive identities.
- Environment, device topology, precision, backend, and decoding settings.
- Stage, optimizer step, completed jobs, selected checkpoint, and gate results.
- Relative artifact references with their root type: models, data, or code.
- Collected, checked, trained, and evaluated token counters, with separate units.
- GPU allocation intervals, wall time, disk use, retries, and budget remaining.

A checked-label record must distinguish the observed rollout from the proposed
forced prefix and from the completed-answer check. Keep immutable record IDs.
Record the decoder and collector checkpoint so a change in context distribution
is visible. Do not count repeated checks as new unique training examples.

A resumable checkpoint must include every state in section 11. Write to a
new temporary path, finish the write, then atomically publish the checkpoint
manifest. Do not expose a partly written checkpoint as complete. Keep at least
the current resumable state and the best eligible checkpoint. Move a copy to a
new directory and verify that its next update matches an uninterrupted run
within the declared deterministic tolerance. Cross-hardware numerical identity
must not be assumed; report changes in hardware or distributed topology.

### Completion requirements for the coding agent

1. Inspect the existing modules in section 2. Preserve prior run records.
2. Implement the modules and CLI contract in section 11. Keep machine settings
   separate from the experiment configuration. Add no private host paths.
3. Add the tests in section 12, including relocation and distributed reduction.
4. Run CPU tests, then a disposable H100 smoke run. Verify decoder correctness,
   task-check isolation, trainable scope, frozen weights, and merged behavior.
5. Profile the actual 4- or 8-GPU node. Save throughput, memory, storage growth,
   coverage yield, and the revised cost estimate before the long stages.
6. Run the fixed offline warm start and continued CE stages, with intermediate
   benchmarks and explicit stop gates. Preserve optimizer state across stages.
7. Freeze checkpoint selection before final quality tests. Complete all declared
   evaluations or list each missing result and why it is missing.
8. Produce `results/<run-id>/final-report.md`, per-example results, paired
   comparisons, the selected adapter manifest, and actual resource costs.
9. Add verified launch, profile, resume, and report commands to this file after
   the new CLI exists. Do not publish placeholder commands as working commands.
10. Produce a new source bundle with this file and the tested implementation.
    Verify its manifest after extraction. Transfer runtime files separately.

The final report must distinguish an acceptance gain, a throughput gain, and
quality preservation. Report each separately. A completed negative experiment
is valid. An untrained fallback, a partial benchmark, or an unresolved decoder
mismatch must be stated directly.

## 17. Active plan without H100s: CTCE-Lite

Updated: 19 October 2026. Experiment ID: `ctce-lite-v1`.
Proposed run: `ctce-lite-v1-s17-r01`. Status: plan only; no new run started.

### 17.1. Hardware and evidence

H100 GPUs are unavailable. The previous local experiments used one RTX 3090
with 24 GB. The MDPD report records 9.239 GiB peak allocated training memory.
That measurement excludes allocator reserves and driver memory. It shows that
this narrow adapter experiment previously fit on a consumer GPU. It does not
predict memory for different context lengths, batches, or model replicas.

The current `nvidia-smi` check failed to communicate with the NVIDIA driver.
Confirm the available GPU and a working CUDA environment before execution.
Do not conclude that there is no physical GPU from this failed check. Do not
change drivers or start a paid GPU job as part of this planning step.

Use a single 24 GB GPU as the provisional design target. If no GPU is available,
perform the saved-record audit and CPU tests first. Training and new throughput
measurements require access to a suitable working GPU. Do not substitute CPU
throughput for the intended GPU deployment measurement.

### 17.2. What must improve

The objective remains faster speculative generation at acceptable task quality.
A small training loss or more acceptance on the fitting set is insufficient.
Our prior run changed held-out acceptance by only three tokens in 72 blocks.
Its throughput change was inconclusive. More compute alone does not resolve
weak generalization, sparse checked labels, or a decoder correctness problem.

DFlash uses target hidden features to condition its parallel proposals.
[Primary reference: DFlash](https://arxiv.org/abs/2602.06036).
Our pinned drafter taps are [1, 9, 17, 25, 33], and adapters are in layers 34/35.
Keep that scope. For the same token prefix, the frozen earlier layers retain
the same features under the same numerical execution. New generated prefixes
can still change the drafter inputs. This is an architectural reason for the
narrow adaptation scope, not a guarantee of better acceptance.

Use the following approximation only to interpret measurements:

\[
R_{decode} \approx \frac{E[C]}{E[T_{round}]}, \qquad
\frac{R_{new}}{R_{base}} \approx
\frac{E[C_{new}]}{E[C_{base}]}
\frac{E[T_{round,base}]}{E[T_{round,new}]}.
\]

C is committed tokens per round, including the target contribution. Measure it
from the actual decoder. T includes drafting, verification, and round overhead.
For the simple case C = 1 + A, a move from A = 2.74 to 2.94 corresponds to about
5.3% higher decode throughput if round time stays constant. This is an
illustration, not a forecast. Prefill, output length, EOS, and numerical changes
can change the measured end-to-end result. Never substitute fixed-block
validation acceptance for online committed tokens in this calculation.

### 17.3. Smaller experiment settings

These settings override the large-run settings for this diagnostic only:

| Item | CTCE-Lite setting |
|---|---|
| Hardware | One working 24 GB GPU, subject to confirmation and smoke test |
| Models | Same pinned Qwen3-4B and DFlash; non-thinking, greedy, BF16 |
| Adapter | Fresh rank-8/alpha-16 LoRA, `o_proj`/`down_proj`, layers 34/35 |
| Loss | Same 0.5 checked CE + 0.25 block KL + 0.25 ordinary-anchor KL |
| Reference | Original target, evaluated with adapters disabled under `no_grad` |
| Microbatch | One edit/anchor pair, with the two contexts processed sequentially |
| Accumulation | Four pairs per optimizer update; no DDP |
| Context cap | 3,072 tokens; report all exclusions |
| Rollout/check caps | 512/2,048 new tokens, within the total context cap |
| Optimizer | Same AdamW and clipping; initial LR 3e-5 |
| Schedule | Eight-step warmup; cosine decay to 3e-6 at step 256 |
| Offline warm start | 64 updates on the checked archive |
| Continued training | Up to three further 64-update stages; 256 total maximum |
| Refresh | Up to 64 training prompts per stage; keep solved edits in replay |
| Drift monitor | Every 16 updates; keep the original mean/tail KL limits |
| Development check | Step 0 and every 64 updates; inspect merged behavior |
| Initial compute limit | Eight allocated GPU-hours, including diagnostic evaluation |
| Evaluation reserve | Stop collection/training with two hours of that limit left |
| Disk allowance | Plan for 50 GiB including current files, environment, and pilot outputs |

The eight-hour value is a stop budget, not a measured completion-time estimate.
Profile collection, checking, training, and timing for 20–30 minutes first.
Reduce the number of stages if the budget cannot cover them. Do not silently
skip the report or mark an unfinished evaluation as complete. The full final
quality suite is a later allocation if this pilot produces useful evidence.
The 150 GiB and 40–100 H100 GPU-hour estimates above apply to the original
large run, not this diagnostic.

Keep one base model on the GPU for training. A disabled adapter supplies the
reference without a second full base replica. Do not merge into that instance.
Unload the drafter during training-only work if needed. Use a separate evaluation
process or unload and reload models for merging. Chunk full-vocabulary KL and
avoid full-sequence logits where only selected rows are needed. Quantization
is not required by the previous memory result; changing it would require new
baseline and decoder checks.

### 17.4. Spend the data budget on checked decisions

Audit existing records before generating new ones. The prior report lists 175
selected records, of which 170 were math and five were code. These are not
175 automatically reusable CTCE training labels. Check partition, source group,
reference identity, complete prefix, masks, checks, duplicates, and leakage.
Apply the CE eligibility criteria again. Exclude all validation, monitor, and
final-test groups. Do not use the reported total as the usable training count.

Start with math edits and retain ordinary math/code/general preservation
anchors. Five checked code records are too few for a credible code-edit study.
Treat any first gain as specific to the tested math workload. Test other domains
for regressions, but do not claim broad quality preservation from this pilot.

Aim for 128–256 unique checked training blocks. Require at least 64 blocks from
32 distinct training prompts before a main pilot; otherwise run only a labelled
fitting diagnostic. These replace the large-run coverage gates for CTCE-Lite.
Allow at most 256 additional training prompts in the initial collection pass.
Keep the same first-reachable-rejection, rank <= 5, gap <= 0.5, and completed-
answer checks. Prefer candidates that unlock more accepted prefix tokens per
check; keep the CE loss unweighted. Record the sampling rule and resulting mix.
Do not train on arbitrary later mismatches that an earlier rejection prevents
from being reached. Do not force a label during the speed benchmark.

Replay all valid solved edits. Fill a short fresh-data batch from the archive
instead of stopping because a fixed fresh/replay quota is not met. This directly
addresses the earlier run's 31-versus-32-block stopping condition. Count unique
prompt exposure and repetitions. Repetition cannot substitute for generalization.

Before optimization, inspect existing held-out blocks for reachable near-tie
rejections and possible extra accepted prefix tokens under a single intervention.
Use this only as a diagnostic of local opportunity. Do not make training labels
from held-out blocks, and do not call this simulated gain an end-to-end bound.

### 17.5. Development gates and speed measurement

Use whole prompt groups for train, monitor, and development separation. Build
fixed sets from training-source holdouts: 48 monitor prompts (16 per domain)
and 96 development prompts (32 per domain). Reuse prior holdouts only within
their original role, with provenance. Exclude every prior held-out group from
training. Keep final-test inputs out of the iterative selection process.

Measure actual development rollouts as well as fixed-block acceptance. Run
math answer checks and code functional checks on the development generations;
general-language examples supply measured drift and protected NLL diagnostics.
Report truncation and changes in task correctness. Reject a stage that fails
the existing merged mean/tail KL gates. For this small pilot, treat any observed
correct-to-incorrect development task change as a review/stop gate, rather than
claiming that a tiny sample can certify a one-percentage-point quality budget.
Rollback state consistently; allow at most two retries within the same budget.

At step 0 and each stage boundary, time 32 fixed development prompts: 16 math,
eight code, and eight general. Use three alternating base/adapted repeats,
matched caps and settings, and exclusive GPU use. Save results by domain and
for the complete workload. Compare base AR, base DFlash, adapted AR, and adapted
DFlash. Resolve algorithmic AR/spec mismatches before the long run. Disclose
precision-only differences; do not claim output identity when it fails.

Select the eligible stage with the best measured development end-to-end DFlash
throughput; use acceptance as an explanation and retain the earlier stage on
a tie. Stop after two consecutive stages without an eligible throughput gain.
Do not change the loss or expand the adapter mid-run to rescue a flat curve.

If an eligible checkpoint has at least a 5% development throughput gain, freeze
it and test a separate confirmation workload, with at least 64 held-out prompts
and three paired repeats. Report paired prompt-level intervals and task results.
If that confirmation cannot finish within the reserved budget, save it as pending.
A confirmation gain is evidence for this workload, not a full quality guarantee.
Only expand to the complete quality suite in section 10 after this gate passes.
Do not tune again on the confirmation set.

### 17.6. Optional way to reduce repeated training work

If profiling shows repeated frozen-layer forwards are costly, cache the detached
hidden states at the input to layer 34 for fixed training contexts. Reuse them
for the original and adapted last-two-layer passes. Cache the full causal
context, not only the edit row: the last two attention layers still require
all preceding states. Preserve masks, positions, RoPE settings, and exact token
IDs. Key entries by model weights, tokenizer, context, precision, and backend.

For hidden width 2,560, 256 contexts of 1,536 tokens need about 1.875 GiB in BF16
for one boundary tensor each. A separate anchor context per record doubles that
to about 3.75 GiB, before metadata. Do not cache full-vocabulary logits.

This cache is a proposed optimization, not existing functionality. Compare its
logits, gradients, and one optimizer update with the uncached path before use.
A cache only helps repeated contexts; it does not remove new-rollout or checker
cost. It also does not make the serving model faster. Merge the trained LoRA
into a separate target for inference so adapter operations do not erase a small
acceptance benefit.

### 17.7. Decision at the end

Produce a report even if the best selection remains the original model. State
whether the result is a fitting gain, held-out acceptance gain, measured speed
gain, or an inconclusive result. List all missing quality checks. A larger GPU
allocation is justified only after the small run shows useful held-out behavior.
If it does not, revisit candidate yield, generalization, and decoder timing
before increasing the number of training steps.

