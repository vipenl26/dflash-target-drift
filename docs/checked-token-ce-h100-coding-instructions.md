# Checked-Token CE Distillation: H100 coding instructions

The [complete CTCE-v1 experiment file](ctce-v1-experiment.md) supersedes this
document as the coding handoff. It includes this protocol and the storage,
server-transfer, dependency, and implementation details in one file.

Date: 18 October 2026.
Experiment: **Checked-Token CE Distillation (CTCE)**.
Protocol ID: `ctce-v1`. Proposed first run: `ctce-v1-s17-r01`.
Status: implementation specification. No training has been started by this document.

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
logits by default. See the [storage and transfer guide](portability-and-storage.md)
for the measured current size, storage budget, environment file, and transfer
commands.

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
