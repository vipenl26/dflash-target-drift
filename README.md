# Target Drift

**Catalog of every experiment, 10 October to 20 November 2026: [docs/experiment-catalog-2026-11-10.md](docs/experiment-catalog-2026-11-10.md)** (started 10 November 2026, updated 21 November 2026). One entry per run with dates, method, numbers confirmed against the result files, verdict and files. Best result: AUF-trained drafter + delta-4 verifier rule, throughput x1.163 over strict DFlash on the RTX 3090 (13 Nov, 3 passes), -0.22 points accuracy (not significant). Target finetunes give more speed only with larger accuracy loss (LoRA + delta-4 x1.185, -2.90 points; full finetune + delta-4 x1.194, -5.36 points).

**Latest handoff: [complete report, 22-25 October 2026](docs/target-drift-report-2026-10-25.md)**
(25 October 2026). Result: a layer-34/35 LoRA learns near-tie flips, but on
160 benchmark prompts gained and lost draft blocks stay in balance. The best
net acceptance change is +0.4% (95% interval 1.000-1.008), measured with the new
block-replay metric. No adapter passed the drift and correctness gates, and no
wall-clock speedup is established. Derivations: [simple-drift design note](docs/simple-drift-design-2026-10-24.md).

**Previous handoff: [levers-v1 complete report](docs/levers-v1-report-2026-10-22.md)**
(22 October 2026). It documents the diagnosis, the methods, the shared-GPU
protocol, every result of 19-21 October, the implementation, the state at the
stop and how to resume. The chronological log with the protocol decisions is
[docs/drift-levers-plan-2026-10-19.md](docs/drift-levers-plan-2026-10-19.md).
Auto-built tables: `results/levers-v1/report.md`. Status:
`artifacts/levers-v1-status.json` (`stopped-by-user`). Tests: `tests/test_levers.py`.

Summary. Three earlier runs tried to flip near-tie target decisions under a
0.0005 nats/token KL limit and gave no speedup; INT8 quantization moves the
distribution 11 times more than that limit. Sequence-level drift (distill
checked drafter-led trajectories from relaxed verification into a layer-34/35
LoRA) gave the first held-out gain: 1.056x tokens per decoder round on 48
development prompts (95% interval 1.01-1.11), correctness 22 -> 24/32, no
regressions, drift at half the INT8 reference. The gain did not transfer to
the five benchmark sets of the official DFlash evaluator (ratios 0.99-1.005),
and no wall-clock speedup is established because every timing ran beside
another GPU tenant. Feature-side drift was within noise at drift-safe rates.
The armed final round (fresh and official-format data, 96-prompt evaluations,
selection, full quality suites, exclusive speed chain) resumes with
`bash results/levers-v1/resume.sh`.

## Earlier handoffs (historical)

Use the [complete CTCE-v1 experiment and coding instructions](docs/ctce-v1-experiment.md)
as the single handoff. It includes the loss, training stages, benchmarks, module
interfaces, server transfer, storage, and H100 cost estimates. The present
project uses 9.16 GiB, excluding its Conda environment. H100s are unavailable;
section 17 now defines a small single-GPU CTCE-Lite pilot. Its trainer still
needs implementation. The original large-run plan remains a future reference.

Verifier-side LoRA alignment of Qwen3-4B to a frozen Qwen3-4B-DFlash-b16 drafter.
The first experiment uses greedy decoding, BF16, and LoRA rank 8/alpha 16 on
`o_proj` and `down_proj` in target layers 34/35. A 32-step pilot and a 256-step
continuation have completed; the continuation showed no clear speed gain.
The initial loss is described in [docs/loss-discussion.md](docs/loss-discussion.md).
The experimental [prefix loss with constrained drift](docs/prefix-loss-design.md)
is implemented in `scripts/prefix_loss.py` and integrated into
`scripts/prefix_training.py`, with full-block collection and refreshed rollouts.
`train_lora.py` still uses the original margin+KL objective.

The latest experiment is **Minimum-Drift Prefix Distillation (MDPD)**,
experiment ID `mdpd-v1`. It uses minimum-KL teacher distributions for selected
draft prefixes, completed-answer checks, and short training cycles with fresh
rollouts. The [experiment specification](docs/minimum-drift-plan-2026-10-17.md)
records the hypothesis, loss derivation, fine-tuning method, controls, and success
criteria. Run `mdpd-v1-full-s17-r03` completed two 32-step cycles on the RTX 3090.
It selected cycle 1. Fixed validation acceptance increased from 4.555556 to
4.597222 draft tokens/block. The small timing workload measured a 0.6% gain;
it did not establish a useful speed gain or exact AR/spec output agreement.
The selected merged adapter passed the measured drift limits. The complete
one-percentage-point task-quality limit has not been established.
See the [final report](results/mdpd-v1-full-s17-r03/final-report.md).

The completed continuation used `configs/mdpd-overnight-r03.json`; the original
pilot settings are in `configs/mdpd-overnight.json`. The protocol starts with a disposable GPU
smoke check, collects 96 training responses plus separate validation and monitor
responses, and checks completed answers for candidate prefix edits. It compares
hinge, cross-entropy, and projected teachers on 32 checked blocks at two learning
rates. Only a passing fitting test permits expansion to 500 training prompts
and short cycles with fresh rollouts, replay, drift rollback, and development
quality checks. General-language examples supply protection anchors.

The eight-hour limit starts when the GPU becomes free and includes a 90-minute
reserve for final diagnostics. The GPU wait has a separate 12-hour limit.
Original runner status: `artifacts/mdpd-v1-full-s17-r03-status.json`. Logs and reports
are in `results/mdpd-v1-full-s17-r03`. Follow-up checks have a separate status
in that directory's `followup/status.json`. A failed fitting test stops the larger
run. A zero-step selection is reported as a fallback.

Attempt `r01` stopped before any MDPD optimizer step because code prompts did
not specify the function names required by their tests. Its records are kept.
Attempt `r02` supplies the reference function signatures without solution bodies
in both training and functional evaluation prompts.

Attempt `r02` collected 144 responses and 21 checked blocks, with no optimizer
update. Continuation `r03` reuses that data and the same validation/monitor sets.
It reached 32 checked blocks after 115 diagnostic training responses, then
expanded to 500 training prompts. It stopped after two cycles because only 31
fresh and rechecked replay blocks remained, below the required 32. The original
runner finished at 07:13 IST, before its 11:39 IST deadline. Counters in r03
include inherited r02 collection. Later completion checks are recorded separately.

## Overnight prefix-loss run

`configs/prefix-overnight.json` configures a fresh target-only adapter, 400 new
training prompts across math/code/general, 24 held-out validation prompts,
12,000 maximum optimizer steps, and an eight-hour total deadline. Training
reserves the final 90 minutes for quality, distribution-drift, and DFlash speed
diagnostics. The runner saves separate job logs and handles failures and timeouts.
Checkpoints include optimizer and controller states. Resume/replay orchestration
is not implemented; preserve the run configuration, data, and logs.

The 12 October run completed all 12,000 optimizer steps. **No trained
checkpoint met every measured drift budget**, so checkpoint selection retained
the zero-step adapter. Fixed-block held-out acceptance was 3.5208 accepted
draft tokens per block at the start and at the final step. The highest observed
mean was 3.5556 at step 2,304, with several KL budget violations. Quality and
DFlash speed checks used the zero-step adapter; they do not measure the trained
model's quality or speed. See the [overnight result note](docs/prefix-overnight-results-2026-10-12.md)
for the checkpoint table, evidence, and interpretation.

The completed run uses these locations:

- `artifacts/prefix-overnight-20261012-r1-status.json`: pipeline stage and job PIDs.
- `artifacts/prefix-overnight-20261012-r1-training-status.json`: optimizer progress.
- `checkpoints/prefix-overnight-20261012-r1`: link to models under the required model directory.
- `results/prefix-overnight-20261012-r1`: job logs and final diagnostics/report.

The selected checkpoint maximizes fixed-block held-out acceptance within measured
mean/tail KL budgets; it can remain the zero-step adapter if training finds no
qualified improvement. This selection does not establish the one-percentage-point
task-quality budget. Post-training quality checks use 64 examples per task and
are explicitly diagnostic. DFlash checks use the original 32-prompt/512-token
settings and disclose matching prompts, output differences, and timing limits.

## Paths and environment

Follow `AGENTS.md`: models in `/home/vipen/Documents/viplol/models`, datasets in
`/home/vipen/Documents/viplol/data/target-drift`, environment `viplol`.
This machine has a 24 GB RTX 3090. Use short contexts and batch size 1 initially.
The installed Conda environment is `/home/vipen/.conda/envs/viplol`. Use
`conda run -n viplol` or invoke its Python directly:

```bash
cd /home/vipen/Documents/viplol/target-drift
export TD_PYTHON=/home/vipen/.conda/envs/viplol/bin/python
"$TD_PYTHON" -m pip install -r requirements.txt
HF_HUB_DISABLE_XET=1 "$TD_PYTHON" scripts/download_models.py
"$TD_PYTHON" scripts/prepare_data.py
```

Model commit IDs are pinned in `configs/model-sources.json`; dataset commits,
row counts and fingerprints are stored in the shared data manifest. Download
logs are in `artifacts/`. The direct HTTP download mode avoids the stalled Xet
transfer observed during setup. Re-running the download is resumable.

## Evaluate base and LoRA models

First check plumbing with a small run (these scores are not quality evidence):

```bash
"$TD_PYTHON" scripts/evaluate_quality.py --limit 4 --output results/base-smoke.json
"$TD_PYTHON" scripts/evaluate_drift.py --limit 4 --generation-limit 2 --output results/base-drift-smoke.json
"$TD_PYTHON" scripts/check_lora.py --save checkpoints/zero-adapter
"$TD_PYTHON" scripts/evaluate_drift.py --adapter checkpoints/zero-adapter --limit 4 --generation-limit 2 --output results/zero-adapter-drift-smoke.json
"$TD_PYTHON" scripts/benchmark_speculation.py --limit 2 --repeats 1 --max-new-tokens 32 --output results/base-spec-smoke.json
```

The zero-update adapter should produce zero KL, no top-token flips and identical
greedy output. `check_lora.py` asserts that only the four intended projections
contain trainable parameters. It does not train them.

Run the actual matched quality suites after training:

```bash
"$TD_PYTHON" scripts/evaluate_quality.py --output results/base-quality.json
"$TD_PYTHON" scripts/evaluate_quality.py --adapter checkpoints/adapter --output results/adapter-quality.json
"$TD_PYTHON" scripts/compare_quality.py results/base-quality.json results/adapter-quality.json --budget-pp 1 --output results/quality-comparison.json
"$TD_PYTHON" scripts/evaluate_drift.py --adapter checkpoints/adapter --output results/adapter-drift.json
"$TD_PYTHON" scripts/benchmark_speculation.py --adapter checkpoints/adapter --output results/adapter-spec.json
```

Quality tasks: ARC-Challenge, HellaSwag, WinoGrande, GSM8K. Runs use fixed seeds,
non-thinking chat formatting, task-default few-shot settings, greedy generation
and the same dataset revisions. They save per-example outputs and uncertainty
estimates. Check each task's individual score; the provisional budget is at most
1 percentage point degradation per benchmark, not an average across tasks.
The comparator checks point estimates and does not certify statistical safety.

Code coverage currently consists of exact distribution drift on reference MBPP
code and saved generation outputs. MBPP data is downloaded, but functional
pass@1 is not part of the default quality suite. To add it, run the harness's
`mbpp` task in an isolated code-execution environment, with its required code
execution opt-in. This is necessary before claiming coding quality preservation.

## What the drift and speed results mean

`evaluate_drift.py` measures forward and reverse full-vocabulary KL in nats,
argmax flips, reference-text NLL/perplexity by domain, and greedy generation
prefix divergence. Base/adapted logits are compared at exactly the same prefix.
One PEFT model is used: disabling the adapter supplies the immutable reference.
This controls VRAM use without quantization or an extra resident 4B model.

`benchmark_speculation.py` merges LoRA in memory, freezes the drafter, and
compares speculation with autoregressive greedy decoding from that same target.
It asserts token equality, warms up both paths, alternates timing order, and
reports throughput, speedup, accepted draft prefixes and complete-block rate.
A b16 block has 15 proposals plus a target-provided first token. Raw block traces
retain end-of-output censoring information. Timings include prefill and host
loop overhead. SDPA makes the reference benchmark portable; optimized serving
backend and kernel profiling remain later work.

All benchmark test/validation examples and drift contexts are held out from
LoRA training, rollout collection and replay. Use separate training prompts.
The final quality suite should also be distinct from the validation set used
for repeated checkpoint selection; this initial suite is for drift validation.

## Official DFlash baseline and first training pilot

The official evaluator is checked out at upstream commit
`94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756` in `third_party/dflash`.
The current upstream release requires a newer cache API; this revision supports
our Transformers 4.57 environment. `run_dflash_baseline.py` calls its original
benchmark and decoder, redirects caches to the shared data directory, and
captures per-turn results without changing the official speedup calculation.

```bash
"$TD_PYTHON" scripts/run_dflash_baseline.py --samples 32 --max-new-tokens 512
"$TD_PYTHON" scripts/report_baseline.py
```

Datasets: GSM8K, MATH-500, HumanEval, sanitized MBPP, MT-Bench. The baseline
uses greedy non-thinking generation and b16 blocks, with SDPA and BF16 on the
RTX 3090. MT-Bench evaluates both turns. Saved outputs include exact token
agreement checks; precision-related differences must not be described as
identical outputs. The upstream decode timer excludes target prefill and the
first draft prefill, so full generation throughput is recorded separately.
These runs measure speed and acceptance, not task accuracy or pass@1.

The user selected 32 prompts/dataset and a 512-token cap before the initial
LoRA pilot. Once this baseline completes, `run_training_pilot.py` runs a matched
32-example quality diagnostic, collects rejections, trains the pilot, and runs
held-out drift and adapted-quality diagnostics. Artifacts record each stage.
The pipeline stops on errors and refuses to overwrite an existing adapter.

```bash
"$TD_PYTHON" scripts/prepare_training_data.py
"$TD_PYTHON" scripts/collect_near_misses.py
"$TD_PYTHON" scripts/train_lora.py
```

Training uses 96 prompts from the training splits of GSM8K, sanitized MBPP and
Alpaca. Rejections are collected from the frozen original target and drafter,
then rechecked at the exact stored prefix. Rank <=5 and gap <=1 are required;
examples where the reference already chooses the draft token are excluded.
Whole prompt groups are held out for rejection validation, including removal
of their ordinary anchors from training. Benchmark test/validation examples
are not included. Earlier collected training rejections form the initial static
set; iterative refresh and replay are subsequent experiments.

`configs/pilot.json` fixes the initial pilot: margin 0.1, KL weight 10, learning
rate 1e-5, 32 optimizer steps and accumulation 4. Exact forward KL averages
16 spread-out positions per context. Half the KL weight applies on rejection
prefixes (including accepted tokens), and half on ordinary training contexts.
The reference is obtained by disabling adapters in the same frozen base model.
Only the intended 303,104 LoRA parameters are optimized. No parameter of the
base model or drafter is updated.

The quality runs with `--limit 32` are diagnostics. They cannot establish a
1 percentage point quality budget or coding functional preservation. A saved
pilot is an experimental checkpoint, not an approved final model.

Pilot adapter weights and training records live under the configured model
root at `target-drift/margin-kl-pilot`. The project's
`checkpoints/margin-kl-pilot` path links there. Use the `viplol` environment
on the current machine. Historical reports retain their original host paths.

The instrumented `benchmark_speculation.py` also retains both output token
sequences and their exact agreement. Its speedup uses each mode's own output
token count. Use `--require-exact-match` when a strict equality check is desired;
BF16 block and single-token forwards can resolve near ties differently.

To continue from the pilot adapter with a fresh optimizer, replace
`<model-root>` with the path shown by `manage_workspace.py show`:

```bash
"$TD_PYTHON" scripts/train_lora.py \
  --config configs/training-256.json \
  --init-adapter checkpoints/margin-kl-pilot \
  --output "<model-root>/target-drift/margin-kl-continued-256" \
  --status-file artifacts/training-256-status.json
```

This run adds 256 steps using the existing training-only rejection set, saves
adapter weights, optimizer and RNG states every 64 steps, and validates all
97 held-out near misses. Each output directory must be new. The original
frozen base remains the KL reference. The pilot adapter is preserved, and its
optimizer is initialized afresh because the initial pilot did not save it.

The continued checkpoint's speed check uses the same official decoder, prompt
selection, SDPA/BF16 settings and output cap as the original baseline. LoRA is
merged in memory before timing; the source model files and drafter stay fixed.

```bash
"$TD_PYTHON" scripts/run_dflash_baseline.py \
  --adapter checkpoints/margin-kl-continued-256 \
  --reference-dir results/dflash-baseline \
  --samples 32 --max-new-tokens 512 \
  --output-dir results/dflash-continued-256
"$TD_PYTHON" scripts/report_baseline.py --input-dir results/dflash-continued-256
"$TD_PYTHON" scripts/compare_dflash_runs.py
```

The comparison reports original DFlash versus adapted DFlash throughput,
acceptance and output agreement. It checks settings and static input hashes.
MT-Bench second turns can use different histories when first-turn outputs
change; the comparison records how many inputs match. Workload bootstrap
intervals do not measure repeated-timing uncertainty, so small speed changes
need repeats. BF16 merging can differ from unmerged PEFT inference, and speed
measurements do not establish the held-out quality budget.
