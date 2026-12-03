# Draft starting position selection with a frozen DFlash drafter

Date: 2 December 2026, IST.

Status: stages 0 to 2 ran on 2 December 2026, IST. Result: NO-GO (section
16.5, catalog section 31). The online decoder and controller are not
implemented. This note documents idea 1 and its novelty assessment. It does not
claim a measured speed gain or established novelty.

## 1. Purpose and recommendation

Test whether the starting position of a draft block is a useful control for
decoding speed. Use the original DFlash b16 drafter with frozen weights.

The initial hypothesis was that accepting a shorter verified prefix can make
the next draft block better. The stronger hypothesis separates two choices:

1. How much verified output to retain.
2. Where to start the next draft prediction.

The preferred method retains all verified output and valid target cache states.
It can start the drafter at an earlier position and use only the predictions
beyond the known output. This avoids discarding useful target work solely to
change the draft starting position.

Run a small offline probe first. Measure the effect of starting position with
the real pinned drafter. Compute an oracle bound for each method. Build an
online controller only if the measured opportunity can cover its added cost.

The research question is:

> Can an online policy choose the starting position of a frozen block drafter
> to reduce total decoding cost, while retaining verified output and preserving
> the greedy output of the same target?

## 2. Fixed constraints

Follow [AGENTS.md](../AGENTS.md). These constraints apply to all proposed arms.

| Item | Required setting |
|---|---|
| Drafter | `z-lab/Qwen3-4B-DFlash-b16` |
| Drafter revision | `b74e3a329c4d963783143b1e970d95b002be72bd` |
| Drafter weights | Original weights, frozen in every arm |
| Initial target | `Qwen/Qwen3-4B` |
| Target revision | `1cfa9a7208912126459214e8b04321603b3df60c` |
| Initial target weights | Frozen, with no adapter |
| Draft input | One known anchor token and 15 mask tokens |
| Decoding | Greedy, thinking off, strict target verification |
| Precision | BF16, with explicit numerical agreement checks |
| Primary speed machine | friday, RTX 3090, 24 GB |
| Local environment | `viplol` |
| Time records | IST only |

The revisions come from [model-sources.json](../configs/model-sources.json).
Record checkpoint file hashes in each run manifest. Do not load a drafter
trained in this project. Do not train the drafter or add a trained component to
its prediction network.

Keep the target fixed in the first experiment to isolate the scheduling effect.
A later composition test can use the existing guarded-RL target with strict
verification. Compare that test with the same target under normal DFlash.
Target training is not part of this proposal.

## 3. Evidence and limits of the motivation

The current code starts every new block at the next target-provided token.
It always advances by the full accepted prefix plus one. The draft starting
position is therefore fixed by the previous verification result. See
[dflash_generate](../third_party/dflash/dflash/model.py).

The saved position analysis for the original drafter reports:

- 6.750 tokens per round over 138,777 non-final rounds on four graded sets.
- 41.9% of misses at draft positions 1 through 3.
- Full acceptance of all 15 draft tokens in 12.9% of rounds.

These values are from the
[position analysis](../results/position-hazard/summary.txt). They motivate
checking the structure of draft errors. They do not establish that an earlier
starting position improves predictions.

The latest guarded-RL target plus delta-4 run reports throughput of 1.159 times
strict DFlash, with a 95% interval of [1.111, 1.209]. The speed set has 160
prompts and three passes. Accuracy changes by -0.40 percentage points overall
on 2,240 graded prompts, but by -4.88 points on HumanEval. See the
[report](../results/grl-relax-3090/report.md).

That result is a useful project reference. It is not the primary control here:
it changes the target and uses relaxed verification. The initial experiment
must compare methods with the same original target, the same drafter, and
strict verification. Do not combine the tokens-per-round value from one
workload with the latency value from another to predict speed.

## 4. Hypotheses and possible failure modes

### 4.1 Starting position changes useful draft accuracy

The frozen drafter predicts a block from its starting token, target context
features, and position indices. Moving the starting position changes the
context and the relative prediction offset. Thus, its predictions at a fixed
absolute output position can change.

Hypothesis H1: some earlier starting positions produce a longer useful
continuation than the normal starting position.

H1 fails if the normal start is almost always as good as, or better than, the
earlier choices. More recent conditioning and shorter prediction distance may
make this the likely outcome. Earlier starts also leave fewer positions beyond
the current output within the fixed block of 16.

### 4.2 Best progress in one round need not minimize total cost

Hypothesis H2: a boundary that gives less progress in the current round can
lead to enough extra progress later to reduce total cost.

An illustrative example, with progress measured in token positions:

| Policy | First round | Second round | Total progress |
|---|---:|---:|---:|
| Keep the longest prefix | 6 | 1 | 7 |
| Restart one position earlier | 5 | 12 | 17 |

These are invented values that explain the hypothesis. They are not results.
Two rounds also do not determine the cost of the complete answer. The oracle
must evaluate the full fixed output, including its terminal condition.

H2 fails as a practical method if the benefit needs future information that
cannot be predicted cheaply online.

### 4.3 Retaining verified work can remove the need for a shorter prefix

Hypothesis H3: an earlier draft start can provide the useful predictions of an
early restart while retaining all verified tokens and valid target states.

For example, if six tokens are known, retain them. Run the drafter from the
earlier selected position. Ignore its proposals for already known positions.
Submit only the continuation beyond the known output to the target verifier.

This is a proposed construction, not a measured dominance result. Cache
handling, verification shapes, and numerical changes can affect latency and
output agreement. It is a required control for the original early-restart idea.

If retaining verified work matches or beats early restart, the useful research
claim concerns draft-start selection. It does not concern discarding accepted
tokens.

## 5. Prior work and novelty assessment

The literature check was made on 2 December 2026, IST. It found close prior
work. It did not establish an exact precedent for the complete proposed method.
Absence from this search is not proof of novelty.

| Work | Relevant contribution | Distinction to test |
|---|---|---|
| [BlockPilot](https://arxiv.org/abs/2606.31315) | Selects a block size from the prefill representation, once per input. | This proposal keeps the drafter input at b16 and selects its start during decoding. |
| [ReAnchor](https://arxiv.org/html/2610.26531v1) | Runs the pretrained drafter at shifted positions using discarded verifier states. It combines the proposals for target verification. | This proposal first tests earlier starts within the valid prefix, with all verified output retained. |
| [When Speculative Decoding Meets Mixture-of-Experts](https://openreview.net/pdf?id=emH00GOWjr) | Uses a Bellman oracle to partition a fixed replay sequence under an ideal drafter and a verification-cost model. | This proposal measures start-dependent errors of the actual frozen drafter. |
| [DDTree](https://arxiv.org/abs/2604.12989) | Builds a verification tree from one block drafter's position distributions. | Changing the conditioning start is a different control from selecting branches from one set of predictions. |
| [CaDDTree](https://arxiv.org/abs/2606.01813) | Selects tree structure and budget using a throughput objective and verification cost. | An improvement must survive a cost comparison with an efficient tree method. |
| [BASTION](https://arxiv.org/abs/2605.29727) | Uses a draft acceptance estimate and a latency model to control tree expansion. | Cost-aware selection alone is not a new contribution. |

The MoE manuscript's Section 4.4 assumes an ideal drafter whose proposed tokens
are accepted. Its partition oracle isolates boundary cost from prediction
error. Therefore, neither the Bellman recurrence nor the idea of optimizing
round boundaries can be claimed as new here. The retrieved manuscript is an
anonymous submission; this note does not assert an acceptance status.

ReAnchor is the closest method in draft construction. Its described shifted
starts come from the rejected suffix of the preceding round. Its baseline
start remains the new target token. Our proposed backward offsets use valid
past context. This distinction needs to produce a useful result; different
offsets alone are a weak novelty claim.

Potential contribution, subject to evidence:

> An online policy that selects earlier draft starts from valid target context,
> using measured start-dependent prediction errors and future decoding cost,
> while retaining verified output and using unchanged DFlash weights.

Do not describe the following as novel results:

- Adaptive draft length or verification length by itself.
- A shortest-path or dynamic-programming formulation by itself.
- Multiple draft starting positions by themselves.
- A speed gain against only an unoptimized baseline.

## 6. State and token-count convention

Use an explicit convention to avoid counting the target's bonus token twice.
The equations below use response-relative positions. Actual model position IDs
include the prompt length and retain their absolute values.

Let the fixed target response be `x[0], ..., x[N]`. Position `N` is terminal:
it is the first EOS token or the last token allowed by the output cap.

At state `i`, where `i < N`:

- The output is known through `x[i]`.
- The valid target KV cache contains the prompt and response positions `< i`.
- `x[i]` is a known, pending token. Its target KV state is not yet in the cache.
- Normal DFlash uses `x[i]` as its anchor and predicts positions `i+1` to `i+15`.

Let `a` be a selected draft start and let `d = i - a` be its backward offset.
The initial candidate offsets are `d in {0, 1, 2}`, subject to `a >= 0`.
Offset zero is normal DFlash. Keep the block input length `B = 16` in all cases.

The drafter at `a` receives only target context from positions `< a`, plus
anchor `x[a]` and 15 masks. Denote its proposals by `q_a[j]`, for
`a < j <= a+B-1`.

The useful horizon beyond the current pending token is:

```text
h(i, a) = max(0, a + B - 1 - i) = max(0, B - 1 - d).
```

For `d = 0, 1, 2`, this gives 15, 14, or 13 possible future proposals.
An earlier start reduces available horizon. The experiment must measure whether
better predictions can compensate for that loss.

At state `i = N`, stop without processing the terminal token again. Prefill,
first-token production, EOS handling, and cap handling must match across arms.
If the current harness performs extra terminal work, report it separately and
use a common terminal policy for the algorithm comparison.

## 7. Methods to compare

### 7.1 Normal DFlash

Set `a = i`. Run the drafter and the target verifier. Retain the full valid
prefix and the target correction or bonus token. Advance to the next normal
state. This is the primary baseline.

### 7.2 Early restart after full verification

Run the ordinary full-block verification. Suppose it permits an advance of
`A(i)` positions. Choose an advance `u` with `1 <= u <= A(i)`.

Retain the valid target cache only through positions `< i+u`. Use the already
known token `x[i+u]` as the next anchor. Redo later work as needed.

The primary restricted choices are:

```text
u in {A(i), max(1, A(i)-1), max(1, A(i)-2)}.
```

Do not credit this method with a cheaper current verification pass. That pass
has already processed the full block. Any benefit must come from later rounds.
Treat this as an experimental internal decoder. It must never retract tokens
that have already been sent to a streaming client.

### 7.3 Earlier draft start with all verified output retained

At the current state `i`, select `a <= i`. Keep the target cache through `< i`
and all known output through `i`.

1. Run the original drafter at `a`, with the original one-anchor input format.
2. Ignore proposals for positions `<= i`.
3. Build the target input from `x[i]` followed by proposals for positions
   `i+1` through `a+B-1`.
4. Verify this sequence against the valid target cache through `< i`.
5. Keep the longest strictly verified continuation and the target correction
   or bonus token.
6. Keep only valid target states from the new pass. Advance the frontier.

If `m(i,a)` future proposals match in sequence, the next pending position is:

```text
j(i, a) = min(N, i + m(i, a) + 1).
```

Even if the first future proposal fails, the verifier processes the pending
token and supplies the next target token. Progress is at least one position.

The drafter need not agree with known tokens between `a+1` and `i` for
correctness. Those draft predictions are not committed and are not used as
target context. Agreement in this overlap can be a selection feature, but it
is not a replacement for verification of the new continuation.

Do not place the known overlap tokens into the drafter's masked input in the
initial experiment. That would add a separate input-format change.

### 7.4 Controls that isolate the cause

Compare an earlier start with a current-start proposal truncated to the same
useful horizon. Both run the original b16 drafter and verify the same number
of target input positions. This separates the effect of conditioning position
from savings due only to a smaller verification width.

Also compare fixed offsets, a random offset policy, and a policy based only
on recent acceptance lengths. A complex selector must beat these controls.

## 8. Correctness argument and cache rules

The intended guarantee is greedy equivalence for a fixed target. The argument
assumes deterministic exact arithmetic. BF16 agreement is a separate check.

Assume all known tokens and valid target cache states match the target's greedy
trajectory. The selected draft start changes only proposals. The target
verifies each new candidate under the true retained prefix and any preceding
accepted candidates. Keep a candidate only if it equals the target argmax.
At the first mismatch, use the target argmax. Thus, the extended output remains
the target's greedy trajectory. This establishes the induction step.

Cache requirements:

- Keep the committed output position, target cache length, and draft starting
  position as separate values.
- Restrict draft context visibility to positions `< a`. Do not expose later
  target features to an earlier anchor during oracle collection.
- Preserve absolute RoPE position IDs. An earlier start is not a renumbering.
- Do not crop the valid target cache to `a` in the retained-output method.
- Do not mutate a shared drafter cache while testing a candidate. Use a safe
  view, an independent buffer, or a functional context-KV interface.
- Retain target states only for the verified path. Discard states computed
  after a rejected candidate. The correction token remains pending until the
  next target pass.
- Handle EOS, the output cap, and short final blocks before updating counters.

Earlier-start proposals have less conditioning information. This can reduce
acceptance, but strict verification protects greedy correctness.

Changed matrix shapes can change near-tied BF16 argmax decisions. Require token
agreement checks on the actual backend. If outputs differ, record the first
divergence, its logits, cache positions, and reference prefix. Do not label a
run token-exact merely because its final answers receive the same grade.

This proposal does not establish a sampling guarantee at nonzero temperature.
An adaptive decision that depends on sampled future tokens needs a separate
sampling analysis. Keep the first study at temperature zero.

## 9. Offline oracle definitions

An oracle can use the complete saved target output to evaluate possible
actions. An online selector cannot use that future information. Report oracle
results separately from deployable results.

### 9.1 Oracle for early restart

Collect the frozen drafter's proposals at every response start `i`. Let
`ell(i)` be the number of consecutive proposals that match the fixed target
continuation. Define the maximum legal advance:

```text
A(i) = min(N - i, 1 + ell(i)).
```

The minimum remaining round count is:

```text
R(N) = 0
R(i) = 1 + min over u in U(i) of R(i + u)
```

Use `U(i) = {1, ..., A(i)}` for the full oracle. Use the three restricted
choices from Section 7.2 for the small-action oracle. The normal policy uses
only `u = A(i)`.

For a cost oracle, replace `1` with the measured full-round cost `C_full(i)`.
That current cost is independent of `u`, because early restart happens after
full verification. The cost model can depend on context length and runtime.

### 9.2 Oracle for retaining all verified output

At each frontier `i`, evaluate proposals from allowed starts `a`. Compare only
the future proposals at positions `> i` with the fixed target continuation.
Compute `m(i,a)` and `j(i,a)` as in Section 7.3.

```text
V(N) = 0
V(i) = min over a in S(i) of [C(i, a) + V(j(i, a))]
```

The initial set is `S(i) = {i, i-1, i-2}`, excluding negative positions.
The exploratory full set can include backward offsets through `B-2`, so every
candidate still has at least one future proposal. A separate target-only arm
can measure the value of bypassing drafting.

`C(i,a)` must include drafting, selection, verification, cache handling, and
host overhead. The minimal verification width is `B-(i-a)`, subject to the
terminal limit. Using a constant cost gives a round-count oracle only.

The oracle usually charges one selected drafter call. Offline enumeration
uses many more calls. These enumeration costs are research costs, not the
claimed online cost. If the online policy evaluates several candidates before
choosing one, charge all of them in its measured runtime.

### 9.3 Scope of the oracle bound

The recurrence is exact only for its specified states, actions, deterministic
proposal table, and cost model. It is not an upper bound over all possible
speculative decoding systems.

A position-only state assumes candidate proposals and modeled costs depend on
the valid prefix and selected start, not on hidden scheduling history. If a
controller retains proposal banks or has history-dependent cache costs, add
those variables to the state or label the recurrence an approximation.

The early-restart oracle is not a bound for the retained-output method. The
latter can skip errors in already known overlap positions and uses different
verification widths. Evaluate both explicitly.

## 10. Data collection and proposed run sequence

Use experiment ID `draft-start-v1`. All counts and gates below are proposed
choices. Freeze them in the manifest before collecting results.

### Stage 0: check the measurement path

Use eight smoke prompts covering short output, long output, code, math, EOS,
and output-cap cases.

- Confirm checkpoint revisions and hashes.
- Reproduce normal DFlash with the new collector or wrapper at offset zero.
- Check block proposals, accepted lengths, output IDs, and cache positions.
- Compare full-text feature replay with sequential context collection.
- Record any BF16 differences before calculating an oracle gain.

Saved feature replay is suitable for an initial estimate. If its baseline
differs materially from the online baseline, collect features with the actual
decoder. Do not hide a replay discrepancy inside an algorithm improvement.

### Stage 1: collect a small proposal table

Use 64 fresh prompts: 24 math, 24 code, and 16 general-text prompts. Split them
by prompt into 32 calibration prompts and 32 pilot-evaluation prompts, with
12 math, 12 code, and 8 general prompts in each split. Use seed 17.

Select from documented source splits. Record source revisions and prompt
hashes. Exclude the final evaluation prompts and prior controller-development
prompts. Check exact normalized prompt overlap and source IDs. Document known
near-duplicate limits.

Generate each strict target response with a cap of 512 new tokens. Keep EOS
and cap-hit records separate. Collect proposals at every possible anchor along
the valid response prefix. This is necessary because a changed schedule visits
positions that the normal decoder never uses as starts.

Compute target context features causally. Batch anchor queries where possible,
but mask each query to its own permitted context. Store proposal token IDs and
small score summaries. Full-vocabulary logits are optional and should not be
stored by default. Record collection cost separately from inference cost.

### Stage 2: compute and inspect the oracle bounds

Compute normal scheduling, unrestricted early restart, restricted early
restart, and retained-output selection. Report results per prompt and domain.

Measure:

- Reduction in verifier rounds for an unchanged output.
- Estimated latency under measured shape and context costs.
- Frequency and offset of selected earlier starts.
- How much of the gain remains with offsets limited to one or two.
- Gain from different predictions versus gain from shorter verification.
- Gain distribution across prompts, rather than only a pooled mean.

Also evaluate fixed offsets 1, 2, and 4. Use the calibration split to choose
rules. Use the pilot-evaluation split once for the initial decision.

### Stage 3: test a small online selector

Start with a deterministic rule or a small table. Candidate inputs include
recent accepted lengths, context length, token class, and target confidence
already available from the preceding valid verification step.

Distinguish two implementations:

| Selector | Available information | Required cost accounting |
|---|---|---|
| Select before drafting | Prefix and prior-round records only | One selected draft plus selector cost |
| Select after drafting several candidates | Candidate scores and known-overlap agreement | Every candidate draft, selection, and verification cost |

Do not use future target tokens, oracle best actions, or later acceptance as
online features. A small selector fitted to oracle labels is separate from the
drafter; it must not change drafter weights or token logits. Prefer the simpler
rule if its held-out performance is equal.

Freeze the selector and its thresholds before final evaluation. A failed
pilot-evaluation result must not be repeatedly tuned on the same split without
being labelled exploratory.

### Stage 4: measure complete decoding on friday

Use the existing 160-prompt speed workload, three interleaved passes, and an
exclusive GPU window. Keep prompt format, precision, stop rules, and output
caps identical. Record GPU identity, driver, software versions, and backend.

Warm up each arm. Synchronize at timing boundaries. Report prefill, decode,
and complete-request latency with explicit definitions. Include controller,
draft, verification, cache, and host work. Do not measure GPU execution alone
and call it end-to-end speed.

Run the selected strict method on the four graded full sets, with the existing
2,048-token cap and 2,240 prompts. Check output IDs and functional scores against
the same target baseline. The existing benchmark has already informed earlier
project work; disclose this reuse and add a fresh holdout before a broad claim.

Evaluate ReAnchor and a practical adaptive verification-length control with the
same pinned drafter if the proposed method passes the initial gate. A tree
control is also useful. Published gains on other hardware are not substitute
measurements on friday.

## 11. Metrics and decision rules

For identical outputs and constant round costs, speed scales with the reduction
in round count. Real costs can vary. Use the full cost relation:

```text
throughput = total output tokens / total measured duration
speed ratio = throughput_method / throughput_baseline
```

For the same fixed output, the speed ratio is also baseline duration divided by
method duration. Report aggregate ratios of sums, per-domain results, and
paired bootstrap intervals over prompts. Keep all passes of a prompt together
in the resampling unit. Use the existing median-over-passes convention.

Record both newly emitted tokens and cache-frontier advance. Record draft
calls, target calls, processed verification tokens, and repeated target work.
These counters need not be equal across methods.

Proposed gates:

| Stage | Gate | Decision |
|---|---|---|
| Measurement | Offset-zero path reproduces the reference; discrepancies are resolved or explicitly bounded | Continue to oracle analysis |
| Oracle | Less than 5% round reduction for a method, with no useful modeled cost gain | Stop that method for this workload |
| Oracle | 5% to 10% reduction | Permit only a small selector test |
| Oracle | At least 10% reduction and a positive modeled gain after costs | Proceed to online pilot |
| Online correctness | Zero output-token mismatches against the same target reference | Eligible for a token-exact speed claim on the tested set |
| Online speed | At least 1.05 times throughput, with paired 95% interval above 1.00 | Useful local speed result |
| Novelty comparison | Gain remains against relevant shifted-start and adaptive-length controls | Consider a distinct method claim |

The oracle thresholds are resource-allocation rules, not universal statistical
claims. Report uncertainty, especially with 32 pilot-evaluation prompts. Stop
one method based on its own oracle; do not use the early-restart result to rule
out the retained-output method.

If an online method changes the output, report the mismatch and investigate it.
Passing an answer grader does not satisfy the strict identity gate. If an oracle
wins but the controller loses, report an oracle opportunity and an unsuccessful
online method. Do not report the oracle gain as achieved speedup.

## 12. Implementation map

The following files exist and can support a later implementation:

| Existing file | Relevant use |
|---|---|
| [DFlash model](../third_party/dflash/dflash/model.py) | Reference draft input, target verification, and cache update behavior |
| [Draftability scorer](../scripts/ov_t_draftability.py) | Causal features, context KV construction, and draft queries at supplied starts |
| [Draftability tests](../tests/test_ov_t_draftability.py) | Tiny-model replay and batching checks |
| [Speed harness](../scripts/ov_b2_speed.py) | Paired timing and run manifests |
| [Speculation benchmark](../scripts/benchmark_speculation.py) | AR/spec output checks and timing conventions |
| [Full-set evaluator](../scripts/vd_v1_fullset.py) | Existing math and code output workload |

The draftability scorer already accepts explicit starting positions in its
proposal function. It is a useful base for collecting the proposal table.
It currently returns argmax proposals and follows ordinary block boundaries.
Arbitrary-start collection, oracle calculations, and the new online decoder
are proposed additions, not existing capabilities.

Suggested future modules are a collector, an oracle analyzer, an online decoder,
and a report generator under the `draft_start` name. Preserve the pinned vendored
source and use a separate wrapper. Check the current working-tree changes
before editing shared scripts.

Planned correctness checks for those modules:

1. Compare dynamic programming with exhaustive enumeration on short synthetic
   proposal tables.
2. Test a table where the longest advance is optimal and one where it is not.
3. Test offset zero against the existing decoder.
4. Test retained-output selection when overlap proposals disagree with known
   tokens; future verification must still use the true prefix.
5. Test the first response token, no available backward offset, EOS, output
   cap, and a final partial block.
6. Test cache visibility and absolute position IDs. A future context token
   must not affect a proposal from an earlier anchor.
7. Test that candidate inspection cannot corrupt shared cache state.
8. Check full-model BF16 output identity on the deployed backend.

These are tests for a future implementation. This documentation change does
not implement or execute them.

## 13. Records and storage

Keep the master copy on friday. Proposed locations are:

| Record | Location |
|---|---|
| Model files | `/home/vipen/Documents/viplol/models` |
| Prompt manifest and proposal table | `/home/vipen/Documents/viplol/data/target-drift/draft-start-v1` |
| Reports and small result files | `/home/vipen/Documents/viplol/target-drift/results/draft-start-v1` |
| Logs | `/home/vipen/Documents/viplol/target-drift/logs/draft-start-v1` |

Use the `viplol` environment on friday. For heavy collection, use `ssh praj`
with the `specrnn` environment. Put every new remote file under
`/data/group_ravi/users/pratyush.jena/misc/flowday`. Check the available GPU before
estimating memory or runtime. Copy outputs and logs back to friday and verify
their hashes. Do not put new files in the old `flowdrift` directory.

Use harshajarvis only when the user says it is idle. It is not required for this
plan. Do not leave the master copy of any record on a temporary remote host.

Minimum run manifest:

- Experiment ID, stage, code commit, and a copy or hash of uncommitted code.
- Target and drafter IDs, full revisions, and checkpoint file hashes.
- Tokenizer revision, chat template, stop IDs, mask ID, and position convention.
- Dataset revisions, prompt IDs, hashes, split assignments, seed, and output cap.
- Hardware, environment, package versions, attention backend, and precision.
- Candidate offsets, selector inputs, cost model, and fixed decision gates.
- Start and end timestamps in IST, completion status, and failure reason.

Minimum per-anchor record:

- Prompt and response hashes, anchor position, visible context limit, block size.
- Proposal IDs, optional small score summaries, and replay provenance.
- Baseline matching-prefix length and terminal availability mask.

Minimum per-round online record:

- Pending-token position, target cache length, selected anchor, and offset.
- Number of candidate drafts, useful horizon, and verification width.
- Accepted proposal count, next pending position, EOS or cap status.
- Component costs, total cost, peak memory, and output identity status.

Record failures and no-gain results. Add an experiment-catalog entry after a
run, with links to its manifest, report, and decision. Do not label this proposal
as a completed experiment.

## 14. Main risks and interpretation

| Risk | How to detect it | Interpretation |
|---|---|---|
| Earlier context weakens predictions | Fixed-offset and oracle comparisons | No useful start-position effect on this workload |
| Earlier starts lose too much horizon | Acceptance and horizon by offset | Restrict offsets or stop |
| Benefit is only shorter verification | Current-start control with the same verification width | No evidence for a conditioning-position contribution |
| Benefit comes from revisiting known tokens | Retained-output control and repeated-work counters | Discarding valid output is unnecessary |
| Oracle uses unavailable future information | Strict separation of labels and online features | Oracle gain is not an online result |
| Candidate selection is expensive | Component and complete-request timing | Acceptance gain does not produce speedup |
| Replay exposes future features | Causal masking and prefix-isolation checks | Invalid proposal table; recollect it |
| Numerical changes alter outputs | First-divergence inspection | No token-exact claim until resolved |
| Existing methods explain the gain | ReAnchor and adaptive-length controls | Narrow or withdraw the novelty claim |
| A few prompts dominate | Per-prompt distributions and paired intervals | Limit the claim to the supported workload |

## 15. First concrete experiment

Build the eight-prompt parity check and the 64-prompt proposal-table collector.
Compute both oracle families with offset zero included. Compare each against
normal DFlash and the matching verification-width control.

The first report must answer three questions:

1. Do earlier starts improve useful predictions of this frozen drafter?
2. Does the benefit survive retaining all verified output and accounting for
   the shorter available horizon?
3. Is the remaining cost reduction large enough to justify an online selector?

Only a positive answer supports further implementation. A novel method claim
also needs a clear distinction from prior work and measured gains over the
relevant controls.

## 16. Implementation of stages 0 to 2 (2 December 2026, IST)

Status: code written and tested on the CPU with tiny models. No GPU run yet.
The online decoder (stage 3) is not written. It waits for the oracle gate.

### 16.1 Prior expectation, written before the run

We expect a no-go for earlier starts. Reasons:

1. An earlier start removes the two strongest inputs of the drafter: the true
   pending token `x[i]` as the anchor, and the newest target features.
2. In most rounds, `x[i]` is the target correction at the position where the
   drafter failed. An earlier start makes the drafter guess that position
   again with less information. After a miss, the drafter's next token is
   wrong in 67 to 76 % of cases (catalog section 29b), so its block tends to
   follow its own wrong path.
3. The oracle takes the best of several correlated candidates. Part of any
   oracle gain is chance that no online rule can see.

The probe is still cheap: one proposal table serves every offset, because the
proposal `q_a` does not depend on the decoding state.

### 16.2 Files

| File | Purpose |
|---|---|
| [draft_start_collect.py](../scripts/draft_start_collect.py) | `prepare` (prompt set, CPU), `generate` (recording strict DFlash, GPU), `table` (proposals at every anchor, GPU), `parity` (stage 0 checks, CPU) |
| [draft_start_oracle.py](../scripts/draft_start_oracle.py) | Stage 2 oracles, controls, and offline versions of the stage 3 rules (CPU) |
| [test_draft_start_collect.py](../tests/test_draft_start_collect.py) | Decoder copy equals vendored `dflash_generate`; table equals `ov_t_draftability.propose`; causal isolation; parity |
| [test_draft_start_oracle.py](../tests/test_draft_start_oracle.py) | Dynamic programs equal brute force; rules see no future data; terminal cases |

Data: `/home/vipen/Documents/viplol/data/target-drift/draft-start-v1`.
Results: `results/draft-start-v1`. Logs: `logs/draft-start-v1`.

### 16.3 Choices made during implementation

- Prompts. Math and code rows come from the guarded-RL prompt pool
  (`guarded-rl-v1/train.jsonl`: MATH train, GSM8K train, MBPP full train).
  These rows are already free of evaluation-set text. General rows come from
  the Nemotron V2 chat rows of `dflash10-v1/prompts.jsonl`, which are already
  decontaminated against all five evaluation sets. General rows must be in
  English, to match the English evaluation workload. A fixed rule applies
  before the draw (no language-ID package is installed): ASCII letters only,
  at least one English function word, and fewer foreign function words than
  English ones. It removes 11,453 of 35,434 chat rows; it also removes some
  English rows with accented letters. The draw uses seed 17. Prompt file
  sha256 starts with `a87fa2e6ee2581c3`.
  The 8 smoke prompts are a random draw, not a hand-picked set.
- Main set: 64 prompts. Calibration and pilot each get 6 MATH, 6 GSM8K,
  12 MBPP, and 8 chat prompts. Smoke set: 2 MATH, 1 GSM8K, 3 MBPP, 2 chat.
- Decoder. `generate` uses a copy of the vendored `dflash_generate` loop with
  record lines only. A test shows equal output and acceptance lengths.
  The models load with the full-set loader (`vd_v1_fullset.load_models`,
  sdpa, BF16), the same as the strict full-set runs.
- The AR check uses HF `generate` with `use_model_defaults=False`. Without
  this flag, the Qwen3 defaults switch on sampling.
- Proposal table. One target forward pass per text gives the features. The
  drafter then runs at every response anchor `a`, with context only at
  positions `< P+a`. This is a feature replay, not the online decoder. The
  replay check of 28 October passed on the pooled rate (ratio 0.9969), but
  only 112 of 256 texts had equal round counts (BF16 near-ties). Thus, the
  oracle compares every arm inside the same replay. `parity` also compares
  the replay drafts with the real decoder drafts at each real round start.
- Cost model. No earlier run measured the drafter share of round time. The
  oracle reports a modeled factor for drafter cost `r` = 0, 0.1, 0.2, and 0.3
  of a normal round. It ignores verify-width cost. A real timing run needs an
  exclusive GPU window.
- Added deployable rules (offline): overlap agreement (P5) and draft
  confidence (P6). Both draft offsets 0, 1, and 2 and are charged 3 drafter
  calls. A tree union of the same 3 candidates (P7) is the control for them.
- Grid settings are fixed in `GRIDS` in the oracle script. The calibration
  split selects them. The pilot split is used once.

### 16.4 Commands (run only after approval)

```bash
cd /home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
$PY scripts/draft_start_collect.py generate --set smoke >> logs/draft-start-v1/generate-smoke.log 2>&1
$PY scripts/draft_start_collect.py table --set smoke >> logs/draft-start-v1/table-smoke.log 2>&1
$PY scripts/draft_start_collect.py parity --set smoke >> logs/draft-start-v1/parity-smoke.log 2>&1
$PY scripts/draft_start_oracle.py --set smoke
```

Then the same four commands with `--set main`.

### 16.5 Result (2 December 2026, 14:38 to 14:44 IST, friday)

The user approved the run. The chain is
[chain.sh](../results/draft-start-v1/chain.sh). Full numbers are in
[oracle-main.md](../results/draft-start-v1/oracle-main.md) and catalog
section 31.

- Stage 0: the replay passes the parity rule. Main set: 5,060 replay rounds
  against 5,062 real rounds, tokens per round ratio 0.9959.
- Pilot split (32 prompts), rounds at a constant round cost:
  - Oracle, retained output, offsets 0 to 2: x1.048 [1.041, 1.054]. This is
    below the 5 % stop line. All offsets: x1.064.
  - Fixed start one position earlier: x0.745. Same-width control: x0.995.
    Thus, the earlier start itself causes the loss.
  - Best online rule (draft confidence, 3 drafter calls): x0.959.
- Decision: stop this method for this workload. Do not build stage 3.
