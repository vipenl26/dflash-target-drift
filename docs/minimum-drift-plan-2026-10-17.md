# Minimum-Drift Prefix Distillation (MDPD)

Date: 17 October 2026. Experiment ID: `mdpd-v1`.
Status: run `mdpd-v1-full-s17-r03` completed two 32-step cycles on the RTX 3090
and selected cycle 1. Fixed validation acceptance increased from 4.555556 to
4.597222 tokens/block. The small timing workload measured a 0.6% gain, with
incomplete AR/spec output agreement. The merged adapter passed measured drift
limits; the complete task-quality limit is not established. See the
[final report](../results/mdpd-v1-full-s17-r03/final-report.md).
This document records the experiment specification.

The implementation is in `scripts/mdpd.py`, `scripts/mdpd_checks.py`, and
`scripts/mdpd_training.py`. `scripts/run_mdpd_overnight.py` controls the GPU wait,
eight-hour experiment budget, job logs, and final diagnostics. The exact pilot
settings are in `configs/mdpd-overnight-r03.json`. See the live status in
`artifacts/mdpd-v1-full-s17-r03-status.json`. The first pilot uses checked math
and code edits. General-language examples supply original-target protection
anchors; they do not receive unchecked edits. Prior held-out prompt groups
remain excluded; prior training prompt groups can be reused.

The r02 collection supplied 21 checked blocks from 96 training prompts, plus
separate validation and monitor data. It made no optimizer update. Continuation
r03 reuses these records and can collect up to 160 diagnostic training prompts
to obtain the 32 checked blocks needed for fitting. It retains the original
11:39 IST deadline. Its token counters include inherited r02 collection.

The proposal is to select useful draft-prefix edits, calculate the smallest local
distribution change that permits those edits, and teach the target to make those
changes. Check the completed answer before selecting an edit. Use short training
cycles and fresh DFlash rollouts to check that the changes remain useful.

This is a hypothesis for this project. It is not a demonstrated speed gain or a
claim that the method is the first of its kind.

## Experiment record

| Field | Definition |
|---|---|
| Name | Minimum-Drift Prefix Distillation |
| Short name | MDPD |
| Experiment ID | `mdpd-v1` |
| Main hypothesis | Minimum-KL teachers for selected draft prefixes improve held-out acceptance at matched measured drift and task quality. |
| Target and drafter | Qwen3-4B target; frozen Qwen3-4B-DFlash-b16 drafter. |
| Trainable parameters | Rank-8, alpha-16 LoRA on `o_proj` and `down_proj` in target layers 34 and 35. |
| Main loss | Forward KL from the projected teacher to the adapted target; original-target teachers at protected contexts. |
| Data method | Complete draft blocks, continuation checks, short update cycles, fresh adapted-target rollouts, and replay. |
| Main comparison | Existing hinge and draft-token cross-entropy, with matched adapter scope, training exposure, and preservation data. |
| Final success criterion | Higher measured end-to-end throughput, with each task within the declared quality budget and all declared drift limits met. |
| Current evidence | Numerical tests, six fitting controls, two pilot cycles, and final diagnostics; no demonstrated speed-and-quality success. |

The name describes three parts of the method. **Minimum drift** refers to the
exact local forward-KL projection, not a guarantee about total model drift.
**Prefix** refers to selecting consecutive draft tokens that can pass together.
**Distillation** refers to training the target against the resulting soft
teacher distributions.

Use `mdpd-v1` for this protocol. Future run IDs should also identify the variant,
seed, and repeat, for example `mdpd-v1-full-s01-r01`. This example is a naming
rule; it does not identify a completed or scheduled run. Record the exact
configuration, data split, model revisions, and budget settings with each run.

The primary loss comparison is held-out acceptance at matched measured drift
and quality. The final system comparison is measured throughput. Use the
existing proposed limit of one percentage point of degradation per task, and
report paired uncertainty. A small quality diagnostic cannot establish that
limit. Fix the numerical KL limits and timing protocol before the main run;
do not change them after observing final test results.

## Basis and scope

I read [AGENTS.md](../AGENTS.md), all five pages of
[targetdrift.pdf](../targetdrift.pdf), the existing loss designs, the reported
experiments, and the relevant local DFlash decoder code.

Keep the PDF's main setup: Qwen3-4B, a frozen DFlash-b16 drafter, and target LoRA
on `o_proj` and `down_proj` in layers 34 and 35. Start with rank 8 and alpha 16.
Freeze earlier layers, embeddings, and the language-model head. Verify the
actual drafter feature taps before a future run. Features stay unchanged only
on identical token prefixes; changed output tokens change later features.

The first experiment uses greedy decoding. A b16 block contains one token
already supplied by the target and 15 draft proposals. Acceptance means a
contiguous prefix of those proposals. It does not mean independent token matches.

The [12 October result note](prefix-overnight-results-2026-10-12.md) reports
3.5208 accepted draft tokens per block at initialization. Its best checkpoint
reached 3.5556, or five more tokens across 144 fixed blocks, but exceeded drift
limits. No trained checkpoint passed all measured limits. Quality and speed
checks used the zero-step fallback. These results do not identify the cause of
the failure. They justify a small diagnostic before another long run.

The PDF names an A6000; the previous run notes name a 3090. This plan does not
assume either GPU is present. Use the `viplol` environment. Models must remain
under `/home/vipen/Documents/viplol/models`; data must remain under
`/home/vipen/Documents/viplol/data`, as required by the updated `AGENTS.md`.
The current run uses existing model snapshots and pinned dataset caches.

## 1. State the optimization problem correctly

Let p0 be the immutable original target, p_theta the adapted target, and D the
frozen drafter. At a block context x, which includes the target-supplied anchor,
D proposes d_1,...,d_B, with B=15. Each target row uses x_i=(x,d_<i).

Define the exact accepted draft count:

\[
A_\theta(x,d)=\sum_{k=1}^{B}\prod_{i=1}^{k}
\mathbf1[d_i=\arg\max_v p_\theta(v\mid x_i)].
\]

The research objective is higher measured throughput, subject to quality limits:

\[
\max_\theta\quad
\frac{\mathbb E_{(x,d)\sim\mu_\theta}[N_{\rm committed}]}
     {\mathbb E_{(x,d)\sim\mu_\theta}[T_{\rm round}]},
\qquad
R_j(p_0)-R_j(p_\theta)\le\delta_j\quad\text{for each task }j.
\]

Here mu_theta is the block distribution from actual adapted-target rollouts.
For ordinary full rounds, committed tokens are A_theta+1. Account separately
for prefill, EOS, output caps, and the final pending token in complete workloads.
The ratio of expectations is a useful steady-state objective; end-to-end timing
is still required. An expectation of per-block ratios is a different metric.

Use mean and upper-tail KL from p0 as additional drift checks. They are not
substitutes for R_j, which measures generated task quality. The existing
one-percentage-point task budget is a proposed acceptance criterion, not a
consequence of any chosen KL threshold.

## 2. Calculate a minimum-change teacher

At a selected draft position, let p=p0(.|x_i), d=d_i, and m>0 be a small logit
margin. Define the teacher distribution:

\[
q_i^*=\arg\min_{q\in\Delta^{V-1}}D_{\rm KL}(p\|q)
\quad\text{subject to}\quad
q(d)\ge e^m q(v)\quad\forall v\ne d.
\]

This asks for the closest distribution, in forward KL, that makes the draft
token beat every competitor by m. It provides a finite probability target.
It does not ask the adapted model to make the draft token certain.

There is a simple solution. Set r=exp(-m). Let S contain the competitors that
must be reduced. Then

\[
s=\frac{p(d)+\sum_{v\in S}p(v)}{1+r|S|},\qquad
q_i^*(d)=s,\qquad
q_i^*(v)=
\begin{cases}
rs,&v\in S,\\
p(v),&v\notin S\cup\{d\}.
\end{cases}
\]

The active set must satisfy p(v)>rs for each member and p(v)<=rs for every
other competitor. To find it, sort competitors by probability. Start with
s=p(d). Add the next competitor while its probability exceeds rs, then
recalculate s. Stop at the first competitor that does not exceed rs. Boundary
ties give the same distribution. If p already meets the margin, q_i^*=p.

Why this works: the optimum pools the probability mass of d and the active
competitors. Each active constraint fixes q(v)=r q(d). The first-order
conditions leave probabilities outside the pool unchanged. Normalization
then gives the expression for s. The objective is strictly convex when p has
positive entries, as a finite-logit softmax does, so the feasible optimum is
unique. Implement this in stable log/FP32 arithmetic for an actual vocabulary.

For example, if p=(0.400,0.390,0.210), the second token is the draft token, and
m=0.05, the teacher is approximately

\[
q^*=(0.385127,0.404873,0.210000),\qquad
D_{\rm KL}(p\|q^*)=0.00056014\text{ nats}.
\]

The third token keeps its probability. The first two exchange only enough
mass to meet the specified margin.

Define c_i=KL(p0(.|x_i)||q_i^*). This is the exact minimum local forward-KL cost
for all vocabulary constraints at that row. The existing pairwise calculation
is only a lower bound when other competitors also matter. Neither calculation
includes effects from shared LoRA parameters, unseen contexts, or task outcomes.

Choose m using measured decision changes between unmerged and merged inference.
A margin too small for the deployment numerics is unreliable. A large margin
spends unnecessary drift. The value 0.05 above is an example, not a chosen
training value.

## 3. Select a useful prefix before calculating gradients

At cycle t, measure a_t=A_theta_t(x,d). Consider endpoints k>a_t. For each k,
construct q_i^* for every i<=k and calculate

\[
C_b(k)=\sum_{i=1}^{k}c_i,\qquad
G_b(k)=k-a_t.
\]

If the model fits these teachers, at least k draft proposals will pass on the
recorded block. G_b is the intended fixed-block gain. It is not an estimate of
future throughput. C_b is an unweighted local sum, not mean rollout KL; do not
compare it directly with a per-token drift budget.

Include a no-edit option with score zero. Select a candidate with

\[
k_b^*=\arg\max_{k\in\{\varnothing,a_t+1,\ldots,B\}}
\{G_b(k)-\lambda_{\rm select}C_b(k)-\gamma r_b(k)\},
\]

subject to a local cost cap and task checks. Here r_b(k) is estimated task
regret from the continuation check below. Both coefficients are selection
parameters to calibrate on training/development data. They are not quality
guarantees. Keep the no-edit option when no candidate has positive score.

Candidate blocks can first pass a cheap original-target rank/gap screen.
Audit a random sample outside that screen to measure missed opportunities.
For the first diagnostic, select candidates that need one changed greedy
decision and then unlock several already compatible tokens. Test several
required edits per block only after this case works.

Example: a block matches at positions 1 and 2, fails at 3, matches at 4 through
8 under the draft prefixes, and has a costly failure at 9. One change at 3 can
increase accepted count from 2 to 8. A similar change followed by a failure at
4 only increases it from 2 to 3. Prefer the former when cost and outcome risk
are comparable. A later reward is valid only if all preceding failures are
also included in the selected plan.

This selector replaces smooth products of acceptance gates. It supplies
explicit training targets to all selected rows, without a product of small
gates reducing their gradients. Its labels are detached and refreshed between
cycles. It remains a surrogate: a single LoRA model may fail to realize the
row-wise plan, and future blocks can change.

## 4. Check the completed answer before approving a teacher edit

For each promising candidate, compare two continuations from the same x:

1. Continue normally with p0.
2. Force the entire proposed prefix d_1:k, then continue with p0.

Score the completed results with task information from the training split.
For math, compare the final answer with the known answer. For code, use
training unit tests in an isolated execution environment. Do not use final
benchmark tests to select training examples. If both continuations are wrong,
the pair does not establish that the proposed edit is useful or harmless.

Start with pairs where both completions pass the available task check. Reject
edits that turn a correct completion into an incorrect one. Partial tests and
answer-only checks remain incomplete measures of quality. For open-ended
language, a quality judge is weaker evidence; put those examples in a separate
group and retain broad original-target anchors.

Check the entire selected prefix. Several changes that pass individual checks
can fail when combined. Complete the continuation when possible: a short
horizon can miss an error in the final answer. A forced prefix is permitted
only during data construction. Normal decoding must use the unchanged exact
greedy verification rule.

This procedure tests a local intervention under p0. It does not prove that
p_theta will produce an equally good answer. Free-running adapted-model
quality tests remain necessary after training. Initial tests can be limited
to high-value candidates because full continuation checks are costly.

## 5. Train against one consistent teacher per context

Construct a teacher table q_tilde_t(x): use q_i^* at selected edited rows and
p0(.|x) at unedited rows. Include the other rows of each selected block,
ordinary target-generated response prefixes, current rollout prefixes, and
replay prefixes. Give exactly identical contexts one consistent teacher.
If competing records require different winning tokens at the same context,
choose one plan or exclude that conflict; the target cannot satisfy both.

The proposed core loss is

\[
\boxed{
\mathcal L_t(\theta)=
\mathbb E_{x\sim\mathcal M_t}
  [w_xD_{\rm KL}(\widetilde q_t(.|x)\|p_\theta(.|x))]
+\beta\mathbb E_{x\sim\mathcal A_t}
  D_{\rm KL}(p_{\theta_t}(.|x)\|p_\theta(.|x)).
}
\]

M_t is the declared training mixture. A_t is a broad, separate set of training
anchors. The second term is an optional small-step penalty. p_theta_t is the
frozen model at the start of the cycle; it is used only for this penalty.
All cumulative drift checks and all projected teachers still use immutable p0.
Use beta=0 as the simplest first ablation.

Set w_x=1 initially. Selection already accounts for prefix value. Balance the
edited-row and preservation-row losses explicitly so rare edits are not lost
in a very large number of anchors. Report the two losses and gradient norms
separately. Add normalized, capped value weights only as a later ablation.

For a single row, the logit gradient of the first KL is p_theta-q_tilde.
It is zero at the finite teacher distribution. In contrast, one-hot draft-token
cross-entropy keeps pushing toward probability one. This distinction is the
main loss-function hypothesis.

Do not also assign p0 as an unrestricted teacher at an intentionally edited
row. Such duplicate targets create a compromise distribution that can undo
the intended argmax change. The original model remains the teacher elsewhere,
and original-to-adapted KL is still measured at edited rows. Shared weights
can cause conflicts even with distinct contexts; log and diagnose those
conflicts. This design does not remove them by definition.

For each domain, check the actual mean and upper-tail KL to p0 on an
unprioritized monitor set. If a short update exceeds the specified limits,
restore the previous model and optimizer state, reduce the update size or
select fewer edits, and retry. Use a training monitor for this line search,
development data for model selection, and a final untouched test set. A
finite monitor cannot guarantee global constraint satisfaction.

Use FP32 for probabilities, KL, and projection arithmetic. Gradients flow only
through the adapted target. Proposals, teacher distributions, endpoint labels,
and original-reference scores are detached. The target stays causal; the
logit row before d_i must use exactly x,d_<i, with no future proposal visible.

## 6. Fine-tuning method

The proposed order is important. Do not start with a long optimizer run.

1. **Measure the available gain.** Collect complete draft blocks from disjoint
   training prompts. Build a curve of fixed-block gain versus projected KL
   cost. Count candidates that survive the continuation check. Record the
   cost and gain by domain and rejection position. This is an optimistic
   opportunity estimate, since each row has independent probabilities.

2. **Fit a small set.** Select 32-64 useful blocks. Compare the old hinge,
   draft-token CE, and projected-teacher KL with matched adapter scope,
   examples, anchor exposure, and optimizer budget. Measure actual argmax
   changes, not just lower loss. Check unmerged and merged BF16 decisions.
   If none can fit the set, inspect gradient size, clipping, capacity, and
   precision before collecting more data.

3. **Build the initial pool.** A proposed pilot uses 500-1,000 training prompts
   across math, code, and general language, subject to available disjoint
   data. Generate p0 responses for anchors. Sample block starts throughout
   these responses to widen context coverage. Also collect complete blocks
   from the real DFlash loop. Synthetic starts supplement real rollouts.

4. **Make short updates.** Start from the original target. Try 32-64 optimizer
   steps per cycle, with equal edited/protected-row loss contributions as an
   initial setting. Use gradient accumulation as needed. Compare learning
   rates 1e-5 and 3e-5 in the small fitting diagnostic before choosing one.
   These counts and values are proposed pilot settings, not established optima.

5. **Refresh the state distribution.** Generate new DFlash rollouts with the
   current adapted target and the frozen drafter. Recompute reference scores,
   candidate plans, and teacher labels at the exact new prefixes. Start with
   half fresh alignment blocks and half replay blocks. Keep ordinary p0
   anchors in every cycle. Recheck replay for conflicts and lost utility.

6. **Stop when the evidence stops improving.** Check fresh rollout acceptance,
   protected-prefix decisions, drift, and development task outcomes after
   each cycle. Stop after two cycles without development improvement, or
   earlier after a persistent constraint failure. Do not increase step count
   solely because training loss continues to decrease.

DFlash uses target-generated responses and random block anchors to train its
drafter. That supports these data sources. Here the drafter stays frozen and
the target receives projected teachers at verified draft prefixes; the target
does not receive DFlash's bidirectional masking objective.
[DFlash, training section](https://arxiv.org/html/2602.06036v1#S4.SS2).

The training-only planner and continuation checks add no inference modules.
Merge LoRA for the final benchmark. Separately compare the adapted target's
autoregressive output with its speculative output, including precision effects.
Speculation can preserve the adapted target's greedy rule. Adaptation itself
does not preserve the original target's output distribution.

## 7. Hypotheses and stopping tests

| Hypothesis | Evidence that supports it | Evidence against it |
|---|---|---|
| Useful low-cost edits exist. | Many checked blocks gain several prefix tokens at small local KL. | Almost all useful edits are costly or break task checks. |
| Minimum-change teachers use drift better. | Higher held-out acceptance at matched measured KL and quality than hinge/CE controls. | They only reduce KL or training loss without changing greedy decisions. |
| Completed-answer checks protect quality. | Fewer correct-to-incorrect regressions at matched acceptance gain. | Local checks fail to predict free-running quality. |
| Short refresh cycles improve transfer. | Fresh-prefix performance exceeds a static-data control at matched exposure. | Gains remain restricted to recorded training blocks. |
| The adapter can represent the plan. | It fits a small set with limited protected-prefix changes. | Row-wise projections look cheap but shared updates cause broad drift. |

Use a staged comparison: existing hinge; projected teacher with the same data;
add prefix selection; add continuation checks; then add refreshed rollouts.
Measure training and data-generation cost for each stage. Compare both equal
optimizer exposure and total compute where the data pipeline differs.

Use these variant labels in future records:

| Variant | Purpose |
|---|---|
| `base` | Unchanged target and frozen drafter. |
| `hinge` | Existing margin loss with original-target preservation. |
| `ce` | Selected draft-token cross-entropy with the same preservation data. |
| `project` | Projected teachers on the same selected examples as the loss controls. |
| `prefix` | Add selection by prefix gain and projected cost. |
| `checked` | Add completed-answer checks during example selection. |
| `full` | Add short cycles with fresh adapted-target rollouts and replay. |

The optional small-step penalty is a separate ablation of `full`; the first
comparison uses beta=0. Keep all other settings fixed within each paired
comparison. Where filtering changes the available pool, report coverage and
match optimizer exposure. Preserve the same final evaluation workloads.

Report accepted draft tokens per block, all-proposal acceptance rate with its
denominator, committed tokens per round, complete-block rate, newly lost
acceptances, and generated task quality. Include every held-out block, even
when it was ineligible for training. Report whole-prompt paired uncertainty.

Measure code pass@1 and math answer accuracy on a final disjoint set. The
existing 32-64-example checks cannot establish a one-percentage-point general
quality bound. Compare original and adapted DFlash throughput in alternating
order with repeated timings, matched prompts, and fixed conversation histories.
Report output lengths, truncation, and task success so a shorter poor response
cannot count as the desired speed gain.

The first decision is whether to run the small opportunity and fitting
diagnostic. A larger training run is justified only if those checks show a
realizable gain and subsequent fresh-rollout tests preserve quality.

## Mathematical check and related work

I checked the projection formula in the `viplol` environment against an
independent SciPy SLSQP optimizer on 60 random distributions with 3, 6, and 12
tokens and margins between 0.01 and 0.5. The maximum absolute probability
difference was 2.89e-7; the maximum absolute KL difference was 4.63e-13.
Normalization and all margin constraints passed. This is a small numerical
check of the derivation, not a full-vocabulary implementation or model result.

Target adaptation already has related work. Medusa-2 trains its heads and
backbone together with a quality-preservation recipe.
[Medusa proceedings](https://proceedings.mlr.press/v235/cai24b.html).
Halfway studies joint drafter-target adaptation, and states that transfer to
parallel diffusion drafters remains unresolved.
[Halfway manuscript](https://sergiu-nistor.com/assets/publications/Halfway_Speculative_Decoding.pdf).

The research claim to test is narrower: whether a frozen DFlash drafter can
benefit from target-only adaptation taught by minimum-KL prefix edits, selected
with continuation checks and refreshed through short rollout cycles. The exact
local KL optimum is a mathematical property. Better task quality or throughput
from this training recipe remains an empirical hypothesis.
