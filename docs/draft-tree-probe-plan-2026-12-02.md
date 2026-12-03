# Draft tree probe with the frozen DFlash drafter

Date: 2 December 2026, IST.

Status: proposal. Nothing in this note has been implemented or run. The user
asked for this document after the draft-start-v1 result. A GPU run needs the
user's approval first.

## 1. Purpose and recommendation

Test whether a lossless draft tree increases tokens per round for the pinned
DFlash drafter and the original Qwen3-4B target on friday. Then measure
whether the extra verify width costs less time than the tree saves.

A draft tree gives the target more than one guess per position. The target
checks all guesses in one pass and keeps the longest path that equals its own
greedy output. The output does not change. The drafter does not change.

Recommendation: run two small steps first.

1. An offline tree probe on the 64 draft-start-v1 prompts (about 5 minutes of
   GPU time, then CPU).
2. A verify-cost timing run (about 10 minutes, exclusive GPU window).

Build a real tree decoder only if both steps pass their gates (section 8).

## 2. Fixed constraints

Follow [AGENTS.md](../AGENTS.md).

| Item | Required setting |
|---|---|
| Drafter | `z-lab/Qwen3-4B-DFlash-b16`, revision `b74e3a329c4d963783143b1e970d95b002be72bd`, original weights, frozen |
| Target | `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`, no adapter in stages 1 to 3 |
| Draft input | One anchor token and 15 mask tokens (unchanged) |
| Decoding | Greedy, thinking off, strict verification |
| Precision | BF16, with output identity checks |
| Speed machine | friday, RTX 3090, exclusive window for every timing run |
| Time records | IST only |

Do not train or fine-tune the drafter. Do not use a drafter that was trained
in this project. The tree changes only which drafter guesses the target
checks.

## 3. Evidence for this step

- The experiment catalog ranks lossless draft trees first among the ideas not
  run (catalog section 17, idea 1). The other high-ranked ideas need drafter
  training, which the hard rule forbids.
- Prior work reports trees for DFlash: DDTree (arXiv 2604.12989; best-first
  node budget, ancestor-only attention mask) and BASTION (arXiv 2605.29727;
  about +39 % over single-path block drafting, with the output distribution
  kept). These are measurements on other setups. They are not measurements
  on friday.
- Failure analysis section 7.3: 65,986 of 110,032 drafter misses are the first
  token of a word. Training moved this miss rate only from 21.0 % to 19.1 %.
  No saved file has the drafter's second choice. The analysis names a
  second-choice probe as the test that decides whether a tree is worth the
  work.
- Position analysis (catalog section 28): positions 1 to 3 hold 42 % of all
  misses. A second guess at early positions has the highest value, because
  each later position is reached by fewer rounds.
- draft-start-v1 (catalog section 31): three drafts from three start
  positions, verified together, gave x1.045 in rounds. That cost 2.97 drafter
  calls and 43.7 verify tokens per round. The three drafts often guess the
  same tokens. A tree from one draft costs one drafter call and puts the
  extra width on different guesses.

## 4. Why one draft can give a tree

DFlash predicts all 15 block positions in one parallel pass. The block input
is the anchor and 15 mask tokens. Thus, the drafter's distribution at a
position does not depend on the token chosen at an earlier position of the
same block. One drafter call gives a distribution for every position.

A tree takes the top guesses at each position. The score of a path is the
product of the drafter probabilities of its tokens. A best-first tree with a
budget of `n` nodes keeps the `n` highest-scoring paths. The score cannot
increase along a path, so this set always contains the parent of each node.

Limit: the drafter predicts later positions as if its own context were true.
After a branch to the second guess, the guesses at deeper positions can fit
the first guess better than the branch. The probe measures this directly.

## 5. Offline probe definitions

### 5.1 Data

Reuse the draft-start-v1 main set: 64 prompts (32 calibration, 32 pilot),
strict DFlash responses with a cap of 512 tokens, and the saved prompt file
(sha256 starts with `a87fa2e6ee2581c3`). Do not generate the responses again.

Run only the table step again. At every response anchor `a`, store the top
`K = 16` drafter tokens and their probabilities for each of the 15 positions.
Use the same causal context rule as draft-start-v1 (target context only at
positions `< P+a`). Write a new table file. Do not overwrite the
draft-start-v1 table.

### 5.2 Acceptance of a tree

Use the state convention of the draft-start plan (section 6): at state `i`,
`x[i]` is the pending token, and the drafter anchors at `x[i]`.

For a tree with node budget `n`:

1. Build the best-first tree from the stored top-K lists of anchor `i`.
2. Let `t` be the largest depth such that the target path
   `x[i+1], ..., x[i+t]` is a node path in the tree. Count only positions up
   to `L-1`.
3. The round accepts `t` drafts plus one target token. The next state is
   `min(N, i + t + 1)`.

The target output is fixed, so this replay is exact for a greedy lossless
tree, apart from BF16 differences between the replay and the online decoder.
A tree with `K = 1` and `n = 15` is the single path. It must give the normal
DFlash schedule.

The stored top-K list can cut the tree when `n` is large. Report the share of
rounds where the tree would need a token outside the top 16. Repeat the
analysis with `K = 8` to show the effect of the cut.

### 5.3 Arms

| Arm | Description |
|---|---|
| Single path | Normal DFlash (baseline). Must equal draft-start-v1 `normal`. |
| Best-first tree | Node budgets `n` = 16, 32, 64, 128 (verify width `n + 1` with the pending token). |

Report verify tokens per round for each arm.

The best-first tree has no tuned value except `n`. Report all budgets on both
splits. Use the pilot split for the gate.

### 5.4 Diagnostics

- At each miss of the normal decoder: rank of the target token in the
  drafter's distribution (rank 2, 3, 4 to 8, 9 to 16, not in the top 16).
  Split by domain and by first token of a word against other tokens (same
  rule as the failure analysis).
- After a branch to rank 2 or 3: share of rounds in which the next drafter
  guess (rank 1) still equals the target token.
- Depth distribution of the accepted path for each budget.

## 6. Verify-cost timing

A wider verify pass can cost more time. No earlier run measured this on the
3090.

Measure one target forward pass of width `w` = 16, 32, 64, 128, and 256
tokens at context lengths 256, 512, 1024, and 2048. Use BF16 and the same
attention backend as the strict runs. Use an ancestor-only 4D tree mask for
`w > 16`. Also time the width-16 pass with that mask, because a custom mask
can select a slower attention kernel than the causal path.

Also time one drafter call and the tree build on the host. Use warm-up passes
and synchronize at each timing boundary. Use an exclusive GPU window (user
rule). Report the median of at least 50 repeats per cell.

Modeled speed of a tree with budget `n`:

```text
speed(n) = (tokens per round of tree(n) / tokens per round of single path)
           x (round time of single path / round time of tree(n))
```

The round time includes the drafter call, the verify pass, and the host work.
Use the context-length distribution of the main set to weight the cells.

## 7. Real decoder (only after the gates in section 8)

- Implement the tree decoder in a new script. Do not edit the vendored DFlash
  code. Keep the target cache only for the accepted path.
- Check output identity against strict DFlash on the 64 probe prompts. Record
  the first divergence, its logits, and its cache positions. Do not label a
  run token-exact on grade agreement alone.
- Speed: the 160-prompt speed workload, three interleaved passes, exclusive
  window, paired bootstrap over prompts. Report prefill, decode, and full
  request time.
- Accuracy and identity: the four graded full sets (2,240 prompts, cap 2,048).

Later composition tests, each as its own decision:

1. Guarded-RL target with the tree, strict verification. Compare with the
   guarded-RL target on a single path.
2. A relaxed rule (delta-4) on a tree. This needs its own rule definition,
   because a tree can admit a near-tie at more than one branch.

## 8. Gates

| Stage | Gate | Decision |
|---|---|---|
| Offline probe (pilot) | Tokens per round at `n` = 32 or 64 at least x1.10 against single path | Go to timing |
| Offline probe (pilot) | Less than x1.05 at every budget up to 64 | Stop the tree line for this pair |
| Offline probe (pilot) | x1.05 to x1.10 | Run timing; decide on the modeled speed |
| Timing | Modeled speed at least x1.10 at the best budget | Build the real decoder |
| Real decoder, identity | Zero output mismatches on the 64 probe prompts, or every mismatch explained as a BF16 near-tie | Run speed and full sets |
| Real decoder, speed | At least x1.05 throughput, paired 95 % interval above 1.00 | Useful lossless speed result |

The gates are resource rules, not statistical claims. Report all budgets,
including failed ones.

## 9. Novelty and how to report

Draft trees for DFlash are prior work. This line replicates the method on the
project's pair and hardware. The project's own parts are:

- Honest accounting on a 3090: rounds, verify width cost, and wall time
  together.
- The interaction with the target-side results: the guarded-RL target and the
  relaxed rule (delta-4). Earlier notes say near-ties overlap with tree gains,
  so the lossy gain must be measured on top of a tree.

Do not call the tree a new method.

## 10. Implementation map

| Piece | Plan |
|---|---|
| Top-K table | Add a `--topk K` option to the `table` step of [draft_start_collect.py](../scripts/draft_start_collect.py), or a small new script that imports its functions. New arrays: `topk_ids` (int32) and `topk_p` (float16), shape `(sum L, 15, K)`. |
| Tree analyzer | New CPU script `scripts/draft_tree_oracle.py`. Reuse the text and terminal conventions of [draft_start_oracle.py](../scripts/draft_start_oracle.py). |
| Timing | New script `scripts/verify_width_timing.py`. |
| Tests | Best-first tree equals brute-force enumeration on small cases; `K = 1`, `n = 15` equals the normal schedule; the tree is closed under parents; the top-K cut is reported. |

Estimated size of the top-16 table: about 23,400 anchors x 15 positions x
16 x 6 bytes, about 34 MB.

## 11. Records and storage

Experiment ID: `draft-tree-v1`.

| Record | Location |
|---|---|
| Top-K table | `/home/vipen/Documents/viplol/data/target-drift/draft-tree-v1` |
| Reports and small results | `/home/vipen/Documents/viplol/target-drift/results/draft-tree-v1` |
| Logs | `/home/vipen/Documents/viplol/target-drift/logs/draft-tree-v1` |

Run manifests follow draft-start-v1: code hash, model revisions and file
hashes, prompt file hash, hardware, package versions, attention backend, and
start and end times in IST. Add a catalog entry after each run.

## 12. Main risks

| Risk | How to detect it | Interpretation |
|---|---|---|
| Deeper guesses do not fit a branch | Section 5.4 branch diagnostic | Gains stay at shallow depth; a small budget is enough |
| Verify width is expensive on the 3090 | Section 6 timing | Tokens per round gain does not become speed |
| Custom tree mask selects a slow attention kernel | Width-16 pass with and without the mask | Kernel choice, not the tree, sets the cost |
| BF16 differences change the output | Identity check with first-divergence records | No token-exact claim until explained |
| Replay differs from the online decoder | Parity against the real decoder, as in draft-start-v1 | Report the replay gain as an estimate only |
