# First LoRA objective: proposal for discussion

The first experiment uses greedy target verification (temperature 0). Let p0 be
original Qwen3-4B and p_theta its LoRA adaptation; d is the first rejected draft
token at the exact prefix that reaches that rejection. The drafter stays frozen.

## Recommended: finite-margin ranking plus forward KL

    L_rank(x,d) = max(0, m + max_{v != d} z_theta(v|x) - z_theta(d|x))
    L_preserve = E_{x ~ anchors} KL(p0(.|x) || p_theta(.|x))
    L = E_{(x,d) ~ filtered rejections} L_rank(x,d) + lambda * L_preserve

The competitor is the current adapted target's strongest non-draft token. A
positive margin requires d to beat every competitor, matching greedy acceptance.
The ranking term becomes zero once that margin is met; KL still acts. Unlike
cross-entropy, ranking alone does not keep increasing draft confidence afterward.

Compute KL at temperature 1 across the full vocabulary, sum across vocabulary,
then average over valid token positions. KL direction is original -> adapted.
Anchors must include ordinary training prefixes, already accepted draft positions,
and replay prefixes, not just the rejected positions. Held-out evaluation data
must never be used as anchors or rejection training examples.

Filter rejections using the immutable ORIGINAL model at that same prefix:
rank0(d) <= k and log p0(best) - log p0(d) <= delta. This log-probability gap is
also the raw-logit gap. Nearness is a heuristic, not a guarantee of correctness.
Measure its distribution before fixing cutoffs. Candidate initial settings:
k=5, delta=1 nat, m=0.1 logits; test m=0.5 as an ablation. These are proposals,
not settings established by evidence. Start with uniform example weights.

Treat KL as a constraint in spirit: maximize acceptance/throughput subject to
held-out quality loss <= 1 percentage point per benchmark. Lambda is a tunable
multiplier; its absolute value depends on the loss reduction and data mixture.
Log ranking loss and KL separately, then choose a small pilot sweep rather than
pretending a particular lambda guarantees a quality budget. KL is a proxy;
actual benchmark quality is the selection criterion.

## Necessary baseline: selected-token cross-entropy plus the same KL

    L_CE(x,d) = -log p_theta(d|x)
    L = E L_CE + lambda * L_preserve

Use identical filtered examples, anchor mixture, adapter capacity and update
budget. CE is simpler and may train more smoothly, but it continues rewarding
higher draft probability after greedy acceptance has already become possible.
Compare with margin+KL and with zero-update/base checkpoints.

## Why other losses are secondary

A logistic pairwise loss softplus(z_competitor-z_draft) supplies smoother
updates but never switches off completely. DPO introduces a reference-relative
preference objective that does not directly express the greedy argmax condition.
Distribution overlap losses become more natural with sampled drafting and
rejection sampling, but are unnecessary for the agreed greedy pilot.

## Memory and evaluation

Use one PEFT model and disable its adapters under no_grad for p0; keep model
weights unchanged and dropout off for the reference. This avoids two 4B copies.
Since only layers 34/35 change, the lower-layer features remain shared; caching
frozen activations is a later optimization. Do not approximate full KL by simply
renormalizing a top-k teacher distribution without documenting lost tail mass.

Measure exact full-vocabulary KL and argmax flips on identical held-out prefixes.
Also compare free-running outputs and task accuracy: teacher-forced closeness
alone does not measure how generation paths diverge. Speculation must reproduce
the adapted target's greedy output, and the base drafter pipeline must reproduce
the base target. Improvements change the target model's distribution; they do
not preserve the original target distribution by construction.

DFlash b16 proposes 15 new draft tokens per 16-token verification block; the
first token is already supplied by the target. Distinguish accepted draft count
from committed tokens per target call when reporting acceptance.

Sources: downloaded immutable model source manifests in artifacts/; published
[DFlash model](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16),
[reference verifier](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16/blob/main/dflash.py).
