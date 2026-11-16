"""Shared training utilities for the FSD and SLD levers."""
import json
import math
import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

import common
import levers
from mdpd_checks import check_answer
from speculation import speculative


def load_prompt_table(source_run):
    rows = [json.loads(l) for l in (common.DATA / source_run / 'prompts.jsonl').read_text().splitlines()]
    return {r['id']: r for r in rows}


def load_rollouts(source_run, partitions=('train',), step=0, domains=None):
    """Original-target greedy rollouts recorded by the MDPD run (step 0 = immutable original)."""
    table = load_prompt_table(source_run)
    out = []
    for line in (common.DATA / source_run / 'rollouts.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['partition'] not in partitions or r['step'] != step:
            continue
        row = table[r['prompt_id']]
        if domains and row['domain'] not in domains:
            continue
        out.append(dict(prompt_id=r['prompt_id'], domain=row['domain'], input_ids=row['input_ids'],
                        output_ids=r['output_ids'], completed=r['completed']))
    return out


class DualKL:
    """Multiplicative dual ascent that keeps a running KL near a budget."""

    def __init__(self, budget, initial, lr, maximum, minimum=0.1):
        self.budget, self.value, self.lr, self.maximum, self.minimum = budget, initial, lr, maximum, minimum

    def step(self, kl):
        violation = max(-1.0, min(1.0, (kl - self.budget) / self.budget))
        self.value = float(min(self.maximum, max(self.minimum, self.value * math.exp(self.lr * violation))))
        return self.value


def lr_at(step, total, peak, warmup, floor=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def make_trainable(target, lora_cfg, init_adapter=None):
    target.config.use_cache = False
    target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    target.enable_input_require_grads()
    if init_adapter:
        model = PeftModel.from_pretrained(target, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(target, LoraConfig(task_type='CAUSAL_LM', **lora_cfg))
    params = [p for p in model.parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all('lora_' in n for n in names), 'Only LoRA parameters may train'
    return model, params, names


def make_full_layers(target, layer_ids):
    """Train every weight of the listed decoder layers, no LoRA.

    The originals stay on the device for the reference forward (common.full_layer_switch). The input
    embeddings are left without a gradient on purpose: nothing below the first trained layer needs one,
    so the backward pass stops there.
    """
    layer_ids = [int(i) for i in layer_ids]
    target.config.use_cache = False
    target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    target.requires_grad_(False)
    for i in layer_ids:
        target.model.layers[i].requires_grad_(True)
    common.full_layer_switch(target, layer_ids)
    params = [p for p in target.parameters() if p.requires_grad]
    names = [n for n, p in target.named_parameters() if p.requires_grad]
    allowed = tuple(f'model.layers.{i}.' for i in layer_ids)
    assert names and all(n.startswith(allowed) for n in names), 'Only the listed layers may train'
    return target, params, names


@torch.no_grad()
def reference_logits(model, ids, keep):
    with model.disable_adapter():
        return model(ids, logits_to_keep=keep, use_cache=False).logits[0].float()


def kl_positions(n_prompt, length, count, rng):
    pool = list(range(n_prompt - 1, length - 1))
    if len(pool) > count:
        pool = sorted(rng.sample(pool, count))
    return torch.tensor(pool, device='cuda')


class Evaluator:
    """Quick development checks: replay of original trajectories and real strict decoding."""

    def __init__(self, source_run, draft, tok, meta, eos_ids, replay_per_domain, decode_per_domain, max_new_tokens, seed=17):
        self.draft, self.tok, self.meta, self.eos_ids = draft, tok, meta, eos_ids
        self.eos = torch.tensor(eos_ids, device='cuda')
        self.max_new_tokens = max_new_tokens
        self.table = load_prompt_table(source_run)
        dev = load_rollouts(source_run, ('validation', 'monitor'), 0)
        rng = random.Random(seed)
        rng.shuffle(dev)
        by = defaultdict(list)
        for r in dev:
            by[r['domain']].append(r)
        self.replay = [r for d in sorted(by) for r in by[d][:replay_per_domain]]
        self.decode = [r for d in sorted(by) for r in by[d][:decode_per_domain]]
        self.baseline = None

    @torch.no_grad()
    def run(self, model, label):
        was_training = model.training
        model.eval()
        base = levers.base_of(model)
        replay = defaultdict(list)
        for r in self.replay:
            ids = torch.tensor([r['input_ids'] + r['output_ids']], device='cuda')
            rounds = levers.forced_acceptance(model, self.draft, ids, len(r['input_ids']), meta=self.meta, eos=self.eos)
            replay[r['domain']].append(levers.rounds_summary(rounds, len(r['output_ids']))['tokens_per_round'])
        decode = defaultdict(list)
        details = []
        for r in self.decode:
            ids = torch.tensor([r['input_ids']], device='cuda')
            result, trace = speculative(base, self.draft, ids, self.max_new_tokens, self.eos)
            out = result[0, ids.shape[1]:].tolist()
            tpr = len(out) / max(len(trace), 1)
            original = r['output_ids']
            prefix = 0
            for x, y in zip(out, original):
                if x != y:
                    break
                prefix += 1
            row = self.table[r['prompt_id']]
            completed = bool(out) and out[-1] in self.eos_ids
            check = check_answer(row, self.tok.decode(out, skip_special_tokens=True), completed) if row['domain'] != 'general' else dict(passed=None)
            decode[r['domain']].append(dict(tokens_per_round=tpr, identical=out == original,
                                            common_prefix_fraction=prefix / max(len(original), 1),
                                            correct=check.get('passed'), output_tokens=len(out)))
            details.append(dict(prompt_id=r['prompt_id'], domain=r['domain'], tokens_per_round=tpr,
                                identical=out == original, correct=check.get('passed'), output_tokens=len(out)))
        summary = dict(label=label)
        for d in sorted(set(replay) | set(decode)):
            dec = decode.get(d, [])
            summary[d] = dict(replay_tokens_per_round=sum(replay[d]) / len(replay[d]) if replay.get(d) else None,
                              decode_tokens_per_round=sum(x['tokens_per_round'] for x in dec) / len(dec) if dec else None,
                              identical_outputs=sum(x['identical'] for x in dec),
                              mean_common_prefix=sum(x['common_prefix_fraction'] for x in dec) / len(dec) if dec else None,
                              correct=sum(1 for x in dec if x['correct']) if dec and d != 'general' else None,
                              decoded=len(dec))
        alld = [x for d in decode for x in decode[d]]
        allr = [x for d in replay for x in replay[d]]
        summary['all'] = dict(replay_tokens_per_round=sum(allr) / len(allr) if allr else None,
                              decode_tokens_per_round=sum(x['tokens_per_round'] for x in alld) / len(alld) if alld else None,
                              identical_outputs=sum(x['identical'] for x in alld), decoded=len(alld),
                              correct=sum(1 for x in alld if x['correct']),
                              checked=sum(1 for x in alld if x['correct'] is not None))
        summary['details'] = details
        if was_training:
            model.train()
        return summary


def sft_loss_chunked(model, ids, n_prompt, chunk=128):
    """Mean next-token cross-entropy over the response without full-vocabulary logits in memory.

    The LM head and the loss are recomputed per chunk in the backward pass, so the
    peak holds one chunk of float logits instead of the whole response.
    Returns (loss, argmax token match rate).
    """
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    base = levers.base_of(model)
    hidden = base.model(ids, use_cache=False).last_hidden_state[0, n_prompt - 1:-1]
    labels = ids[0, n_prompt:]
    head = base.lm_head

    def piece(h, l):
        logits = head(h).float()
        return F.cross_entropy(logits, l, reduction='sum'), logits.argmax(-1).eq(l).sum()

    total = hidden.new_zeros((), dtype=torch.float32)
    matches = 0
    for s in range(0, hidden.shape[0], chunk):
        loss_c, match_c = checkpoint(piece, hidden[s:s + chunk], labels[s:s + chunk], use_reentrant=False)
        total = total + loss_c
        matches += int(match_c)
    return total / labels.numel(), matches / labels.numel()


def save_adapter(model, directory, extra):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(directory))
    common.write_json(directory / 'training-record.json', extra)


def now():
    return datetime.now(timezone.utc).isoformat()


def pref_loss_chunked(model, ids, n_prompt, beta=1.0, chunk=128, max_gap=None):
    """Token-level preference on the deviating decisions of one trajectory, KL anchor on the rest.

    The reference is the same model with adapters disabled. A response position
    deviates when the reference argmax (the rejected token) differs from the
    trajectory token (the chosen token). On deviating positions the loss is
    -log sigmoid(beta * [(log p(c) - log p_ref(c)) - (log p(r) - log p_ref(r))]).
    On every other position the loss is the full-vocabulary forward KL from the
    reference, so the trajectory itself holds the model in place where no change
    is wanted. Logits are computed per chunk and recomputed in the backward pass.

    max_gap (nats): when set, only deviating positions whose reference gap
    log p_ref(r) - log p_ref(c) is at most max_gap are learned. Deviating
    positions with a larger gap get no loss: no preference, no cross-entropy and
    no KL. With max_gap=None every deviating position is learned.
    Returns (pref_mean, ce_dev_mean, kl_mean, stats); the first two are means
    over the learned positions, the KL is a mean over the non-deviating positions.
    """
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    base = levers.base_of(model)
    labels = ids[0, n_prompt:]
    with torch.no_grad():
        with model.disable_adapter():
            ref = model(ids, use_cache=False).logits[0, n_prompt - 1:-1]
        rejected = ref.argmax(-1)
        deviating = rejected.ne(labels)
        idx_all = torch.arange(labels.numel(), device=ref.device)
        # The softmax normalizer cancels in a difference of log-probabilities, so raw logits give the gap.
        gap = (ref[idx_all, rejected].float() - ref[idx_all, labels].float()).clamp_min(0)
        learn = deviating if max_gap is None else deviating & gap.le(max_gap)
        keep = ~deviating
    hidden = base.model(ids, use_cache=False).last_hidden_state[0, n_prompt - 1:-1]
    head = base.lm_head

    def piece(h, lab, rej, ref_chunk, lrn, kp):
        logits = head(h).float()
        logp = logits.log_softmax(-1)
        ref_logp = ref_chunk.float().log_softmax(-1)
        idx = torch.arange(lab.numel(), device=h.device)
        lc, lr = logp[idx, lab], logp[idx, rej]
        rc, rr = ref_logp[idx, lab], ref_logp[idx, rej]
        margin = (lc - rc) - (lr - rr)
        lrnf, kpf = lrn.float(), kp.float()
        pref = -(F.logsigmoid(beta * margin) * lrnf).sum()
        ce = -(lc * lrnf).sum()
        kl = ((ref_logp.exp() * (ref_logp - logp)).sum(-1) * kpf).sum()
        flips = (logits.argmax(-1).eq(lab) & lrn).sum()
        return pref, ce, kl, flips, (margin.detach() * lrnf).sum()

    pref_sum = hidden.new_zeros((), dtype=torch.float32)
    ce_sum = hidden.new_zeros((), dtype=torch.float32)
    kl_sum = hidden.new_zeros((), dtype=torch.float32)
    flips, margin_sum = 0, 0.0
    for s in range(0, hidden.shape[0], chunk):
        p, c, k, f, m = checkpoint(piece, hidden[s:s + chunk], labels[s:s + chunk], rejected[s:s + chunk],
                                   ref[s:s + chunk], learn[s:s + chunk], keep[s:s + chunk], use_reentrant=False)
        pref_sum = pref_sum + p
        ce_sum = ce_sum + c
        kl_sum = kl_sum + k
        flips += int(f)
        margin_sum += float(m)
    n_dev = int(deviating.sum())
    n_learn = int(learn.sum())
    n_keep = int(keep.sum())
    stats = dict(deviating=n_dev, learned=n_learn, positions=int(labels.numel()), flip_rate=flips / max(n_learn, 1),
                 mean_margin=margin_sum / max(n_learn, 1))
    return pref_sum / max(n_learn, 1), ce_sum / max(n_learn, 1), kl_sum / max(n_keep, 1), stats
