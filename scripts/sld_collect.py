"""Collect and score candidate trajectories for sequence-level drift (SLD).

For each prompt the collector produces:
* the strict greedy DFlash trajectory of the current target;
* relaxed-verification trajectories at several deltas (the drafter leads
  whenever the target is within delta nats of indifference);
* optional temperature samples.

Every candidate gets a completed-answer check (math numeric answer, isolated
code tests), a strict teacher-forced replay under the current target, and
log-probability statistics. The selection keeps, per prompt, the correct
candidate with the most output tokens per decoder round, subject to a length
ratio limit and a minimum gain over greedy.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

import common
import levers
from mdpd_checks import check_answer

GENERATORS = ('greedy', 'relaxed', 'samples')


def load_prompts(source_run, partitions=('train',), domains=('math', 'code', 'general'),
                 per_domain=None, seed=17):
    rows = [json.loads(l) for l in (common.DATA / source_run / 'prompts.jsonl').read_text().splitlines()]
    rows = [r for r in rows if r['partition'] in partitions and r['domain'] in domains]
    rng = random.Random(seed)
    rng.shuffle(rows)
    if per_domain:
        kept, counts = [], {d: 0 for d in domains}
        for row in rows:
            limit = per_domain.get(row['domain'], 0) if isinstance(per_domain, dict) else per_domain
            if counts[row['domain']] < limit:
                kept.append(row)
                counts[row['domain']] += 1
        rows = kept
    return sorted(rows, key=lambda r: (r['domain'], r['id']))


def used_prompt_ids(source_run):
    """Every prompt id any run has trained on, selected with, or held out."""
    used = {json.loads(l)['id'] for l in (common.DATA / source_run / 'prompts.jsonl').read_text().splitlines()}
    for path in common.DATA.glob('*/manifest.json'):
        old = json.loads(path.read_text())
        for key, value in old.items():
            if key.endswith('prompt_ids') and isinstance(value, list):
                used.update(value)
    for path in (common.ROOT / 'results').glob('*/*/extra-prompts.jsonl'):
        used.update(json.loads(l)['id'] for l in path.read_text().splitlines() if l.strip())
    # Development-only pools are never drawn for training.
    for path in (common.DATA / 'fresh-pools').glob('dev-*.jsonl'):
        for l in path.read_text().splitlines():
            if l.strip():
                row = json.loads(l)
                used.add(row['id'])
                if row.get('source_id'):
                    used.add(row['source_id'])
    return used


def pool_prompts(name, count, seed, used):
    """Rows from a prepared fresh pool (scripts/prepare_fresh_pools.py), excluding used ids."""
    path = common.DATA / 'fresh-pools' / f'{name}.jsonl'
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r['id'] not in used]
    rng = random.Random(seed + 2000 + sum(map(ord, name)))
    rng.shuffle(rows)
    return rows[:count]


def fresh_gsm8k_prompts(source_run, count, seed, tok, max_prompt_tokens=400):
    """Unused GSM8K training questions: not in any partition of the source run, nor any prior held-out group."""
    from datasets import Dataset
    manifest = json.loads((common.DATA / 'dataset-manifest.json').read_text())
    info = manifest['gsm8k']
    files = [f for f in (common.DATA / 'hf/datasets').rglob('gsm8k-train.arrow') if info['revision'] in f.parts]
    if len(files) != 1:
        raise RuntimeError(f'Expected one pinned GSM8K training cache, found {files}')
    dataset = Dataset.from_file(str(files[0]))
    used = used_prompt_ids(source_run)
    rng = random.Random(seed + 1000)
    order = list(range(len(dataset)))
    rng.shuffle(order)
    rows = []
    for index in order:
        ident = f'gsm8k:train:{index}'
        if ident in used:
            continue
        row = dataset[index]
        prompt = row['question'] + '\nPlease reason step by step, and put your final answer within \\boxed{}.'
        ids = tok.apply_chat_template([dict(role='user', content=prompt)], tokenize=True,
                                      add_generation_prompt=True, enable_thinking=False)
        if len(ids) > max_prompt_tokens:
            continue
        rows.append(dict(id=ident, domain='math', prompt=prompt, answer=row['answer'], input_ids=ids,
                         source_split='train', partition='train-extra'))
        if len(rows) == count:
            break
    return rows


class Scorer:
    """Strict replay and log-probability statistics under one fixed target."""

    def __init__(self, target, draft, tok, meta, eos_ids):
        self.target, self.draft, self.tok, self.meta = target, draft, tok, meta
        self.eos_ids = list(eos_ids)
        self.eos = torch.tensor(self.eos_ids, device='cuda')
        self.base = levers.base_of(target)

    @torch.no_grad()
    def score(self, full_ids, n_prompt, chunk=192):
        out = self.base.model(full_ids, use_cache=False, output_hidden_states=True)
        features = levers.features_from_hidden(out.hidden_states, self.meta['taps'])
        rounds = levers.forced_acceptance(self.target, self.draft, full_ids, n_prompt,
                                          features=features, meta=self.meta, eos=self.eos)
        final = out.hidden_states[-1][0, n_prompt - 1:-1]
        labels = full_ids[0, n_prompt:]
        chosen, best = [], []
        for s in range(0, final.shape[0], chunk):
            logp = self.base.lm_head(final[s:s + chunk]).float().log_softmax(-1)
            chosen.append(logp.gather(-1, labels[s:s + chunk, None])[:, 0])
            best.append(logp.max(-1).values)
            del logp
        chosen, best = torch.cat(chosen), torch.cat(best)
        gap = best - chosen
        n_out = labels.numel()
        stats = levers.rounds_summary(rounds, n_out)
        stats.update(mean_logprob=float(chosen.mean()), min_logprob=float(chosen.min()),
                     non_greedy_tokens=int(gap.gt(1e-6).sum()), total_gap_nats=float(gap.sum()),
                     max_gap_nats=float(gap.max()))
        del out, final
        return stats, rounds

    def text(self, output_ids):
        return self.tok.decode(output_ids, skip_special_tokens=True)


def _candidate(row, generator, output_ids, scorer, n_prompt, ids, cfg, **extra):
    output_ids = [int(t) for t in output_ids]
    completed = bool(output_ids) and output_ids[-1] in scorer.eos_ids
    full = torch.cat([ids, torch.tensor([output_ids], device=ids.device)], dim=1)
    stats, _ = scorer.score(full, n_prompt)
    text = scorer.text(output_ids)
    check = check_answer(row, text, completed) if row['domain'] != 'general' else dict(passed=None, status='unchecked-general')
    return dict(prompt_id=row['id'], domain=row['domain'], generator=generator, output_ids=output_ids,
                completed=completed, output_tokens=len(output_ids), check=check, strict=stats, **extra)


@torch.no_grad()
def generate_candidates(row, scorer, cfg, generators=GENERATORS, rng=None):
    rng = rng or random.Random(0)
    ids = torch.tensor([row['input_ids']], device='cuda')
    n_prompt = ids.shape[1]
    cap = cfg['max_new_tokens']
    cands = []
    greedy_ids, rounds0 = levers.relaxed_speculative(scorer.target, scorer.draft, ids, cap, scorer.eos,
                                                     delta=0.0, meta=scorer.meta)
    greedy_out = greedy_ids[0, n_prompt:].tolist()
    greedy = _candidate(row, 'greedy', greedy_out, scorer, n_prompt, ids, cfg,
                        decoder=levers.rounds_summary([dict(accepted=r['accepted'], available=15) for r in rounds0], len(greedy_out)))
    cands.append(greedy)
    if 'relaxed' in generators:
        for delta in cfg['deltas']:
            out, rounds = levers.relaxed_speculative(scorer.target, scorer.draft, ids, cap, scorer.eos,
                                                     delta=float(delta), meta=scorer.meta)
            output = out[0, n_prompt:].tolist()
            cands.append(_candidate(row, 'relaxed', output, scorer, n_prompt, ids, cfg, delta=float(delta),
                                    relaxed=dict(rounds=len(rounds),
                                                 tokens_per_round=len(output) / max(len(rounds), 1),
                                                 deviations=sum(r['deviations'] for r in rounds),
                                                 deviation_cost=sum(r['deviation_cost'] for r in rounds))))
    if 'samples' in generators and cfg.get('samples_per_temperature', 0) > 0:
        sample_cap = int(min(cap, cfg['max_length_ratio'] * len(greedy_out) + 32))
        for temperature in cfg['sample_temperatures']:
            torch.manual_seed(rng.randrange(1 << 30))
            gen = scorer.base.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True,
                                       temperature=float(temperature), top_p=1.0, top_k=0,
                                       num_return_sequences=int(cfg['samples_per_temperature']),
                                       max_new_tokens=sample_cap, pad_token_id=scorer.tok.pad_token_id or scorer.eos_ids[0],
                                       eos_token_id=scorer.eos_ids)
            for k in range(gen.shape[0]):
                output = gen[k, n_prompt:].tolist()
                for i, t in enumerate(output):
                    if t in scorer.eos_ids:
                        output = output[:i + 1]
                        break
                if not output:
                    continue
                cands.append(_candidate(row, 'sample', output, scorer, n_prompt, ids, cfg,
                                        temperature=float(temperature), sample_index=k))
    return cands


def select_candidate(cands, cfg):
    """Pick the correct candidate with the most tokens per round; fall back to greedy."""
    greedy = next(c for c in cands if c['generator'] == 'greedy')
    g_tpr = greedy['strict']['tokens_per_round']
    g_len = max(greedy['output_tokens'], 1)
    eligible = []
    for c in cands:
        if c['domain'] == 'general':
            continue
        if not c['check'].get('passed'):
            continue
        if c['output_tokens'] > cfg['max_length_ratio'] * g_len or c['output_tokens'] < cfg.get('min_length_ratio', 0.5) * g_len:
            continue
        if c['generator'] == 'sample' and c['strict']['max_gap_nats'] > cfg.get('max_sample_gap_nats', 6.0):
            continue
        eligible.append(c)
    chosen, reason = greedy, 'greedy-kept'
    if eligible:
        best = max(eligible, key=lambda c: (c['strict']['tokens_per_round'], -c['strict']['total_gap_nats']))
        gain = best['strict']['tokens_per_round'] - g_tpr
        if best is not greedy and (gain >= cfg['min_gain_tokens_per_round'] or not greedy['check'].get('passed')):
            chosen, reason = best, 'improved' if greedy['check'].get('passed') else 'greedy-incorrect'
    elif not greedy['check'].get('passed') and greedy['domain'] != 'general':
        reason = 'no-correct-candidate'
    return dict(prompt_id=greedy['prompt_id'], domain=greedy['domain'], reason=reason,
                generator=chosen['generator'], delta=chosen.get('delta'), temperature=chosen.get('temperature'),
                greedy_tokens_per_round=g_tpr, chosen_tokens_per_round=chosen['strict']['tokens_per_round'],
                greedy_correct=greedy['check'].get('passed'), chosen_correct=chosen['check'].get('passed'),
                output_ids=chosen['output_ids'], output_tokens=chosen['output_tokens'],
                greedy_output_ids=greedy['output_ids'])


def load_models(adapter=None):
    levers.apply_memory_cap()
    target, tok = common.load_target(adapter)
    if adapter:
        target = target.merge_and_unload(safe_merge=True).eval()
    target.requires_grad_(False)
    draft = levers.load_draft()
    meta = levers.draft_meta(draft)
    eos = target.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    return Scorer(target, draft, tok, meta, eos_ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/levers-v1.json')
    p.add_argument('--section', default='sld')
    p.add_argument('--adapter')
    p.add_argument('--partitions', nargs='+', default=['train'])
    p.add_argument('--domains', nargs='+', default=['math', 'code', 'general'])
    p.add_argument('--per-domain', type=json.loads, help='JSON dict domain->count')
    p.add_argument('--generators', nargs='+', default=['greedy', 'relaxed'])
    p.add_argument('--output-dir', required=True)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--extra-gsm8k', type=int, default=0, help='Add this many unused GSM8K training prompts')
    p.add_argument('--extra-pool', action='append', default=[], metavar='NAME=COUNT',
                   help='Add COUNT unused rows from the prepared pool NAME (math-train, mbpp-full-train)')
    p.add_argument('--no-source-prompts', action='store_true', help='Collect only the extra prompts')
    a = p.parse_args()
    cfg = json.loads((common.ROOT / a.config).read_text())
    section = dict(cfg[a.section])
    out = common.ROOT / a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = [] if a.no_source_prompts else load_prompts(cfg['source_run'], tuple(a.partitions), tuple(a.domains), a.per_domain, a.seed)
    done = set()
    cand_path, sel_path = out / 'candidates.jsonl', out / 'selected.jsonl'
    if sel_path.exists():
        done = {json.loads(l)['prompt_id'] for l in sel_path.read_text().splitlines() if l.strip()}
    scorer = load_models(a.adapter)
    extra = []
    if a.extra_gsm8k:
        extra += fresh_gsm8k_prompts(cfg['source_run'], a.extra_gsm8k, a.seed, scorer.tok)
    if a.extra_pool:
        used = used_prompt_ids(cfg['source_run']) | {r['id'] for r in extra}
        for spec in a.extra_pool:
            name, count = spec.split('=')
            extra += pool_prompts(name, int(count), a.seed, used)
    if extra:
        extra_path = out / 'extra-prompts.jsonl'
        if extra_path.exists():
            # Resume: reuse the recorded extras so the prompt set is stable across restarts.
            extra = [json.loads(l) for l in extra_path.read_text().splitlines() if l.strip()]
        else:
            with extra_path.open('w') as f:
                for r in extra:
                    f.write(json.dumps(r) + '\n')
        rows = rows + extra
    if not rows:
        raise SystemExit('No prompts to collect')
    rng = random.Random(a.seed)
    started = time.time()
    for i, row in enumerate(rows):
        if row['id'] in done:
            continue
        t0 = time.time()
        cands = generate_candidates(row, scorer, section, tuple(a.generators), rng)
        chosen = select_candidate(cands, section)
        with cand_path.open('a') as f:
            for c in cands:
                f.write(json.dumps(c) + '\n')
        with sel_path.open('a') as f:
            f.write(json.dumps(chosen) + '\n')
        print(json.dumps(dict(i=i, n=len(rows), prompt=row['id'], reason=chosen['reason'],
                              greedy_tpr=round(chosen['greedy_tokens_per_round'], 3),
                              chosen_tpr=round(chosen['chosen_tokens_per_round'], 3),
                              seconds=round(time.time() - t0, 1), elapsed=round(time.time() - started))), flush=True)
    common.write_json(out / 'manifest.json', dict(config=section, adapter=a.adapter, partitions=a.partitions,
                                                  domains=a.domains, per_domain=a.per_domain, generators=a.generators,
                                                  prompts=len(rows), extra_gsm8k=a.extra_gsm8k, extra_pools=a.extra_pool, extra_prompts=len(extra), extra_prompt_ids=[r['id'] for r in extra],
                                                  source_run=cfg['source_run'], seed=a.seed))


if __name__ == '__main__':
    main()
