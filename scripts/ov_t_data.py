"""Overnight 2026-10-29, target line: samples, greedy outputs, grades, draftability, gate G-P and training files.

Subcommands (all paths under --root, default $O/data/<set>):

  sample   (GPU) For each prompt of <set>/prompts.jsonl in this shard: 8 samples (temperature 0.8, top-p 1,
           top-k off, cap 1024 new tokens, stop at <|im_end|> or <|endoftext|>) with HF generate, and the
           greedy output of the strict DFlash decoder (pinned drafter, cap 1024, the official decoder as in the
           full-set harness). Writes samples.shard<K>of<N>.jsonl and greedy.shard<K>of<N>.jsonl, one line per
           prompt, flushed; a restart skips the prompts that exist. --reuse DIR copies the lines of the
           prompts that DIR already has (main reuses the pilot).
  submit   (CPU) Math grading (answer_grading, in this process, 10 s limit per output) of every sample and
           greedy output -> grades-math.jsonl. Code outputs go to $O/to-grade/<name>.jsonl for the local
           bwrap bridge (no model code runs on praj).
  score    (GPU) Draftability (ov_t_draftability) of every complete sample and every greedy output ->
           scores.jsonl. For the greedy outputs it also compares the replay rounds with the real decoder.
  collect  (CPU) Wait at most --wait-min minutes for $O/graded/<name>.jsonl, then merge all grades ->
           grades.jsonl. Without the graded file, the code prompts are left out (recorded).
  gate     (CPU) Gate G-P (plan section 4) on the pilot -> decisions/G-P.json.
  select   (CPU) Training files: T1 = the most draftable correct sample per prompt, T2 = a random correct
           sample per prompt (random.Random(17)) -> train-T1.jsonl, train-T2.jsonl, select-summary.json.

Definitions. Tokens per round of a text = committed / rounds of its block replay (ov_t_draftability).
Pooled tokens per round of a set of texts = sum of committed / sum of rounds. A sample is complete when it
has a stop id within 1024 tokens (it is cut after the first stop id); incomplete samples are dropped. The
median correct sample of a prompt is the correct sample at index k // 2 of its k correct samples sorted by
tokens per round (the upper median). Intervals: paired bootstrap over prompts (2,000 resamples, seed 0).
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import random
import signal
import statistics
import sys
import time
from pathlib import Path

import common

sys.path.insert(0, str(common.ROOT / 'third_party/dflash'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
STOP_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|>
GREEDY_STOP = [151645]  # the full-set harness stops at tokenizer.eos_token_id
SAMPLES = 8
TEMPERATURE = 0.8
MAX_NEW = 1024
GATE_RATIO = 1.05
SEED = 17
BOOT = 2000
O_DEFAULT = common.ROOT / 'results/overnight-1029'


def now_utc():
    return dt.datetime.now(dt.timezone.utc)


def stamp(t=None):
    t = t or now_utc()
    return f'{t:%Y-%m-%d %H:%M:%S} UTC / {t.astimezone(IST):%Y-%m-%d %H:%M:%S} IST'


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


def read_jsonl(path):
    """Complete lines of a JSONL file (a truncated last line is ignored)."""
    path = Path(path)
    if not path.is_file():
        return []
    data = path.read_bytes()
    out = []
    for raw in data[:data.rfind(b'\n') + 1].split(b'\n'):
        if raw.strip():
            out.append(json.loads(raw))
    return out


def read_glob(directory, pattern):
    out = []
    for path in sorted(Path(directory).glob(pattern)):
        out += read_jsonl(path)
    return out


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in rows))
    tmp.replace(path)


def load_prompts(set_dir):
    rows = read_jsonl(Path(set_dir) / 'prompts.jsonl')
    if not rows:
        raise SystemExit(f'no prompts in {set_dir}/prompts.jsonl')
    return rows


def cut_at_stop(ids, stops=STOP_IDS):
    """(ids up to and including the first stop id, complete)."""
    for k, t in enumerate(ids):
        if t in stops:
            return list(ids[:k + 1]), True
    return list(ids), False


# ---------------------------------------------------------------------------
# sample (GPU)
# ---------------------------------------------------------------------------

def generation_config(tok):
    from transformers import GenerationConfig
    return GenerationConfig(do_sample=True, temperature=TEMPERATURE, top_p=1.0, top_k=0, min_p=None,
                            repetition_penalty=1.0, max_new_tokens=MAX_NEW, num_return_sequences=SAMPLES,
                            eos_token_id=list(STOP_IDS), pad_token_id=tok.pad_token_id or STOP_IDS[1])


def sample_batch(model, tok, rows, seed, cfg):
    """8 samples per prompt with the fast sampler (ov_t_sampler; the HF generate path is sample_batch_hf)."""
    import ov_t_sampler
    prompts = [r['input_ids'] for r in rows for _ in range(SAMPLES)]
    got = ov_t_sampler.sample(model, prompts, temperature=TEMPERATURE, max_new=MAX_NEW, stop_ids=STOP_IDS,
                              pad_id=cfg.pad_token_id, seed=seed)
    return [[dict(output_ids=seq, complete=complete) for seq, complete in got[i * SAMPLES:(i + 1) * SAMPLES]]
            for i in range(len(rows))]


def sample_batch_hf(model, tok, rows, seed, cfg):
    import torch
    width = max(len(r['input_ids']) for r in rows)
    pad = cfg.pad_token_id
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    att = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):  # left padding
        n = len(r['input_ids'])
        ids[i, width - n:] = torch.tensor(r['input_ids'])
        att[i, width - n:] = 1
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        out = model.generate(input_ids=ids.to(model.device), attention_mask=att.to(model.device), generation_config=cfg,
                             use_model_defaults=False)
    new = out[:, width:].tolist()
    result = []
    for i, r in enumerate(rows):
        samples = []
        for j in range(SAMPLES):
            seq, complete = cut_at_stop(new[i * SAMPLES + j])
            samples.append(dict(output_ids=seq, complete=complete))
        result.append(samples)
    return result


def cmd_sample(a):
    import torch
    import vd_v1_fullset as F
    from dflash.model import dflash_generate
    set_dir = Path(a.root)
    prompts = load_prompts(set_dir)
    mine = [p for k, p in enumerate(prompts) if k % a.num_shards == a.shard]
    s_path = set_dir / f'samples.shard{a.shard}of{a.num_shards}.jsonl'
    g_path = set_dir / f'greedy.shard{a.shard}of{a.num_shards}.jsonl'
    have_s = {r['prompt_id'] for r in read_glob(set_dir, 'samples.*.jsonl')}
    have_g = {r['prompt_id'] for r in read_glob(set_dir, 'greedy.*.jsonl')}
    if a.reuse and a.shard == 0:
        reuse = Path(a.reuse)
        ids = {p['prompt_id'] for p in prompts}
        for kind, have in (('samples', have_s), ('greedy', have_g)):
            rows = [r for r in read_glob(reuse, f'{kind}.shard*.jsonl') if r['prompt_id'] in ids and r['prompt_id'] not in have]
            if rows:
                with open(set_dir / f'{kind}.reused.jsonl', 'a') as f:
                    for r in rows:
                        f.write(json.dumps(r, separators=(',', ':')) + '\n')
                have.update(r['prompt_id'] for r in rows)
                log(f'reused {len(rows)} {kind} lines from {reuse}')
    elif a.reuse:  # shard 0 copies the reused lines; the other shards only skip those prompts
        have_s |= {r['prompt_id'] for r in read_glob(Path(a.reuse), 'samples.shard*.jsonl')}
        have_g |= {r['prompt_id'] for r in read_glob(Path(a.reuse), 'greedy.shard*.jsonl')}
    todo_s = [p for p in mine if p['prompt_id'] not in have_s]
    todo_g = [] if a.no_greedy else [p for p in mine if p['prompt_id'] not in have_g]
    log(f'sample: {len(prompts)} prompts, {len(mine)} in shard {a.shard}/{a.num_shards}; to do: samples '
        f'{len(todo_s)}, greedy {len(todo_g)}')
    if not todo_s and not todo_g:
        return 0
    target, drafter = F.load_models()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    cfg = generation_config(tok)
    log(f'generation config: {cfg.to_json_string(use_diff=True)}')
    started = time.time()
    deadline = started + a.budget_min * 60 if a.budget_min else None
    # Group similar prompts (same domain) so batch lengths are similar.
    todo_s.sort(key=lambda p: (p['domain'], p.get('order', 0)))
    done = tokens = 0
    with open(s_path, 'a') as f:
        for b in range(0, len(todo_s), a.batch_prompts):
            if deadline and time.time() > deadline:
                log(f'sample: time budget {a.budget_min} min reached after {done} prompts; stop sampling')
                break
            rows = todo_s[b:b + a.batch_prompts]
            seed = SEED * 1000003 + int(hashlib.sha256(rows[0]['prompt_id'].encode()).hexdigest()[:8], 16)
            t0 = time.time()
            res = sample_batch(target, tok, rows, seed, cfg)
            for r, samples in zip(rows, res):
                f.write(json.dumps(dict(prompt_id=r['prompt_id'], domain=r['domain'], seed=seed, samples=samples),
                                   separators=(',', ':')) + '\n')
                tokens += sum(len(s['output_ids']) for s in samples)
            f.flush()
            done += len(rows)
            log(f'sample: {done}/{len(todo_s)} prompts | batch {time.time() - t0:.1f} s | {tokens} tokens | '
                f'{tokens / (time.time() - started):.0f} tokens/s | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
            torch.cuda.empty_cache()
    with open(g_path, 'a') as f:
        for k, r in enumerate(todo_g):
            ids = torch.tensor([r['input_ids']], device=target.device)
            with torch.inference_mode():
                res = dflash_generate(drafter, target=target, input_ids=ids, max_new_tokens=MAX_NEW,
                                      stop_token_ids=GREEDY_STOP, temperature=0.0, block_size=16, return_stats=True)
            out = res.output_ids[0, res.num_input_tokens:].tolist()
            f.write(json.dumps(dict(prompt_id=r['prompt_id'], domain=r['domain'], output_ids=out,
                                    complete=any(t in STOP_IDS for t in out),
                                    acceptance_lengths=[int(x) for x in res.acceptance_lengths],
                                    rounds=len(res.acceptance_lengths)), separators=(',', ':')) + '\n')
            f.flush()
            if (k + 1) % 50 == 0 or k + 1 == len(todo_g):
                log(f'greedy: {k + 1}/{len(todo_g)} prompts')
    log(f'sample: shard {a.shard}/{a.num_shards} done in {time.time() - started:.0f} s')
    return 0


# ---------------------------------------------------------------------------
# grading (CPU)
# ---------------------------------------------------------------------------

class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def grader_row(prompt):
    """The reference row in the form the graders take (as vd_v1_d1_grade.grader_row)."""
    import answer_grading
    domain, answer = prompt['domain'], prompt.get('answer')
    if domain == 'gsm8k':
        answer = str(answer)
        return dict(answer=answer if '####' in answer else '#### ' + answer)
    if domain == 'math':
        answer = str(answer)
        boxed = answer_grading.last_boxed(answer) if ('\\boxed' in answer or '\\fbox' in answer) else None
        return dict(answer=boxed if boxed is not None else answer)
    if domain == 'mbpp':
        setup = prompt.get('test_setup_code') or ''
        return dict(task_id=prompt['prompt_id'], code=answer or '', test_list=list(prompt.get('test_list') or []),
                    test_imports=[setup] if setup.strip() else [])
    raise ValueError(f'{prompt["prompt_id"]}: unknown domain {domain!r}')


def grade_math(domain, row, text, limit_s=10):
    import answer_grading
    fn = answer_grading.grade_gsm8k if domain == 'gsm8k' else answer_grading.grade_math500
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(limit_s)
    try:
        g = fn(row, text)
        return dict(passed=bool(g.get('passed')), status=g.get('status'))
    except Timeout:
        return dict(passed=False, status='grader-timeout')
    except Exception as exc:  # noqa: BLE001
        return dict(passed=False, status='grader-error', error=f'{type(exc).__name__}: {exc}'[:200])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def outputs(set_dir):
    """[(prompt_id, kind, index, output_ids, complete)] for every sample and greedy output."""
    out = []
    for r in read_glob(set_dir, 'samples.*.jsonl'):
        for j, s in enumerate(r['samples']):
            out.append((r['prompt_id'], 'sample', j, s['output_ids'], s['complete']))
    for r in read_glob(set_dir, 'greedy.*.jsonl'):
        out.append((r['prompt_id'], 'greedy', 0, r['output_ids'], r['complete']))
    seen = {}
    for o in out:  # the last line of a key wins (a restart can repeat a prompt)
        seen[(o[0], o[1], o[2])] = o
    return list(seen.values())


def decoder():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))

    def decode(ids):
        # As the vd-v1 graders: the text before the first stop id, special tokens skipped.
        cut, complete = cut_at_stop(ids)
        return tok.decode(cut[:-1] if complete else cut, skip_special_tokens=True)
    return decode


def cmd_submit(a):
    set_dir = Path(a.root)
    prompts = {p['prompt_id']: p for p in load_prompts(set_dir)}
    decode = decoder()
    math_rows, code_items = [], []
    t0 = time.time()
    for pid, kind, j, ids, complete in outputs(set_dir):
        p = prompts[pid]
        text = decode(ids)
        if p['domain'] in ('gsm8k', 'math'):
            g = grade_math(p['domain'], grader_row(p), text)
            math_rows.append(dict(prompt_id=pid, kind=kind, index=j, complete=complete, **g))
        else:
            code_items.append(dict(key=f'{pid}|{kind}|{j}', grader='mbpp', row=grader_row(p), text=text,
                                   prompt_id=pid, kind=kind, index=j, complete=complete))
    write_jsonl(set_dir / 'grades-math.jsonl', math_rows)
    name = a.name or f'{set_dir.name}-code'
    to_grade = Path(a.o) / 'to-grade' / f'{name}.jsonl'
    write_jsonl(to_grade, code_items)
    log(f'submit: {len(math_rows)} math outputs graded in {time.time() - t0:.0f} s '
        f'({sum(r["passed"] for r in math_rows)} pass); {len(code_items)} code outputs -> {to_grade}')
    return 0


def cmd_collect(a):
    set_dir = Path(a.root)
    name = a.name or f'{set_dir.name}-code'
    graded = Path(a.o) / 'graded' / f'{name}.jsonl'
    expected = len(read_jsonl(Path(a.o) / 'to-grade' / f'{name}.jsonl'))
    t0 = time.time()
    while expected > 0:
        rows = read_jsonl(graded) if graded.is_file() else []
        if graded.is_file() and len(rows) >= expected:
            break
        if time.time() - t0 > a.wait_min * 60:
            break
        time.sleep(30)
    code = read_jsonl(graded) if graded.is_file() else []
    by_key = {r['key']: r for r in code}
    missing_code = expected > 0 and len(by_key) < expected
    rows = read_jsonl(set_dir / 'grades-math.jsonl')
    for item in read_jsonl(Path(a.o) / 'to-grade' / f'{name}.jsonl'):
        g = by_key.get(item['key'])
        if g is None:
            continue
        rows.append(dict(prompt_id=item['prompt_id'], kind=item['kind'], index=item['index'], complete=item['complete'],
                         passed=bool(g.get('passed')), status=g.get('status')))
    write_jsonl(set_dir / 'grades.jsonl', rows)
    info = dict(code_expected=expected, code_graded=len(by_key), code_missing=bool(missing_code),
                waited_seconds=round(time.time() - t0), graded_file=str(graded), time=stamp())
    common.write_json(set_dir / 'grades-info.json', info)
    log(f'collect: {len(rows)} grades ({len(by_key)}/{expected} code from the bridge, waited '
        f'{info["waited_seconds"]} s){" | CODE MISSING: code prompts are left out" if missing_code else ""}')
    return 0


# ---------------------------------------------------------------------------
# score (GPU)
# ---------------------------------------------------------------------------

def cmd_score(a):
    import torch
    import levers
    import ov_t_draftability as D
    set_dir = Path(a.root)
    prompts = {p['prompt_id']: p for p in load_prompts(set_dir)}
    path = set_dir / 'scores.jsonl'
    if a.reuse:
        reuse = read_jsonl(Path(a.reuse) / 'scores.jsonl')
        have = {(r['prompt_id'], r['kind'], r['index']) for r in read_jsonl(path)}
        rows = [r for r in reuse if r['prompt_id'] in prompts and (r['prompt_id'], r['kind'], r['index']) not in have]
        if rows:
            with open(path, 'a') as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(',', ':')) + '\n')
            log(f'reused {len(rows)} scores from {a.reuse}')
    have = {(r['prompt_id'], r['kind'], r['index']) for r in read_jsonl(path)}
    items = []
    for pid, kind, j, ids, complete in outputs(set_dir):
        if (pid, kind, j) in have or (kind == 'sample' and not complete) or not ids:
            continue
        items.append(dict(prompt_id=pid, kind=kind, index=j, input_ids=prompts[pid]['input_ids'], output_ids=ids))
    log(f'score: {len(items)} texts to score ({len(have)} done before)')
    if not items:
        return 0
    target, _ = common.load_target()
    target.requires_grad_(False)
    draft = levers.load_draft()
    meta = levers.draft_meta(draft)
    t0 = time.time()
    chunk = 512
    with open(path, 'a') as f:
        for c in range(0, len(items), chunk):
            part = items[c:c + chunk]
            res = D.score_texts(target, draft, part, meta, a.max_tokens, a.max_texts, stop_ids=STOP_IDS)
            for it, r in zip(part, res):
                f.write(json.dumps(dict(prompt_id=it['prompt_id'], kind=it['kind'], index=it['index'],
                                        rounds=r['rounds'], committed=r['committed'], output_tokens=r['output_tokens'],
                                        ended=r['ended'], accepted=r['accepted']), separators=(',', ':')) + '\n')
            f.flush()
            done = c + len(part)
            log(f'score: {done}/{len(items)} texts | {time.time() - t0:.0f} s | '
                f'{done / (time.time() - t0):.1f} texts/s | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
    return 0


# ---------------------------------------------------------------------------
# gate and selection (CPU)
# ---------------------------------------------------------------------------

def tpr(s):
    return s['committed'] / s['rounds'] if s['rounds'] else 0.0


def assemble(set_dir):
    """Per prompt: domain, greedy score (+ real rounds), correct complete samples with scores."""
    prompts = {p['prompt_id']: p for p in load_prompts(set_dir)}
    scores = {(r['prompt_id'], r['kind'], r['index']): r for r in read_jsonl(Path(set_dir) / 'scores.jsonl')}
    grades = {(r['prompt_id'], r['kind'], r['index']): r for r in read_jsonl(Path(set_dir) / 'grades.jsonl')}
    greedy = {r['prompt_id']: r for r in read_glob(set_dir, 'greedy.*.jsonl')}
    samples = {r['prompt_id']: r for r in read_glob(set_dir, 'samples.*.jsonl')}
    out = {}
    counts = dict(prompts=len(prompts), sampled=0, samples=0, complete=0, graded=0, correct=0, scored=0)
    for pid, p in prompts.items():
        if pid not in samples:
            continue
        counts['sampled'] += 1
        cand = []
        for j, s in enumerate(samples[pid]['samples']):
            counts['samples'] += 1
            counts['complete'] += bool(s['complete'])
            g = grades.get((pid, 'sample', j))
            counts['graded'] += g is not None
            sc = scores.get((pid, 'sample', j))
            counts['scored'] += sc is not None
            if s['complete'] and g is not None and g['passed'] and sc is not None and sc['rounds']:
                counts['correct'] += 1
                cand.append(dict(index=j, output_ids=s['output_ids'], rounds=sc['rounds'], committed=sc['committed'],
                                 output_tokens=sc['output_tokens'], tpr=tpr(sc)))
        gs = scores.get((pid, 'greedy', 0))
        gg = grades.get((pid, 'greedy', 0))
        out[pid] = dict(domain=p['domain'], input_ids=p['input_ids'], correct=cand,
                        greedy=dict(rounds=gs['rounds'], committed=gs['committed'], output_tokens=gs['output_tokens'],
                                    tpr=tpr(gs), real_rounds=greedy[pid]['rounds'],
                                    real_committed=sum(greedy[pid]['acceptance_lengths']),
                                    complete=greedy[pid]['complete'], passed=bool(gg and gg['passed']))
                        if gs is not None and pid in greedy and gs['rounds'] else None)
    return out, counts


def best(cand):
    return max(cand, key=lambda c: (c['tpr'], -c['index']))


def median_sample(cand):
    ranked = sorted(cand, key=lambda c: (c['tpr'], c['index']))
    return ranked[len(ranked) // 2]


def pooled(xs):
    r = sum(x['rounds'] for x in xs)
    return sum(x['committed'] for x in xs) / r if r else None


def boot_ratio(pairs, resamples=BOOT, seed=0):
    """Paired bootstrap over prompts of pooled(num) / pooled(den); pairs = [(num_text, den_text)]."""
    import numpy as np
    arr = np.asarray([[a['committed'], a['rounds'], b['committed'], b['rounds']] for a, b in pairs], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(resamples, len(arr)))
    s = arr[idx].sum(axis=1)
    ratios = (s[:, 0] / s[:, 1]) / (s[:, 2] / s[:, 3])
    return [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]


def comparisons(data, domains=None, need_greedy=True):
    """Pooled tokens per round of the selected, median and greedy texts on the same prompts.

    need_greedy True (the gate): only prompts with a correct complete sample AND a greedy score. False (the
    main set, sampled without greedy outputs): every prompt with a correct complete sample; the greedy
    comparison is then left out.
    """
    rows = [(pid, d) for pid, d in data.items() if d['correct'] and (d['greedy'] is not None or not need_greedy)
            and (domains is None or d['domain'] in domains)]
    if not rows:
        return None
    sel = [best(d['correct']) for _, d in rows]
    med = [median_sample(d['correct']) for _, d in rows]
    out = dict(prompts=len(rows), correct_per_prompt=statistics.fmean(len(d['correct']) for _, d in rows),
               single_correct=sum(len(d['correct']) == 1 for _, d in rows),
               tpr_selected=pooled(sel), tpr_median=pooled(med))
    out['ratio_vs_median'] = out['tpr_selected'] / out['tpr_median']
    out['ratio_vs_median_ci'] = boot_ratio(list(zip(sel, med)))
    out['length_selected'] = statistics.fmean(x['output_tokens'] for x in sel)
    out['length_median'] = statistics.fmean(x['output_tokens'] for x in med)
    if all(d['greedy'] is not None for _, d in rows):
        gre = [d['greedy'] for _, d in rows]
        out['tpr_greedy'] = pooled(gre)
        out['ratio_vs_greedy'] = out['tpr_selected'] / out['tpr_greedy']
        out['ratio_vs_greedy_ci'] = boot_ratio(list(zip(sel, gre)))
        out['length_greedy'] = statistics.fmean(x['output_tokens'] for x in gre)
    return out


def greedy_check(data):
    """Replay of the greedy outputs against the real strict decoder (pre-registered tolerance 1 %)."""
    g = [d['greedy'] for d in data.values() if d['greedy'] is not None]
    if not g:
        return None
    rr, real = sum(x['rounds'] for x in g), sum(x['real_rounds'] for x in g)
    t_replay = sum(x['committed'] for x in g) / rr
    t_real = sum(x['real_committed'] for x in g) / real
    return dict(texts=len(g), rounds_equal=sum(x['rounds'] == x['real_rounds'] for x in g), rounds_ratio=rr / real,
                tokens_per_round_replay=t_replay, tokens_per_round_real=t_real, tokens_per_round_ratio=t_replay / t_real,
                within_1pct=abs(t_replay / t_real - 1) <= 0.01)


def cmd_gate(a):
    set_dir = Path(a.root)
    data, counts = assemble(set_dir)
    info = json.loads((set_dir / 'grades-info.json').read_text()) if (set_dir / 'grades-info.json').is_file() else {}
    code_missing = bool(info.get('code_missing', True))
    domains = ('gsm8k', 'math') if code_missing else None
    pooled_all = comparisons(data, domains)
    per_domain = {d: comparisons(data, (d,)) for d in ('gsm8k', 'math', 'mbpp')}
    t = now_utc()
    decision = dict(gate='G-P', plan='docs/overnight-2026-10-29-plan.md section 4',
                    rule=('GO if the most draftable correct sample per prompt gives pooled tokens per round >= 1.05 x the '
                          'greedy output AND >= 1.05 x the median correct sample; else NO-GO (skip T1-T3 and refit).'),
                    inputs=dict(set_dir=str(set_dir), prompts=str(set_dir / 'prompts.jsonl'),
                                samples_per_prompt=SAMPLES, temperature=TEMPERATURE, max_new_tokens=MAX_NEW,
                                drafter='pinned Qwen3-4B-DFlash-b16', features='original target',
                                code_grades=info, code_left_out=code_missing),
                    counts=counts, pooled=pooled_all, per_domain=per_domain, greedy_replay_check=greedy_check(data),
                    definitions=__doc__.split('Definitions. ')[1].strip(),
                    time_utc=t.strftime('%Y-%m-%d %H:%M:%S UTC'), time_ist=t.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST'))
    if pooled_all is None:
        decision.update(verdict='NO-GO', reason='no prompt with a correct complete sample and a greedy score')
    else:
        go = pooled_all['ratio_vs_greedy'] >= GATE_RATIO and pooled_all['ratio_vs_median'] >= GATE_RATIO
        decision['verdict'] = 'GO' if go else 'NO-GO'
        decision['reason'] = (f"selected/greedy {pooled_all['ratio_vs_greedy']:.4f} (95% CI "
                              f"{pooled_all['ratio_vs_greedy_ci'][0]:.4f}-{pooled_all['ratio_vs_greedy_ci'][1]:.4f}), "
                              f"selected/median {pooled_all['ratio_vs_median']:.4f} (95% CI "
                              f"{pooled_all['ratio_vs_median_ci'][0]:.4f}-{pooled_all['ratio_vs_median_ci'][1]:.4f}); "
                              f"threshold {GATE_RATIO} for both")
    out = Path(a.o) / 'decisions' / 'G-P.json'
    common.write_json(out, decision)
    log(f"G-P: {decision['verdict']} | {decision['reason']} | -> {out}")
    return 0


def cmd_select(a):
    set_dir = Path(a.root)
    data, counts = assemble(set_dir)
    info = json.loads((set_dir / 'grades-info.json').read_text()) if (set_dir / 'grades-info.json').is_file() else {}
    code_missing = bool(info.get('code_missing', True))
    rng = random.Random(SEED)
    t1, t2 = [], []
    for pid in sorted(data):
        d = data[pid]
        if not d['correct'] or (code_missing and d['domain'] == 'mbpp'):
            continue
        b = best(d['correct'])
        r = rng.choice(sorted(d['correct'], key=lambda c: c['index']))
        for rows, c, how in ((t1, b, 'most-draftable'), (t2, r, 'random')):
            rows.append(dict(prompt_id=pid, domain=d['domain'], input_ids=d['input_ids'], output_ids=c['output_ids'],
                             sample_index=c['index'], tokens_per_round=c['tpr'], rounds=c['rounds'], selection=how))
    write_jsonl(set_dir / 'train-T1.jsonl', t1)
    write_jsonl(set_dir / 'train-T2.jsonl', t2)
    summary = dict(counts=counts, code_grades=info, code_left_out=code_missing, T1=len(t1), T2=len(t2),
                   same_sample=sum(x['sample_index'] == y['sample_index'] for x, y in zip(t1, t2)),
                   domains={k: sum(x['domain'] == k for x in t1) for k in ('gsm8k', 'math', 'mbpp')},
                   tokens_T1=sum(len(x['output_ids']) for x in t1), tokens_T2=sum(len(x['output_ids']) for x in t2),
                   pooled=comparisons(data, ('gsm8k', 'math') if code_missing else None, need_greedy=False),
                   greedy_replay_check=greedy_check(data), time=stamp())
    common.write_json(set_dir / 'select-summary.json', summary)
    log(f"select: T1 {len(t1)} rows ({summary['tokens_T1']} tokens), T2 {len(t2)} rows, same sample "
        f"{summary['same_sample']} | {json.dumps(summary['pooled'])}")
    return 0 if t1 else 3


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('command', choices=['sample', 'submit', 'score', 'collect', 'gate', 'select'])
    p.add_argument('--root', required=True, help='set directory with prompts.jsonl ($O/data/pilot or $O/data/main)')
    p.add_argument('--o', default=str(O_DEFAULT), help='overnight directory (to-grade, graded, decisions)')
    p.add_argument('--name', help='to-grade / graded file stem (default <set>-code)')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--batch-prompts', type=int, default=24)
    p.add_argument('--budget-min', type=float, help='sample: stop starting new batches after this many minutes')
    p.add_argument('--reuse', help='sample / score: a set directory whose lines this set reuses (the pilot)')
    p.add_argument('--no-greedy', action='store_true', help='sample: no greedy outputs (the main set needs none)')
    p.add_argument('--wait-min', type=float, default=60)
    p.add_argument('--max-tokens', type=int, default=24000)
    p.add_argument('--max-texts', type=int, default=48)
    a = p.parse_args(argv)
    return dict(sample=cmd_sample, submit=cmd_submit, score=cmd_score, collect=cmd_collect, gate=cmd_gate,
                select=cmd_select)[a.command](a)


if __name__ == '__main__':
    sys.exit(main())
