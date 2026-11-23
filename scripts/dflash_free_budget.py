"""dflash5-free: size the drafter free-run to a token budget, and build the target SFT file from it (CPU).

The experiment (2026-11-18, user: "rollout 42m tokens from dflash drafter"): the ORIGINAL pinned DFlash drafter
(Qwen3-4B-DFlash-b16) writes free-run answers (scripts/dr_v1_collect.py --mode free: every drafter token is
accepted; the target gives the features and 1 bonus token per 16-token round) on the dflash5-v1 prompts. Then the
TARGET (Qwen3-4B) gets plain SFT on that drafter text (scripts/ov_t_train.py).

Budget: 42,000,000 tokens (prompt + output), the user's number. Basis: 5% of the DFlash training data. DFlash
trains on about 800K samples; our measured mean is 230 prompt tokens (dflash10-v1 build) + about 826 target answer
tokens = about 1,056 tokens per sample. 5% x 800,000 x 1,056 = 42,240,000; the user rounded it to 42,000,000.

Subcommands:

* size: read a merged pilot free-run (the dr_v1_collect --merge layout: prompts.jsonl, rollouts.jsonl,
  manifest.json; e.g. dflash5-free-pilot) and give K = the number of source train rows (--source-run, default
  dflash5-v1, in prompts.jsonl order) that the full free-run needs. Expected tokens of source row j = its ACTUAL prompt
  length + the pilot mean output length. K = the smallest K whose sum of expected tokens is at least
  budget x (1 + margin) (margin default 5%), at most the number of source train rows (40,000 for dflash5-v1).
  The table also gives: mean prompt and output tokens of the pilot, share at the cap, share completed (a stop id),
  mean free.target_agreement, the loop share (see below), seconds per prompt and an estimate of the collect time.
* build-sft: walk the train rows of a merged free-run in the order of the source prompts.jsonl (default: the run's
  manifest source_run) and keep rows until the sum of (prompt + output) tokens is at least the budget (the stop is
  right after the row that crosses it). Rows with no output, rows longer than --max-context (ov_t_train.py drops
  them) and, with --drop-loops, rows that the loop measure flags are skipped (they do not count to the budget).
  Writes <out-dir>/train.jsonl (prompt_id, input_ids, output_ids, completed: the ov_t_train.py input),
  <out-dir>/dev.jsonl (the 48 dev rows of the run: the co-align-v1 TARGET greedy answers, not drafter text; for a
  held-out loss) and <out-dir>/stats.json.

Loop measure (one row): W = the last --loop-window (512) output tokens (all of them when the output is shorter).
distinct_ratio = (number of distinct --loop-n-grams (32 tokens) in W) / (number of 32-gram positions in W). A
32-token run that repeats is a literal copy; normal text gives a ratio near 1.0, a loop with a period p gives about
p / (|W| - 31). The row is a loop when distinct_ratio < --loop-threshold (0.5: more than half of the 32-gram
positions repeat an earlier 32-gram). An output shorter than 32 tokens is not a loop.

Times in the outputs are IST.

usage:
  dflash_free_budget.py size --pilot-run dflash5-free-pilot [--source-run dflash5-v1] [--budget-tokens 42000000]
      [--margin 0.05] [--shards 4] [--data-root DIR] [--out results/dflash5-free/size.json]
  dflash_free_budget.py build-sft --run dflash5-free [--source-run dflash5-v1] [--budget-tokens 42000000]
      [--drop-loops] [--max-context 3072] [--data-root DIR] [--out-dir <data root>/dflash5-free-sft]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DATA_ROOT = '/home/vipen/Documents/viplol/data/target-drift'
BUDGET_TOKENS = 42_000_000
MARGIN = 0.05
SOURCE_RUN = 'dflash5-v1'
LOOP_WINDOW, LOOP_N, LOOP_THRESHOLD = 512, 32, 0.5
MAX_CONTEXT = 3072  # prompt <= 1,024 (dflash10-v1 filter) + answer <= 2,048 (the free-run cap)


def now_ist():
    return dt.datetime.now(dt.timezone.utc).astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- loop measure

def distinct_ratio(output_ids, window=LOOP_WINDOW, n=LOOP_N):
    """Distinct n-grams / n-gram positions in the last `window` tokens; None when fewer than n tokens."""
    w = list(output_ids)[-window:]
    positions = len(w) - n + 1
    if positions < 1:
        return None
    return len({tuple(w[i:i + n]) for i in range(positions)}) / positions


def is_loop(output_ids, window=LOOP_WINDOW, n=LOOP_N, threshold=LOOP_THRESHOLD):
    r = distinct_ratio(output_ids, window, n)
    return r is not None and r < threshold


# ---------------------------------------------------------------- run reading

def load_run(data_root, run):
    """(manifest, {prompt id: prompt row}, train rollouts in file order, dev rollouts in file order)."""
    folder = Path(data_root) / run
    manifest = json.loads((folder / 'manifest.json').read_text())
    prompts = {r['id']: r for r in read_jsonl(folder / 'prompts.jsonl')}
    train, dev = [], []
    for r in read_jsonl(folder / 'rollouts.jsonl'):
        (train if r['partition'] == 'train' else dev).append(r)
    return manifest, prompts, train, dev


def source_train_rows(data_root, source_run):
    rows = read_jsonl(Path(data_root) / source_run / 'prompts.jsonl')
    return [r for r in rows if r['partition'] == 'train']


def cap_of(manifest):
    return int(manifest['settings']['max_new_tokens'])


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def row_stats(rows, prompts, cap, loop_kw):
    """Stats of a list of free-run train rollouts."""
    n = len(rows)
    p_tok = [len(prompts[r['prompt_id']]['input_ids']) for r in rows]
    o_tok = [len(r['output_ids']) for r in rows]
    loops = [is_loop(r['output_ids'], **loop_kw) for r in rows]
    at_cap = [k >= cap for k in o_tok]
    free = [r.get('free') or {} for r in rows]
    drafted = sum(f.get('drafted') or 0 for f in free)
    mism = sum(f.get('mismatches') or 0 for f in free)
    return dict(
        rows=n, prompt_tokens=sum(p_tok), output_tokens=sum(o_tok), total_tokens=sum(p_tok) + sum(o_tok),
        mean_prompt_tokens=mean(p_tok), mean_output_tokens=mean(o_tok),
        at_cap=sum(at_cap), at_cap_share=sum(at_cap) / n if n else None,
        completed=sum(bool(r['completed']) for r in rows),
        completed_share=sum(bool(r['completed']) for r in rows) / n if n else None,
        mean_target_agreement=mean([f.get('target_agreement') for f in free]),
        pooled_target_agreement=1 - mism / drafted if drafted else None,
        loops=sum(loops), loop_share=sum(loops) / n if n else None,
        loop_share_at_cap=(sum(1 for c, lp in zip(at_cap, loops) if c and lp) / sum(at_cap)) if sum(at_cap) else None,
        mean_output_tokens_no_loop=mean([k for k, lp in zip(o_tok, loops) if not lp]),
        mean_seconds_per_prompt=mean([r.get('seconds') for r in rows]),
    )


# ---------------------------------------------------------------- size

def rows_for_budget(prompt_lengths, per_row_output, target_tokens):
    """Smallest K with sum_{j<K} (prompt_lengths[j] + per_row_output) >= target_tokens; None if never reached."""
    total = 0.0
    for k, p in enumerate(prompt_lengths, 1):
        total += p + per_row_output
        if total >= target_tokens:
            return k
    return None


def size(a):
    manifest, prompts, train, _ = load_run(a.data_root, a.pilot_run)
    if manifest.get('mode') != 'free':
        raise SystemExit(f'{a.pilot_run} is mode {manifest.get("mode")}, not free')
    if not train:
        raise SystemExit(f'{a.pilot_run} has no train rollouts')
    cap = cap_of(manifest)
    loop_kw = dict(window=a.loop_window, n=a.loop_n, threshold=a.loop_threshold)
    st = row_stats(train, prompts, cap, loop_kw)
    src = source_train_rows(a.data_root, a.source_run)
    p_len = [len(r['input_ids']) for r in src]
    src_ids = {r['id'] for r in src}
    not_in_source = sum(1 for r in train if r['prompt_id'] not in src_ids)
    target = a.budget_tokens * (1 + a.margin)
    o = st['mean_output_tokens']
    k_exact = rows_for_budget(p_len, o, a.budget_tokens)
    k_margin = rows_for_budget(p_len, o, target)
    k = min(k_margin or len(src), len(src))
    # With --drop-loops in build-sft only the rows that are not loops count: expected tokens per row are then
    # (1 - loop share) x (prompt + mean output of the rows that are not loops).
    keep = 1 - (st['loop_share'] or 0.0)
    o_nl = st['mean_output_tokens_no_loop'] or 0.0
    total, k_drop = 0.0, None
    for j, p in enumerate(p_len, 1):
        total += keep * (p + o_nl)
        if total >= target:
            k_drop = j
            break
    exp_tokens = sum(p_len[:k]) + k * o
    sec = st['mean_seconds_per_prompt']
    out = dict(
        kind='dflash-free-size', created=now_ist(), pilot_run=a.pilot_run, source_run=a.source_run,
        pilot_manifest=dict(mode=manifest.get('mode'), source_run=manifest.get('source_run'), cap=cap,
                            drafter=manifest.get('drafter'), stats=manifest.get('stats')),
        budget_tokens=a.budget_tokens, margin=a.margin, budget_with_margin=target,
        budget_basis='5% of DFlash ~800K samples x (230 prompt + ~826 target answer) = 42,240,000; user: 42,000,000',
        loop_measure=dict(window=a.loop_window, n=a.loop_n, threshold=a.loop_threshold,
                          rule='loop when distinct n-grams / n-gram positions in the last window tokens < threshold'),
        pilot=st, pilot_rows_not_in_source=not_in_source,
        source_train_rows=len(src), source_mean_prompt_tokens=mean(p_len),
        K=k, K_without_margin=k_exact, K_with_margin_uncapped=k_margin, K_capped=k_margin is None or k_margin > len(src),
        K_if_drop_loops=k_drop,
        expected_tokens_at_K=exp_tokens, expected_output_tokens_at_K=k * o,
        estimate_collect_hours=(k * sec / a.shards / 3600) if sec else None, shards_for_estimate=a.shards,
        estimate_note='seconds per prompt from the pilot records (per shard process, with the pilot shard count); '
                      'not a speed measurement',
    )
    write_json(a.out, out)
    pct = lambda x: '-' if x is None else f'{100 * x:.1f} %'
    num = lambda x, f='{:,.1f}': '-' if x is None else f.format(x)
    lines = [
        f'pilot {a.pilot_run}: {st["rows"]} train rows | cap {cap} | drafter '
        f'{(manifest.get("drafter") or {}).get("path", "?")}',
        '| item | value |', '|---|---|',
        f'| mean prompt tokens (pilot) | {num(st["mean_prompt_tokens"])} |',
        f'| mean output tokens (pilot) | {num(st["mean_output_tokens"])} |',
        f'| at cap | {st["at_cap"]} ({pct(st["at_cap_share"])}) |',
        f'| completed (stop id) | {st["completed"]} ({pct(st["completed_share"])}) |',
        f'| mean target agreement | {pct(st["mean_target_agreement"])} |',
        f'| loops (distinct {a.loop_n}-gram ratio < {a.loop_threshold}, last {a.loop_window}) | '
        f'{st["loops"]} ({pct(st["loop_share"])}; at cap {pct(st["loop_share_at_cap"])}) |',
        f'| seconds per prompt (pilot) | {num(sec, "{:.2f}")} |',
        f'| source {a.source_run} train rows / mean prompt tokens | {len(src):,} / {num(mean(p_len))} |',
        f'| budget / with margin {pct(a.margin)} | {a.budget_tokens:,} / {target:,.0f} |',
        f'| K (with margin, cap {len(src):,}) | {k:,}{" (CAPPED: budget not reached)" if out["K_capped"] else ""} |',
        f'| K without margin | {num(k_exact, "{:,}")} |',
        f'| K if --drop-loops | {num(k_drop, "{:,}")} |',
        f'| expected tokens at K (prompt + output) | {exp_tokens:,.0f} |',
        f'| collect estimate at K, {a.shards} shards | {num(out["estimate_collect_hours"])} h |',
    ]
    print('\n'.join(lines))
    print(f'written: {a.out}')
    return out


# ---------------------------------------------------------------- build-sft

def build_sft(a):
    manifest, prompts, train, dev = load_run(a.data_root, a.run)
    if manifest.get('mode') != 'free':
        raise SystemExit(f'{a.run} is mode {manifest.get("mode")}, not free')
    source_run = a.source_run or manifest['source_run']
    src = source_train_rows(a.data_root, source_run)
    src_table = {r['id']: r for r in src}
    bad = [r['prompt_id'] for r in train if r['prompt_id'] not in src_table]
    if bad:
        raise SystemExit(f'{len(bad)} train rollouts of {a.run} are not train rows of {source_run} (first {bad[:3]})')
    differ = [r['prompt_id'] for r in train if prompts[r['prompt_id']]['input_ids'] != src_table[r['prompt_id']]['input_ids']]
    if differ:
        raise SystemExit(f'{len(differ)} prompts of {a.run} differ from {source_run} (first {differ[:3]})')
    cap = cap_of(manifest)
    loop_kw = dict(window=a.loop_window, n=a.loop_n, threshold=a.loop_threshold)
    by_id = {r['prompt_id']: r for r in train}
    kept, total = [], 0
    walked = no_rollout = empty = over = loops_seen = loops_dropped = 0
    for row in src:
        if total >= a.budget_tokens:
            break
        r = by_id.get(row['id'])
        if r is None:
            no_rollout += 1
            continue
        walked += 1
        n_tok = len(row['input_ids']) + len(r['output_ids'])
        if not r['output_ids']:
            empty += 1
            continue
        if n_tok > a.max_context:
            over += 1
            continue
        loop = is_loop(r['output_ids'], **loop_kw)
        loops_seen += loop
        if loop and a.drop_loops:
            loops_dropped += 1
            continue
        kept.append(r)
        total += n_tok
    out_dir = Path(a.out_dir or Path(a.data_root) / f'{a.run}-sft')
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f'.train.jsonl.{os.getpid()}.tmp'
    with tmp.open('w') as f:
        for r in kept:
            f.write(json.dumps(dict(prompt_id=r['prompt_id'], input_ids=src_table[r['prompt_id']]['input_ids'],
                                    output_ids=r['output_ids'], completed=bool(r['completed'])),
                               separators=(',', ':')) + '\n')
    tmp.replace(out_dir / 'train.jsonl')
    tmp = out_dir / f'.dev.jsonl.{os.getpid()}.tmp'
    with tmp.open('w') as f:
        for r in dev:
            f.write(json.dumps(dict(prompt_id=r['prompt_id'], partition=r['partition'],
                                    input_ids=prompts[r['prompt_id']]['input_ids'], output_ids=r['output_ids'],
                                    completed=bool(r['completed'])), separators=(',', ':')) + '\n')
    tmp.replace(out_dir / 'dev.jsonl')
    st = row_stats(kept, prompts, cap, loop_kw)
    stats = dict(
        kind='dflash-free-sft', created=now_ist(), run=a.run, source_run=source_run, cap=cap,
        drafter=manifest.get('drafter'), budget_tokens=a.budget_tokens, budget_reached=total >= a.budget_tokens,
        max_context=a.max_context, drop_loops=a.drop_loops,
        loop_measure=dict(window=a.loop_window, n=a.loop_n, threshold=a.loop_threshold),
        train_rollouts_in_run=len(train), source_rows_walked_with_rollout=walked, source_rows_without_rollout=no_rollout,
        skipped=dict(empty_output=empty, over_max_context=over, loops=loops_dropped),
        loops_flagged_in_walk=loops_seen, last_prompt_id=kept[-1]['prompt_id'] if kept else None,
        kept=st, dev_rows=len(dev),
        dev_note='dev.jsonl: the 48 dev rows of the run = co-align-v1 TARGET greedy answers (not drafter text)',
        files=dict(train=str(out_dir / 'train.jsonl'), train_sha256=file_sha256(out_dir / 'train.jsonl'),
                   dev=str(out_dir / 'dev.jsonl'), dev_sha256=file_sha256(out_dir / 'dev.jsonl')),
    )
    write_json(out_dir / 'stats.json', stats)
    print(json.dumps(dict(rows=st['rows'], total_tokens=st['total_tokens'], prompt_tokens=st['prompt_tokens'],
                          output_tokens=st['output_tokens'], budget_reached=stats['budget_reached'],
                          at_cap_share=st['at_cap_share'], completed_share=st['completed_share'],
                          loop_share_kept=st['loop_share'], loops_flagged_in_walk=loops_seen,
                          loops_dropped=loops_dropped, skipped=stats['skipped'], out_dir=str(out_dir))))
    return stats


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('size', 'build-sft'):
        s = sub.add_parser(name)
        s.add_argument('--data-root', default=DATA_ROOT)
        s.add_argument('--budget-tokens', type=int, default=BUDGET_TOKENS, help='prompt + output tokens')
        s.add_argument('--loop-window', type=int, default=LOOP_WINDOW)
        s.add_argument('--loop-n', type=int, default=LOOP_N)
        s.add_argument('--loop-threshold', type=float, default=LOOP_THRESHOLD)
        if name == 'size':
            s.add_argument('--pilot-run', required=True)
            s.add_argument('--source-run', default=SOURCE_RUN)
            s.add_argument('--margin', type=float, default=MARGIN)
            s.add_argument('--shards', type=int, default=4, help='shard processes for the time estimate')
            s.add_argument('--out', default=str(ROOT / 'results' / 'dflash5-free' / 'size.json'))
        else:
            s.add_argument('--run', required=True)
            s.add_argument('--source-run', help='prompt order and prompt ids (default: the run manifest source_run)')
            s.add_argument('--drop-loops', action='store_true', help='skip the rows that the loop measure flags')
            s.add_argument('--max-context', type=int, default=MAX_CONTEXT)
            s.add_argument('--out-dir', help='default: <data root>/<run>-sft')
    a = p.parse_args(argv)
    if a.budget_tokens < 1 or a.loop_n < 1 or a.loop_window < a.loop_n or not 0 < a.loop_threshold <= 1:
        p.error('need --budget-tokens >= 1, --loop-window >= --loop-n >= 1, 0 < --loop-threshold <= 1')
    if a.cmd == 'size' and (a.margin < 0 or a.shards < 1):
        p.error('need --margin >= 0 and --shards >= 1')
    return a


def main(argv=None):
    a = parse_args(argv)
    return size(a) if a.cmd == 'size' else build_sft(a)


if __name__ == '__main__':
    main()
    sys.exit(0)
