"""Put the rows of a new collect with a larger cap in place of the cut rows of a merged dflash run (CPU).

2026-11-17: in dflash5-delta4 (cap 512), 25,539 of the 40,000 train rows stopped at the cap without a stop id
(record field completed false). We collect those prompts again FROM SCRATCH with a larger cap (source run from
scripts/dflash_prefix_subset.py --ids-file, then scripts/dr_v1_collect.py --max-new-tokens <cap> and --merge). This
script makes a third run:

* <dst>/rollouts.jsonl: the lines of <base>/rollouts.jsonl in base order. Each base train line with completed false
  is replaced by the regen line with the same prompt_id (byte for byte). All other base lines (the complete train
  rows and the dev rows) are kept byte for byte.
* <dst>/prompts.jsonl: a byte copy of <base>/prompts.jsonl (levers_train.load_rollouts and train_drafter.py
  --source-run read <dst> as they read <base>).
* <dst>/manifest.json: the dr-v1-collect layout (mode, source_run, settings, drafter, rule, counts, stats,
  prompt_ids, prompts_sha256, rollouts_sha256), kind dflash-replace-capped, settings.max_new_tokens = the regen cap,
  plus the inputs (sha256 of each file), the two caps and the replace stats. The shard files are not copied.

The script stops (SystemExit) when: a cut base row has no regen row, the regen run has train ids that are not cut
rows of the base, an id is repeated in a file, the regen dev lines differ from the base dev lines, a regen prompt
line differs from the base prompt line, the regen cap is smaller than the base cap, or the decoder settings differ
(mode, stop ids, block size, drafter sha256, rule sha256, limit).

Prefix check (report only, no stop): for each replaced row, are the first <base cap> regen output ids equal to the base
output ids? The decode is greedy, so most rows must agree; a GPU kernel difference can change some.

Partial mode (--partial, 2026-11-18): the regen runs are NOT merged. They can be stopped part-way or still run.
--regen takes one or more run names. For each regen run, the script reads only <regen>/shards/:
meta.shard{k}of{n}.json and rollouts.shard{k}of{n}.jsonl.

* Each shard file is read one time (one byte snapshot). The script never writes to the shard files. A last line that
  has no newline or does not parse is dropped (a process stopped in the middle of a write, or an rsync in progress).
* The meta files of one run must agree on the dr_v1_collect META_KEYS settings, and num_shards must equal the number of
  meta files. The settings of each run (from its shard meta) must agree with the base settings (check_settings).
* The regen prompt lines come from <settings.source_run>/prompts.jsonl of each run. The regen prompt line of each
  replaced row must be byte-equal to the base prompt line.
* Each regen id must be a cut base row. An id must not repeat in one run. When an id is in more than one run, the
  row of the run that is first in --regen is used; the other rows are counted (stats.duplicates_ignored).
* A cut base row with a regen row is replaced by the shard line (byte for byte). A cut base row without a regen row
  is kept (the base line, byte for byte). There is no dev-lines check (the shards have no dev lines).
* The manifest has kind dflash-replace-capped-partial and partial true. inputs.regen is a list (one entry per run:
  shard files with sha256, bytes and line counts used, settings, source_run). stats add replaced, kept_cut,
  replaced_per_run and duplicates_ignored; the replaced_* fields count the replaced rows only. still_cut counts all
  train rows with completed false.

usage: dflash_replace_capped.py --base dflash5-delta4 --regen dflash5-cut2048-delta4 --dst dflash5-delta4-cap2048 \
           [--data-root DIR]
       dflash_replace_capped.py --partial --base dflash5-delta4 --regen RUN [RUN ...] --dst NAME [--data-root DIR]
"""
import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

import common
import dr_v1_collect as D

# Decoder settings that must agree between base and regen (the cap may differ; the regen cap must not be smaller).
SAME_KEYS = ('mode', 'stop_ids', 'block_size', 'temperature', 'top_p', 'seed', 'batch_prompts', 'limit')
SHOW_DIFFERENCES = 20


def lines_by_id(path, key):
    """[(id, raw line, row)] of a jsonl file in file order. Stops on a repeated id."""
    out, seen = [], set()
    for raw in Path(path).read_bytes().split(b'\n'):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if row[key] in seen:
            raise SystemExit(f'{path}: repeated id {row[key]}')
        seen.add(row[key])
        out.append((row[key], raw, row))
    return out


def first_difference(a, b):
    """First index where a and b differ (len of the shorter one when one is a prefix of the other), None if equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def check_settings(base_m, regen_m):
    bs, rs = base_m['settings'], regen_m['settings']
    diff = [k for k in SAME_KEYS if bs.get(k) != rs.get(k)]
    if (bs.get('drafter') or {}).get('sha256') != (rs.get('drafter') or {}).get('sha256'):
        diff.append('drafter.sha256')
    if (bs.get('rule') or {}).get('sha256') != (rs.get('rule') or {}).get('sha256'):
        diff.append('rule.sha256')
    if diff:
        raise SystemExit(f'base and regen decoder settings differ: {diff}')
    if rs['max_new_tokens'] < bs['max_new_tokens']:
        raise SystemExit(f'regen cap {rs["max_new_tokens"]} is smaller than the base cap {bs["max_new_tokens"]}')


def stats_of(recs, table, mode, cap):
    """The dr_v1_collect.merge stats of train records (at_cap counts rows with at least `cap` output tokens)."""
    n_out = [len(r['output_ids']) for r in recs]
    s = dict(train_rollouts=len(recs), completed=sum(bool(r['completed']) for r in recs),
             at_cap=sum(1 for n in n_out if n >= cap),
             output_tokens=sum(n_out), mean_output_tokens=sum(n_out) / len(n_out) if n_out else None,
             trainable_rows_768=sum(1 for r in recs if len(table[r['prompt_id']]['input_ids']) + len(r['output_ids'])
                                    <= 768 and len(r['output_ids']) >= 8))
    if mode in ('delta4', 'free'):
        rounds = sum(r['rounds'] for r in recs)
        committed = sum(sum(r['trace']) for r in recs)
        s.update(rounds=rounds, tokens_per_round=committed / rounds if rounds else None)
    if mode == 'delta4':
        adm = sum(r['admission']['admissions'] for r in recs)
        com = sum(r['admission']['committed_tokens'] for r in recs)
        s.update(admissions=adm, admissions_per_100=100 * adm / com if com else None)
    return s


def write_atomic(path, data):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def replace(data_root, base, regen, dst, log=D.log):
    """Write <dst> (see the module doc). Returns the manifest."""
    data_root = Path(data_root)
    if len({base, regen, dst}) != 3:
        raise SystemExit('--base, --regen and --dst must be three different runs')
    b_dir, r_dir, d_dir = data_root / base, data_root / regen, data_root / dst
    for f in ('manifest.json', 'prompts.jsonl', 'rollouts.jsonl'):
        for folder in (b_dir, r_dir):
            if not (folder / f).is_file():
                raise SystemExit(f'input missing: {folder / f}')
    if d_dir.exists():
        raise SystemExit(f'{d_dir} exists; use another --dst')
    base_m = json.loads((b_dir / 'manifest.json').read_text())
    regen_m = json.loads((r_dir / 'manifest.json').read_text())
    check_settings(base_m, regen_m)
    base_cap, regen_cap = base_m['settings']['max_new_tokens'], regen_m['settings']['max_new_tokens']
    mode = base_m['settings']['mode']

    base_lines = lines_by_id(b_dir / 'rollouts.jsonl', 'prompt_id')
    regen_lines = lines_by_id(r_dir / 'rollouts.jsonl', 'prompt_id')
    cut = [i for i, _, r in base_lines if r['partition'] == 'train' and not r['completed']]
    regen_train = {i: (raw, r) for i, raw, r in regen_lines if r['partition'] == 'train'}
    missing = [i for i in cut if i not in regen_train]
    if missing:
        raise SystemExit(f'{len(missing)} cut base rows have no regen row (first {missing[:3]})')
    cut_set = set(cut)
    extra = [i for i in regen_train if i not in cut_set]
    if extra:
        raise SystemExit(f'{len(extra)} regen train rows are not cut rows of {base} (first {extra[:3]})')
    base_dev = [raw for _, raw, r in base_lines if r['partition'] != 'train']
    regen_dev = [raw for _, raw, r in regen_lines if r['partition'] != 'train']
    if base_dev != regen_dev:
        raise SystemExit(f'the dev lines of {regen} differ from the dev lines of {base}')

    base_prompts = lines_by_id(b_dir / 'prompts.jsonl', 'id')
    regen_prompts = {i: raw for i, raw, _ in lines_by_id(r_dir / 'prompts.jsonl', 'id')}
    table = {i: r for i, _, r in base_prompts}
    base_prompt_raw = {i: raw for i, raw, _ in base_prompts}
    bad = [i for i in cut if regen_prompts.get(i) != base_prompt_raw.get(i)]
    if bad:
        raise SystemExit(f'{len(bad)} regen prompt lines differ from the base prompt lines (first {bad[:3]})')

    out_lines, train_recs, prefix_same, differences = [], [], 0, []
    for i, raw, r in base_lines:
        if r['partition'] == 'train' and not r['completed']:
            new_raw, new = regen_train[i]
            out_lines.append(new_raw)
            train_recs.append(new)
            k = first_difference(new['output_ids'][:len(r['output_ids'])], r['output_ids'])
            if k is None:
                prefix_same += 1
            else:
                differences.append((i, k))
        else:
            out_lines.append(raw)
            if r['partition'] == 'train':
                train_recs.append(r)
    replaced = [regen_train[i][1] for i in cut]
    rollouts_bytes = b''.join(x + b'\n' for x in out_lines)
    prompts_bytes = (b_dir / 'prompts.jsonl').read_bytes()

    rep_out = [len(r['output_ids']) for r in replaced]
    stats = stats_of(train_recs, table, mode, regen_cap)
    stats.update(
        replaced=len(cut),
        replaced_completed=sum(bool(r['completed']) for r in replaced),
        replaced_still_at_new_cap=sum(1 for r in replaced if not r['completed'] and len(r['output_ids']) >= regen_cap),
        replaced_output_tokens=sum(rep_out),
        replaced_mean_output_tokens=sum(rep_out) / len(rep_out) if rep_out else None,
        still_cut=sum(1 for r in train_recs if not r['completed']),
        prefix_check=dict(
            rule=f'first {base_cap} regen output ids equal the base output ids (report only)',
            same=prefix_same, differ=len(differences),
            median_first_difference=statistics.median(k for _, k in differences) if differences else None,
            first_differences=[dict(prompt_id=i, index=k) for i, k in differences[:SHOW_DIFFERENCES]]))
    settings = dict(base_m['settings'], max_new_tokens=regen_cap)
    d_dir.mkdir(parents=True)
    write_atomic(d_dir / 'prompts.jsonl', prompts_bytes)
    write_atomic(d_dir / 'rollouts.jsonl', rollouts_bytes)
    manifest = dict(
        experiment_id=base_m.get('experiment_id'), kind='dflash-replace-capped', run=dst, mode=mode,
        source_run=base_m['source_run'], source=base_m.get('source'), settings=settings,
        drafter=base_m.get('drafter'), rule=base_m.get('rule'), temperature=base_m.get('temperature'),
        top_p=base_m.get('top_p'), seed=base_m.get('seed'), prompts=len(base_prompts),
        dev_rows_copied=len(base_dev),
        dev_rows_note=f'the dev lines of {base}, byte for byte, in {base} order',
        rule_note=(f'{base} rollouts in {base} order; each train row with completed false (stopped at the cap '
                   f'{base_cap}) is replaced by the {regen} row of the same prompt (collected from scratch with cap '
                   f'{regen_cap}); every other line is kept byte for byte'),
        caps=dict(base=base_cap, regen=regen_cap, settings_note='settings = base settings with max_new_tokens = regen cap'),
        inputs=dict(
            base=dict(run=base, manifest_sha256=D.file_sha256(b_dir / 'manifest.json'),
                      prompts_sha256=D.sha256_bytes(prompts_bytes),
                      rollouts_sha256=D.file_sha256(b_dir / 'rollouts.jsonl'),
                      kind=base_m.get('kind'), source_run=base_m.get('source_run')),
            regen=dict(run=regen, manifest_sha256=D.file_sha256(r_dir / 'manifest.json'),
                       prompts_sha256=D.file_sha256(r_dir / 'prompts.jsonl'),
                       rollouts_sha256=D.file_sha256(r_dir / 'rollouts.jsonl'),
                       kind=regen_m.get('kind'), source_run=regen_m.get('source_run'), source=regen_m.get('source'),
                       settings=regen_m['settings'], shards=regen_m.get('shards'))),
        counts=base_m.get('counts'), stats=stats, base_stats=base_m.get('stats'), regen_stats=regen_m.get('stats'),
        prompt_ids=[i for i, _, _ in base_prompts],
        prompts_sha256=D.sha256_bytes(prompts_bytes), rollouts_sha256=D.sha256_bytes(rollouts_bytes),
        merged=D.stamp_dict())
    common.write_json(d_dir / 'manifest.json', manifest)
    log(f'{dst}: {len(train_recs)} train rows ({len(cut)} replaced from {regen}) + {len(base_dev)} dev rows | '
        f'{json.dumps({k: v for k, v in stats.items() if k != "prefix_check"})} | prefix same '
        f'{prefix_same}/{len(cut)}')
    return manifest


# ---------------------------------------------------------------- partial mode (unmerged regen runs)

SHARD_NAME = re.compile(r'(meta|rollouts)\.shard(\d+)of(\d+)\.(json|jsonl)')


def read_shard_snapshot(path):
    """(complete raw lines, file info) of one shard file. Reads the file one time and never writes to it.

    dr_v1_collect.read_done does not fit here: it returns parsed records (not the raw lines) and the last line of a
    repeated id wins. This function uses the same rule for a cut last line (drop the bytes after the last newline) and
    also drops a last complete line that does not parse.
    """
    path = Path(path)
    data = path.read_bytes() if path.is_file() else b''
    end = data.rfind(b'\n') + 1
    lines = [x for x in data[:end].split(b'\n') if x.strip()]
    dropped_lines = 1 if end < len(data) else 0
    if lines:
        try:
            json.loads(lines[-1])
        except ValueError:
            end -= len(lines[-1]) + 1
            lines.pop()
            dropped_lines += 1
    info = dict(file=path.name, present=path.is_file(), sha256=D.sha256_bytes(data), bytes=len(data), bytes_used=end,
                lines_used=len(lines), dropped_last_lines=dropped_lines)
    return lines, info


def load_shard_run(data_root, run):
    """Read the shards of one unmerged run. Returns (settings, [(id, raw, rec)], source prompt lines {id: raw}, info)."""
    shards = Path(data_root) / run / 'shards'
    if not shards.is_dir():
        raise SystemExit(f'input missing: {shards}')
    names = {}
    for p in shards.iterdir():
        m = SHARD_NAME.fullmatch(p.name)
        if m and (m.group(1) == 'meta') == (m.group(4) == 'json'):
            names[(m.group(1), int(m.group(2)), int(m.group(3)))] = p
    metas = sorted((k, n, p) for (kind, k, n), p in names.items() if kind == 'meta')
    if not metas:
        raise SystemExit(f'no shard meta in {shards}')
    n = len(metas)
    if [(k, nn) for k, nn, _ in metas] != [(k, n) for k in range(n)]:
        raise SystemExit(f'{shards}: the {n} meta files {[p.name for _, _, p in metas]} must be meta.shard0of{n}.json '
                         f'.. meta.shard{n - 1}of{n}.json')
    meta_data = [json.loads(p.read_text()) for _, _, p in metas]
    first = meta_data[0]['settings']
    for k, m in enumerate(meta_data[1:], 1):
        diff = [x for x in D.META_KEYS if m['settings'].get(x) != first.get(x)]
        if diff:
            raise SystemExit(f'{run}: shard {k} settings differ from shard 0: {diff}')
    if first.get('num_shards') != n:
        raise SystemExit(f'{run}: settings.num_shards {first.get("num_shards")} differs from the {n} meta files')
    extra = [p.name for (kind, k, nn), p in names.items() if kind == 'rollouts' and (nn != n or k >= n)]
    if extra:
        raise SystemExit(f'{run}: shard rollouts files without a meta file: {sorted(extra)}')

    out, seen, files = [], set(), []
    for k in range(n):
        path = D.shard_path(data_root, run, k, n)
        lines, info = read_shard_snapshot(path)
        meta = meta_data[k]
        info.update(meta_file=metas[k][2].name, meta_sha256=D.file_sha256(metas[k][2]), host=meta.get('host'),
                    gpu=meta.get('gpu'), starts=meta.get('starts'))
        files.append(info)
        for j, raw in enumerate(lines):
            try:
                rec = json.loads(raw)
            except ValueError:
                raise SystemExit(f'{path}: line {j + 1} does not parse (not the last line)')
            i = rec['prompt_id']
            if rec.get('partition') != 'train':
                raise SystemExit(f'{path}: {i} has partition {rec.get("partition")!r}, not train')
            if i in seen:
                raise SystemExit(f'{run}: repeated id {i} in the shard files')
            seen.add(i)
            out.append((i, raw, rec))

    source_run = first['source_run']
    prompts_path = Path(data_root) / source_run / 'prompts.jsonl'
    if not prompts_path.is_file():
        raise SystemExit(f'input missing: {prompts_path}')
    prompts_sha = D.file_sha256(prompts_path)
    for k, m in enumerate(meta_data):
        want = (m.get('source') or {}).get('prompts_sha256')
        if want is not None and want != prompts_sha:
            raise SystemExit(f'{run}: shard {k} was collected from other {source_run} prompts (sha256 {want[:12]}, '
                             f'file {prompts_sha[:12]})')
    prompts = {i: raw for i, raw, _ in lines_by_id(prompts_path, 'id')}
    info = dict(run=run, kind='dr-v1-collect shards (not merged)', source_run=source_run, source=meta_data[0].get('source'),
                prompts_sha256=prompts_sha, settings=first, num_shards=n, rows=len(out), shards=files)
    return first, out, prompts, info


def replace_partial(data_root, base, regens, dst, log=D.log):
    """Write <dst> from <base> and the shard files of one or more unmerged regen runs (see the module doc)."""
    data_root = Path(data_root)
    regens = list(regens)
    if not regens:
        raise SystemExit('--regen needs at least one run')
    if len({base, dst, *regens}) != 2 + len(regens):
        raise SystemExit('--base, --regen and --dst must be different runs')
    b_dir, d_dir = data_root / base, data_root / dst
    for f in ('manifest.json', 'prompts.jsonl', 'rollouts.jsonl'):
        if not (b_dir / f).is_file():
            raise SystemExit(f'input missing: {b_dir / f}')
    if d_dir.exists():
        raise SystemExit(f'{d_dir} exists; use another --dst')
    base_m = json.loads((b_dir / 'manifest.json').read_text())
    base_cap, mode = base_m['settings']['max_new_tokens'], base_m['settings']['mode']

    runs = []
    for run in regens:
        settings, lines, prompts, info = load_shard_run(data_root, run)
        check_settings(base_m, dict(settings=settings))
        runs.append((run, settings, lines, prompts, info))
    caps = sorted({s['max_new_tokens'] for _, s, _, _, _ in runs})
    if len(caps) != 1:
        raise SystemExit(f'the regen runs have different caps: {caps}')
    regen_cap = caps[0]

    base_lines = lines_by_id(b_dir / 'rollouts.jsonl', 'prompt_id')
    cut = [i for i, _, r in base_lines if r['partition'] == 'train' and not r['completed']]
    cut_set = set(cut)
    regen_train, regen_prompt, origin = {}, {}, {}
    duplicates = {run: 0 for run in regens}
    for run, _, lines, prompts, _ in runs:
        extra = [i for i, _, _ in lines if i not in cut_set]
        if extra:
            raise SystemExit(f'{len(extra)} {run} rows are not cut rows of {base} (first {extra[:3]})')
        for i, raw, rec in lines:
            if i in regen_train:
                duplicates[run] += 1
                continue
            regen_train[i] = (raw, rec)
            regen_prompt[i] = prompts.get(i)
            origin[i] = run

    base_prompts = lines_by_id(b_dir / 'prompts.jsonl', 'id')
    table = {i: r for i, _, r in base_prompts}
    base_prompt_raw = {i: raw for i, raw, _ in base_prompts}
    bad = [i for i in cut if i in regen_train and regen_prompt[i] != base_prompt_raw.get(i)]
    if bad:
        raise SystemExit(f'{len(bad)} regen prompt lines differ from the base prompt lines (first {bad[:3]})')

    out_lines, train_recs, prefix_same, differences, replaced, kept = [], [], 0, [], [], 0
    per_run = {run: 0 for run in regens}
    for i, raw, r in base_lines:
        if r['partition'] == 'train' and not r['completed'] and i in regen_train:
            new_raw, new = regen_train[i]
            out_lines.append(new_raw)
            train_recs.append(new)
            replaced.append(new)
            per_run[origin[i]] += 1
            k = first_difference(new['output_ids'][:len(r['output_ids'])], r['output_ids'])
            if k is None:
                prefix_same += 1
            else:
                differences.append((i, k))
        else:
            out_lines.append(raw)
            if r['partition'] == 'train':
                train_recs.append(r)
                kept += not r['completed']
    rollouts_bytes = b''.join(x + b'\n' for x in out_lines)
    prompts_bytes = (b_dir / 'prompts.jsonl').read_bytes()
    n_dev = sum(1 for _, _, r in base_lines if r['partition'] != 'train')

    rep_out = [len(r['output_ids']) for r in replaced]
    stats = stats_of(train_recs, table, mode, regen_cap)
    stats.update(
        replaced=len(replaced), kept_cut=kept, replaced_per_run=per_run, duplicates_ignored=duplicates,
        replaced_completed=sum(bool(r['completed']) for r in replaced),
        replaced_still_at_new_cap=sum(1 for r in replaced if not r['completed'] and len(r['output_ids']) >= regen_cap),
        replaced_output_tokens=sum(rep_out),
        replaced_mean_output_tokens=sum(rep_out) / len(rep_out) if rep_out else None,
        still_cut=sum(1 for r in train_recs if not r['completed']),
        prefix_check=dict(
            rule=f'first {base_cap} regen output ids equal the base output ids (report only)',
            same=prefix_same, differ=len(differences),
            median_first_difference=statistics.median(k for _, k in differences) if differences else None,
            first_differences=[dict(prompt_id=i, index=k) for i, k in differences[:SHOW_DIFFERENCES]]))
    settings = dict(base_m['settings'], max_new_tokens=regen_cap)
    d_dir.mkdir(parents=True)
    write_atomic(d_dir / 'prompts.jsonl', prompts_bytes)
    write_atomic(d_dir / 'rollouts.jsonl', rollouts_bytes)
    manifest = dict(
        experiment_id=base_m.get('experiment_id'), kind='dflash-replace-capped-partial', partial=True, run=dst,
        mode=mode, source_run=base_m['source_run'], source=base_m.get('source'), settings=settings,
        drafter=base_m.get('drafter'), rule=base_m.get('rule'), temperature=base_m.get('temperature'),
        top_p=base_m.get('top_p'), seed=base_m.get('seed'), prompts=len(base_prompts),
        dev_rows_copied=n_dev,
        dev_rows_note=f'the dev lines of {base}, byte for byte, in {base} order',
        rule_note=(f'{base} rollouts in {base} order; each train row with completed false (stopped at the cap '
                   f'{base_cap}) that has a row in the shard files of {", ".join(regens)} (collected from scratch with '
                   f'cap {regen_cap}, not merged) is replaced by that shard line (the first run in this list wins); '
                   'a cut row without a regen row and every other line are kept byte for byte'),
        caps=dict(base=base_cap, regen=regen_cap, settings_note='settings = base settings with max_new_tokens = regen cap'),
        inputs=dict(
            base=dict(run=base, manifest_sha256=D.file_sha256(b_dir / 'manifest.json'),
                      prompts_sha256=D.sha256_bytes(prompts_bytes),
                      rollouts_sha256=D.file_sha256(b_dir / 'rollouts.jsonl'),
                      kind=base_m.get('kind'), source_run=base_m.get('source_run')),
            regen=[info for _, _, _, _, info in runs]),
        counts=base_m.get('counts'), stats=stats, base_stats=base_m.get('stats'), regen_stats=None,
        prompt_ids=[i for i, _, _ in base_prompts],
        prompts_sha256=D.sha256_bytes(prompts_bytes), rollouts_sha256=D.sha256_bytes(rollouts_bytes),
        merged=D.stamp_dict())
    common.write_json(d_dir / 'manifest.json', manifest)
    log(f'{dst} (partial): {len(train_recs)} train rows ({len(replaced)} replaced {json.dumps(per_run)}, {kept} cut rows '
        f'kept) + {n_dev} dev rows | {json.dumps({k: v for k, v in stats.items() if k != "prefix_check"})} | prefix same '
        f'{prefix_same}/{len(replaced)}')
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--base', default='dflash5-delta4', help='merged run with the cut rows')
    p.add_argument('--regen', required=True, nargs='+',
                   help='merged run of the cut prompts, collected with a larger cap (with --partial: one or more '
                        'unmerged runs; the first run wins for a repeated id)')
    p.add_argument('--dst', required=True, help='new run name')
    p.add_argument('--data-root', help='data root (default: common.DATA)')
    p.add_argument('--partial', action='store_true',
                   help='read the shard files of unmerged regen runs; keep the cut rows that have no regen row')
    a = p.parse_args(argv)
    for name in (a.base, *a.regen, a.dst):
        if not name or '/' in name or name in ('.', '..'):
            p.error('runs must be plain folder names')
    root = Path(a.data_root) if a.data_root else common.DATA
    if a.partial:
        replace_partial(root, a.base, a.regen, a.dst)
    else:
        if len(a.regen) != 1:
            p.error('without --partial, --regen takes one run')
        replace(root, a.base, a.regen[0], a.dst)
    return 0


if __name__ == '__main__':
    sys.exit(main())
