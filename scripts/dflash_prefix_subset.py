"""Make a smaller source run from the first N train rows of a dflash source run, or from a list of ids (CPU).

User request 2026-11-15: "let's only do 5% of the dflash rollouts for now" -> dflash5-v1 = the first 40,000 train
rows of dflash10-v1 (80,000 rows, shuffled with seed 17, so a prefix is a uniform random subset of the same mix) plus
the same 48 dev rows, byte for byte. rollouts.jsonl (the 48 dev rollout lines) is copied byte for byte.

Why a prefix: dr_v1_collect.py gives train row j to shard j % N and runs each shard in file order. With the same N,
every prompt of the prefix stays in the same shard, and the rollouts that the dflash10 run wrote before its stop are
the first rows of each shard. Thus they can be copied into the new run and the collector skips them.

--ids-file PATH (in place of --train-rows): the train rows whose ids are in PATH (one id per line), in SOURCE FILE
order (not in the order of PATH), plus every non-train row, byte for byte. Use: a new collect of only some rows, e.g.
the rows of dflash5-delta4 that stopped at the 512 cap (2026-11-17: a new collect from scratch with a larger cap; then
scripts/dflash_replace_capped.py puts the new rows in place of the cut rows). The script stops when an id is not in
the source, is not a train row, or is in PATH more than one time. The manifest has the same layout (the chain preflight
reads outputs.prompts_sha256, outputs.rollouts_sha256, outputs.train_rows and counts.chosen) and also records the ids
file (name, path, sha256, lines).

usage: dflash_prefix_subset.py --src dflash10-v1 --dst dflash5-v1 --train-rows 40000 [--data-root DIR]
       dflash_prefix_subset.py --src dflash5-v1 --dst dflash5-cut2048-v1 --ids-file <data root>/capfix/cut-ids.txt
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
from pathlib import Path

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_ids(path):
    """Ids of an ids file (one per line; blank lines are ignored). Stops on a repeated id."""
    ids = [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]
    seen, dup = set(), []
    for i in ids:
        if i in seen:
            dup.append(i)
        seen.add(i)
    if dup:
        raise SystemExit(f'{path}: {len(dup)} repeated ids (first {dup[:3]})')
    if not ids:
        raise SystemExit(f'{path}: no ids')
    return ids


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--src', default='dflash10-v1')
    p.add_argument('--dst', default='dflash5-v1')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--train-rows', type=int)
    g.add_argument('--ids-file', help='keep the train rows with these ids (one per line), in source file order')
    p.add_argument('--data-root', default='/home/vipen/Documents/viplol/data/target-drift')
    a = p.parse_args(argv)
    if a.ids_file is None and a.train_rows is None:
        a.train_rows = 40000
    root = Path(a.data_root)
    src, dst = root / a.src, root / a.dst
    src_manifest = json.loads((src / 'manifest.json').read_text())
    lines = [x for x in (src / 'prompts.jsonl').read_bytes().split(b'\n') if x.strip()]
    wanted = set(read_ids(a.ids_file)) if a.ids_file else None
    keep, train, counts, partition = [], 0, collections.Counter(), {}
    for raw in lines:
        row = json.loads(raw)
        partition[row['id']] = row['partition']
        if row['partition'] == 'train':
            if wanted is not None and row['id'] not in wanted:
                continue
            if wanted is None and train >= a.train_rows:
                continue
            train += 1
            counts[row['id'].split(':')[0].replace('nemotron-', '')] += 1
        keep.append(raw)
    if wanted is not None:
        missing = sorted(i for i in wanted if i not in partition)
        if missing:
            raise SystemExit(f'{len(missing)} ids are not in {a.src} (first {missing[:3]})')
        not_train = sorted(i for i in wanted if partition[i] != 'train')
        if not_train:
            raise SystemExit(f'{len(not_train)} ids are not train rows of {a.src} (first {not_train[:3]})')
        if train != len(wanted):
            raise SystemExit(f'{a.src}: {train} train rows selected for {len(wanted)} ids (repeated ids in the source?)')
    elif train != a.train_rows:
        raise SystemExit(f'{a.src} has only {train} train rows')
    dst.mkdir(parents=True, exist_ok=False)
    prompts = b'\n'.join(keep) + b'\n'
    rollouts = (src / 'rollouts.jsonl').read_bytes()
    (dst / 'prompts.jsonl').write_bytes(prompts)
    (dst / 'rollouts.jsonl').write_bytes(rollouts)
    now = dt.datetime.now(dt.timezone.utc)
    seed = src_manifest.get("seed", src_manifest.get("settings", {}).get("seed"))
    if wanted is None:
        kind, extra = 'dflash-prefix-subset', {}
        rule = (f'the first {a.train_rows} train rows of {a.src} in file order (that file is shuffled with seed '
                f'{seed}) + every non-train row, byte for byte')
        request = 'user 2026-11-15: "let\'s only do 5% of the dflash rollouts for now" (5% of the DFlash ~800K mix)'
    else:
        ids_path = Path(a.ids_file)
        kind = 'dflash-id-subset'
        extra = dict(ids_file=dict(name=ids_path.name, path=str(ids_path.resolve()), sha256=sha(ids_path.read_bytes()),
                                   ids=len(wanted)))
        rule = (f'the train rows of {a.src} whose ids are in {ids_path.name}, in {a.src} file order, + every non-train '
                'row, byte for byte')
        request = ('2026-11-17: collect again from scratch, with a larger cap, the rows that stopped at the cap '
                   '(scripts/dflash_replace_capped.py puts the new rows in place)')
    manifest = dict(
        kind=kind, run=a.dst, parent_run=a.src,
        parent_prompts_sha256=sha((src / 'prompts.jsonl').read_bytes()),
        parent_manifest_sha256=sha((src / 'manifest.json').read_bytes()),
        rule=rule, request=request, **extra,
        counts=dict(chosen=dict(counts), parent_chosen=src_manifest['counts']['chosen']),
        outputs=dict(prompts_sha256=sha(prompts), rollouts_sha256=sha(rollouts), train_rows=train,
                     dev_rows=len(keep) - train),
        created=dict(utc=now.strftime('%F %T UTC'), ist=now.astimezone(IST).strftime('%F %T IST')),
    )
    (dst / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(run=a.dst, train=train, dev=len(keep) - train, chosen=dict(counts),
                          prompts_sha256=manifest['outputs']['prompts_sha256'])))
    return manifest


if __name__ == '__main__':
    main()
