"""Make a smaller source run from the first N train rows of a dflash source run (CPU).

User request 2026-11-15: "let's only do 5% of the dflash rollouts for now" -> dflash5-v1 = the first 40,000 train
rows of dflash10-v1 (80,000 rows, shuffled with seed 17, so a prefix is a uniform random subset of the same mix) plus
the same 48 dev rows, byte for byte. rollouts.jsonl (the 48 dev rollout lines) is copied byte for byte.

Why a prefix: dr_v1_collect.py gives train row j to shard j % N and runs each shard in file order. With the same N,
every prompt of the prefix stays in the same shard, and the rollouts that the dflash10 run wrote before its stop are
the first rows of each shard. Thus they can be copied into the new run and the collector skips them.

usage: dflash_prefix_subset.py --src dflash10-v1 --dst dflash5-v1 --train-rows 40000 [--data-root DIR]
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default='dflash10-v1')
    p.add_argument('--dst', default='dflash5-v1')
    p.add_argument('--train-rows', type=int, default=40000)
    p.add_argument('--data-root', default='/home/vipen/Documents/viplol/data/target-drift')
    a = p.parse_args()
    root = Path(a.data_root)
    src, dst = root / a.src, root / a.dst
    src_manifest = json.loads((src / 'manifest.json').read_text())
    lines = [x for x in (src / 'prompts.jsonl').read_bytes().split(b'\n') if x.strip()]
    keep, train, counts = [], 0, collections.Counter()
    for raw in lines:
        row = json.loads(raw)
        if row['partition'] == 'train':
            if train >= a.train_rows:
                continue
            train += 1
            counts[row['id'].split(':')[0].replace('nemotron-', '')] += 1
        keep.append(raw)
    if train != a.train_rows:
        raise SystemExit(f'{a.src} has only {train} train rows')
    dst.mkdir(parents=True, exist_ok=False)
    prompts = b'\n'.join(keep) + b'\n'
    rollouts = (src / 'rollouts.jsonl').read_bytes()
    (dst / 'prompts.jsonl').write_bytes(prompts)
    (dst / 'rollouts.jsonl').write_bytes(rollouts)
    now = dt.datetime.now(dt.timezone.utc)
    manifest = dict(
        kind='dflash-prefix-subset', run=a.dst, parent_run=a.src,
        parent_prompts_sha256=sha((src / 'prompts.jsonl').read_bytes()),
        parent_manifest_sha256=sha((src / 'manifest.json').read_bytes()),
        rule=f'the first {a.train_rows} train rows of {a.src} in file order (that file is shuffled with seed '
             f'{src_manifest.get("seed", src_manifest.get("settings", {}).get("seed"))}) + every non-train row, byte for byte',
        request='user 2026-11-15: "let\'s only do 5% of the dflash rollouts for now" (5% of the DFlash ~800K mix)',
        counts=dict(chosen=dict(counts), parent_chosen=src_manifest['counts']['chosen']),
        outputs=dict(prompts_sha256=sha(prompts), rollouts_sha256=sha(rollouts), train_rows=train,
                     dev_rows=len(keep) - train),
        created=dict(utc=now.strftime('%F %T UTC'), ist=now.astimezone(IST).strftime('%F %T IST')),
    )
    (dst / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(run=a.dst, train=train, dev=len(keep) - train, chosen=dict(counts),
                          prompts_sha256=manifest['outputs']['prompts_sha256'])))


if __name__ == '__main__':
    main()
