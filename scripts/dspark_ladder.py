"""DSpark drafter-only ladder (2026-11-24, docs/dspark-ladder-plan-2026-11-24.md).

User (24 Nov IST): "small set of rollouts from 10% drafter only, 20%, 30%, 50%, 60%, 80% and check the quality of
the text, which one is good enough to train our target on".

Pair: the official DSpark drafter (deepseek-ai/dspark_qwen3_4b_block7) + the pinned Qwen3-4B target.
Decoder: dspark_speculation.dspark_generate (the official DFlash loop, verify block 8). The target is greedy: its
bonus token is its argmax. A drafter-only token is an admitted draft token that is not the target argmax.

Arms (plan section 3):
  L0    greedy drafter, no hook (strict: the target's own text)
  L10   greedy drafter, configs/vd-v1/ladder-p10.json (ledger cap 10 %)
  L20   greedy drafter, ladder-p20
  L20s  sampled drafter at T = 1.0, ladder-p20 (link arm: sampling alone at the same cap)
  L30 L50 L60 L80   sampled drafter, ladder-p30 / p50 / p60 / p80, T from the temperature check
Every ladder rule: no gap limit (max_gap 1000), k_min 0, loop guard 8, budget_rate = level, budget_base 2. A new
AdmissionHook is made for each row, so each prompt starts with an empty ledger.

Prompts: the first 128 train rows (file order) of dflash5-free-pilot-v1 + all 48 non-train rows (16 GSM8K with
answers, 16 MBPP with tests, 16 general). The temperature check uses the first 32 train rows.

Modes (one model load per GPU process; --dry-run prints the work and loads nothing):
  calibrate    sampled drafter, no ledger cap (configs/vd-v1/relax-ginf-k0-lg8.json), T = 1.0, 1.5, 2.0
  calib-merge  (CPU) calib.json: the drafter-only share for each T, token weighted
  plan         (CPU) arms.json: the arms with their T (lowest T whose share >= level + 0.05, else the highest T),
               the rule sha256 values and the seed
  run          the arms of arms.json
  merge        (CPU) arms/<arm>.jsonl (prompt order) + summary.json
Sharding: --shard K --num-shards N takes work items K, K + N, ... (arm major). A process skips the (arm, id) pairs
that its shard file has (resume). The random generator of each row is seeded from sha256(seed, arm, prompt id).

Output: <data root>/<run>/ (default run dspark-ladder): calib/, calib.json, arms.json, shards/, arms/, summary.json.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SOURCE_RUN = 'dflash5-free-pilot-v1'
RUN = 'dspark-ladder'
N_TRAIN = 128
N_CALIB = 32
MAX_NEW = 2048
STOP_IDS = (151645, 151643)
CALIB_TEMPS = (1.0, 1.5, 2.0)
CALIB_RULE = 'configs/vd-v1/relax-ginf-k0-lg8.json'
MARGIN = 0.05
SEED = 20261124
ARMS = (
    dict(arm='L0', level=0.0, rule=None, sampled=False, temperature=0.0),
    dict(arm='L10', level=0.10, rule='configs/vd-v1/ladder-p10.json', sampled=False, temperature=0.0),
    dict(arm='L20', level=0.20, rule='configs/vd-v1/ladder-p20.json', sampled=False, temperature=0.0),
    dict(arm='L20s', level=0.20, rule='configs/vd-v1/ladder-p20.json', sampled=True, temperature=1.0),
    dict(arm='L30', level=0.30, rule='configs/vd-v1/ladder-p30.json', sampled=True, temperature=None),
    dict(arm='L50', level=0.50, rule='configs/vd-v1/ladder-p50.json', sampled=True, temperature=None),
    dict(arm='L60', level=0.60, rule='configs/vd-v1/ladder-p60.json', sampled=True, temperature=None),
    dict(arm='L80', level=0.80, rule='configs/vd-v1/ladder-p80.json', sampled=True, temperature=None),
)
ARM_NAMES = tuple(a['arm'] for a in ARMS)
# 2026-11-24 (user "Yes, run gap ladder"; plan doc section 9): the 10 % and 20 % levels again, greedy drafter, with a gap
# limit of 4 or 8 nats (the ladder rules above have no gap limit). L0 is the same arm as above (reference).
GAP_ARMS = (
    dict(arm='L0', level=0.0, rule=None, sampled=False, temperature=0.0),
    dict(arm='G4-10', level=0.10, rule='configs/vd-v1/ladder-g4-p10.json', sampled=False, temperature=0.0),
    dict(arm='G4-20', level=0.20, rule='configs/vd-v1/ladder-g4-p20.json', sampled=False, temperature=0.0),
    dict(arm='G8-10', level=0.10, rule='configs/vd-v1/ladder-g8-p10.json', sampled=False, temperature=0.0),
    dict(arm='G8-20', level=0.20, rule='configs/vd-v1/ladder-g8-p20.json', sampled=False, temperature=0.0),
)
# 2026-11-26 (user "pause the rollout and run the sweep"): gap sweep. Greedy drafter, gap 2 / 4 / 6 / 8 / 12 / 16 nats,
# ledger cap 30 % (high, so that the gap sets the share), loop guard 8. Prompts: source run dspark-gapsweep-v1
# (scripts/gap_sweep_prompts.py: the pilot rows + 150 reference rows with answers). L0 is the reference arm.
SWEEP_GAPS = (2, 4, 6, 8, 12, 16)
SWEEP_ARMS = (dict(arm='L0', level=0.0, rule=None, sampled=False, temperature=0.0),) + tuple(
    dict(arm=f'S{g}', level=0.30, rule=f'configs/vd-v1/sweep-g{g}-p30.json', sampled=False, temperature=0.0)
    for g in SWEEP_GAPS)
ARM_SETS = {'ladder': ARMS, 'gap': GAP_ARMS, 'sweep': SWEEP_ARMS}


def stamp():
    return dt.datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def log(msg):
    print(f'[{stamp()}] {msg}', flush=True)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    p = Path(path)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1) + '\n')


# ---------------------------------------------------------------- prompts, seeds, temperatures

def select_prompts(rows, n_train=N_TRAIN):
    """The first n_train train rows in file order, then every non-train row in file order."""
    train = [r for r in rows if r.get('partition') == 'train'][:n_train]
    return train + [r for r in rows if r.get('partition') != 'train']


def calib_prompts(rows, n=N_CALIB):
    return [r for r in rows if r.get('partition') == 'train'][:n]


def row_seed(seed, arm, prompt_id):
    return int(hashlib.sha256(f'{seed}|{arm}|{prompt_id}'.encode()).hexdigest()[:15], 16)


def pick_temperature(shares, level, margin=MARGIN):
    """shares: {T: drafter-only share}. The lowest T whose share >= level + margin, else the highest T."""
    temps = sorted(float(t) for t in shares)
    for t in temps:
        if shares[t] >= level + margin:
            return t
    return temps[-1]


def resolve_arms(calib_shares, seed=SEED, root=None, margin=MARGIN, arms=ARMS):
    """The arms of the plan with a temperature each. calib_shares: {T: share} (from calib.json)."""
    root = Path(root or common.ROOT)
    shares = {float(k): float(v) for k, v in calib_shares.items()}
    out = []
    for a in arms:
        a = dict(a)
        if a['temperature'] is None:
            a['temperature'] = pick_temperature(shares, a['level'], margin)
            a['temperature_rule'] = f'lowest T with calibration share >= level + {margin}, else the highest T'
        a['rule_sha256'] = file_sha256(root / a['rule']) if a['rule'] else None
        a['seed'] = seed
        out.append(a)
    return out


def calib_arms(seed=SEED, root=None):
    root = Path(root or common.ROOT)
    sha = file_sha256(root / CALIB_RULE)
    return [dict(arm=f'calib-T{t:g}', level=None, rule=CALIB_RULE, rule_sha256=sha, sampled=True, temperature=t,
                 seed=seed) for t in CALIB_TEMPS]


def work_items(arms, prompts, shard=0, num_shards=1):
    """Arm-major list of (arm dict, prompt row); this shard takes items shard, shard + N, ..."""
    items = [(a, r) for a in arms for r in prompts]
    return items[shard::num_shards]


# ---------------------------------------------------------------- record

def share_of(drafter_only, output_tokens):
    return drafter_only / output_tokens if output_tokens else 0.0


def make_record(row, arm, ids, stats, seconds, text, plan_sha=None):
    from free_rollout_compare import loop_stats
    ids = [int(t) for t in ids]
    pos = [int(p) for p in stats['drafter_only_positions']]
    ls = loop_stats(ids)
    return dict(id=row['id'], domain=row.get('domain'), partition=row.get('partition'), arm=arm['arm'],
                level=arm['level'], temperature=arm['temperature'], rule=arm['rule'], rule_sha256=arm['rule_sha256'],
                seed=arm['seed'], plan_sha256=plan_sha, input_tokens=len(row['input_ids']), output_ids=ids,
                text=text, output_tokens=len(ids), completed=bool(ids) and ids[-1] in STOP_IDS,
                loop=ls['loop'], distinct_32gram_ratio=ls['distinct_32gram_ratio'],
                first_repeat_16gram=ls['first_repeat_16gram'], rounds=len(stats['acceptance_lengths']),
                acceptance_lengths=[int(x) for x in stats['acceptance_lengths']], drafter_only_positions=pos,
                drafter_only=len(pos), share=round(share_of(len(pos), len(ids)), 6),
                vetoed=stats.get('vetoed'), seconds=round(float(seconds), 3), ist=stamp())


def decode_row(target, drafter, row, arm, max_new=MAX_NEW, root=None):
    """One rollout. Returns (output ids, stats dict, seconds)."""
    import torch
    import admission as ADM
    from dspark_speculation import dspark_generate
    root = Path(root or common.ROOT)
    device = next(target.parameters()).device
    hook = ADM.AdmissionHook(ADM.AdmissionConfig.from_file(root / arm['rule'])) if arm['rule'] else None
    gen = None
    if arm['temperature'] > 0:
        gen = torch.Generator(device=device)
        gen.manual_seed(row_seed(arm['seed'], arm['arm'], row['id']))
    ids = torch.tensor([row['input_ids']], dtype=torch.long, device=device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        res = dspark_generate(drafter, target, ids, max_new, list(STOP_IDS), 0.0, return_stats=True,
                              admission=hook, draft_temperature=float(arm['temperature']), generator=gen)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    sec = time.perf_counter() - t0
    out = res.output_ids[0, ids.shape[1]:].tolist()
    stats = dict(acceptance_lengths=res.acceptance_lengths, drafter_only_positions=res.drafter_only_positions,
                 vetoed=(sum(int(r.get('vetoed') or 0) for r in hook.rounds) if hook is not None else None))
    return out, stats, sec


# ---------------------------------------------------------------- merge

def summarize(records):
    """Per-arm numbers. share = drafter-only tokens / output tokens, token weighted."""
    out = {}
    for name in dict.fromkeys(r['arm'] for r in records):
        rs = [r for r in records if r['arm'] == name]
        tok = sum(r['output_tokens'] for r in rs)
        train = [r for r in rs if r['partition'] == 'train']
        ttok = sum(r['output_tokens'] for r in train)
        rounds = sum(r['rounds'] for r in rs)
        out[name] = dict(rows=len(rs), temperature=rs[0]['temperature'], level=rs[0]['level'], rule=rs[0]['rule'],
                         share=round(share_of(sum(r['drafter_only'] for r in rs), tok), 4),
                         share_train=round(share_of(sum(r['drafter_only'] for r in train), ttok), 4),
                         completed=round(sum(r['completed'] for r in rs) / len(rs), 4),
                         loops=round(sum(r['loop'] for r in rs) / len(rs), 4),
                         mean_output_tokens=round(tok / len(rs), 1),
                         tokens_per_round=round(tok / rounds, 3) if rounds else None,
                         output_tokens=tok, seconds=round(sum(r['seconds'] for r in rs), 1))
    return out


def gather(folder):
    recs = []
    for f in sorted(Path(folder).glob('shard*.jsonl')):
        recs.extend(read_jsonl(f))
    return recs


def check_complete(records, arms, prompts):
    """(missing pairs, duplicate pairs)."""
    seen, dup = set(), []
    for r in records:
        key = (r['arm'], r['id'])
        if key in seen:
            dup.append(key)
        seen.add(key)
    missing = [(a['arm'], p['id']) for a in arms for p in prompts if (a['arm'], p['id']) not in seen]
    return missing, dup


# ---------------------------------------------------------------- main

def check_source(plan, source_run):
    """arms.json records its source run; run and merge must read the same prompts (2026-11-26)."""
    if plan.get('source_run') not in (None, source_run):
        raise SystemExit(f"arms.json was planned on {plan['source_run']}, not {source_run}; pass --source-run")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mode', choices=('calibrate', 'calib-merge', 'plan', 'run', 'merge'))
    p.add_argument('--data-root', default=str(common.DATA))
    p.add_argument('--source-run', default=SOURCE_RUN)
    p.add_argument('--run', default=RUN)
    p.add_argument('--drafter', default=str(common.MODELS / 'dspark_qwen3_4b_block7'))
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--max-new-tokens', type=int, default=MAX_NEW)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--limit', type=int, help='first L work items of this shard (smoke)')
    p.add_argument('--partial', action='store_true', help='merge: write what exists, also when rows are missing')
    p.add_argument('--arm-set', choices=tuple(ARM_SETS), default='ladder',
                   help='plan: ladder = the 8 arms of the plan (needs calib.json); gap = L0 + 4 gap-limited greedy '
                        'arms; sweep = L0 + S2..S16 (gap 2-16 nats, cap 30 %%)')
    p.add_argument('--dry-run', action='store_true', help='print the work list; load no model')
    a = p.parse_args(argv)
    if not 0 <= a.shard < a.num_shards:
        p.error('need 0 <= shard < num-shards')
    out = Path(a.data_root) / a.run
    rows = read_jsonl(Path(a.data_root) / a.source_run / 'prompts.jsonl')
    if not rows:
        raise SystemExit(f'no prompts in {Path(a.data_root) / a.source_run}')

    if a.mode == 'calib-merge':
        recs = gather(out / 'calib')
        arms, prompts = calib_arms(a.seed), calib_prompts(rows)
        missing, dup = check_complete(recs, arms, prompts)
        if (missing or dup) and not a.partial:
            raise SystemExit(f'calibration incomplete: {len(missing)} missing, {len(dup)} duplicate')
        summ = summarize(recs)
        shares = {f"{s['temperature']:g}": s['share'] for s in summ.values()}
        write_json(out / 'calib.json', dict(made=stamp(), prompts=len(prompts), rule=CALIB_RULE, margin=MARGIN,
                                            shares=shares, arms=summ, missing=len(missing)))
        log(f'calib.json: shares {shares}')
        return 0
    if a.mode == 'plan':
        arm_set = ARM_SETS[a.arm_set]
        needs_calib = any(x['temperature'] is None for x in arm_set)
        calib = json.loads((out / 'calib.json').read_text()) if needs_calib else dict(shares={})
        arms = resolve_arms(calib['shares'], a.seed, arms=arm_set)
        write_json(out / 'arms.json', dict(made=stamp(), source_run=a.source_run, n_train=N_TRAIN,
                                           max_new_tokens=a.max_new_tokens, stop_ids=list(STOP_IDS),
                                           calib_shares=calib['shares'], arm_set=a.arm_set, arms=arms))
        for x in arms:
            log(f"{x['arm']}: T {x['temperature']} rule {x['rule']}")
        return 0
    if a.mode == 'merge':
        plan = json.loads((out / 'arms.json').read_text())
        check_source(plan, a.source_run)
        recs, prompts = gather(out / 'shards'), select_prompts(rows)
        missing, dup = check_complete(recs, plan['arms'], prompts)
        if (missing or dup) and not a.partial:
            raise SystemExit(f'run incomplete: {len(missing)} missing, {len(dup)} duplicate (use --partial)')
        order = {p_['id']: i for i, p_ in enumerate(prompts)}
        (out / 'arms').mkdir(parents=True, exist_ok=True)
        for x in plan['arms']:
            rs = sorted((r for r in recs if r['arm'] == x['arm']), key=lambda r: order.get(r['id'], 1 << 30))
            (out / 'arms' / f"{x['arm']}.jsonl").write_text(''.join(json.dumps(r) + '\n' for r in rs))
        write_json(out / 'summary.json', dict(made=stamp(), missing=len(missing), duplicates=len(dup),
                                              arms=summarize(recs)))
        log(f'merged {len(recs)} rows; missing {len(missing)}')
        return 0

    # GPU modes
    if a.mode == 'calibrate':
        arms, prompts, folder, plan_sha = calib_arms(a.seed), calib_prompts(rows), out / 'calib', None
    else:
        plan_path = out / 'arms.json'
        plan = json.loads(plan_path.read_text())
        check_source(plan, a.source_run)
        arms, prompts, folder = plan['arms'], select_prompts(rows, plan.get('n_train', N_TRAIN)), out / 'shards'
        plan_sha = file_sha256(plan_path)
    items = work_items(arms, prompts, a.shard, a.num_shards)
    shard_file = folder / f'shard{a.shard}of{a.num_shards}.jsonl'
    old = read_jsonl(shard_file)
    if any(r.get('plan_sha256') != plan_sha for r in old):
        raise SystemExit(f'{shard_file} has rows from another arms.json; move it away first')
    done = {(r['arm'], r['id']) for r in old}
    todo = [(x, r) for x, r in items if (x['arm'], r['id']) not in done]
    if a.limit is not None:
        todo = todo[:a.limit]
    log(f'{a.mode} | shard {a.shard}/{a.num_shards} | {len(items)} items | {len(done)} done | {len(todo)} to do | '
        f'cap {a.max_new_tokens} | out {shard_file}')
    if a.dry_run:
        for x, r in todo[:20]:
            print(x['arm'], x['temperature'], x['rule'], r['id'])
        return 0
    import dr_v1_collect as C
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(common.BASE))
    target, drafter = C.load_dspark_pair(a.drafter)
    folder.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    with open(shard_file, 'a') as f:
        for i, (x, r) in enumerate(todo, 1):
            ids, stats, sec = decode_row(target, drafter, r, x, a.max_new_tokens)
            rec = make_record(r, x, ids, stats, sec, tok.decode(ids), plan_sha)
            f.write(json.dumps(rec) + '\n')
            f.flush()
            if i % 10 == 0 or i == len(todo):
                el = time.perf_counter() - t_start
                log(f'{i}/{len(todo)} | {el / i:.1f} s per row | last {x["arm"]} share {rec["share"]:.3f} '
                    f'loop {rec["loop"]} | eta {(len(todo) - i) * el / i / 60:.0f} min')
    return 0


if __name__ == '__main__':
    sys.exit(main())
