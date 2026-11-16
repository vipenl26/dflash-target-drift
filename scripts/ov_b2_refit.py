"""Overnight 2026-10-29, agent B2, steps 50-59: drafter refit on the best target arm (gate G-F, plan sections 4-5).

  pick         Step 50 (CPU). SKIP (exit 3) when G-P is not GO or no decisions/G-T-<arm>.json exists (T1-sel-lora,
               T2-rand-lora, T3-sel-full). Else the arm with the lowest S1 rounds ratio; SKIP when that ratio is above
               0.98. Writes the plan (arm, model kind and path, ratio, all candidates).
  rollouts     Step 51 (GPU, one shard). The new target's greedy outputs on the co-align-v1 stage-0 prompts (the
               prompts of drafter-auf: data/co-align-v1/prompts.jsonl, 8,491 rows, train + validation partitions;
               not agent B's training prompts, so that the refit differs from drafter-auf only in the target).
               Strict DFlash decoding with the pinned drafter is lossless: the output is the new target's greedy
               output. Cap 512 new tokens and stop ids 151645, 151643 (the co-align-v1 collect settings). The target is
               loaded as the full-set harness loads it (vd_v1_fullset.load_models: LoRA merged with safe_merge, or the
               full checkpoint). Resumes by prompt id.
  merge        Step 51 (CPU). The shard files -> data/<run>/rollouts.jsonl (prompt order of the source run),
               prompts.jsonl (a copy of the source run's rows) and manifest.json, the layout that
               levers_train.load_rollouts and train_drafter.py --source-run read.
  full-layers  Step 52 (for a full-checkpoint arm such as T3-sel-full): the 36 decoder layers of the checkpoint ->
               <dir>/full_layers.safetensors + full_layers.json (common.load_full_layers), which train_drafter.py
               --adapter loads (embeddings, final norm and lm_head were frozen, so they equal the base).
  summary      Step 54 (CPU). decisions/G-F-<arm>.json: the refit pair (new target + refit drafter, strict) against
               (original target + drafter-auf, strict) = $O/fullset/auf-strict and against the strict original.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import common

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
T_ARMS = {'T1-sel-lora': 'target_adapter', 'T2-rand-lora': 'target_adapter', 'T3-sel-full': 'target_checkpoint'}
SOURCE_RUN = 'co-align-v1'
MAX_NEW_TOKENS = 512
STOP_IDS = [151645, 151643]
RATIO_LIMIT = 0.98


def stamp():
    t = dt.datetime.now(dt.timezone.utc)
    return t.strftime('%Y-%m-%d %H:%M:%S UTC'), t.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST')


def log(message):
    u, i = stamp()
    print(f'[{u} / {i}] {message}', flush=True)


def jload(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- pick

def pick(o, models):
    """(plan or None, reason)."""
    gp = jload(Path(o) / 'decisions' / 'G-P.json')
    if not gp or gp.get('verdict') != 'GO':
        return None, f"G-P is {gp.get('verdict') if gp else 'missing'} (not GO): no target arm"
    cands = {}
    for arm in T_ARMS:
        d = jload(Path(o) / 'decisions' / f'G-T-{arm}.json')
        if d and d.get('S1', {}).get('rounds_ratio') is not None:
            cands[arm] = d['S1']['rounds_ratio']
    if not cands:
        return None, 'no decisions/G-T-<arm>.json with a rounds ratio'
    best = min(cands, key=cands.get)
    if cands[best] > RATIO_LIMIT:
        return None, f'best target arm {best} has rounds ratio {cands[best]:.4f} > {RATIO_LIMIT}'
    kind = T_ARMS[best]
    path = Path(models) / best
    return dict(arm=best, kind=kind, path=str(path), rounds_ratio=cands[best], candidates=cands,
                rule=f'lowest S1 rounds ratio; run only if <= {RATIO_LIMIT} (plan section 4, G-F)',
                run=f'overnight-1029-refit-{best}', prompts=f'{SOURCE_RUN} stage-0 prompts (drafter-auf prompts)',
                time=stamp()), f'best {best} ratio {cands[best]:.4f}'


def cmd_pick(a):
    plan, reason = pick(a.o, a.models)
    if plan is None:
        print(f'SKIP: {reason}')
        return 3
    kind_ok = (Path(plan['path']) / ('adapter_model.safetensors' if plan['kind'] == 'target_adapter' else 'config.json')).is_file()
    if not kind_ok:
        print(f"FAIL: model of {plan['arm']} missing: {plan['path']}")
        return 1
    common.write_json(Path(a.out), plan)
    print(json.dumps(plan))
    return 0


# ---------------------------------------------------------------- rollouts

def selected(rows, num_shards, limit=None):
    """[(line, row)] to roll out: every row; with a limit (smoke), the first `limit` rows of each shard plus every
    row outside the train partition (the evaluation rows of train_drafter.py)."""
    return [(i, r) for i, r in enumerate(rows)
            if not limit or (i // num_shards) < limit or r.get('partition') != 'train']


def shard_path(run, k, n):
    return common.DATA / run / 'shards' / f'rollouts.shard{k}of{n}.jsonl'


def cmd_rollouts(a):
    import torch
    import vd_v1_fullset as F
    from dflash.model import dflash_generate
    plan = json.loads(Path(a.plan).read_text())
    rows = [json.loads(l) for l in (common.DATA / SOURCE_RUN / 'prompts.jsonl').read_text().splitlines()]
    mine = [r for i, r in selected(rows, a.num_shards, a.limit) if i % a.num_shards == a.shard]
    out = shard_path(a.run or plan['run'], a.shard, a.num_shards)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.is_file():
        data = out.read_bytes()
        end = data.rfind(b'\n') + 1
        if end < len(data):
            with open(out, 'r+b') as f:
                f.truncate(end)
        done = {json.loads(x)['prompt_id'] for x in data[:end].split(b'\n')[:-1]}
    todo = [r for r in mine if r['id'] not in done]
    log(f"rollouts {plan['arm']} shard {a.shard}/{a.num_shards}: {len(mine)} prompts, {len(done)} done, {len(todo)} to do")
    if not todo:
        return 0
    adapter = plan['path'] if plan['kind'] == 'target_adapter' else None
    ckpt = plan['path'] if plan['kind'] == 'target_checkpoint' else None
    target, drafter = F.load_models(adapter, ckpt, None)
    started = time.time()
    with out.open('a') as f:
        for k, r in enumerate(todo, 1):
            ids = torch.tensor([r['input_ids']], device=target.device)
            res = dflash_generate(drafter, target=target, input_ids=ids, max_new_tokens=MAX_NEW_TOKENS,
                                  stop_token_ids=STOP_IDS, temperature=0.0, block_size=F.BLOCK_SIZE)
            output = res[0, ids.shape[1]:].tolist()
            f.write(json.dumps(dict(prompt_id=r['id'], partition=r['partition'], step=0, output_ids=output,
                                    completed=bool(output) and output[-1] in STOP_IDS,
                                    source=f"dflash-strict new target {plan['arm']}")) + '\n')
            f.flush()
            if k % 100 == 0 or k == len(todo):
                rate = (time.time() - started) / k
                log(f'shard {a.shard}: {k}/{len(todo)} | {rate:.2f} s per prompt | eta {rate * (len(todo) - k) / 60:.1f} min')
    return 0


def cmd_merge(a):
    plan = json.loads(Path(a.plan).read_text())
    run = a.run or plan['run']
    rows = [json.loads(l) for l in (common.DATA / SOURCE_RUN / 'prompts.jsonl').read_text().splitlines()]
    got = {}
    for k in range(a.num_shards):
        p = shard_path(run, k, a.num_shards)
        if p.is_file():
            for line in p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    got[r['prompt_id']] = r
    want = [r for _, r in selected(rows, a.num_shards, a.limit)]
    missing = [r['id'] for r in want if r['id'] not in got]
    if missing:
        print(f'FAIL: {len(missing)} prompts without a rollout (first {missing[:3]})')
        return 1
    d = common.DATA / run
    text_p = ''.join(json.dumps(r) + '\n' for r in want)
    text_r = ''.join(json.dumps(got[r['id']]) + '\n' for r in want)
    (d / 'prompts.jsonl').write_text(text_p)
    (d / 'rollouts.jsonl').write_text(text_r)
    src = json.loads((common.DATA / SOURCE_RUN / 'manifest.json').read_text())
    common.write_json(d / 'manifest.json', dict(
        experiment_id='overnight-1029', run=run, source_run=SOURCE_RUN, target=plan, prompts=len(want),
        prompt_ids=[r['id'] for r in want], max_new_tokens=MAX_NEW_TOKENS, stop_ids=STOP_IDS,
        decoder='official DFlash strict (dflash_generate, block 16, pinned drafter): lossless greedy of the new target',
        completed=sum(bool(got[r['id']]['completed']) for r in want),
        output_tokens=sum(len(got[r['id']]['output_ids']) for r in want),
        source_manifest_counts=src.get('counts'),
        prompts_sha256=hashlib.sha256(text_p.encode()).hexdigest(),
        rollouts_sha256=hashlib.sha256(text_r.encode()).hexdigest(), time=stamp()))
    print(json.dumps(dict(run=run, prompts=len(want), output_tokens=sum(len(got[r['id']]['output_ids']) for r in want))))
    return 0


# ---------------------------------------------------------------- full layers

def cmd_full_layers(a):
    from safetensors import safe_open
    from safetensors.torch import save_file
    ck = Path(a.checkpoint)
    out = Path(a.out)
    if (out / common.FULL_LAYERS_FILE).is_file() and (out / common.FULL_LAYERS_META).is_file():
        log(f'{out} exists; nothing to do')
        return 0
    cfg = json.loads((ck / 'config.json').read_text())
    n_layers = int(cfg['num_hidden_layers'])
    tensors = {}
    for f in sorted(ck.glob('*.safetensors')):
        with safe_open(str(f), framework='pt') as st:
            for k in st.keys():
                if k.startswith('model.layers.'):
                    tensors[k] = st.get_tensor(k).contiguous()
    layers = sorted({int(k.split('.')[2]) for k in tensors})
    if layers != list(range(n_layers)):
        print(f'FAIL: checkpoint layers {layers[:3]}... do not cover 0..{n_layers - 1}')
        return 1
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (common.FULL_LAYERS_FILE + '.tmp')
    save_file(tensors, str(tmp))
    tmp.replace(out / common.FULL_LAYERS_FILE)
    common.write_json(out / common.FULL_LAYERS_META, dict(layers=layers, base=common.BASE.name,
                                                          parameters=sum(v.numel() for v in tensors.values()),
                                                          source_checkpoint=str(ck)))
    log(f'wrote {out}: {len(tensors)} tensors of {len(layers)} layers')
    return 0


# ---------------------------------------------------------------- summary

def cmd_summary(a):
    import ov_t_fullset_summary as S
    import vd_v1_fullset_grade as G
    plan = json.loads(Path(a.plan).read_text())
    o = Path(a.o)
    label = f"refit-{plan['arm']}"
    arm_dir, auf_dir = Path(a.arm_dir), Path(a.auf_dir)
    ref_dir = Path(a.ref_dir) if Path(a.ref_dir).is_absolute() else common.ROOT / a.ref_dir
    arm, auf, ref = S.load_arm(arm_dir), S.load_arm(auf_dir), S.load_arm(ref_dir)
    for name, recs in (('refit', arm), ('auf-strict', auf), ('strict original', ref)):
        if not a.allow_partial and not S.complete(recs):
            print(f'SKIP: {name} folder is not complete')
            return 3
    rows = json.loads((o / 'ref' / 'fullset-rows.json').read_text())
    decode = S.decoder()

    def math_grades(recs):
        return {(n, i): S.grade_math(n, rows[n]['rows'][i], decode(r['output_ids']))['passed']
                for n in S.MATH_SETS for i, r in recs[n].items()}

    def code_grades(path, lab):
        t0 = time.time()
        n_code = sum(len(arm[n]) for n in S.CODE_SETS)
        while time.time() - t0 < a.wait_min * 60 and len(S.read_jsonl(path)) < n_code:
            time.sleep(30)
        out = {}
        for g in S.read_jsonl(path):
            parts = g['key'].split('|')
            if len(parts) == 3 and parts[0] == lab:
                out[(parts[1], int(parts[2]))] = bool(g['passed'])
        return out, round(time.time() - t0)

    gdir = Path(a.graded_dir) if a.graded_dir else o / 'graded'
    g_arm = math_grades(arm)
    c_arm, waited = code_grades(gdir / f'{a.graded_prefix}{label}.jsonl', label)
    g_arm.update(c_arm)
    g_auf = math_grades(auf)
    c_auf, _ = code_grades(gdir / f'{a.graded_prefix}auf-strict.jsonl', 'auf-strict')
    g_auf.update(c_auf)
    ref_local = {(r['dataset'], r['index']): bool(r['passed'])
                 for r in json.loads(Path(a.ref_grades).read_text())['records']}

    def tab(recs, grades):
        return {n: {i: dict(passed=grades.get((n, i)), rounds=r['rounds'], committed_tokens=sum(r['acceptance_lengths']),
                            output_tokens=r['output_tokens'], completed=bool(r['completed']), admissions=0,
                            omega_sum=0.0, kl_sum=0.0) for i, r in recs[n].items()} for n in S.DATASETS}
    A, B, R = tab(arm, g_arm), tab(auf, g_auf), tab(ref, ref_local)
    sets = list(S.DATASETS)
    e_auf = G.efficiency({'a': A, 'b': B}, 'a', 'b', sets)
    e_ref = G.efficiency({'a': A, 'b': R}, 'a', 'b', sets)

    def acc(X, Y, gx, gy):
        have = {n: [i for i in X[n] if gx.get((n, i)) is not None and gy.get((n, i)) is not None and i in Y[n]]
                for n in sets}
        xs = {n: [gx[(n, i)] for i in have[n]] for n in sets if have[n]}
        ys = {n: [gy[(n, i)] for i in have[n]] for n in sets if have[n]}
        if not xs:
            return None
        import vd_v1_correctness as C
        s = C.paired(xs, ys)
        return dict(n=s['n'], diff_points=100 * s['diff'], ci_points=[100 * s['ci_low'], 100 * s['ci_high']]
                    if s['ci_low'] is not None else [None, None], arm_pass=s['x_pass'], other_pass=s['y_pass'],
                    sets=list(xs))
    p_auf, p_ref = e_auf['pooled'], e_ref['pooled']
    acc_ref = acc(A, R, g_arm, ref_local)
    S1 = dict(rounds_ratio=p_auf['rounds_ratio'], ci=list(p_auf['rounds_ci']),
              passed=bool(p_auf['rounds_ratio'] <= 0.95 and p_auf['rounds_ci'][1] is not None and p_auf['rounds_ci'][1] <= 0.98))
    S2 = dict(acc_ref or {}, passed=bool(acc_ref and acc_ref['diff_points'] >= -1.0 - 1e-9 and acc_ref['ci_points'][0] is not None
                                         and acc_ref['ci_points'][0] > -2.0))
    S3 = dict(length_ratio=p_auf['length_ratio'], ci=list(p_auf['length_ci']),
              passed=bool(0.95 <= p_auf['length_ratio'] <= 1.05))
    code_complete = len(c_arm) == sum(len(arm[n]) for n in S.CODE_SETS)
    verdict = 'PASS' if (S1['passed'] and S2['passed'] and S3['passed'] and code_complete) else \
        ('INCOMPLETE' if S1['passed'] and S3['passed'] and not code_complete else 'FAIL')
    u, i = stamp()
    decision = dict(
        gate=f'G-F-{plan["arm"]}', plan_section='docs/overnight-2026-10-29-plan.md sections 4 (G-F) and 5 (refit)',
        refit_plan=plan, arm=label,
        comparison='refit pair (new target + refit drafter, strict) / (original target + drafter-auf, strict)',
        rounds_ratio_vs_auf=dict(ratio=p_auf['rounds_ratio'], ci=list(p_auf['rounds_ci'])),
        tokens_per_round=dict(refit=p_auf['tokens_per_round_rule'], auf=p_auf['tokens_per_round_strict'],
                              ratio=p_auf['tokens_per_round_ratio'], ci=list(p_auf['tokens_per_round_ci'])),
        target_share=dict(definition='tokens per round of the new pair / tokens per round of (original target + '
                                     'drafter-auf), strict, full sets (the co-align-v1 target share)',
                          value=p_auf['tokens_per_round_ratio'], ci=list(p_auf['tokens_per_round_ci'])),
        length_ratio_vs_auf=dict(ratio=p_auf['length_ratio'], ci=list(p_auf['length_ci'])),
        vs_strict_original=dict(rounds_ratio=p_ref['rounds_ratio'], ci=list(p_ref['rounds_ci']),
                                tokens_per_round_ratio=p_ref['tokens_per_round_ratio'], length_ratio=p_ref['length_ratio']),
        accuracy=dict(vs_strict_original=acc_ref, vs_auf_strict=acc(A, B, g_arm, g_auf),
                      code_graded=len(c_arm), code_wait_seconds=waited, auf_code_graded=len(c_auf)),
        per_set={n: dict(rounds_ratio_vs_auf=e_auf[n]['rounds_ratio'], ci=list(e_auf[n]['rounds_ci']),
                         tokens_per_round_ratio=e_auf[n]['tokens_per_round_ratio']) for n in sets},
        speed_eligibility=dict(S1=S1, S2=S2, S3=S3, note='Interpretation for the speed step: the G-T criteria S1-S3 '
                               'applied to the refit pair (rounds and length vs auf-strict, accuracy vs the strict '
                               'original). The plan gives G-F no numeric threshold of its own.'),
        verdict=verdict, time_utc=u, time_ist=i)
    common.write_json(Path(a.output), decision)
    log(f"G-F-{plan['arm']}: {verdict} | rounds x{p_auf['rounds_ratio']:.4f} vs auf-strict | tokens/round "
        f"x{p_auf['tokens_per_round_ratio']:.4f} | length x{p_auf['length_ratio']:.4f} | acc vs strict "
        f"{None if acc_ref is None else round(acc_ref['diff_points'], 2)} pts")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('pick')
    q.add_argument('--o', required=True)
    q.add_argument('--models', required=True)
    q.add_argument('--out', required=True)
    r = sub.add_parser('rollouts')
    r.add_argument('--plan', required=True)
    r.add_argument('--run', help='output run name under the data root (default: the plan run)')
    r.add_argument('--shard', type=int, default=0)
    r.add_argument('--num-shards', type=int, default=1)
    r.add_argument('--limit', type=int, help='first L prompts of this shard (smoke)')
    m = sub.add_parser('merge')
    m.add_argument('--plan', required=True)
    m.add_argument('--run')
    m.add_argument('--num-shards', type=int, required=True)
    m.add_argument('--limit', type=int)
    f = sub.add_parser('full-layers')
    f.add_argument('--checkpoint', required=True)
    f.add_argument('--out', required=True)
    s = sub.add_parser('summary')
    s.add_argument('--plan', required=True)
    s.add_argument('--o', required=True)
    s.add_argument('--arm-dir', required=True)
    s.add_argument('--auf-dir', required=True)
    s.add_argument('--ref-dir', default='results/vd-v1-fullset/strict')
    s.add_argument('--ref-grades', required=True)
    s.add_argument('--output', required=True)
    s.add_argument('--wait-min', type=float, default=60)
    s.add_argument('--allow-partial', action='store_true')
    s.add_argument('--graded-dir', help='bridge output folder (default: <o>/graded)')
    s.add_argument('--graded-prefix', default='', help='file name prefix of the graded files (smoke: smoke-B2-)')
    a = p.parse_args(argv)
    return {'pick': cmd_pick, 'rollouts': cmd_rollouts, 'merge': cmd_merge, 'full-layers': cmd_full_layers,
            'summary': cmd_summary}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
