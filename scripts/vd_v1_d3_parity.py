"""vd-v1 D3 smoke: judge parity on the D1 dev prompts (the online judge score equals the offline score).

The full-set and speed runs give each judge arm its judge and token_class=admission.token_class_fn(tokenizer)
(vd_v1_fullset.load_judges and make_hooks). This script builds the hooks with the same functions and runs the
pinned official decoder (admission.generate_with_admission) on the D1 dev prompts, whose strict outputs,
candidates and features D1 recorded (results/vd-v1-d1/record/dev, features/dev; the D2 thresholds come from
the same candidates). A thin wrapper around the judge keeps what the judge saw and the score it gave.

Per judge arm and dev prompt, two decoder calls (cap --max-new-tokens, default 256):
1. shadow: the arm's config with theta = +inf. The judge scores every candidate and admits none, so every
   round is on the strict path. The output must equal the D1 (strict) output on its first tokens. The scored
   candidates must be exactly the D1 candidates with an output offset below the output length of this call
   (key: round, start, t; the same token_c and token_r).
2. real: the arm's config. Up to and including the round of the first admission the path is the strict path.
   In those rounds, the scored first-mismatch candidates must be exactly the D1 candidates of the same rounds,
   and the output must equal the D1 output before the first admitted token. This compares the score of the
   first admission of each prompt.

For each compared candidate:
- scalars gap, best_logp, logp_c, entropy, rank_log, position, omega: |online - D1| <= SCALAR_TOL (1e-3, the
  gap tolerance of the D1 branch replays); class_c and class_r: equal (a missing token_class gives -1);
- h_t and h_after: the online bfloat16 values as float16 (the D1 storage function) against the D1 files: the
  largest difference is reported (0 expected);
- score: |online - offline| <= SCORE_TOL, where offline = the same judge on the D1 record scalars and the D1
  float16 hidden states (MlpJudge.batch as D2 used it for theta; the judge call for a linear judge).

SCORE_TOL = 1e-3 (absolute), because:
(a) storage is exact: float16 holds every bfloat16 value of the normal float16 range (bfloat16 has 8
    significant bits, float16 has 11). The largest D1 dev value is 162, and a float16 -> bfloat16 -> float16
    round trip changes 0 of the 3.7 M D1 dev values (the dry run checks it again). So both sides see the same
    numbers, and "float16 in D1 against bfloat16 online" is not a source of difference;
(b) the remaining difference is the float32 summation order (GPU against CPU). float32 against float64
    differs by at most 7e-7 (A_v) and 1.6e-6 (B_v) on the 732 dev candidates, so 1e-3 leaves a factor > 600;
(c) the wiring errors that the check must catch are far above 1e-3: no token classes moves 100 % (A_v) and
    98 % (B_v) of the dev scores by more than 1e-3 (median 0.53 and 0.027); position + 1 moves 94 % of the B_v
    scores; swapped, equal or shifted hidden states move every B_v score by a median of 0.8 to 1.5 (the dry
    run prints these numbers from the D1 files).
A candidate whose offline score is within SCORE_TOL of theta can take the other decision online; the report
counts these (information, not a failure).

Output: <output-dir>/parity.json and log lines (UTC and IST). Exit codes: 0 pass, 5 parity failure.
--dry-run (CPU): D1 files, offline scores, the tolerance numbers, the plan and a cost estimate; no model.
"""
import common
import argparse
import datetime as dt
import json
import math
from pathlib import Path
import statistics
import sys
import time

import vd_v1_fullset as F  # puts the vendored decoder on sys.path, sets the offline flags, imports torch
import vd_v1_d1_labels as L
import admission as ADM
import numpy as np
import torch

log = F.log

ARMS = ('judge-A_v', 'judge-B_v', 'omega-rank-k1-m2-ledger')
PROMPTS = common.DATA / 'vd-v1-d1' / 'prompts.jsonl'
D1_DIR = 'results/vd-v1-d1'
OUTPUT_DIR = 'results/vd-v1-d3-parity'
MAX_NEW_TOKENS = 256
SCALARS = ('gap', 'best_logp', 'logp_c', 'entropy', 'rank_log', 'position', 'omega')
SCORE_TOL = 1e-3
SCALAR_TOL = L.GAP_TOLERANCE
EXIT_PARITY = 5
RATE_ONE = 300.0  # tok/s of one process alone on praj (planning value; D4 strict: 325 tok/s at cap 2048)


# ---------------------------------------------------------------------------
# D1 files
# ---------------------------------------------------------------------------

def load_d1_records(d1_dir, split='dev'):
    """{prompt_id: record} from <d1-dir>/record/<split>/shard*of*.jsonl (complete lines; the last line wins)."""
    out = {}
    for path in sorted((Path(d1_dir) / 'record' / split).glob('shard*of*.jsonl')):
        data = path.read_bytes()
        for raw in data[:data.rfind(b'\n') + 1].split(b'\n')[:-1]:
            rec = json.loads(raw)
            out[rec['prompt_id']] = rec
    return out


def load_features(d1_dir, prompt_id, split='dev'):
    """(h_t, h_after) float16 arrays in candidate order (cid 0 .. C-1) of one D1 prompt."""
    with np.load(L.feature_path(d1_dir, split, prompt_id)) as z:
        if z['cid'].tolist() != list(range(len(z['cid']))):
            raise ValueError(f'{prompt_id}: feature cids are not 0 .. C-1')
        return z['h_t'], z['h_after']


def offline_scores(judge, cands, h_t, h_after):
    """Scores of D1 candidates as D2 computed them: MlpJudge.batch on the record scalars and the float16 states."""
    if not cands:
        return np.zeros(0)
    if isinstance(judge, ADM.MlpJudge):
        return judge.batch([[float(c[k]) for k in judge.scalars] for c in cands], [int(c['class_c']) for c in cands],
                           [int(c['class_r']) for c in cands], np.asarray(h_t, dtype=np.float32),
                           np.asarray(h_after, dtype=np.float32))
    return np.asarray([float(judge(dict(c, h_t=torch.from_numpy(np.asarray(h_t[i], dtype=np.float32)),
                                        h_after=torch.from_numpy(np.asarray(h_after[i], dtype=np.float32)))))
                       for i, c in enumerate(cands)])


# ---------------------------------------------------------------------------
# Online capture and comparison
# ---------------------------------------------------------------------------

class Capture:
    """Wraps a hook's judge: calls it and keeps the features it saw and the score it gave."""

    def __init__(self, judge, hook):
        self.judge, self.hook, self.items = judge, hook, []
        self.use_hidden = getattr(judge, 'use_hidden', False)

    def __call__(self, feats):
        score = self.judge(feats)
        h_t, _ = L.to_fp16(feats['h_t'])
        h_after, _ = L.to_fp16(feats['h_after'])
        self.items.append(dict(round=len(self.hook.rounds), t=int(feats['position']), score=float(score),
                               scalars={k: float(feats[k]) for k in SCALARS}, class_c=int(feats['class_c']),
                               class_r=int(feats['class_r']), h_t=h_t, h_after=h_after))
        return score

    def reset(self):
        self.items = []


def shadow_config(cfg):
    """The arm's config with theta = +inf: every candidate is scored, none is admitted (the strict path)."""
    return ADM.AdmissionConfig(**dict(cfg.to_dict(), theta=math.inf, name=f'{cfg.name}-shadow'))


def compare(record, h_t, h_after, judge, rounds, items, output_ids, mode):
    """Compare one call's scored candidates with the D1 candidates. Returns a dict (problems: a list of text).

    mode 'shadow': every round is on the strict path. mode 'real': the rounds up to and including the first
    round with an admission (all rounds when there is none); only first-mismatch candidates count.
    """
    n_in = record['input_tokens']
    problems = []
    first_adm = next((k for k, r in enumerate(rounds) if r['admissions']), None)
    last = len(rounds) - 1 if (mode == 'shadow' or first_adm is None) else first_adm
    limit = len(output_ids)
    if first_adm is not None and mode == 'real':
        a = rounds[first_adm]['admissions'][0]
        limit = min(limit, L.output_offset(rounds[first_adm]['start'], a['t'], n_in))
    # The output must follow the strict output on the strict-path part.
    prefix = output_ids[:limit] == record['output_ids'][:limit]
    if not prefix:
        problems.append(f'output differs from the D1 strict output before token {limit}')
    if mode == 'shadow' and first_adm is not None:
        problems.append('the shadow call admitted a candidate')
    online = {}
    for it in items:
        r = rounds[it['round']]
        if it['round'] > last or it['t'] != r['strict_accepted']:
            continue  # after the strict-path part, or a second candidate in a block after an admission
        if L.output_offset(r['start'], it['t'], n_in) >= len(output_ids):
            continue  # after the stop token or the cap of this call: D1 keeps no such candidate
        online[(it['round'], r['start'], it['t'])] = it
    d1 = {(c['round'], c['start'], c['t']): (k, c) for k, c in enumerate(record['candidates'])
          if c['round'] <= last and c['offset'] < len(output_ids)}
    missing, extra = sorted(set(d1) - set(online)), sorted(set(online) - set(d1))
    if missing or extra:
        problems.append(f'candidate sets differ: {len(missing)} only in D1 {missing[:3]}, {len(extra)} only online '
                        f'{extra[:3]}')
    keys = sorted(set(d1) & set(online))
    cands = [d1[k][1] for k in keys]
    idx = [d1[k][0] for k in keys]
    offline = offline_scores(judge, cands, h_t[idx] if len(idx) else h_t[:0], h_after[idx] if len(idx) else h_after[:0])
    score_diff, scalar_diff, hidden_diff, class_bad = [], {k: 0.0 for k in SCALARS}, 0.0, 0
    for key, c, off in zip(keys, cands, offline):
        it = online[key]
        score_diff.append(abs(it['score'] - float(off)))
        for k in SCALARS:
            scalar_diff[k] = max(scalar_diff[k], abs(it['scalars'][k] - float(c[k])))
        class_bad += (it['class_c'] != c['class_c']) + (it['class_r'] != c['class_r'])
        k_d1 = d1[key][0]
        hidden_diff = max(hidden_diff, float(np.abs(it['h_t'].astype(np.float32) - h_t[k_d1].astype(np.float32)).max()),
                          float(np.abs(it['h_after'].astype(np.float32) - h_after[k_d1].astype(np.float32)).max()))
    worst = max(score_diff) if score_diff else 0.0
    if worst > SCORE_TOL:
        problems.append(f'score differs by up to {worst:.3g} (tolerance {SCORE_TOL:g})')
    bad = {k: v for k, v in scalar_diff.items() if v > SCALAR_TOL}
    if bad:
        problems.append(f'scalars differ: {bad}')
    if class_bad:
        problems.append(f'{class_bad} token classes differ (token_class missing or different?)')
    return dict(mode=mode, compared=len(keys), first_admission_round=first_adm, strict_part_rounds=last + 1,
                prefix_tokens=limit, prefix_equal=prefix, max_score_diff=worst, max_scalar_diff=scalar_diff,
                class_mismatches=class_bad, max_hidden_diff=hidden_diff, online_scores=[online[k]['score'] for k in keys],
                offline_scores=[float(x) for x in offline], problems=problems)


def run_parity(target, drafter, prompts, records, d1_dir, arms, judges, token_class, *, stop_token_ids,
               max_new_tokens=MAX_NEW_TOKENS, block_size=F.BLOCK_SIZE, generate=None, log=log):
    """Shadow and real calls for every arm and prompt; returns the report dict (ok, arms: {name: summary})."""
    generate = generate or ADM.generate_with_admission
    report = dict(ok=True, score_tol=SCORE_TOL, scalar_tol=SCALAR_TOL, max_new_tokens=max_new_tokens, arms={})
    started = time.time()
    for name, cfg in arms.items():
        judge = judges[name]
        rows = []
        for mode, mode_cfg in (('shadow', shadow_config(cfg)), ('real', cfg)):
            hook = F.make_hooks({name: mode_cfg}, {name: judge}, token_class)[name]
            cap = Capture(judge, hook)
            hook.judge = cap
            for p in prompts:
                rec = records[p['prompt_id']]
                ids = L.prompt_tensor(p)
                if rec['input_hash'] != F.input_hash(ids):
                    raise ValueError(f"{p['prompt_id']}: the D1 record is for another input")
                h_t, h_after = load_features(d1_dir, p['prompt_id'])
                cap.reset()
                output_ids, lengths, seconds = L.decode(generate, target, drafter, ids, hook,
                                                        max_new_tokens=max_new_tokens, stop_token_ids=stop_token_ids,
                                                        block_size=block_size)
                if len(hook.rounds) != len(lengths):
                    raise RuntimeError('admission hook rounds differ from the decoder acceptance lengths')
                row = compare(rec, h_t, h_after, judge, hook.rounds, cap.items, output_ids, mode)
                row.update(prompt_id=p['prompt_id'], output_tokens=len(output_ids), seconds=seconds,
                           admissions=sum(len(r['admissions']) for r in hook.rounds), theta=float(cfg.theta),
                           near_theta=int(sum(abs(s - cfg.theta) <= SCORE_TOL for s in row['offline_scores'])))
                rows.append(row)
                if row['problems']:
                    log(f"PARITY PROBLEM {name} {mode} {p['prompt_id']}: {'; '.join(row['problems'])}")
            part = [r for r in rows if r['mode'] == mode]
            log(f"{name} {mode}: {len(part)} prompts | {sum(r['compared'] for r in part)} candidates compared | max "
                f"|score diff| {max([r['max_score_diff'] for r in part] or [0]):.3g} | max |hidden diff| "
                f"{max([r['max_hidden_diff'] for r in part] or [0]):.3g} | class mismatches "
                f"{sum(r['class_mismatches'] for r in part)} | prefix equal {sum(r['prefix_equal'] for r in part)}/"
                f"{len(part)} | prompts with problems {sum(bool(r['problems']) for r in part)} | elapsed "
                f"{dt.timedelta(seconds=int(time.time() - started))}")
        summary = summarize(rows)
        report['arms'][name] = dict(summary, rows=rows)
        report['ok'] = report['ok'] and summary['ok']
    return report


def summarize(rows):
    out = {}
    for mode in ('shadow', 'real'):
        part = [r for r in rows if r['mode'] == mode]
        scal = {k: max([r['max_scalar_diff'][k] for r in part] or [0.0]) for k in SCALARS}
        out[mode] = dict(prompts=len(part), compared=sum(r['compared'] for r in part),
                         max_score_diff=max([r['max_score_diff'] for r in part] or [0.0]), max_scalar_diff=scal,
                         max_hidden_diff=max([r['max_hidden_diff'] for r in part] or [0.0]),
                         class_mismatches=sum(r['class_mismatches'] for r in part),
                         prefix_equal=sum(r['prefix_equal'] for r in part),
                         prompts_with_admission=sum(r['first_admission_round'] is not None for r in part),
                         near_theta=sum(r['near_theta'] for r in part),
                         problems=[f"{r['prompt_id']}: {x}" for r in part for x in r['problems']])
    out['ok'] = not out['shadow']['problems'] and not out['real']['problems'] and out['shadow']['compared'] > 0
    return out


# ---------------------------------------------------------------------------
# Dry run: offline numbers for the tolerance
# ---------------------------------------------------------------------------

def tolerance_numbers(judge, records, d1_dir, prompts, theta):
    """float32 vs float64, storage round trip and wiring-error effects on the dev candidates of `prompts`."""
    cands, hts, has = [], [], []
    for p in prompts:
        rec = records[p['prompt_id']]
        h_t, h_after = load_features(d1_dir, p['prompt_id'])
        cands += rec['candidates']
        hts.append(h_t)
        has.append(h_after)
    h_t, h_after = np.concatenate(hts), np.concatenate(has)
    base = offline_scores(judge, cands, h_t, h_after)
    out = dict(candidates=len(cands), score_min=float(base.min()), score_max=float(base.max()),
               within_tol_of_theta=int((np.abs(base - theta) <= SCORE_TOL).sum()))
    t = torch.from_numpy(np.concatenate([h_t, h_after]).astype(np.float32))
    out['fp16_values_not_exact_in_bf16'] = int((t.to(torch.bfloat16).to(torch.float32) != t).sum())
    if isinstance(judge, ADM.MlpJudge):
        j64 = ADM.MlpJudge(judge.spec, {k: v.astype(np.float64) for k, v in judge.arrays.items()})
        j64.arrays = {k: np.asarray(v, dtype=np.float64) for k, v in judge.arrays.items()}
        x = torch.from_numpy(judge.scalar_inputs([[float(c[k]) for k in judge.scalars] for c in cands],
                                                 [c['class_c'] for c in cands], [c['class_r'] for c in cands])
                             .astype(np.float64))
        out64 = j64.score_tensor(j64.forward(x, torch.from_numpy(h_t.astype(np.float64)),
                                             torch.from_numpy(h_after.astype(np.float64)))).numpy()
        out['max_fp32_vs_fp64'] = float(np.abs(out64 - base).max())
    variants = {'no token class': ([dict(c, class_c=-1, class_r=-1) for c in cands], h_t, h_after),
                'position + 1': ([dict(c, position=c['position'] + 1) for c in cands], h_t, h_after)}
    if getattr(judge, 'use_hidden', False):
        variants.update({'h_t and h_after swapped': (cands, h_after, h_t), 'h_after = h_t': (cands, h_t, h_t),
                         'states of the previous candidate': (cands, np.roll(h_t, 1, 0), np.roll(h_after, 1, 0))})
    out['wiring_errors'] = {}
    for label, (cs, a, b) in variants.items():
        d = np.abs(offline_scores(judge, cs, a, b) - base)
        out['wiring_errors'][label] = dict(median=float(np.median(d)), max=float(d.max()),
                                           share_above_tol=float((d > SCORE_TOL).mean()))
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description='vd-v1 D3 judge parity on the D1 dev prompts.')
    p.add_argument('--arms', nargs='+', default=list(ARMS), help=f'Judge arms ({F.ARM_DIR}/<arm>.json + .spec.json)')
    p.add_argument('--prompts', default=str(PROMPTS))
    p.add_argument('--d1-dir', default=D1_DIR)
    p.add_argument('--split', default='dev', choices=L.SPLITS)
    p.add_argument('--limit', type=int, help='First L prompts of the split (default: all)')
    p.add_argument('--max-new-tokens', type=int, default=MAX_NEW_TOKENS)
    p.add_argument('--output-dir', default=OUTPUT_DIR)
    p.add_argument('--dry-run', action='store_true', help='CPU only: D1 files, offline scores, tolerance, plan')
    a = p.parse_args(argv)
    if a.max_new_tokens < 1 or (a.limit is not None and a.limit < 1):
        p.error('--max-new-tokens and --limit must be positive')
    if len(set(a.arms)) != len(a.arms):
        p.error('--arms has a repeated name')
    return a


def main(argv=None):
    a = parse_args(argv)
    d1_dir = common.ROOT / a.d1_dir
    output = common.ROOT / a.output_dir
    arms = F.load_arms(a.arms)
    judges, info = F.load_judges(arms)
    missing = [n for n in arms if judges[n] is None]
    if missing:
        raise SystemExit(f'error: no judge spec for {missing}; parity needs judge arms')
    rows, sha = L.load_prompts(a.prompts)
    prompts = L.select(rows, a.split, limit=a.limit)
    records = load_d1_records(d1_dir, a.split)
    absent = [p['prompt_id'] for p in prompts if p['prompt_id'] not in records
              or not L.feature_path(d1_dir, a.split, p['prompt_id']).is_file()]
    if absent:
        raise SystemExit(f'error: {len(absent)} prompts have no D1 record or features in {d1_dir} (first {absent[:3]})')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(common.BASE))
    stop_token_ids = [tokenizer.eos_token_id]
    token_class = ADM.token_class_fn(tokenizer)
    n_cands = sum(sum(c['offset'] < a.max_new_tokens for c in records[p['prompt_id']]['candidates']) for p in prompts)
    log(f'vd-v1 D3 parity | {a.split} prompts {len(prompts)} of {a.prompts} (sha256 {sha[:12]}) | D1 {d1_dir} | cap '
        f'{a.max_new_tokens} | D1 candidates below the cap: about {n_cands} | score tolerance {SCORE_TOL:g} | scalar '
        f'tolerance {SCALAR_TOL:g} | output {output}')
    for name, cfg in arms.items():
        j = info[name]
        log(f"arm {name}: theta {cfg.theta:.6g} | judge {j['spec_file']} (type {j['type']}, hidden states "
            f"{j['use_hidden']}) | token_class {F.TOKEN_CLASS}")
    if a.dry_run:
        for name, cfg in arms.items():
            tol = tolerance_numbers(judges[name], records, d1_dir, prompts, cfg.theta)
            log(f"{name} offline: {tol['candidates']} candidates, scores {tol['score_min']:.3f} to "
                f"{tol['score_max']:.3f}, {tol['within_tol_of_theta']} within {SCORE_TOL:g} of theta | float16 values "
                f"not exact in bfloat16: {tol['fp16_values_not_exact_in_bf16']}"
                + (f" | max |float32 - float64| {tol['max_fp32_vs_fp64']:.2g}" if 'max_fp32_vs_fp64' in tol else ''))
            for label, v in tol['wiring_errors'].items():
                log(f'{name} wiring error "{label}": |score change| median {v["median"]:.3g}, max {v["max"]:.3g}, '
                    f'share above the tolerance {100 * v["share_above_tol"]:.1f} %')
        tokens = sum(min(records[p['prompt_id']]['output_tokens'], a.max_new_tokens) for p in prompts)
        seconds = 2 * len(arms) * tokens / RATE_ONE + 60
        log(f'plan: {len(arms)} arms x 2 calls (shadow, real) x {len(prompts)} prompts = {2 * len(arms) * len(prompts)} '
            f'decoder calls, about {2 * len(arms) * tokens} tokens; GPU about {seconds / 60:.1f} min at '
            f'{RATE_ONE:g} tok/s plus the model load')
        log('dry run: no model load, nothing written')
        return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available; use --dry-run on a CPU host')
    log(f'GPU {torch.cuda.get_device_name(0)} | float32 matmul precision {torch.get_float32_matmul_precision()} | '
        f'TF32 matmul {torch.backends.cuda.matmul.allow_tf32}; loading models')
    target, drafter = F.load_models()
    report = run_parity(target, drafter, prompts, records, d1_dir, arms, judges, token_class,
                        stop_token_ids=stop_token_ids, max_new_tokens=a.max_new_tokens)
    report.update(generated=F.stamp(), prompts_file=str(a.prompts), prompts_sha256=sha, d1_dir=str(d1_dir),
                  split=a.split, judges=info, gpu=torch.cuda.get_device_name(0),
                  float32_matmul_precision=torch.get_float32_matmul_precision(),
                  tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32))
    output.mkdir(parents=True, exist_ok=True)
    common.write_json(output / 'parity.json', report)
    for name, s in report['arms'].items():
        for mode in ('shadow', 'real'):
            m = s[mode]
            log(f"{name} {mode}: {m['compared']} candidates in {m['prompts']} prompts | max |score diff| "
                f"{m['max_score_diff']:.3g} | max |scalar diff| {max(m['max_scalar_diff'].values()):.3g} | max |hidden "
                f"diff| {m['max_hidden_diff']:.3g} | class mismatches {m['class_mismatches']} | prefix equal "
                f"{m['prefix_equal']}/{m['prompts']} | prompts with an admission {m['prompts_with_admission']} | "
                f"candidates within the tolerance of theta {m['near_theta']} | problems {len(m['problems'])}")
    log(f"parity {'PASS' if report['ok'] else 'FAIL'}: wrote {output / 'parity.json'}")
    if not report['ok']:
        log('STOP: the online judge differs from the offline judge')
        sys.exit(EXIT_PARITY)


if __name__ == '__main__':
    main()
