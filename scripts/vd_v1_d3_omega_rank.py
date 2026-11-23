"""vd-v1 D3: the post-hoc control arm "omega-rank-k1-m2-ledger" (CPU only).

POST-HOC. This arm is not pre-registered. After D2 (results/vd-v1/d2-judge.md) the main thread found offline
that a plain rank by omega gives a value_k8 ratio of x1.054 against the gap <= 4 set, while the value judges
A_v and B_v give x1.08 to x1.10. Thus "prefer the candidates with the longest verified suffix" is the fair
simple control for the O1 / O2 decision of proposal section 5: does the learned judge add more than this
simple rule at the same admission rate?

Judge: type "linear" (admission.LinearJudge), score = 1.0 * omega - 0.01 * gap. The rank is by omega first and,
inside one omega, by the lower gap first: gap <= 8 nats, so the gap term is at most 0.08 and never crosses an
omega step.
Config: the same as the judge arms of D2 (enabled, max_gap 8, per_block 2, k_min 1, ledger 0.028 x committed
+ 2), so only the score differs.
theta: exactly as D2 (vd_v1_d2_judge.theta_at_matched_count on the D1 dev candidates): the n4-th largest score,
n4 = the number of dev candidates with gap <= 4 (609 of 732). Thus the rule admits as many dev candidates as
the gate at 4 nats. The scores come from the LinearJudge itself, on the scalars of the D1 dev records.

Outputs: configs/vd-v1/omega-rank-k1-m2-ledger.json (AdmissionConfig fields plus a "note"; from_file ignores the
note), configs/vd-v1/omega-rank-k1-m2-ledger.spec.json, results/vd-v1/d3-omega-rank.json (counts).
--check: compute again and compare with the files (exit 1 on a difference); write nothing.
"""
import os

os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import argparse
import json
from pathlib import Path

import numpy as np

import common
import admission as A
import vd_v1_d2_judge as J

NAME = 'omega-rank-k1-m2-ledger'
SPEC = dict(type='linear', bias=0.0, weights=dict(omega=1.0, gap=-0.01),
            note=('POST-HOC control of vd-v1 D3 (not pre-registered): rank by omega first, then by the lower gap. '
                  'Chosen after D2, because ranking by omega gave a value_k8 ratio of x1.054 offline (judges A_v, '
                  'B_v: x1.08 to x1.10). See scripts/vd_v1_d3_omega_rank.py.'))
NOTE = ('POST-HOC control of vd-v1 D3 (not pre-registered): the judge-arm config with the omega-rank judge of '
        f'{NAME}.spec.json; theta matches the D1 dev count of the gate at 4 nats (as D2 did for the judges).')
OUTPUT = 'results/vd-v1/d3-omega-rank.json'


def dev_scores(dev, judge):
    """Scores of the LinearJudge on the D1 dev candidates (arrays of vd_v1_d2_judge.load_dev_candidates)."""
    names = list(J.SCALARS)
    out = np.empty(len(dev['gap']))
    for i in range(len(out)):
        feats = {k: float(dev['scalars'][i, j]) for j, k in enumerate(names)}
        feats['gap'] = float(dev['gap'][i])
        feats.update(class_c=int(dev['class_c'][i]), class_r=int(dev['class_r'][i]))
        out[i] = judge(feats)
    return out


def build(d1_dir, configs_dir):
    """theta and the dev counts of the omega-rank rule, and the overlap with the D2 value judges (information)."""
    dev, counts = J.load_dev_candidates(d1_dir)
    if dev is None:
        raise SystemExit(f'error: no D1 dev candidates with features in {d1_dir}: {counts}')
    judge = A.judge_from_spec(SPEC)
    scores = dev_scores(dev, judge)
    th = J.theta_at_matched_count(scores, dev['gap'])
    omega = dev['scalars'][:, J.SCALARS.index('omega')].astype(int)
    chosen = scores >= th['theta']
    out = dict(name=NAME, spec=SPEC, dev_counts=counts, **th,
               admitted_by_omega={int(o): [int((chosen & (omega == o)).sum()), int((omega == o).sum())]
                                  for o in np.unique(omega)},
               gap_cut_at_lowest_omega=None, overlap={})
    lowest = int(omega[chosen].min()) if chosen.any() else None
    if lowest is not None and (omega == lowest).sum() > (chosen & (omega == lowest)).sum():
        out['gap_cut_at_lowest_omega'] = dict(omega=lowest, max_admitted_gap=float(dev['gap'][chosen & (omega == lowest)].max()))
    out['overlap']['gap<=4'] = int((chosen & (dev['gap'] <= J.GAP_REF)).sum())
    for model in ('A_v', 'B_v'):
        spec = Path(configs_dir) / f'judge-{model}.spec.json'
        cfg = Path(configs_dir) / f'judge-{model}.json'
        if spec.is_file() and cfg.is_file():
            s = J.score_rows(A.judge_from_spec(spec), dev)
            out['overlap'][f'judge-{model}'] = int((chosen & (s >= A.AdmissionConfig.from_file(cfg).theta)).sum())
    return out


def config_for(theta):
    cfg = dict(J.CONFIG_FIELDS, theta=float(theta), name=NAME)
    return dict({k: cfg[k] for k in A.AdmissionConfig.__dataclass_fields__ if k in cfg}, note=NOTE)  # loop_guard (2026-11-18) not in J.CONFIG_FIELDS: default 0


def write(configs_dir, result, output):
    configs_dir = Path(configs_dir)
    common.write_json(configs_dir / f'{NAME}.spec.json', SPEC)
    common.write_json(configs_dir / f'{NAME}.json', config_for(result['theta']))
    common.write_json(output, result)


def check(configs_dir, result):
    """Differences between the files and a new computation (empty list = equal)."""
    configs_dir = Path(configs_dir)
    problems = []
    for path, want in ((configs_dir / f'{NAME}.spec.json', SPEC), (configs_dir / f'{NAME}.json', config_for(result['theta']))):
        if not path.is_file():
            problems.append(f'{path} is missing')
        elif json.loads(path.read_text()) != json.loads(json.dumps(want)):
            problems.append(f'{path} differs from a new computation')
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--d1-dir', default=J.D1_DIR)
    p.add_argument('--configs-dir', default=J.CONFIGS_DIR)
    p.add_argument('--output', default=OUTPUT)
    p.add_argument('--check', action='store_true', help='compare with the files; write nothing')
    a = p.parse_args(argv)
    configs_dir = J.G.resolve(a.configs_dir)
    result = build(J.G.resolve(a.d1_dir), configs_dir)
    print(f"{NAME}: theta {result['theta']:.10g} | dev candidates {result['n_dev']} | gap <= 4: {result['n_gap4']} | "
          f"score >= theta: {result['n_at_theta']} | admitted / candidates by omega {result['admitted_by_omega']} | "
          f"lowest admitted omega: {result['gap_cut_at_lowest_omega']} | overlap of the admitted set with "
          f"{result['overlap']}", flush=True)
    if a.check:
        problems = check(configs_dir, result)
        print('check: ' + ('; '.join(problems) if problems else 'the files equal a new computation'), flush=True)
        raise SystemExit(1 if problems else 0)
    write(configs_dir, result, J.G.resolve(a.output))
    print(f'wrote {configs_dir / (NAME + ".json")}, {configs_dir / (NAME + ".spec.json")} and {a.output}', flush=True)


if __name__ == '__main__':
    main()
