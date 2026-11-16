"""Select the final adapter from paired evaluations by a fixed rule.

Eligible: no correctness regression, adapted correct >= reference correct,
and mean drift KL over all contexts below the INT8 weight-quantization reference
(0.0057 nats/token, E0c). Among eligible candidates the highest tokens-per-round
ratio over all development prompts wins. Every candidate's numbers are recorded.
"""
import argparse
import json

import common

INT8_REFERENCE = 0.0057


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--candidates', nargs='+', required=True, help='paired-eval.json files')
    p.add_argument('--output', default='results/levers-v1/final-selection.json')
    p.add_argument('--drift-limit', type=float, default=INT8_REFERENCE)
    a = p.parse_args()
    rows = []
    for path in a.candidates:
        full = common.ROOT / path
        if not full.exists():
            rows.append(dict(path=path, missing=True, eligible=False))
            continue
        ev = json.loads(full.read_text())
        s = ev['summary']['all']
        drift = ev['drift']['all']['mean_kl'] if ev.get('drift') else None
        eligible = (s['regressions'] == 0 and s['correct'] >= s['ref_correct'] and drift is not None and drift <= a.drift_limit)
        rows.append(dict(path=path, adapter=ev['adapter'], name=full.parent.name, tokens_per_round_ratio=s['tokens_per_round_ratio'],
                         code=ev['summary'].get('code', {}).get('tokens_per_round_ratio'), math=ev['summary'].get('math', {}).get('tokens_per_round_ratio'),
                         general=ev['summary'].get('general', {}).get('tokens_per_round_ratio'), correct=s['correct'], ref_correct=s['ref_correct'],
                         regressions=s['regressions'], drift_mean_kl=drift, eligible=eligible))
    eligible = [r for r in rows if r['eligible']]
    chosen = max(eligible, key=lambda r: r['tokens_per_round_ratio']) if eligible else None
    common.write_json(common.ROOT / a.output, dict(rule=dict(regressions=0, correct_at_least_reference=True, drift_limit=a.drift_limit,
                                                          objective='max tokens_per_round_ratio over all prompts'),
                                                 candidates=rows, selected=chosen))
    print(json.dumps(dict(selected=chosen, candidates=rows), indent=1))
    if chosen is None:
        raise SystemExit('No eligible candidate')


if __name__ == '__main__':
    main()
