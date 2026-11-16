"""vd-v1 online D0: the fixed admission rules against the strict baseline, as tables.

For each rule the script reads two inputs. The compare file from
``compare_acceptance.py`` gives the acceptance ratio (tokens per round), the
rounds ratio and the length ratio, each with a bootstrap 95% interval. The run
files from ``run_dflash_baseline.py`` give the admission counts: every dflash
record carries an ``admission`` summary (rounds, committed tokens, admissions,
mean omega, KL-equivalent per token).

Pooled numbers are token-weighted: a sum of tokens over a sum of rounds, a sum
of admissions over a sum of committed tokens. The script never averages
per-dataset means. The D0 one-step prediction for the same rule name comes
from ``d0-omega.json`` (benchmark cache). A rule that is not in that file gets
an empty cell and a note.

Outputs: ``online-d0.md`` and ``online-d0.json`` in the output directory.
"""
import argparse
import datetime as dt
import json
from pathlib import Path

import common

RULES = ('delta-2-k1-m2-ledger', 'delta-4-k1-m2-ledger', 'delta-1-k0')
DATASETS = ('gsm8k', 'math500', 'humaneval', 'mbpp', 'mt-bench')
D0_CACHE = 'cache-dflash-32'


def resolve(path, base):
    """Keep an absolute path. Put a relative path under `base`."""
    path = Path(path)
    return path if path.is_absolute() else base / path


def shown(path):
    """A path under the project root, written relative to it; any other path as it is."""
    path = Path(path)
    return str(path.relative_to(common.ROOT)) if path.is_relative_to(common.ROOT) else str(path)


def generated_stamp():
    utc = dt.datetime.now(dt.timezone.utc)
    ist = utc.astimezone(dt.timezone(dt.timedelta(hours=5, minutes=30)))
    return f'{utc:%Y-%m-%d %H:%M} UTC / {ist:%Y-%m-%d %H:%M} IST'


def dflash_records(path):
    return [r for r in json.loads(Path(path).read_text())['records'] if r['mode'] == 'dflash']


def strict_totals(records):
    """Rounds and accepted tokens of a strict run, from the official acceptance lengths."""
    return dict(strict_turns=len(records), strict_rounds=sum(len(r['acceptance_lengths']) for r in records),
                strict_committed_tokens=sum(sum(r['acceptance_lengths']) for r in records),
                strict_output_tokens=sum(r['output_tokens'] for r in records))


def admission_totals(records, where):
    """Sum the per-record admission summaries. Keep the raw sums so that pooling stays token-weighted."""
    missing = sum(1 for r in records if not r.get('admission'))
    if missing:
        raise ValueError(f'{missing} dflash records without an admission summary in {where}: the hook was not active')
    adm = [r['admission'] for r in records]
    return dict(turns=len(records), rounds=sum(x['rounds'] for x in adm),
                official_rounds=sum(len(r['acceptance_lengths']) for r in records),
                committed_tokens=sum(x['committed_tokens'] for x in adm),
                output_tokens=sum(r['output_tokens'] for r in records),
                admissions=sum(x['admissions'] for x in adm),
                omega_sum=sum(x['mean_omega'] * x['admissions'] for x in adm if x['admissions']),
                kl_sum=sum(x['kl_eq_per_token'] * x['committed_tokens'] for x in adm),
                strict_first_mismatch_sum=sum(x['strict_tokens_first_mismatch'] * x['rounds'] for x in adm))


def add_sums(total, part):
    for k, v in part.items():
        total[k] = total.get(k, 0) + v
    return total


def derived(t):
    """Per-100 rates and weighted means from the raw sums."""
    committed, admissions = t['committed_tokens'], t['admissions']
    return dict(admissions_per_100=100.0 * admissions / max(committed, 1),
                mean_omega=(t['omega_sum'] / admissions) if admissions else None,
                kl_eq_per_token=t['kl_sum'] / max(committed, 1),
                rule_tokens_per_round_records=committed / max(t['rounds'], 1),
                strict_first_mismatch_tokens_per_round=t['strict_first_mismatch_sum'] / max(t['rounds'], 1))


def gain_per_unit(ratio, admissions_per_100):
    """Acceptance gain per admission per 100 committed tokens. None without admissions."""
    if ratio is None or not admissions_per_100:
        return None
    return (ratio - 1.0) / admissions_per_100


def d0_cells(d0, cache, rule, group):
    """One-step ratio and admissions per 100 from d0-omega.json. None when the rule or group is absent."""
    try:
        s = d0['caches'][cache]['rules'][rule]['groups'][group]
    except (KeyError, TypeError):
        return dict(d0_ratio=None, d0_admissions_per_100=None, d0_gain_per_unit=None)
    return dict(d0_ratio=s['ratio'], d0_admissions_per_100=s['admissions_per_100'],
                d0_gain_per_unit=gain_per_unit(s['ratio'], s['admissions_per_100']))


def compare_cells(cmp):
    """Ratios and intervals, copied from one compare-file entry (per dataset or pooled)."""
    return dict(prompts=cmp['prompts'], strict_tokens_per_round=cmp['baseline_tokens_per_round'],
                rule_tokens_per_round=cmp['adapted_tokens_per_round'], ratio=cmp['ratio'], ci95=cmp['ci95'],
                rounds_ratio=cmp['rounds_ratio'], rounds_ci95=cmp['rounds_ci95'],
                length_ratio=cmp['length_ratio'], length_ci95=cmp['length_ci95'])


def check_rounds(cmp, strict, adm, where):
    """The compare file and the run files must describe the same runs."""
    if cmp.get('baseline_rounds') is not None and cmp['baseline_rounds'] != strict['strict_rounds']:
        raise ValueError(f'{where}: compare file baseline rounds {cmp["baseline_rounds"]} != baseline dir {strict["strict_rounds"]}')
    if cmp.get('adapted_rounds') is not None and cmp['adapted_rounds'] != adm['official_rounds']:
        raise ValueError(f'{where}: compare file adapted rounds {cmp["adapted_rounds"]} != run dir {adm["official_rounds"]}')


def make_row(cmp, strict, adm, d0):
    row = compare_cells(cmp)
    row.update(strict)
    row.update(adm)
    row.update(derived(adm))
    row['gain_per_unit'] = gain_per_unit(row['ratio'], row['admissions_per_100'])
    row.update(d0)
    return row


def summarize_rule(rule, datasets, compare_file, run_dir, baseline, d0, d0_cache):
    """Per-dataset rows and a token-weighted pooled row for one rule."""
    cmp = json.loads(compare_file.read_text())
    per_dataset, strict_all, adm_all = {}, {}, {}
    for name in datasets:
        if name not in cmp['per_dataset']:
            raise ValueError(f'{compare_file}: no dataset {name}')
        strict = strict_totals(dflash_records(baseline / f'{name}.json'))
        adm = admission_totals(dflash_records(run_dir / f'{name}.json'), f'{run_dir / name}.json')
        check_rounds(cmp['per_dataset'][name], strict, adm, f'{rule}/{name}')
        per_dataset[name] = make_row(cmp['per_dataset'][name], strict, adm, d0_cells(d0, d0_cache, rule, name))
        add_sums(strict_all, strict)
        add_sums(adm_all, adm)
    pooled = make_row(cmp['pooled'], strict_all, adm_all, d0_cells(d0, d0_cache, rule, 'all'))
    return dict(run_dir=shown(run_dir), compare_file=shown(compare_file), per_dataset=per_dataset, pooled=pooled)


def num(x, digits=3):
    return '' if x is None else f'{x:.{digits}f}'


def with_ci(x, lo_hi, digits=3):
    if x is None:
        return ''
    return f'{x:.{digits}f} [{lo_hi[0]:.{digits}f}, {lo_hi[1]:.{digits}f}]'


ROW_HEAD = ('Strict tok/round | Rule tok/round | Ratio [95% CI] | Rounds ratio [95% CI] | Length ratio [95% CI] | '
            'Adm/100 | Mean omega | KL-eq/token | Gain/unit | Committed | D0 ratio | D0 adm/100 |')
ROW_ALIGN = '---:|' * 12


def row_cells(r):
    return (f"{num(r['strict_tokens_per_round'])} | {num(r['rule_tokens_per_round'])} | {with_ci(r['ratio'], r['ci95'])} | "
            f"{with_ci(r['rounds_ratio'], r['rounds_ci95'])} | {with_ci(r['length_ratio'], r['length_ci95'])} | "
            f"{num(r['admissions_per_100'], 2)} | {num(r['mean_omega'], 2)} | {num(r['kl_eq_per_token'], 4)} | "
            f"{num(r['gain_per_unit'], 4)} | {r['committed_tokens']} | {num(r['d0_ratio'])} | {num(r['d0_admissions_per_100'], 2)} |")


def markdown(result):
    d0 = result['d0']
    lines = ['# vd-v1 online D0: fixed admission rules against the strict baseline', '',
             f'Generated {result["generated"]} by `scripts/vd_v1_online_table.py`.', '',
             f'Strict baseline: `{result["baseline_dir"]}`. Rules: ' +
             ', '.join(f'`{r}` (`{v["run_dir"]}`)' for r, v in result['rules'].items()) + '.', '',
             'Ratio = rule tokens per round / strict tokens per round, from the compare file (bootstrap over prompts; '
             'conversations stay whole). Rounds ratio = rule verifier rounds / strict rounds; lower is fewer rounds. '
             'Length ratio = rule output tokens / strict output tokens. Adm/100 = admissions per 100 committed tokens. '
             'Mean omega = verified draft tokens after an admitted mismatch, weighted by admissions. '
             'KL-eq/token = minimum-flip KL-equivalent per committed token, weighted by committed tokens. '
             'Gain/unit = (ratio - 1) / Adm/100; empty without admissions. Committed = tokens the rule committed. '
             'Pooled rows are token-weighted sums over all datasets, not means of per-dataset means.', '',
             f'D0 columns: one-step prediction for the same rule name from `{d0["path"]}` (cache `{d0["cache"]}`, '
             'group = dataset, pooled = `all`). The decoder diverges after the first admission, so D0 is the first-round effect only.']
    if not d0['found']:
        lines.append(f'D0 file not found; the D0 columns stay empty.')
    if d0['rules_missing']:
        lines.append('D0 prediction not available for: ' + ', '.join(f'`{r}`' for r in d0['rules_missing']) +
                     ' (no rule of that name in the D0 file); those cells stay empty.')
    if result['skipped']:
        lines += ['', 'Skipped (inputs not complete): ' + ', '.join(f'`{r}`: {why}' for r, why in result['skipped'].items()) + '.']
    for rule, v in result['rules'].items():
        lines += ['', f'## Rule `{rule}`', '', f'| Dataset | Prompts | {ROW_HEAD}', f'|---|---:|{ROW_ALIGN}']
        for name, r in v['per_dataset'].items():
            lines.append(f"| {name} | {r['prompts']} | {row_cells(r)}")
        lines.append(f"| **pooled** | {v['pooled']['prompts']} | {row_cells(v['pooled'])}")
    lines += ['', '## Pooled, all rules', '', f'| Rule | Prompts | {ROW_HEAD}', f'|---|---:|{ROW_ALIGN}']
    for rule, r in result['summary']['pooled'].items():
        lines.append(f"| {rule} | {r['prompts']} | {row_cells(r)}")
    rules = list(result['rules'])
    lines += ['', '## Rounds ratio by dataset (rule rounds / strict rounds, 95% CI; lower is fewer verifier rounds)', '',
              '| Dataset | ' + ' | '.join(rules) + ' |', '|---|' + '---:|' * len(rules)]
    for name, cells in result['summary']['rounds_ratio'].items():
        label = '**pooled**' if name == 'pooled' else name
        lines.append(f'| {label} | ' + ' | '.join(with_ci(cells[r]['rounds_ratio'], cells[r]['rounds_ci95']) for r in rules) + ' |')
    return '\n'.join(lines) + '\n'


def build(a):
    """Read every input and return the result dict that the JSON mirrors."""
    results_root = resolve(a.results_root, common.ROOT)
    baseline = resolve(a.baseline_dir, results_root)
    d0_path = resolve(a.d0_file, results_root) if a.d0_file else results_root / 'vd-v1' / 'd0-omega.json'
    d0 = json.loads(d0_path.read_text()) if d0_path.exists() else None
    d0_rules = set(d0['caches'].get(a.d0_cache, {}).get('rules', {})) if d0 else set()
    rules, skipped = {}, {}
    for rule in a.rules:
        compare_file = results_root / 'vd-v1' / f'compare-{rule}-vs-strict.json'
        run_dir = results_root / f'dflash-vd-v1-{rule}'
        absent = [p for p in [compare_file] + [run_dir / f'{n}.json' for n in a.datasets] if not p.exists()]
        if absent:
            if not a.allow_missing:
                raise FileNotFoundError(f'{rule}: missing {absent[0]}')
            skipped[rule] = f'missing {absent[0].name}'
            continue
        rules[rule] = summarize_rule(rule, a.datasets, compare_file, run_dir, baseline, d0, a.d0_cache)
    if not rules:
        raise FileNotFoundError('no rule has complete inputs')
    rounds = {name: {r: dict(rounds_ratio=v['per_dataset'][name]['rounds_ratio'], rounds_ci95=v['per_dataset'][name]['rounds_ci95'])
                     for r, v in rules.items()} for name in a.datasets}
    rounds['pooled'] = {r: dict(rounds_ratio=v['pooled']['rounds_ratio'], rounds_ci95=v['pooled']['rounds_ci95']) for r, v in rules.items()}
    return dict(generated=generated_stamp(), settings=vars(a), baseline_dir=shown(baseline),
                d0=dict(path=shown(d0_path), cache=a.d0_cache, found=d0 is not None,
                        rules_present=[r for r in rules if r in d0_rules], rules_missing=[r for r in rules if r not in d0_rules]),
                rules=rules, skipped=skipped,
                summary=dict(pooled={r: v['pooled'] for r, v in rules.items()}, rounds_ratio=rounds),
                note='Ratios and intervals come from the compare files; admission counts come from the run records. '
                     'Pooled numbers are token-weighted.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--results-root', default='results', help='relative paths are under the project root')
    p.add_argument('--output-dir', default='results/vd-v1')
    p.add_argument('--rules', nargs='+', default=list(RULES))
    p.add_argument('--baseline-dir', default='dflash-baseline-praj', help='strict run; relative paths are under --results-root')
    p.add_argument('--datasets', nargs='+', default=list(DATASETS))
    p.add_argument('--d0-file', default=None, help='default: <results-root>/vd-v1/d0-omega.json')
    p.add_argument('--d0-cache', default=D0_CACHE, help='cache entry of the D0 file that holds the benchmark prompts')
    p.add_argument('--allow-missing', action='store_true', help='skip a rule whose inputs are not complete yet')
    a = p.parse_args(argv)
    result = build(a)
    out_dir = resolve(a.output_dir, common.ROOT)
    common.write_json(out_dir / 'online-d0.json', result)
    (out_dir / 'online-d0.md').write_text(markdown(result))
    for rule, r in result['summary']['pooled'].items():
        print(f"{rule}: ratio {with_ci(r['ratio'], r['ci95'])}, rounds {r['rounds_ratio']:.3f}, adm/100 {r['admissions_per_100']:.2f}, "
              f"gain/unit {num(r['gain_per_unit'], 4) or '-'}, D0 ratio {num(r['d0_ratio']) or '-'}")
    print(f'wrote {out_dir / "online-d0.md"} and online-d0.json')
    return result


if __name__ == '__main__':
    main()
