"""Finetuned-target 3090 report (scripts/target_eval_3090_report.py) and the adapter merge check helpers
(scripts/adapter_merge_check.py): input check, length / acceptance split, accuracy, speed, report text (CPU only)."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import adapter_merge_check as AMC
import target_eval_3090_report as R
import vd_v1_correctness as C
import vd_v1_fullset_grade as G

N = 6
SIZES = {n: N for n in R.DATASETS}
SHA = 'ab' * 32
STOP = 151645
LABEL = R.LABEL


def rec(arm, name, i, rounds=4, tokens=20, ids=None, completed=True):
    ids = list(ids) if ids is not None else list(range(tokens - 1)) + [STOP]
    tokens = len(ids)
    acc = [tokens // rounds + (1 if k < tokens % rounds else 0) for k in range(rounds)]
    return dict(dataset=name, index=i, arm=arm, input_hash=f'h-{name}-{i}', output_ids=ids, output_tokens=tokens,
                completed=completed, acceptance_lengths=acc, rounds=rounds)


def base_manifest(**extra):
    m = dict(settings=dict(max_new_tokens=2048, block_size=16, temperature=0.0, enable_thinking=False,
                           stop_token_ids=[STOP], attention_implementation='sdpa', dtype='bfloat16', prompts='all'),
             models=dict(target='t', drafter='d'), vendor_revision='v', dataset_revisions=dict(gsm8k='r'))
    m.update(extra)
    return m


def write_fullsets(root, n=N, skip=(), label_manifest=None, records=None):
    """root/base/strict (2 shards) and root/run/<LABEL> (1 shard). records(arm, name, i) -> record."""
    root = Path(root)
    records = records or (lambda arm, name, i: rec(arm, name, i))
    (root / 'base').mkdir(parents=True, exist_ok=True)
    (root / 'base' / 'manifest.json').write_text(json.dumps(base_manifest()))
    for arm in (R.STRICT, LABEL):
        if arm in skip:
            continue
        top = root / ('base' if arm == R.STRICT else 'run') / arm
        top.mkdir(parents=True)
        shards = 2 if arm == R.STRICT else 1
        for name in R.DATASETS:
            for k in range(shards):
                lines = [json.dumps(records(arm, name, i)) for i in range(n) if i % shards == k]
                (top / f'{name}.shard{k}of{shards}.jsonl').write_text(''.join(x + '\n' for x in lines))
        if arm == LABEL:
            m = base_manifest(arm_labels={arm: 'strict'},
                              target_override=dict(kind='lora-adapter', sha256={'adapter_model.safetensors': SHA}))
            if label_manifest:
                label_manifest(m)
            (top / 'manifest.json').write_text(json.dumps(m))
    return root / 'run', root / 'base'


class CheckInputs(unittest.TestCase):
    def test_good_layout(self):
        with tempfile.TemporaryDirectory() as d:
            run, base = write_fullsets(d)
            self.assertEqual(R.check_inputs(run, base, LABEL, SHA, sizes=SIZES), [])

    def test_problems(self):
        def bad(m):
            m['target_override']['sha256'] = {'adapter_model.safetensors': 'cd' * 32}
            m['drafter_override'] = dict(sha256={'model.safetensors': 'x'})
            m['settings']['max_new_tokens'] = 512
            m['arm_labels'] = {LABEL: 'delta-4-k1-m2-ledger'}
        with tempfile.TemporaryDirectory() as d:
            run, base = write_fullsets(d, label_manifest=bad)
            (Path(base) / 'strict' / 'mbpp.shard1of2.jsonl').unlink()
            text = '\n'.join(R.check_inputs(run, base, LABEL, SHA, sizes=SIZES))
            self.assertIn('adapter sha256', text)
            self.assertIn('drafter override', text)
            self.assertIn('settings.max_new_tokens: 512 vs 2048', text)
            self.assertIn("arm_labels[d5g8k0-strict] is 'delta-4-k1-m2-ledger'", text)
            self.assertIn(f'strict/mbpp: {N // 2} of {N} prompts', text)
            self.assertNotIn('strict/mbpp', '\n'.join(R.check_inputs(run, base, LABEL, None, True, sizes=SIZES)))

    def test_missing_arm(self):
        with tempfile.TemporaryDirectory() as d:
            run, base = write_fullsets(d, skip=(LABEL,))
            Path(run).mkdir()
            text = '\n'.join(R.check_inputs(run, base, LABEL, SHA, sizes=SIZES))
            self.assertIn('manifest.json does not exist', text)
            self.assertIn(f'missing: {LABEL}/ (no directory)', text)


class Efficiency(unittest.TestCase):
    def recs(self, f):
        return {n: {i: f(n, i) for i in range(N)} for n in R.DATASETS}

    def test_split_of_rounds_is_exact(self):
        """Label: same length, 3 rounds instead of 4 -> tokens/round x4/3, rounds x0.75, length x1."""
        strict = self.recs(lambda n, i: rec('strict', n, i, rounds=4))
        label = self.recs(lambda n, i: rec(LABEL, n, i, rounds=3))
        out = R.efficiency(strict, label)
        p = out['all']['pooled']
        self.assertEqual(p['n'], 4 * N)
        self.assertAlmostEqual(p['rounds_ratio'], 0.75)
        self.assertAlmostEqual(p['tokens_per_round_ratio'], 4 / 3)
        self.assertAlmostEqual(p['length_ratio'], 1.0)
        self.assertAlmostEqual(p['committed_ratio'] * p['acceptance_factor'], p['rounds_ratio'])
        self.assertEqual(out['identical_outputs']['pooled']['n'], 4 * N)

    def test_shorter_answers_are_not_acceptance(self):
        """Label: half the length, same tokens per round -> rounds x0.5 from length only (acceptance x1)."""
        strict = self.recs(lambda n, i: rec('strict', n, i, rounds=4, tokens=20))
        label = self.recs(lambda n, i: rec(LABEL, n, i, rounds=2, tokens=10))
        p = R.efficiency(strict, label)['all']['pooled']
        self.assertAlmostEqual(p['rounds_ratio'], 0.5)
        self.assertAlmostEqual(p['tokens_per_round_ratio'], 1.0)
        self.assertAlmostEqual(p['committed_ratio'], 0.5)
        self.assertAlmostEqual(p['acceptance_factor'], 1.0)
        self.assertAlmostEqual(p['length_ratio'], 0.5)

    def test_subsets(self):
        # index 0: identical output; index 1: cap hit in the label; index 2: 30 % longer; others: other text, same length
        def label_rec(n, i):
            if i == 0:
                return rec(LABEL, n, i, rounds=3)
            if i == 1:
                return rec(LABEL, n, i, tokens=40, completed=False)
            if i == 2:
                return rec(LABEL, n, i, ids=[5] * 25 + [STOP])
            return rec(LABEL, n, i, ids=[7] * 19 + [STOP])
        strict = self.recs(lambda n, i: rec('strict', n, i))
        label = self.recs(label_rec)
        out = R.efficiency(strict, label)
        self.assertEqual(out['all']['pooled']['n'], 4 * N)
        self.assertEqual(out['both_completed']['pooled']['n'], 4 * (N - 1))
        self.assertEqual(out['similar_length']['pooled']['n'], 4 * (N - 2))
        self.assertEqual(out['identical_outputs']['pooled']['n'], 4)
        self.assertAlmostEqual(out['identical_outputs']['pooled']['tokens_per_round_ratio'], 4 / 3)
        ident = R.identical(strict, label)
        self.assertEqual(ident['pooled'], dict(paired=4 * N, identical=4))
        ln = R.lengths(label)
        self.assertEqual(ln['pooled']['cap_hits'], 4)
        self.assertEqual(ln['gsm8k']['prompts'], N)

    def test_hash_difference_is_not_paired(self):
        strict = self.recs(lambda n, i: rec('strict', n, i))
        label = self.recs(lambda n, i: rec(LABEL, n, i))
        label['gsm8k'][0]['input_hash'] = 'other'
        self.assertEqual(R.efficiency(strict, label)['all']['pooled']['n'], 4 * N - 1)


class Accuracy(unittest.TestCase):
    def test_accuracy_part_from_grader_report(self):
        """Grade a tiny layout with the real vd_v1_fullset_grade.evaluate and fake graders."""
        ids = {(LABEL, 'gsm8k', 1): [7, STOP], (LABEL, 'gsm8k', 3): [7, STOP], ('strict', 'math500', 0): [7, STOP]}
        with tempfile.TemporaryDirectory() as d:
            run, base = write_fullsets(d, records=lambda arm, n, i: rec(arm, n, i, ids=ids.get((arm, n, i))))
            loaded, missing = G.load_two_dirs(run, base, [R.STRICT, LABEL], [R.STRICT], list(R.DATASETS),
                                              allow_partial=True, set_sizes=SIZES)
            self.assertEqual(missing, [])
            rows = {n: [dict(task_id=f'{n}/{i}') for i in range(N)] for n in R.DATASETS}
            graders = {n: (lambda row, text: dict(passed=text != '7', status='ok')) for n in R.DATASETS}
            report, _ = G.evaluate(loaded, R.STRICT, [LABEL], list(R.DATASETS),
                                   lambda x: ' '.join(str(t) for t in C.cut_at_stop(x)[0]), graders, rows)
            out = R.accuracy_part(json.loads(json.dumps(report)))
        self.assertEqual(out['accuracy']['strict']['pooled']['passed'], 4 * N - 1)
        self.assertEqual(out['accuracy'][LABEL]['gsm8k']['passed'], N - 2)
        p = out['vs_strict']['pooled']
        self.assertAlmostEqual(p['diff_points'], 100 * (-2 + 1) / (4 * N))
        self.assertEqual((p['arm_only'], p['reference_only']), (1, 2))
        self.assertEqual(out['coverage'], {'strict': 4 * N, LABEL: 4 * N})
        self.assertAlmostEqual(p['arm_accuracy'], (4 * N - 2) / (4 * N))
        self.assertAlmostEqual(p['reference_accuracy'], (4 * N - 1) / (4 * N))

    def test_ist_only(self):
        self.assertEqual(R.ist_only('2026-11-19 20:33 UTC / 2026-11-20 02:03 IST'), '2026-11-20 02:03 IST')
        self.assertEqual(R.ist_only('2026-11-20 02:03 IST'), '2026-11-20 02:03 IST')

    def test_needs_the_label(self):
        with self.assertRaises(R.InputError):
            R.accuracy_part(dict(strict='strict', accuracy={'strict': {}}, main={}))


# ---------------------------------------------------------------- speed

SPEED_ARMS = ['strict', 'hook-strict', LABEL]
FACTOR = {'strict': 1.0, 'hook-strict': 1.0, LABEL: 1.2, 'ar': 0.25, 'delta-4': 1.1, 'd5-delta4': 1.3, 'd5-strict': 1.05}
ROUND_TOKENS = {'strict': 5, 'hook-strict': 5, LABEL: 6, 'ar': 1, 'delta-4': 6, 'd5-delta4': 8, 'd5-strict': 5}
LENGTH = {'d5-delta4': 1.5}  # output length factor (1 for the other arms)


def write_speed(d, passes=2, bad_call=None, hook_differs=False, arms=None, ar=True):
    """A tiny speed run: 2 sets x 3 prompts, 1 turn; time = tokens / 100 / factor; ar in pass 0 only (ar=False:
    no ar arm, as with ov_b2_speed.py --ar-passes 0)."""
    arms = SPEED_ARMS if arms is None else arms
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    calls, records, t = [], [], 1000.0
    for p in range(passes):
        for s in ('gsm8k', 'mbpp'):
            for i in range(3):
                for arm in arms + (['ar'] if p == 0 and ar else []):
                    c = {'pass': p, 'set': s, 'index': i, 'turn': 1, 'arm': arm}
                    calls.append(c)
                    tokens = int((120 + 30 * i) * LENGTH.get(arm, 1))
                    sec = tokens / 100 / FACTOR[arm]
                    n_rounds = tokens // ROUND_TOKENS[arm]
                    ids = [1, 2, 4] if hook_differs and arm == 'hook-strict' and i == 0 else [1, 2, 3]
                    records.append(dict(c, output_tokens=tokens, wall_seconds=sec, rounds=n_rounds,
                                        acceptance_lengths=[ROUND_TOKENS[arm]] * n_rounds, tpot_seconds=sec / tokens,
                                        ttft_seconds=0.01, output_ids=ids, input_hash=f'{s}-{i}', t_start_unix=t,
                                        t_end_unix=t + sec, contaminated=False, contamination=[]))
                    t += sec + 0.5
    events = [dict(kind='start', t=999.0, exclusive=True)]
    if bad_call is not None:
        r = next(x for x in records if (x['arm'], x['pass'], x['set'], x['index']) == bad_call)
        mid = (r['t_start_unix'] + r['t_end_unix']) / 2
        events += [dict(kind='sample', t=mid - 0.01, ok=True), dict(kind='sample', t=mid, ok=True, bad=['foreign']),
                   dict(kind='sample', t=mid + 0.01, ok=True)]
    (d / 'manifest.json').write_text(json.dumps(dict(
        settings=dict(arms=(['ar'] if ar else []) + arms, passes=passes, ar_passes=1 if ar else 0, limit=None,
                      b2_spec=[dict(name=LABEL, target_adapter_identity=dict(sha256={'adapter_model.safetensors': SHA}))]),
        gpu='TEST GPU', host='test', watcher=dict(seconds=1.0))))
    (d / 'schedule.json').write_text(json.dumps(dict(calls=calls)))
    (d / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    (d / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    return d


class Speed(unittest.TestCase):
    def test_ratios(self):
        with tempfile.TemporaryDirectory() as d:
            out = R.speed_part(write_speed(Path(d) / 'speed'), LABEL, resamples=200)
        self.assertEqual(out['status'], 'FINAL', out['status_reasons'])
        p = out['pairs'][f'{LABEL} / hook-strict']
        self.assertAlmostEqual(p['throughput']['ratio'], 1.2)
        self.assertAlmostEqual(p['wall_time']['ratio'], 1 / 1.2)
        self.assertAlmostEqual(p['length']['ratio'], 1.0)
        self.assertAlmostEqual(p['tokens_per_round']['ratio'], 6 / 5)
        self.assertAlmostEqual(out['pairs'][f'{LABEL} / ar']['throughput']['ratio'], 1.2 / 0.25)
        self.assertNotIn('tokens_per_round', out['pairs'][f'{LABEL} / ar'])
        self.assertEqual(out['hook_strict_identity']['equal'], out['hook_strict_identity']['compared'])
        self.assertEqual(out['clean_prompts'], 6)
        self.assertEqual(out['adapter_identity'], [dict(sha256={'adapter_model.safetensors': SHA})])
        self.assertTrue(out['start'].endswith('IST'))

    def test_contamination_and_identity_make_it_provisional(self):
        with tempfile.TemporaryDirectory() as d:
            out = R.speed_part(write_speed(Path(d) / 'speed', bad_call=(LABEL, 1, 'mbpp', 2), hook_differs=True),
                               LABEL, resamples=200)
        self.assertEqual(out['status'], 'PROVISIONAL')
        self.assertEqual(out['clean_prompts'], 5)
        self.assertEqual(out['contaminated_prompts'], 1)
        self.assertIn('throughput_all_prompts', out['pairs'][f'{LABEL} / strict'])
        self.assertTrue(any('hook-strict differs' in r for r in out['status_reasons']))

    def test_label_must_be_in_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(R.InputError):
                R.speed_part(write_speed(Path(d) / 'speed'), 'other-arm', resamples=50)


class ReportEndToEnd(unittest.TestCase):
    def test_build_render_summary(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run, base = write_fullsets(d, records=lambda arm, n, i: rec(arm, n, i, rounds=3 if arm == LABEL else 4))
            write_speed(d / 'speed')
            smoke = d / 'smoke' / 'base-strict'
            smoke.mkdir(parents=True)
            for n in R.DATASETS:
                lines = [json.dumps(rec('base-strict', n, i)) for i in range(2)]
                (smoke / f'{n}.shard0of1.jsonl').write_text(''.join(x + '\n' for x in lines))
            (d / 'check.json').write_text(json.dumps(dict(ok=True, time='2026-11-20 01:54:56 IST', lora_modules=14,
                                                          lora_parameters=7340032, layers_changed=[34, 35],
                                                          weights_changed=14, weights_compared=398, min_cosine=0.9995,
                                                          mean_relative_change=0.1, adapter_sha256=SHA, modules={})))
            a = R.main(['report', '--fullset-dir', str(run), '--base-fullset-dir', str(base), '--grades-json', '-',
                        '--speed-dir', str(d / 'speed'), '--adapter-check', str(d / 'check.json'),
                        '--smoke-dir', str(d / 'smoke'), '--earlier', str(d / 'none.json'), '--md', str(d / 'r.md'),
                        '--json', str(d / 'r.json'), '--summary', str(d / 's.json'), '--resamples', '100'])
            self.assertEqual(a, 0)
            md = (d / 'r.md').read_text()
            s = json.loads((d / 's.json').read_text())
        self.assertIn('Tokens per round x1.333', md)
        self.assertIn('The full sets are not complete', md)  # 6 prompts per set, not 2240
        self.assertIn('8 outputs are identical to the 28 Oct outputs', md)
        self.assertNotIn('UTC', md)
        self.assertAlmostEqual(s['fullset_efficiency']['all']['rounds_ratio'], 0.75)
        self.assertEqual(s['smoke_identity'], dict(available=True, compared=8, equal=8))
        self.assertAlmostEqual(s['speed']['pairs'][f'{LABEL} / hook-strict']['throughput'], 1.2)
        self.assertTrue(s['adapter_check_ok'])


# ---------------------------------------------------------------- other rule and base arm (relaxed evaluation)

DELTA = 'delta-4-k1-m2-ledger'
RLABEL = 'd5-delta4'
LSTRICT = 'd5-strict'
FAILS = {(RLABEL, 'gsm8k', 1), (RLABEL, 'math500', 2), (LSTRICT, 'gsm8k', 0)}  # outputs that the fake grader fails


def rec_adm(arm, name, i, rounds=4, tokens=20, admissions=0, ids=None):
    r = rec(arm, name, i, rounds=rounds, tokens=tokens, ids=ids)
    r['admission'] = dict(rounds=r['rounds'], committed_tokens=sum(r['acceptance_lengths']), admissions=admissions)
    return r


def relaxed_record(arm, name, i):
    ids = [7, STOP] if (arm, name, i) in FAILS else None
    rounds, adm = {R.STRICT: (4, 0), DELTA: (3, 1), LSTRICT: (4, 0), RLABEL: (2, 2)}[arm]
    return rec_adm(arm, name, i, rounds=rounds, admissions=adm, ids=ids)


def write_arm(top, arm, records, shards=1, manifest=None):
    d = Path(top) / arm
    d.mkdir(parents=True)
    for name in R.DATASETS:
        for k in range(shards):
            lines = [json.dumps(records(arm, name, i)) for i in range(N) if i % shards == k]
            (d / f'{name}.shard{k}of{shards}.jsonl').write_text(''.join(x + '\n' for x in lines))
    if manifest is not None:
        (d / 'manifest.json').write_text(json.dumps(manifest))


def write_relaxed(root, label_rule=DELTA, records=relaxed_record):
    """root/base: strict (2 shards) and delta-4 (1 shard); root/run/d5-delta4; root/extra/d5-strict."""
    root = Path(root)
    (root / 'base').mkdir(parents=True)
    bm = base_manifest()
    bm['settings']['arms'] = [R.STRICT, DELTA]
    (root / 'base' / 'manifest.json').write_text(json.dumps(bm))
    write_arm(root / 'base', R.STRICT, records, shards=2)
    write_arm(root / 'base', DELTA, records)
    lora = dict(kind='lora-adapter', sha256={'adapter_model.safetensors': SHA})
    write_arm(root / 'run', RLABEL, records, manifest=base_manifest(arm_labels={RLABEL: label_rule}, target_override=lora))
    write_arm(root / 'extra', LSTRICT, records, manifest=base_manifest(arm_labels={LSTRICT: 'strict'}, target_override=lora))
    return root / 'run', root / 'base', root / 'extra'


def write_grades(root, run, base, extra):
    """Grade the four arms with the real vd_v1_fullset_grade.evaluate and a fake grader; write the grader report and
    the per-record grade files as the grader does. Return the report path."""
    loaded, _ = G.load_two_dirs(run, base, [R.STRICT, DELTA, RLABEL], [R.STRICT, DELTA], list(R.DATASETS),
                                allow_partial=True, set_sizes=SIZES)
    more, _ = G.load_arms(extra, [LSTRICT], list(R.DATASETS), allow_partial=True, set_sizes=SIZES)
    loaded = {a: ({**loaded, **more})[a] for a in (R.STRICT, DELTA, LSTRICT, RLABEL)}
    rows = {n: [dict(task_id=f'{n}/{i}') for i in range(N)] for n in R.DATASETS}
    graders = {n: (lambda row, text: dict(passed=text != '7', status='ok')) for n in R.DATASETS}
    report, graded = G.evaluate(loaded, R.STRICT, [DELTA, LSTRICT, RLABEL], list(R.DATASETS),
                                lambda x: ' '.join(str(t) for t in C.cut_at_stop(x)[0]), graders, rows)
    out = Path(root) / 'grades'
    (out / 'g').mkdir(parents=True)
    for arm, sets in graded.items():
        recs = [r for n in R.DATASETS for r in sets[n].values()]
        (out / 'g' / f'grades-{arm}.json').write_text(json.dumps(dict(arm=arm, records=recs)))
    (out / 'g.json').write_text(json.dumps(report))
    return out / 'g.json'


class OtherRule(unittest.TestCase):
    def test_check_with_rule_base_arm_and_extra_arm(self):
        with tempfile.TemporaryDirectory() as d:
            run, base, extra = write_relaxed(d)
            good = R.check_inputs(run, base, RLABEL, SHA, sizes=SIZES, rule=DELTA, base_arm=DELTA,
                                  extra={LSTRICT: extra})
            self.assertEqual(good, [])
            text = '\n'.join(R.check_inputs(run, base, RLABEL, SHA, sizes=SIZES))  # default rule: strict
            self.assertIn(f"arm_labels[{RLABEL}] is '{DELTA}', not 'strict'", text)
            text = '\n'.join(R.check_inputs(run, base, RLABEL, SHA, sizes=SIZES, rule=DELTA, base_arm='delta-9'))
            self.assertIn("the base arm 'delta-9' is not in settings.arms", text)
            # A run in progress: a set without a file is a problem, but not with allow_incomplete.
            (Path(run) / RLABEL / 'mbpp.shard0of1.jsonl').unlink()
            text = '\n'.join(R.check_inputs(run, base, RLABEL, SHA, sizes=SIZES, rule=DELTA, base_arm=DELTA))
            self.assertIn(f'missing: {RLABEL}/mbpp.shard*of*.jsonl', text)
            self.assertEqual(R.check_inputs(run, base, RLABEL, SHA, True, sizes=SIZES, rule=DELTA, base_arm=DELTA), [])

    def test_check_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            run, base, extra = write_relaxed(d)
            argv = ['check', '--fullset-dir', str(run), '--base-fullset-dir', str(base), '--label', RLABEL,
                    '--adapter', '', '--allow-incomplete', '--extra-arm', f'{LSTRICT}={extra}']
            self.assertEqual(R.main(argv + ['--rule', DELTA, '--base-arm', DELTA]), 0)
            self.assertEqual(R.main(argv), 1)  # the label maps to delta-4, not to strict

    def test_load_order_and_names(self):
        with tempfile.TemporaryDirectory() as d:
            run, base, extra = write_relaxed(d)
            loaded, missing = R.load_fullsets(run, base, RLABEL, SIZES, base_arm=DELTA, extra={LSTRICT: extra})
            self.assertEqual(list(loaded), [R.STRICT, DELTA, LSTRICT, RLABEL])
            self.assertEqual(missing, [])
            with self.assertRaises(ValueError):
                R.load_fullsets(run, base, RLABEL, SIZES, base_arm=DELTA, extra={DELTA: extra})

    def test_admission_share(self):
        recs = lambda arm, adm, tok: {n: {i: rec_adm(arm, n, i, tokens=tok, admissions=adm) for i in range(N)}
                                      for n in R.DATASETS}
        label, base, strict = recs(RLABEL, 3, 20), recs(DELTA, 2, 20), recs(R.STRICT, 0, 20)
        share = R.admission_share(label)
        self.assertAlmostEqual(share['pooled']['share'], 3 / 20)
        self.assertEqual(share['gsm8k']['admissions'], 3 * N)
        c = R.admission_compare(label, base, resamples=200)
        self.assertEqual(c['n'], 4 * N)
        self.assertAlmostEqual(c['ratio'], 1.5)
        self.assertAlmostEqual(c['ci'][0], 1.5)
        self.assertAlmostEqual(c['ci'][1], 1.5)
        none = R.admission_compare(label, strict, resamples=50)
        self.assertIsNone(none['ratio'])
        self.assertEqual(none['share_y'], 0)

    def test_accuracy_against_base_and_comparisons(self):
        with tempfile.TemporaryDirectory() as d:
            run, base, extra = write_relaxed(d)
            path = write_grades(d, run, base, extra)
            grades = json.loads(path.read_text())
            out = R.accuracy_part(grades, RLABEL, DELTA, [(RLABEL, LSTRICT), (RLABEL, R.STRICT), (RLABEL, 'none')],
                                  R.grades_dir(path))
        self.assertNotIn('vs_strict', out)
        self.assertEqual(list(out['accuracy']), [R.STRICT, DELTA, LSTRICT, RLABEL])
        p = out['vs_base']['pooled']
        self.assertAlmostEqual(p['diff_points'], 100 * -2 / (4 * N))
        self.assertEqual((p['arm_only'], p['reference_only']), (0, 2))
        q = out['comparisons'][f'{RLABEL} / {LSTRICT}']['all']['pooled']  # from the per-record grade files
        self.assertAlmostEqual(q['diff_points'], 100 * -1 / (4 * N))
        self.assertEqual((q['arm_only'], q['reference_only']), (1, 2))
        main = out['comparisons'][f'{RLABEL} / strict']['all']['pooled']  # from the grader report (main)
        self.assertEqual(main, R.paired_cell(grades['main'][RLABEL]['all']['pooled']))
        self.assertFalse(out['comparisons'][f'{RLABEL} / none']['available'])

    def test_speed_without_ar_and_with_pairs(self):
        arms = ['strict', 'hook-strict', 'delta-4', 'd5-delta4']
        pairs = [('d5-delta4', 'delta-4'), ('d5-delta4', 'strict'), (LABEL, 'strict'), ('d5-delta4', 'ar')]
        with tempfile.TemporaryDirectory() as d:
            out = R.speed_part(write_speed(Path(d) / 'speed', arms=arms, ar=False), 'd5-delta4', resamples=200,
                               pairs=pairs)
        self.assertEqual(out['status'], 'FINAL', out['status_reasons'])
        self.assertEqual(out['ar_passes'], 0)
        self.assertEqual(list(out['pairs']), [f'{a} / {b}' for a, b in pairs])
        p = out['pairs']['d5-delta4 / delta-4']
        self.assertAlmostEqual(p['throughput']['ratio'], 1.3 / 1.1)
        self.assertAlmostEqual(p['wall_time']['ratio'], 1.5 * 1.1 / 1.3)  # 1.5 x longer answers, 1.3 / 1.1 faster
        self.assertAlmostEqual(p['length']['ratio'], 1.5)
        self.assertAlmostEqual(p['tokens_per_round']['ratio'], 8 / 6)
        self.assertEqual(set(p['wall_time']['per_set']), {'gsm8k', 'mbpp'})
        self.assertFalse(out['pairs'][f'{LABEL} / strict']['available'])
        self.assertEqual(out['pairs']['d5-delta4 / ar']['reason'], 'arm not in this run')
        self.assertNotIn('ar', out['arm_tables'])

    def test_options(self):
        import argparse
        o = R.options_of(argparse.Namespace())
        self.assertFalse(R.is_extended(o))
        o = R.options_of(argparse.Namespace(compare=['a/b:the meaning', 'a/a', 'a/b'], speed_pairs=['x/y', 'x/y']))
        self.assertTrue(R.is_extended(o))
        self.assertEqual(o['compare'], [('a', 'b')])
        self.assertEqual(o['compare_text'], {'a / b': 'the meaning'})
        self.assertEqual(o['speed_pairs'], [('x', 'y')])
        for bad in (['ab'], ['/b'], ['a/']):
            with self.assertRaises(ValueError):
                R.parse_pairs(bad, '/')

    def test_report_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run, base, extra = write_relaxed(d)
            grades = write_grades(d, run, base, extra)
            write_speed(d / 'speed', arms=['strict', 'hook-strict', 'delta-4', 'd5-strict', 'd5-delta4'], ar=False)
            smoke = d / 'smoke'
            write_arm(smoke, 'base-delta4', lambda arm, n, i: relaxed_record(DELTA, n, i) | dict(arm=arm))
            argv = ['report', '--fullset-dir', str(run), '--base-fullset-dir', str(base), '--grades-json', str(grades),
                    '--speed-dir', str(d / 'speed'), '--adapter-check', str(d / 'none.json'), '--smoke-dir', str(smoke),
                    '--smoke-arm', 'base-delta4', '--earlier', str(d / 'none.json'), '--label', RLABEL,
                    '--rule', DELTA, '--base-arm', DELTA, '--extra-arm', f'{LSTRICT}={extra}',
                    '--compare', f'{RLABEL}/strict:the full stack against the lossless baseline',
                    '--compare', f'{RLABEL}/{LSTRICT}', '--compare', f'{DELTA}/strict',
                    '--speed-pairs', 'd5-delta4/delta-4', 'd5-delta4/strict', 'd5-strict/strict', 'hook-strict/strict',
                    '--speed-alias', f'delta-4={DELTA}', '--question', 'Does the finetuned target help?',
                    '--md', str(d / 'r.md'), '--json', str(d / 'r.json'), '--summary', str(d / 's.json'),
                    '--resamples', '100']
            self.assertEqual(R.main(argv), 0)
            md = (d / 'r.md').read_text()
            rj = json.loads((d / 'r.json').read_text())
            s = json.loads((d / 's.json').read_text())
        self.assertNotIn('UTC', md)
        self.assertIn('Question: Does the finetuned target help?', md)
        self.assertTrue(md.split('## Headline\n\n')[1].startswith('- **Accuracy -8.33 points**'))  # number first
        self.assertIn(f'**{RLABEL} / strict** (the full stack against the lossless baseline): accuracy', md)
        # Length-matched prompts: 3 rounds (delta-4) -> 2 rounds (label) for the same 20 tokens.
        self.assertIn('length within 10 %, 22 prompts): tokens per round x1.500 [1.500, 1.500], rounds x0.667', md)
        for part in ('## 1b. Other comparisons', '## 1c. Drafter-only tokens', f'Pass only {RLABEL}',
                     'This run has no ar arm', 'Wall time ratio per set', 'Output length ratio per set',
                     f'{4 * N} outputs are identical', f'the {DELTA} arm is the 28 Oct'):
            self.assertIn(part, md)
        self.assertNotIn(' / ar |', md)
        self.assertTrue(rj['extended'])
        self.assertEqual(s['base_arm'], DELTA)
        self.assertEqual(s['accuracy_change_points_vs'], DELTA)
        self.assertAlmostEqual(s['accuracy_change_points']['pooled']['diff'], 100 * -2 / (4 * N))
        self.assertAlmostEqual(s['comparisons'][f'{RLABEL} / {LSTRICT}']['accuracy']['pooled']['diff'], 100 * -1 / (4 * N))
        self.assertAlmostEqual(s['comparisons'][f'{DELTA} / strict']['rounds'], 0.75)
        self.assertGreater(s['drafter_only_share'][RLABEL], s['drafter_only_share'][DELTA])
        self.assertIn(f'{RLABEL} / {DELTA}', s['drafter_only_share_ratio'])
        self.assertAlmostEqual(s['speed']['pairs']['d5-delta4 / delta-4']['length'], 1.5)
        self.assertIn('per_set', s['speed']['pairs']['d5-delta4 / delta-4'])
        self.assertEqual(s['smoke_identity'], dict(available=True, compared=4 * N, equal=4 * N))



# ---------------------------------------------------------------- full finetune checkpoint target (no adapter)

F1D, F1S = 'f1-delta4', 'f1-strict'
AS_D5 = {F1D: RLABEL, F1S: LSTRICT, R.STRICT: R.STRICT, DELTA: DELTA}  # F1 arms behave as the d5 arms of OtherRule
FACTOR.update({F1D: 1.3, F1S: 1.05})
ROUND_TOKENS.update({F1D: 8, F1S: 5})
LENGTH.update({F1D: 1.5})


def f1_record(arm, name, i):
    return relaxed_record(AS_D5[arm], name, i) | dict(arm=arm)


def write_ckpt(root):
    """A fake full checkpoint: config.json and two weight shards."""
    d = Path(root) / 'F1-ckpt'
    d.mkdir(parents=True)
    (d / 'config.json').write_text('{}')
    (d / 'model-00001-of-00002.safetensors').write_bytes(b'one' * 100)
    (d / 'model-00002-of-00002.safetensors').write_bytes(b'two' * 100)
    return d


def write_f1(root, override=None):
    """root/base: strict (2 shards) and delta-4; root/run: f1-strict and f1-delta4 (one process, one manifest per
    label folder, as vd_v1_fullset.py --arm-labels writes them); root/F1-ckpt. Return run, base, ckpt."""
    root = Path(root)
    ckpt = write_ckpt(root)
    (root / 'base').mkdir(parents=True)
    bm = base_manifest()
    bm['settings']['arms'] = [R.STRICT, DELTA]
    (root / 'base' / 'manifest.json').write_text(json.dumps(bm))
    write_arm(root / 'base', R.STRICT, f1_record, shards=2)
    write_arm(root / 'base', DELTA, f1_record)
    t = override or dict(kind='full-checkpoint', **R.checkpoint_identity(ckpt))
    m = base_manifest(arm_labels={F1S: 'strict', F1D: DELTA}, target_override=t)
    write_arm(root / 'run', F1S, f1_record, manifest=m)
    write_arm(root / 'run', F1D, f1_record, manifest=m)
    return root / 'run', root / 'base', ckpt


def grade_f1(root, run, base):
    loaded, _ = G.load_two_dirs(run, base, [R.STRICT, DELTA, F1S, F1D], [R.STRICT, DELTA], list(R.DATASETS),
                                allow_partial=True, set_sizes=SIZES)
    rows = {n: [dict(task_id=f'{n}/{i}') for i in range(N)] for n in R.DATASETS}
    graders = {n: (lambda row, text: dict(passed=text != '7', status='ok')) for n in R.DATASETS}
    report, graded = G.evaluate(loaded, R.STRICT, [DELTA, F1S, F1D], list(R.DATASETS),
                                lambda x: ' '.join(str(t) for t in C.cut_at_stop(x)[0]), graders, rows)
    out = Path(root) / 'grades'
    (out / 'g').mkdir(parents=True)
    for arm, sets in graded.items():
        recs = [r for n in R.DATASETS for r in sets[n].values()]
        (out / 'g' / f'grades-{arm}.json').write_text(json.dumps(dict(arm=arm, records=recs)))
    (out / 'g.json').write_text(json.dumps(report))
    return out / 'g.json'


def write_f1_speed(d, ckpt, sha=None):
    """Speed run with the F1 arms; the spec records target_checkpoint_identity as ov_b2_speed.py does."""
    d = write_speed(d, arms=['strict', 'hook-strict', 'delta-4', F1S, F1D], ar=False)
    m = json.loads((d / 'manifest.json').read_text())
    ident = R.checkpoint_identity(ckpt)
    if sha:
        ident['sha256'] = dict(ident['sha256'], **{'model-00002-of-00002.safetensors': sha})
    m['settings']['b2_spec'] = [dict(name=a, target_checkpoint=str(ckpt), target_checkpoint_identity=ident)
                                for a in (F1S, F1D)]
    (d / 'manifest.json').write_text(json.dumps(m))
    return d


class FullCheckpoint(unittest.TestCase):
    def test_identity_is_that_of_dir_identity(self):
        with tempfile.TemporaryDirectory() as d:
            ckpt = write_ckpt(d)
            ident = R.checkpoint_identity(ckpt)
            self.assertEqual(ident['path'], str(ckpt.resolve()))
            self.assertEqual(sorted(ident['sha256']), ['model-00001-of-00002.safetensors',
                                                       'model-00002-of-00002.safetensors'])
            self.assertEqual(ident['sha256']['model-00001-of-00002.safetensors'],
                             R.sha256(ckpt / 'model-00001-of-00002.safetensors'))
            with self.assertRaises(R.InputError):
                R.checkpoint_identity(Path(d) / 'base')  # no weight file

    def test_check_good_and_problems(self):
        with tempfile.TemporaryDirectory() as d:
            run, base, ckpt = write_f1(d)
            target = R.checkpoint_identity(ckpt)
            kw = dict(sizes=SIZES, rule=DELTA, base_arm=DELTA, extra={F1S: run}, target=target)
            self.assertEqual(R.check_inputs(run, base, F1D, **kw), [])
            self.assertEqual(R.check_inputs(run, base, F1D, extra_rules={F1S: 'strict'}, **kw), [])
            text = '\n'.join(R.check_inputs(run, base, F1D, extra_rules={F1S: DELTA, 'other': 'strict'}, **kw))
            self.assertIn(f"arm_labels[{F1S}] is 'strict', not '{DELTA}'", text)
            self.assertIn('--extra-rule other: other is not an extra arm', text)
            # A changed weight file: the sha256 of the checkpoint no longer matches both manifests.
            (ckpt / 'model-00002-of-00002.safetensors').write_bytes(b'changed')
            text = '\n'.join(R.check_inputs(run, base, F1D, **dict(kw, target=R.checkpoint_identity(ckpt))))
            self.assertEqual(text.count('target checkpoint sha256 differs in model-00002-of-00002.safetensors'), 2)
            # The default (LoRA) check does not accept a full checkpoint.
            text = '\n'.join(R.check_inputs(run, base, F1D, SHA, sizes=SIZES, rule=DELTA, base_arm=DELTA))
            self.assertIn("target_override kind is 'full-checkpoint', not a LoRA adapter", text)

    def test_check_lora_manifest_and_other_path(self):
        with tempfile.TemporaryDirectory() as d:
            run, base, ckpt = write_f1(d, override=dict(kind='lora-adapter', path='/x', sha256={}))
            text = '\n'.join(R.check_inputs(run, base, F1D, sizes=SIZES, rule=DELTA, base_arm=DELTA, extra={F1S: run},
                                            target=R.checkpoint_identity(ckpt)))
            self.assertIn("target_override kind is 'lora-adapter', not a full finetune checkpoint", text)
            self.assertIn("target checkpoint path is '/x'", text)
            self.assertEqual(text.count('target checkpoint sha256 differs'), 2)  # label and the extra arm

    def test_check_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            run, base, ckpt = write_f1(d)
            argv = ['check', '--fullset-dir', str(run), '--base-fullset-dir', str(base), '--label', F1D,
                    '--rule', DELTA, '--base-arm', DELTA, '--extra-arm', f'{F1S}={run}', '--extra-rule', f'{F1S}=strict',
                    '--adapter', str(Path(d) / 'no-adapter'), '--allow-incomplete']
            self.assertEqual(R.main(argv + ['--target-checkpoint', str(ckpt)]), 0)  # --adapter is not used
            self.assertEqual(R.main(argv + ['--target-checkpoint', str(Path(d) / 'base')]), 1)  # no weight file
            (ckpt / 'model-00001-of-00002.safetensors').write_bytes(b'changed')
            self.assertEqual(R.main(argv + ['--target-checkpoint', str(ckpt)]), 1)

    def test_target_part(self):
        with tempfile.TemporaryDirectory() as d:
            run, base, ckpt = write_f1(d)
            good = R.speed_part(write_f1_speed(Path(d) / 'speed', ckpt), F1D, resamples=50)
            bad = R.speed_part(write_f1_speed(Path(d) / 'speed2', ckpt, sha='ff' * 32), F1D, resamples=50)
            t = R.target_part(ckpt, {F1D: run, F1S: run}, good)
            self.assertTrue(t['consistent'], t['problems'])
            self.assertEqual(set(t['speed']), {F1S, F1D})
            self.assertEqual(t['sha256'], R.checkpoint_identity(ckpt)['sha256'])
            t = R.target_part(ckpt, {F1D: run, F1S: run}, bad)
            self.assertFalse(t['consistent'])
            self.assertIn('the sha256 values differ', t['problems'])
            t = R.target_part(ckpt, {F1D: run, 'none': run}, None)
            self.assertEqual(t['problems'], ['none: no manifest'])

    def test_options(self):
        import argparse
        o = R.options_of(argparse.Namespace(main_compare=[f'{F1S}/strict:both strict'], compare=[f'{F1D}/strict'],
                                            reference=['a.json|x/y|text|sx/sy'], target_checkpoint='/c'))
        self.assertTrue(R.is_extended(o))
        self.assertEqual(o['compare'], [(F1S, 'strict'), (F1D, 'strict')])
        self.assertEqual(o['main_compare'], [f'{F1S} / strict'])
        self.assertEqual(o['compare_text'], {f'{F1S} / strict': 'both strict'})
        self.assertEqual(o['target_checkpoint'], '/c')
        for bad in (['a.json'], ['a.json|xy'], ['a|x/y|t|s'], ['a|x/y|t|s/t|more']):
            with self.assertRaises(ValueError):
                R.options_of(argparse.Namespace(reference=bad))

    def test_reference_part(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 's.json'
            eff = dict(n=10, tokens_per_round_ratio=1.1, tokens_per_round_ci=[1.0, 1.2], rounds_ratio=0.9,
                       rounds_ci=[0.8, 1.0], length_ratio=1.0, length_ci=[0.9, 1.1])
            acc = dict(diff=-1.0, ci=[-2.0, 0.0], mcnemar_p=0.05, n=10)
            p.write_text(json.dumps(dict(
                generated='2026-11-20 05:58:02 IST', label='lab', base_arm='base', fullset_efficiency=dict(all=eff),
                accuracy_change_points=dict(pooled=acc),
                comparisons={'lab / strict': dict(accuracy=dict(pooled=acc), tokens_per_round=1.2, rounds=0.8)},
                speed=dict(pairs={'lab / b': dict(throughput=1.05, throughput_ci=[1.0, 1.1], wall_time=0.95)}))))
            main = R.reference_part(f'{p}|lab/base|main pair|lab/b')
            self.assertTrue(main['available'])
            self.assertEqual(main['efficiency']['tokens_per_round'], 1.1)
            self.assertEqual(main['speed']['throughput'], 1.05)
            comp = R.reference_part(f'{p}|lab/strict')
            self.assertEqual(comp['efficiency']['tokens_per_round'], 1.2)
            self.assertIsNone(comp['speed'])
            self.assertFalse(R.reference_part(f'{p}|lab/other')['available'])
            self.assertFalse(R.reference_part(f'{Path(d) / "none.json"}|lab/base')['available'])
            lines = R.reference_lines(dict(references=[main], reference_text=['plain line']))
        self.assertEqual(lines[0], '- plain line')
        self.assertTrue(lines[1].startswith('- main pair: throughput **x1.050** [1.000, 1.100], wall time x0.950 '
                                            '(speed pair lab / b); accuracy **-1.00 points**'))

    def test_report_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run, base, ckpt = write_f1(d)
            grades = grade_f1(d, run, base)
            write_f1_speed(d / 'speed', ckpt)
            smoke = d / 'smoke'
            write_arm(smoke, 'base-delta4', lambda arm, n, i: f1_record(DELTA, n, i) | dict(arm=arm))
            argv = ['report', '--fullset-dir', str(run), '--base-fullset-dir', str(base), '--grades-json', str(grades),
                    '--speed-dir', str(d / 'speed'), '--adapter-check', '-', '--smoke-dir', str(smoke),
                    '--smoke-arm', 'base-delta4', '--earlier', str(d / 'none.json'), '--label', F1D,
                    '--target-checkpoint', str(ckpt), '--rule', DELTA, '--base-arm', DELTA,
                    '--extra-arm', f'{F1S}={run}', '--main-compare', f'{F1S}/strict:both with the strict rule',
                    '--main-text', 'both with the delta-4 rule',
                    '--compare', f'{F1D}/strict:the full stack', '--compare', f'{F1D}/{F1S}', '--compare', f'{DELTA}/strict',
                    '--speed-pairs', f'{F1D}/delta-4', f'{F1S}/strict', f'{F1D}/strict', 'hook-strict/strict',
                    '--speed-alias', f'delta-4={DELTA}', '--question', 'Does the full finetune help?',
                    '--reference-text', 'praj 29 Oct: accuracy -4.15 points',
                    '--reference', f'{d / "none.json"}|a/b|missing summary',
                    '--md', str(d / 'r.md'), '--json', str(d / 'r.json'), '--summary', str(d / 's.json'),
                    '--resamples', '100']
            self.assertEqual(R.main(argv), 0)
            md = (d / 'r.md').read_text()
            rj = json.loads((d / 'r.json').read_text())
            s = json.loads((d / 's.json').read_text())
        self.assertNotIn('UTC', md)
        self.assertNotIn('Adapter', md)
        self.assertIn(f'Target: full finetune checkpoint `{ckpt.resolve()}`', md)
        self.assertIn('- Full finetune checkpoint identity: GOOD.', md)
        self.assertIn(f'the speed run records the same for {F1S}, {F1D}', md)
        self.assertIn(f'Other full-set arms of this run (same folder as {F1D}): {F1S}.', md)
        self.assertNotIn('reused, not run again', md)
        head = md.split('## Headline\n\n')[1]
        self.assertTrue(head.startswith(f'### {F1D} / {DELTA}: both with the delta-4 rule\n\n- **Accuracy -8.33 points**'))
        for part in (f'### {F1S} / strict: both with the strict rule', '### Other comparisons',
                     '### Speed (exclusive window, 3090)', '### Reference results (earlier runs)',
                     '  - Accuracy per set: gsm8k', f'**Throughput x{1.3 / 1.1:.3f}**', '- praj 29 Oct: accuracy -4.15 points',
                     '- missing summary: not available', f'**Drafter-only tokens'):
            self.assertIn(part, head)
        # f1-strict / strict: one f1-strict output (gsm8k 0) is short and fails; the other 23 are the strict outputs,
        # so the length-matched subset (without the short one) has tokens per round x1.000.
        f1s = head.split(f'### {F1S} / strict')[1].split('### Other comparisons')[0]
        self.assertIn(f'- **Accuracy {100 * -1 / (4 * N):+.2f} points**', f1s)
        self.assertIn('- Length-matched prompts (both completed, length within 10 %, 23 prompts): tokens per round '
                      'x1.000 [1.000, 1.000]', f1s)
        self.assertIn('- Identical outputs: 23 of 24 prompts.', f1s)
        self.assertNotIn(f'**{F1S} / strict**', head.split('### Other comparisons')[1])  # not twice
        self.assertIn(f'**{F1D} / strict** (the full stack)', head)
        self.assertEqual(rj['adapter'], None)
        self.assertNotIn('adapter_check', rj['inputs'])
        self.assertTrue(rj['target_identity']['consistent'])
        self.assertNotIn('adapter', s)
        self.assertNotIn('adapter_check_ok', s)
        self.assertTrue(s['target_identity_ok'])
        self.assertEqual(s['target_kind'], 'full-checkpoint')
        self.assertEqual(s['main_comparisons'], [f'{F1D} / {DELTA}', f'{F1S} / strict'])
        self.assertIn('length_matched', s['comparisons'][f'{F1S} / strict'])
        self.assertNotIn('length_matched', s['comparisons'][f'{F1D} / strict'])
        self.assertAlmostEqual(s['comparisons'][f'{F1S} / strict']['accuracy']['pooled']['diff'], 100 * -1 / (4 * N))
        self.assertAlmostEqual(s['speed']['pairs'][f'{F1D} / delta-4']['throughput'], 1.3 / 1.1)
        self.assertEqual(s['reference_text'], ['praj 29 Oct: accuracy -4.15 points'])
        self.assertEqual(s['smoke_identity'], dict(available=True, compared=4 * N, equal=4 * N))

class AdapterCheckHelpers(unittest.TestCase):
    def test_lora_pairs_and_scale(self):
        names = ['base_model.model.model.layers.34.self_attn.q_proj.lora_A.weight',
                 'base_model.model.model.layers.34.self_attn.q_proj.lora_B.weight',
                 'base_model.model.model.layers.35.mlp.down_proj.lora_A.default.weight',
                 'base_model.model.model.layers.35.mlp.down_proj.lora_B.default.weight',
                 'base_model.model.model.layers.35.mlp.up_proj.lora_A.weight']
        pairs = AMC.lora_pairs(names)
        self.assertEqual(set(pairs), {'model.layers.34.self_attn.q_proj', 'model.layers.35.mlp.down_proj',
                                      'model.layers.35.mlp.up_proj'})
        self.assertEqual(set(pairs['model.layers.35.mlp.down_proj']), {'A', 'B'})
        self.assertEqual(set(pairs['model.layers.35.mlp.up_proj']), {'A'})
        self.assertEqual(AMC.scale_of(dict(r=64, lora_alpha=128)), 2.0)
        self.assertEqual(AMC.scale_of(dict(r=64, lora_alpha=128, use_rslora=True)), 16.0)

    def test_judge(self):
        good = dict(lora_modules=14, unpaired=[], lora_parameters=7340032, unexpected_changes=[], unchanged_adapted=[],
                    missing_in_model=[], lora_layers_left=[], modules={'m': dict(cosine=0.999)})
        self.assertEqual(AMC.judge(good, 7340032), [])
        bad = dict(good, lora_parameters=5, unexpected_changes=['model.embed_tokens.weight'], unchanged_adapted=['m'],
                   modules={'m': dict(cosine=0.2)}, lora_layers_left=['x.lora_A'])
        text = '\n'.join(AMC.judge(bad, 7340032))
        for part in ('LoRA parameters 5', 'does not adapt', 'did not change', 'cosine < 0.9', 'remain after'):
            self.assertIn(part, text)
        self.assertIn('no lora_A', '\n'.join(AMC.judge(dict(good, lora_modules=0))))

    def test_cosine(self):
        import torch
        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.assertAlmostEqual(AMC.cosine(a, 2 * a), 1.0)
        self.assertAlmostEqual(AMC.cosine(a, -a), -1.0)
        self.assertEqual(AMC.cosine(a, torch.zeros(2, 2)), 0.0)


if __name__ == '__main__':
    unittest.main()
