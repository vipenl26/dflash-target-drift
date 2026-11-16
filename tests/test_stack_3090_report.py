"""Stack-3090 final report (scripts/stack_3090_report.py): input check, lossless check, rounds, accuracy, speed (CPU)."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import stack_3090_report as R
import vd_v1_correctness as C
import vd_v1_fullset_grade as G

N = 6
SIZES = {n: N for n in R.DATASETS}
SHA = R.AUF_SHA256
STOP = 151645


def rec(arm, name, i, rounds=4, tokens=20, ids=None):
    acc = [tokens // rounds + (1 if k < tokens % rounds else 0) for k in range(rounds)]
    ids = list(ids) if ids is not None else list(range(tokens - 1)) + [STOP]
    return dict(dataset=name, index=i, arm=arm, input_hash=f'h-{name}-{i}', output_ids=ids, output_tokens=len(ids),
                completed=True, acceptance_lengths=acc, rounds=rounds)


def base_manifest(**extra):
    m = dict(settings=dict(max_new_tokens=2048, block_size=16, temperature=0.0, enable_thinking=False,
                           stop_token_ids=[STOP], attention_implementation='sdpa', dtype='bfloat16', prompts='all'),
             models=dict(target='t', drafter='d'), vendor_revision='v', dataset_revisions=dict(gsm8k='r'))
    m.update(extra)
    return m


def write_fullsets(root, n=N, skip=(), label_manifest=None, rounds=None, ids=None):
    """root/base/{strict,delta-4-k1-m2-ledger} and root/run/{auf-strict,auf-delta4}, 2 shards each."""
    root = Path(root)
    rounds = rounds or {}
    ids = ids or {}
    (root / 'base').mkdir(parents=True, exist_ok=True)
    (root / 'base' / 'manifest.json').write_text(json.dumps(base_manifest()))
    for arm in R.FULLSET_ARMS:
        if arm in skip:
            continue
        top = root / ('base' if arm in R.BASE_ARMS else 'run') / arm
        top.mkdir(parents=True)
        for name in R.DATASETS:
            for k in range(2):
                lines = [json.dumps(rec(arm, name, i, rounds.get(arm, 4), ids=ids.get((arm, name, i))))
                         for i in range(n) if i % 2 == k]
                (top / f'{name}.shard{k}of2.jsonl').write_text(''.join(x + '\n' for x in lines))
        if arm in R.LABEL_RULES:
            m = base_manifest(arm_labels={arm: R.LABEL_RULES[arm]},
                              drafter_override=dict(sha256={'model.safetensors': SHA}))
            if label_manifest:
                label_manifest(arm, m)
            (top / 'manifest.json').write_text(json.dumps(m))
    return root / 'run', root / 'base'


class CheckInputs(unittest.TestCase):
    def test_good_layout(self):
        with tempfile.TemporaryDirectory() as d:
            run, base = write_fullsets(d)
            self.assertEqual(R.check_inputs(run, base, sizes=SIZES), [])

    def test_missing_arm_and_incomplete_set(self):
        with tempfile.TemporaryDirectory() as d:
            run, base = write_fullsets(d, skip=('auf-delta4',))
            (Path(base) / 'strict' / 'mbpp.shard1of2.jsonl').unlink()
            problems = R.check_inputs(run, base, sizes=SIZES)
            text = '\n'.join(problems)
            self.assertIn('auf-delta4/manifest.json does not exist', text)
            self.assertIn('missing: auf-delta4/ (no directory)', text)
            self.assertIn(f'strict/mbpp: {N // 2} of {N} prompts', text)
            # --allow-incomplete accepts the short set, not the missing arm
            text = '\n'.join(R.check_inputs(run, base, allow_incomplete=True, sizes=SIZES))
            self.assertNotIn('strict/mbpp', text)
            self.assertIn('auf-delta4', text)

    def test_manifest_problems(self):
        def bad(arm, m):
            if arm == 'auf-strict':
                m['drafter_override'] = dict(sha256={'model.safetensors': 'cd' * 32})
                m['settings']['max_new_tokens'] = 512
            else:
                m['arm_labels'] = {arm: 'strict'}
        with tempfile.TemporaryDirectory() as d:
            run, base = write_fullsets(d, label_manifest=bad)
            text = '\n'.join(R.check_inputs(run, base, sizes=SIZES))
            self.assertIn('auf-strict/manifest.json: drafter sha256', text)
            self.assertIn('settings.max_new_tokens: 512 vs 2048', text)
            self.assertIn("arm_labels[auf-delta4] is 'strict'", text)


class FullsetParts(unittest.TestCase):
    def test_lossless_counts_differences(self):
        strict = {n: {i: rec('strict', n, i) for i in range(N)} for n in R.DATASETS}
        auf = {n: {i: rec('auf-strict', n, i) for i in range(N)} for n in R.DATASETS}
        auf["gsm8k"][2]["output_ids"] = [0, 1, 99, STOP]
        auf['mbpp'][4]['input_hash'] = 'other'
        del auf['math500'][0]
        out = R.lossless(strict, auf)
        self.assertEqual(out['gsm8k'], dict(paired=N, identical=N - 1, differ=1, hash_differs=0,
                                            identical_fraction=(N - 1) / N))
        self.assertEqual(out['mbpp']['paired'], N - 1)
        self.assertEqual(out['mbpp']['hash_differs'], 1)
        self.assertEqual(out['math500']['paired'], N - 1)
        self.assertEqual(out['pooled']['paired'], 4 * N - 2)
        self.assertEqual(out['pooled']['differ'], 1)
        self.assertEqual(out['differing'], [dict(dataset='gsm8k', index=2, first_difference=2, strict_tokens=20,
                                                 auf_strict_tokens=4)])

    def test_arm_rounds(self):
        recs = {n: {i: rec('x', n, i, rounds=4 if n == 'gsm8k' else 5, tokens=20) for i in range(2)} for n in R.DATASETS}
        out = R.arm_rounds(recs)
        self.assertEqual(out['gsm8k'], dict(prompts=2, rounds=8, committed_tokens=40, output_tokens=40,
                                            tokens_per_round=5.0, rounds_per_prompt=4.0))
        self.assertEqual(out['pooled']['rounds'], 8 + 3 * 10)
        self.assertAlmostEqual(out['pooled']['tokens_per_round'], 160 / 38)

    def test_accuracy_part_from_grader_report(self):
        """Grade a tiny layout with the real vd_v1_fullset_grade.evaluate and fake graders."""
        with tempfile.TemporaryDirectory() as d:
            run, base = write_fullsets(d, rounds={'auf-delta4': 2, R.DELTA4: 3},
                                       ids={('auf-delta4', 'gsm8k', 1): [7, STOP], ('auf-delta4', 'gsm8k', 3): [7, STOP],
                                            ('strict', 'math500', 0): [7, STOP]})
            loaded, missing = G.load_two_dirs(run, base, list(R.FULLSET_ARMS), list(R.BASE_ARMS), list(R.DATASETS),
                                              allow_partial=True, set_sizes=SIZES)
            self.assertEqual(missing, [])
            rows = {n: [dict(task_id=f'{n}/{i}') for i in range(N)] for n in R.DATASETS}
            # a text "7" fails, every other output passes
            graders = {n: (lambda row, text: dict(passed=text != '7', status='ok')) for n in R.DATASETS}
            report, _ = G.evaluate(loaded, R.STRICT, [R.DELTA4, 'auf-strict', 'auf-delta4'], list(R.DATASETS),
                                   lambda ids: ' '.join(str(t) for t in C.cut_at_stop(ids)[0]), graders, rows,
                                   reference=R.DELTA4)
            report = json.loads(json.dumps(report))  # as the grader writes it
            out = R.accuracy_part(report)
        acc = out['accuracy']
        self.assertEqual(acc['strict']['pooled']['passed'], 4 * N - 1)
        self.assertEqual(acc['auf-delta4']['gsm8k']['passed'], N - 2)
        p = out['vs_strict']['auf-delta4']['pooled']
        self.assertAlmostEqual(p['diff_points'], 100 * (-2 + 1) / (4 * N))
        self.assertEqual((p['arm_only'], p['reference_only']), (1, 2))
        self.assertAlmostEqual(out['vs_strict']['auf-strict']['pooled']['diff_points'], 100 / (4 * N))
        self.assertIn('auf-delta4', out['vs_delta4'])
        self.assertAlmostEqual(out['efficiency_vs_strict']['auf-delta4']['pooled']['rounds_ratio'], 0.5)
        self.assertAlmostEqual(out['efficiency_vs_strict']['delta-4']['pooled']['rounds_ratio'], 0.75)
        self.assertEqual(out['coverage'], {'strict': 4 * N, 'delta-4': 4 * N, 'auf-strict': 4 * N, 'auf-delta4': 4 * N})

    def test_accuracy_part_needs_all_arms(self):
        with self.assertRaises(R.InputError):
            R.accuracy_part(dict(strict='strict', accuracy={'strict': {}}))


# ---------------------------------------------------------------- speed

SPEED_ARMS = ['strict', 'hook-strict', 'delta-4', 'auf-strict', 'auf-delta4']
SPEED_FACTOR = {'strict': 1.0, 'hook-strict': 1.0, 'delta-4': 1.1, 'auf-strict': 1.0, 'auf-delta4': 1.25, 'ar': 0.25}


def write_speed(d, passes=2, bad_call=None, hook_differs=False):
    """A tiny speed run: 2 sets x 3 prompts, 1 turn; arm time = 1 / factor per 100 tokens; ar in pass 0 only."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    calls, records, t = [], [], 1000.0
    for p in range(passes):
        for s in ('gsm8k', 'mbpp'):
            for i in range(3):
                for arm in SPEED_ARMS + (['ar'] if p == 0 else []):
                    c = dict(pass_=p, set=s, index=i, turn=1, arm=arm)
                    c = {('pass' if k == 'pass_' else k): v for k, v in c.items()}
                    calls.append(c)
                    tokens = 100 + 10 * i
                    sec = tokens / 100 / SPEED_FACTOR[arm]
                    ids = [1, 2, 3] if not (hook_differs and arm == 'hook-strict' and i == 0) else [1, 2, 4]
                    records.append(dict(c, output_tokens=tokens, wall_seconds=sec, rounds=tokens // 5,
                                        acceptance_lengths=[5] * (tokens // 5), tpot_seconds=sec / tokens,
                                        ttft_seconds=0.01, output_ids=ids, input_hash=f'{s}-{i}', t_start_unix=t,
                                        t_end_unix=t + sec, contaminated=False, contamination=[]))
                    t += sec + 0.5
    events = [dict(kind='start', t=999.0, exclusive=True)]
    if bad_call is not None:  # a watcher sample that taints the time of one call
        r = next(x for x in records if (x['arm'], x['pass'], x['set'], x['index']) == bad_call)
        mid = (r['t_start_unix'] + r['t_end_unix']) / 2
        events.append(dict(kind='sample', t=mid, ok=True, bad=['foreign-process']))
        events.append(dict(kind='sample', t=mid - 0.01, ok=True))
        events.append(dict(kind='sample', t=mid + 0.01, ok=True))
    (d / 'manifest.json').write_text(json.dumps(dict(settings=dict(arms=['ar'] + SPEED_ARMS, passes=passes, ar_passes=1),
                                                     gpu='TEST GPU', host='test', watcher=dict(seconds=1.0))))
    (d / 'schedule.json').write_text(json.dumps(dict(calls=calls)))
    (d / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    (d / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    return d


class SpeedPart(unittest.TestCase):
    def test_ratios_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            out = R.speed_part(write_speed(Path(d) / 's'), resamples=200)
        self.assertEqual(out['status'], 'FINAL')
        self.assertEqual((out['calls'], out['scheduled'], out['clean_prompts'], out['contaminated_calls']), (66, 66, 6, 0))
        h = out['pairs']['auf-delta4 / strict']
        self.assertAlmostEqual(h['throughput']['ratio'], 1.25)
        self.assertAlmostEqual(h['throughput']['ci'][0], 1.25)
        self.assertAlmostEqual(h['wall_time']['ratio'], 0.8)
        self.assertAlmostEqual(out['pairs']['auf-delta4 / ar']['throughput']['ratio'], 5.0)
        self.assertAlmostEqual(out['pairs']['auf-delta4 / delta-4']['throughput']['ratio'], 1.25 / 1.1)
        self.assertEqual(set(h['throughput']['per_set']), {'gsm8k', 'mbpp'})
        self.assertEqual(out['hook_strict_identity']['compared'], 12)
        self.assertEqual(out['hook_strict_identity']['equal'], 12)

    def test_contaminated_prompt_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            out = R.speed_part(write_speed(Path(d) / 's', bad_call=('auf-delta4', 1, 'mbpp', 2)), resamples=200)
        self.assertEqual(out['status'], 'PROVISIONAL')
        self.assertEqual((out['contaminated_calls'], out['contaminated_prompts'], out['clean_prompts']), (1, 1, 5))
        h = out['pairs']['auf-delta4 / strict']
        self.assertEqual(h['prompts'], 5)
        self.assertEqual(h['throughput_all_prompts']['prompts'], 6)
        self.assertAlmostEqual(h['throughput']['ratio'], 1.25)

    def test_hook_difference_and_missing_arm(self):
        with tempfile.TemporaryDirectory() as d:
            out = R.speed_part(write_speed(Path(d) / 's', hook_differs=True), resamples=100)
        self.assertEqual(out['status'], 'PROVISIONAL')
        self.assertTrue(any('hook-strict differs' in r for r in out['status_reasons']))
        with tempfile.TemporaryDirectory() as d:
            s = write_speed(Path(d) / 's')
            m = json.loads((s / 'manifest.json').read_text())
            m['settings']['arms'] = ['strict', 'delta-4', 'auf-delta4']
            (s / 'manifest.json').write_text(json.dumps(m))
            recs = [json.loads(x) for x in (s / 'records.jsonl').read_text().splitlines()]
            keep = [r for r in recs if r['arm'] in m['settings']['arms']]
            (s / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in keep))
            sch = json.loads((s / 'schedule.json').read_text())
            sch['calls'] = [c for c in sch['calls'] if c['arm'] in m['settings']['arms']]
            (s / 'schedule.json').write_text(json.dumps(sch))
            out = R.speed_part(s, resamples=100)
        self.assertFalse(out['pairs']['auf-strict / strict']['available'])
        self.assertFalse(out['pairs']['auf-delta4 / ar']['available'])
        self.assertIsNone(out['hook_strict_identity'])
        self.assertAlmostEqual(out['pairs']['auf-delta4 / strict']['throughput']['ratio'], 1.25)

    def test_speed_report_status_is_merged(self):
        with tempfile.TemporaryDirectory() as d:
            out = R.speed_part(write_speed(Path(d) / 's'), dict(status='PROVISIONAL', status_reasons=['watcher gap'],
                                                                checks=dict(fullset={'auf-delta4/gsm8k': dict(prefix_agree=3, found=3),
                                                                                     'judge-A_v/gsm8k': {}})),
                               resamples=100)
        self.assertEqual(out['status'], 'PROVISIONAL')
        self.assertEqual(out['status_reasons'], ['watcher gap'])
        self.assertEqual(list(out['fullset_agreement']), ['auf-delta4/gsm8k'])

    def test_missing_input_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(R.InputError):
                R.speed_part(Path(d))


class EarlierAndMain(unittest.TestCase):
    def test_earlier_files(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'STACK.json').write_text(json.dumps(dict(fullset_vs_pinned_strict={'auf-delta4': dict(
                diff_points=-0.58, diff_ci_points=[-1.65, 0.49], n=2240, rounds_ratio=0.80)})))
            (d / 'speed.json').write_text(json.dumps(dict(post_hoc=dict(rows=[
                dict(candidate='auf-delta4', reference='delta-4', throughput_vs_reference=dict(ratio=1.05, ci=[1, 1.1], prompts=160)),
                dict(candidate='auf-delta4', reference='strict', throughput_vs_reference=dict(ratio=1.141, ci=[1.1, 1.2], prompts=160))]))))
            (d / 'summary.json').write_text(json.dumps(dict(arms={'strict': dict(tokens_per_second=150.0),
                                                                  'auf-delta4': dict(tokens_per_second=174.0)})))
            out = R.earlier_part(d / 'STACK.json', d / 'speed.json', d / 'summary.json')
            self.assertEqual(out['praj_accuracy']['diff_points'], -0.58)
            self.assertEqual(out['praj_speed']['throughput_ratio'], 1.141)
            self.assertAlmostEqual(out['quick_3090']['throughput_ratio'], 1.16)
            out = R.earlier_part(d / 'none.json', d / 'none.json', d / 'none.json')
            self.assertFalse(any(v['available'] for v in out.values()))

    def test_report_speed_only_writes_files(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            s = write_speed(d / 's')
            rc = R.main(['report', '--speed-dir', str(s), '--grades-json', '-', '--speed-report-json', '-',
                         '--md', str(d / 'r.md'), '--json', str(d / 'r.json'), '--resamples', '100',
                         '--praj-stack', str(d / 'none'), '--praj-speed', str(d / 'none'), '--quick-summary', str(d / 'none')])
            self.assertEqual(rc, 0)
            text = (d / 'r.md').read_text()
            self.assertIn('**x1.250 throughput**', text)
            self.assertIn('hook-strict identity: 12 of 12 calls equal strict.', text)
            self.assertNotIn('## 2. Accuracy', text)
            self.assertEqual(json.loads((d / 'r.json').read_text())['speed']['status'], 'FINAL')

    def test_report_missing_grades_fails(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            s = write_speed(d / 's')
            rc = R.main(['report', '--speed-dir', str(s), '--grades-json', str(d / 'none.json'), '--speed-report-json', '-',
                         '--md', str(d / 'r.md'), '--json', str(d / 'r.json'), '--resamples', '50'])
            self.assertEqual(rc, 1)
            self.assertFalse((d / 'r.md').exists())

    def test_render_with_all_parts(self):
        with tempfile.TemporaryDirectory() as d:
            run, base = write_fullsets(Path(d) / 'f', ids={('auf-strict', 'gsm8k', 0): [5, STOP]})
            loaded, _ = R.load_fullsets(run, base, SIZES)
            rows = {n: [dict(task_id=f'{n}/{i}') for i in range(N)] for n in R.DATASETS}
            graders = {n: (lambda row, text: dict(passed=True, status='ok')) for n in R.DATASETS}
            g, _ = G.evaluate({a: {n: dict(records=loaded[a][n], files=[], lines=0, broken=0, duplicates=0,
                                           duplicates_differ=0) for n in R.DATASETS} for a in R.FULLSET_ARMS},
                              R.STRICT, [R.DELTA4, 'auf-strict', 'auf-delta4'], list(R.DATASETS), lambda ids: 'x',
                              graders, rows, reference=R.DELTA4)
            report = dict(generated=R.stamp(), title='t', inputs={}, speed=R.speed_part(write_speed(Path(d) / 's'),
                                                                                         resamples=50),
                          accuracy=R.accuracy_part(json.loads(json.dumps(g))),
                          rounds={R.SHORT[a]: R.arm_rounds(r) for a, r in loaded.items()},
                          lossless=R.lossless(loaded['strict'], loaded['auf-strict']), fullset_complete=False,
                          earlier=R.earlier_part(Path(d) / 'n', Path(d) / 'n', Path(d) / 'n'))
            text = R.render(report)
        self.assertIn(f'**{4 * N - 1} of {4 * N}** auf-strict outputs are identical', text)
        self.assertIn('gsm8k[0] at 0', text)
        self.assertIn('**The full sets are not complete.**', text)
        self.assertIn('## 4. Rounds and tokens per round', text)
        self.assertIn('no earlier file found', text)


if __name__ == '__main__':
    unittest.main()
