"""DSpark drafter-only ladder (2026-11-24, docs/dspark-ladder-plan-2026-11-24.md), CPU only.

1. Drafter temperature 0 keeps the old greedy path; a sampled drafter with no hook stays lossless.
2. A fixed seed gives the same sampled rollout; another seed gives another one.
3. The ledger keeps the drafter-only tokens at or below level x committed + base; each row starts a new ledger.
4. drafter_only_positions = the output positions where the token is not the target argmax (checked by a full pass).
5. Temperature pick, arm resolution, work sharding, prompt selection, merge checks and the calib/plan/merge flow.
6. Graders (GSM8K, MATH box, MBPP pass / fail / timeout), pass rule, blind-grading packet, samples page, NLL scores.
"""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import admission as ADM
import dspark_ladder as LD
import ladder_quality as LQ
import ladder_score as LS
from dspark_speculation import dspark_generate
from test_dspark_rollouts import tiny_pair, greedy, NEVER

torch.set_num_threads(2)
PILOT = Path('/home/vipen/Documents/viplol/data/target-drift/dflash5-free-pilot-v1/prompts.jsonl')


def open_cfg(**over):
    d = json.loads((ROOT / 'configs/vd-v1/relax-ginf-k0-lg8.json').read_text())
    d.update(over)
    return ADM.AdmissionConfig(**{k: v for k, v in d.items()})


def run(target, draft, ids, new, hook=None, temp=0.0, seed=None):
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    with torch.no_grad():
        return dspark_generate(draft, target, ids, new, [NEVER], 0.0, return_stats=True, admission=hook,
                               draft_temperature=temp, generator=gen)


class TestSampling(unittest.TestCase):
    def setUp(self):
        self.target, self.draft = tiny_pair(seed=3)
        self.ids = torch.tensor([[5, 9, 2, 33, 17, 8]])

    def test_temperature_zero_is_greedy_and_lossless(self):
        ref = greedy(self.target, self.ids, 40)
        a = run(self.target, self.draft, self.ids, 40)
        self.assertTrue(torch.equal(a.output_ids, ref[:, :a.output_ids.shape[1]]))
        self.assertEqual(a.drafter_only_positions, [])

    def test_sampled_drafter_without_hook_stays_lossless(self):
        ref = greedy(self.target, self.ids, 40)
        a = run(self.target, self.draft, self.ids, 40, temp=1.5, seed=7)
        self.assertTrue(torch.equal(a.output_ids, ref[:, :a.output_ids.shape[1]]))

    def test_propose_tiny_temperature_equals_argmax(self):
        from transformers import DynamicCache
        n = self.ids.shape[1]
        with torch.no_grad():
            out = self.target(self.ids, output_hidden_states=True)
            feats = self.draft.target_features(out.hidden_states)
            pos = torch.arange(n + 8)[None]
            cur = torch.tensor([3])
            g, _ = self.draft.propose(feats, cur, n, pos, DynamicCache())
            s, _ = self.draft.propose(feats, cur, n, pos, DynamicCache(), temperature=1e-6,
                                      generator=torch.Generator().manual_seed(1))
            s1, _ = self.draft.propose(feats, cur, n, pos, DynamicCache(), temperature=2.0,
                                       generator=torch.Generator().manual_seed(1))
            s2, _ = self.draft.propose(feats, cur, n, pos, DynamicCache(), temperature=2.0,
                                       generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(g, s))
        self.assertTrue(torch.equal(s1, s2))

    def test_seed_reproducible_and_seeds_differ(self):
        a = run(self.target, self.draft, self.ids, 60, ADM.AdmissionHook(open_cfg(loop_guard=0)), 1.0, 11)
        b = run(self.target, self.draft, self.ids, 60, ADM.AdmissionHook(open_cfg(loop_guard=0)), 1.0, 11)
        c = run(self.target, self.draft, self.ids, 60, ADM.AdmissionHook(open_cfg(loop_guard=0)), 1.0, 12)
        self.assertTrue(torch.equal(a.output_ids, b.output_ids))
        self.assertEqual(a.drafter_only_positions, b.drafter_only_positions)
        self.assertFalse(torch.equal(a.output_ids, c.output_ids))
        self.assertGreater(len(a.drafter_only_positions), 0)

    def test_drafter_only_positions_are_target_mismatches(self):
        hook = ADM.AdmissionHook(open_cfg(loop_guard=0))
        a = run(self.target, self.draft, self.ids, 60, hook, 1.0, 5)
        n = self.ids.shape[1]
        with torch.no_grad():
            arg = self.target(a.output_ids).logits[0].argmax(-1)
        out = a.output_ids[0, n:]
        mism = [i for i in range(len(out)) if int(out[i]) != int(arg[n - 1 + i])]
        self.assertEqual(a.drafter_only_positions, mism)
        # The last round can pass the cap; its tokens after the cap are cut, so the hook can count more admissions.
        self.assertLessEqual(len(mism), sum(len(r['admissions']) for r in hook.rounds))
        self.assertGreater(len(mism), 0)

    def test_ledger_cap(self):
        for level in (0.1, 0.3):
            cfg = open_cfg(loop_guard=0, budget_rate=level, budget_base=2)
            a = run(self.target, self.draft, self.ids, 120, ADM.AdmissionHook(cfg), 2.0, 3)
            committed = sum(a.acceptance_lengths)
            self.assertLessEqual(len(a.drafter_only_positions), level * committed + 2)
            free = run(self.target, self.draft, self.ids, 120, ADM.AdmissionHook(open_cfg(loop_guard=0)), 2.0, 3)
            share_free = len(free.drafter_only_positions) / free.num_output_tokens
            self.assertGreater(share_free, level)  # the cap is active in this test

    def test_decode_row_new_ledger_per_row(self):
        arm = dict(arm='L10', level=0.1, rule='configs/vd-v1/ladder-p10.json', temperature=2.0, seed=1,
                   rule_sha256=None)
        row = dict(id='x:1', domain='chat', partition='train', input_ids=self.ids[0].tolist())
        ids1, st1, _ = LD.decode_row(self.target, self.draft, row, arm, max_new=80)
        ids2, st2, _ = LD.decode_row(self.target, self.draft, row, arm, max_new=80)
        self.assertEqual(ids1, ids2)  # same seed, same row, a new ledger each time
        self.assertEqual(st1, st2)
        self.assertLessEqual(len(st1['drafter_only_positions']), 0.1 * sum(st1['acceptance_lengths']) + 2)
        rec = LD.make_record(row, arm, ids1, st1, 1.0, 'text')
        self.assertEqual(rec['drafter_only'], len(st1['drafter_only_positions']))
        self.assertAlmostEqual(rec['share'], rec['drafter_only'] / len(ids1), places=5)
        self.assertFalse(rec['completed'])


class TestLadderPlan(unittest.TestCase):
    def test_pick_temperature(self):
        shares = {1.0: 0.30, 1.5: 0.45, 2.0: 0.60}
        self.assertEqual(LD.pick_temperature(shares, 0.30), 1.5)
        self.assertEqual(LD.pick_temperature(shares, 0.20), 1.0)
        self.assertEqual(LD.pick_temperature(shares, 0.50), 2.0)
        self.assertEqual(LD.pick_temperature(shares, 0.80), 2.0)  # not reached: the highest T

    def test_resolve_arms(self):
        arms = {a['arm']: a for a in LD.resolve_arms({'1': 0.36, '1.5': 0.5, '2': 0.7})}
        self.assertEqual(list(arms), list(LD.ARM_NAMES))
        self.assertEqual(arms['L0']['temperature'], 0.0)
        self.assertIsNone(arms['L0']['rule_sha256'])
        self.assertEqual(arms['L20']['temperature'], 0.0)
        self.assertEqual(arms['L20s']['temperature'], 1.0)
        self.assertEqual(arms['L30']['temperature'], 1.0)
        self.assertEqual(arms['L50']['temperature'], 2.0)
        self.assertEqual(arms['L80']['temperature'], 2.0)
        self.assertEqual(arms['L10']['rule_sha256'], LD.file_sha256(ROOT / 'configs/vd-v1/ladder-p10.json'))

    def test_gap_arm_set(self):
        """2026-11-24 gap ladder: greedy arms, no calibration, rule files with gap 4 / 8 and the level as budget."""
        arms = {a['arm']: a for a in LD.resolve_arms({}, arms=LD.GAP_ARMS)}
        self.assertEqual(list(arms), ['L0', 'G4-10', 'G4-20', 'G8-10', 'G8-20'])
        self.assertTrue(all(a['temperature'] == 0.0 for a in arms.values()))
        for name, gap, rate in (('G4-10', 4.0, 0.1), ('G4-20', 4.0, 0.2), ('G8-10', 8.0, 0.1), ('G8-20', 8.0, 0.2)):
            c = ADM.AdmissionConfig.from_file(ROOT / arms[name]['rule'])
            self.assertEqual((c.max_gap, c.budget_rate, c.budget_base, c.k_min, c.loop_guard), (gap, rate, 2, 0, 8))
            self.assertEqual(arms[name]['level'], rate)

    def test_rule_files(self):
        for p in (10, 20, 30, 50, 60, 80):
            c = ADM.AdmissionConfig.from_file(ROOT / f'configs/vd-v1/ladder-p{p}.json')
            self.assertEqual((c.max_gap, c.k_min, c.loop_guard, c.budget_base), (1000.0, 0, 8, 2))
            self.assertAlmostEqual(c.budget_rate, p / 100)

    def test_work_items_cover_once(self):
        arms = [dict(arm=a) for a in ('A', 'B', 'C')]
        prompts = [dict(id=str(i)) for i in range(7)]
        got = []
        for k in range(4):
            got += [(a['arm'], r['id']) for a, r in LD.work_items(arms, prompts, k, 4)]
        self.assertEqual(sorted(got), sorted((a['arm'], r['id']) for a in arms for r in prompts))

    def test_row_seed(self):
        self.assertEqual(LD.row_seed(1, 'L30', 'x'), LD.row_seed(1, 'L30', 'x'))
        self.assertNotEqual(LD.row_seed(1, 'L30', 'x'), LD.row_seed(1, 'L50', 'x'))

    @unittest.skipUnless(PILOT.is_file(), 'pilot prompts not on this machine')
    def test_select_prompts_pilot(self):
        rows = LD.read_jsonl(PILOT)
        sel = LD.select_prompts(rows)
        self.assertEqual(len(sel), 176)
        self.assertEqual(sum(r['partition'] == 'train' for r in sel), 128)
        self.assertEqual([r['id'] for r in sel[:128]], [r['id'] for r in rows if r['partition'] == 'train'][:128])
        self.assertEqual(len(LD.calib_prompts(rows)), 32)
        kinds = [LQ.ref_kind(r) for r in sel]
        self.assertEqual((kinds.count('gsm8k'), kinds.count('math'), kinds.count('mbpp')), (8, 8, 16))

    def test_check_complete(self):
        arms, prompts = [dict(arm='A'), dict(arm='B')], [dict(id='1'), dict(id='2')]
        recs = [dict(arm='A', id='1'), dict(arm='A', id='1'), dict(arm='B', id='2')]
        missing, dup = LD.check_complete(recs, arms, prompts)
        self.assertEqual(sorted(missing), [('A', '2'), ('B', '1')])
        self.assertEqual(dup, [('A', '1')])


def fake_rec(arm, rid, part='train', dom='chat', n=10, do=1, loop=False, completed=True, temp=0.0, text='x'):
    return dict(arm=arm, id=rid, partition=part, domain=dom, level=0.1, temperature=temp, rule=None,
                output_ids=list(range(n)), output_tokens=n, drafter_only=do, drafter_only_positions=list(range(do)),
                share=do / n, loop=loop, completed=completed, rounds=3, seconds=1.0, text=text, plan_sha256=None)


class TestLadderFlow(unittest.TestCase):
    def test_calib_plan_merge(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            src = tmp / LD.SOURCE_RUN
            src.mkdir()
            rows = [dict(id=f't{i}', partition='train', domain='chat', input_ids=[1, 2]) for i in range(40)]
            rows += [dict(id='gsm8k:1', partition='validation', domain='math', input_ids=[1])]
            (src / 'prompts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            run = tmp / LD.RUN
            (run / 'calib').mkdir(parents=True)
            recs = []
            for t, share in zip(LD.CALIB_TEMPS, (0.30, 0.5, 0.9)):
                for r in rows[:32]:
                    rec = fake_rec(f'calib-T{t:g}', r['id'], n=100, do=int(share * 100), temp=t)
                    recs.append(rec)
            (run / 'calib' / 'shard0of1.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
            common = ['--data-root', str(tmp)]
            self.assertEqual(LD.main(['calib-merge'] + common), 0)
            calib = json.loads((run / 'calib.json').read_text())
            self.assertEqual(calib['shares'], {'1': 0.3, '1.5': 0.5, '2': 0.9})
            self.assertEqual(LD.main(['plan'] + common), 0)
            plan = json.loads((run / 'arms.json').read_text())
            t = {a['arm']: a['temperature'] for a in plan['arms']}
            self.assertEqual((t['L30'], t['L50'], t['L60'], t['L80']), (1.5, 2.0, 2.0, 2.0))
            self.assertEqual(LD.main(['run', '--dry-run', '--num-shards', '2', '--shard', '1'] + common), 0)
            (run / 'shards').mkdir()
            sel = LD.select_prompts(rows)
            out = [fake_rec(a['arm'], r['id'], part=r['partition']) for a in plan['arms'] for r in sel]
            (run / 'shards' / 'shard0of1.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in out[:-1]))
            with self.assertRaises(SystemExit):
                LD.main(['merge'] + common)
            self.assertEqual(LD.main(['merge', '--partial'] + common), 0)
            (run / 'shards' / 'shard0of1.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in out))
            self.assertEqual(LD.main(['merge'] + common), 0)
            summ = json.loads((run / 'summary.json').read_text())
            self.assertEqual(summ['arms']['L10']['rows'], len(sel))
            self.assertAlmostEqual(summ['arms']['L10']['share'], 0.1)
            self.assertEqual(len(LD.read_jsonl(run / 'arms' / 'L80.jsonl')), len(sel))
            # resume guard: rows from another arms.json stop the run before any model loads
            bad = dict(fake_rec('L0', 't0'), plan_sha256='other')
            (run / 'shards' / 'shard0of1.jsonl').write_text(json.dumps(bad) + '\n')
            with self.assertRaises(SystemExit):
                LD.main(['run', '--dry-run'] + common)
        finally:
            shutil.rmtree(tmp)


class TestQuality(unittest.TestCase):
    def test_gsm8k_and_math(self):
        g = dict(id='gsm8k:train:1', partition='validation', answer='3 + 4 = <<3+4=7>>7\n#### 7')
        self.assertTrue(LQ.grade_row(g, 'so the answer is \\boxed{7}.')['passed'])
        self.assertFalse(LQ.grade_row(g, 'so the answer is \\boxed{8}.')['passed'])
        self.assertEqual(LQ.grade_row(g, 'seven')['status'], 'no-answer')
        m = dict(id='math:train:x:1', partition='validation', answer='We get $\\boxed{\\frac{1}{2}}$.')
        self.assertTrue(LQ.grade_row(m, 'Thus \\boxed{\\dfrac12}')['passed'])
        self.assertIsNone(LQ.grade_row(dict(id='alpaca:1', partition='validation'), 'x'))
        self.assertIsNone(LQ.grade_row(dict(id='t', partition='train'), 'x'))
        self.assertTrue(LQ.boxed_agree('\\boxed{0.5}', '\\boxed{\\frac{1}{2}}'))
        self.assertFalse(LQ.boxed_agree('\\boxed{3}', '\\boxed{4}'))
        self.assertIsNone(LQ.boxed_agree('3', '\\boxed{4}'))

    @unittest.skipUnless(shutil.which('bwrap'), 'bwrap sandbox not installed')
    def test_mbpp(self):
        row = dict(id='mbpp:train:1', partition='validation', test_setup_code='', answer='def add(a, b):\n    return a + b',
                   test_list=['assert add(1, 2) == 3', 'assert add(0, 0) == 0'])
        ok = '```python\ndef add(a, b):\n    return a + b\n```'
        bad = '```python\ndef add(a, b):\n    return a - b\n```'
        hang = '```python\ndef add(a, b):\n    while True:\n        pass\n```'
        self.assertEqual(LQ.grade_row(row, ok)['status'], 'passed')
        self.assertEqual(LQ.grade_row(row, bad)['status'], 'failed')
        self.assertEqual(LQ.grade_row(row, hang)['status'], 'timeout')
        self.assertEqual(LQ.grade_row(row, 'no code')['status'], 'no-code')

    def test_pass_rule(self):
        good = dict(loops=0.05, completed=0.9, correct=20, grade_mean=4.2, grade_low=0.0)
        self.assertEqual(LQ.passes(good, 22), (True, []))
        self.assertFalse(LQ.passes(dict(good, loops=0.11), 22)[0])
        self.assertFalse(LQ.passes(dict(good, completed=0.84), 22)[0])
        self.assertFalse(LQ.passes(dict(good, grade_mean=3.9), 22)[0])
        self.assertFalse(LQ.passes(dict(good, grade_low=0.2), 22)[0])
        self.assertFalse(LQ.passes(dict(good, correct=18), 22)[0])
        self.assertTrue(LQ.passes(dict(good, correct=19), 22)[0])
        self.assertFalse(LQ.passes(dict(good, grade_mean=None, grade_low=None), 22)[0])
        table = dict(L0=dict(level=0.0, passed=True), L20=dict(level=0.2, passed=True),
                     L20s=dict(level=0.2, passed=True), L30=dict(level=0.3, passed=False))
        self.assertEqual(LQ.best_level(table), (0.2, ['L20', 'L20s']))
        self.assertEqual(LQ.best_level(dict(L30=dict(level=0.3, passed=False))), (None, []))

    def test_packet_and_grades(self):
        prompts = ([dict(id=f'c{i}', partition='train', domain=d, prompt='p') for i, d in
                    enumerate(['chat'] * 5 + ['stem'] * 4 + ['math'] * 4 + ['code'] * 4)]
                   + [dict(id='mbpp:1', partition='validation', domain='code', prompt='p'),
                      dict(id='gsm8k:1', partition='validation', domain='math', prompt='p'),
                      dict(id='alpaca:1', partition='validation', domain='general', prompt='p')])
        ids = LQ.grading_prompts(prompts)
        self.assertEqual(len(ids), 12)
        self.assertEqual(ids, LQ.grading_prompts(prompts))
        by_id = {p['id']: p for p in prompts}
        arms = ['L0', 'L50']
        by_arm = {a: {i: fake_rec(a, i, text=f'{a} answer') for i in ids} for a in arms}
        packet, key = LQ.grading_packet(ids, arms, by_arm, by_id)
        self.assertEqual(len(packet), 24)
        self.assertTrue(all('arm' not in x and 'L0' not in x['item'] for x in packet))
        grades = {item: (5 if v['arm'] == 'L0' else 2) for item, v in key.items()}
        st = LQ.grade_stats(grades, key)
        self.assertEqual(st['L0'], dict(n=12, mean=5.0, low=0.0))
        self.assertEqual(st['L50'], dict(n=12, mean=2.0, low=1.0))

    def test_arm_table_and_page(self):
        by_id = {'a': dict(id='a', partition='train', domain='chat', prompt='hi <b>'),
                 'gsm8k:1': dict(id='gsm8k:1', partition='validation', answer='#### 7', prompt='q')}
        plan = [dict(arm='L0', level=0.0, temperature=0.0), dict(arm='L10', level=0.1, temperature=0.0)]
        by_arm = {'L0': {'a': fake_rec('L0', 'a', do=0), 'gsm8k:1': fake_rec('L0', 'gsm8k:1', 'validation',
                                                                              do=0, text='\\boxed{7}')},
                  'L10': {'a': fake_rec('L10', 'a', loop=True), 'gsm8k:1': fake_rec('L10', 'gsm8k:1', 'validation',
                                                                                  text='\\boxed{6}')}}
        scores = {('L10', 'a'): dict(nll_mean=1.0, nll_drafter_only=2.0, rare_rate=0.1)}
        t = LQ.arm_table(plan, by_arm, by_id, scores, {'L0': dict(n=2, mean=5.0, low=0.0)})
        self.assertEqual((t['L0']['correct'], t['L10']['correct']), (1, 0))
        self.assertTrue(t['L0']['passed'])
        self.assertFalse(t['L10']['passed'])
        self.assertEqual(t['L10']['loops'], 0.5)
        self.assertEqual(t['L10']['nll_drafter_only'], 2.0)
        md = LQ.table_md(t, *LQ.best_level(t))
        self.assertIn('Highest passing level: 0%', md)
        page = LQ.samples_page(['a'], ['L0', 'L10'], by_arm, by_id, {}, lambda tok: f'<{tok}>')
        self.assertIn('<mark>&lt;0&gt;</mark>', page)
        self.assertIn('hi &lt;b&gt;', page)

    def test_row_scores(self):
        import math
        lp = [math.log(0.5), math.log(1e-4), math.log(0.9)]
        s = LS.row_scores(lp, [1, 7])
        self.assertAlmostEqual(s['nll_mean'], -sum(lp) / 3, places=4)
        self.assertAlmostEqual(s['nll_drafter_only'], -math.log(1e-4), places=4)
        self.assertAlmostEqual(s['rare_rate'], 1 / 3, places=4)
        self.assertEqual(s['n_drafter_only'], 1)
        self.assertIsNone(LS.row_scores([], [])['nll_mean'])

    def test_output_logp_tiny(self):
        target, _ = tiny_pair(seed=1)
        prompt, out = [5, 9, 2], [7, 8, 11, 40]
        lp = LS.output_logp(target, prompt, out, chunk=3)
        with torch.no_grad():
            ref = target(torch.tensor([prompt + out])).logits[0].float().log_softmax(-1)
        exp = [float(ref[len(prompt) - 1 + i, t]) for i, t in enumerate(out)]
        for a, b in zip(lp, exp):
            self.assertAlmostEqual(a, b, places=4)


DATA = Path('/home/vipen/Documents/viplol/data/target-drift')
SWEEP_SRC = DATA / 'dspark-gapsweep-v1' / 'prompts.jsonl'
GAP_KEY = ROOT / 'results/dspark-ladder/gap/grading/key.json'


class TestGapSweep(unittest.TestCase):
    """2026-11-26 gap sweep: arm set, rule files, source guard, paired count, fixed blind-grade picks, prompt builder."""

    def test_sweep_arm_set(self):
        arms = {a['arm']: a for a in LD.resolve_arms({}, arms=LD.SWEEP_ARMS)}
        self.assertEqual(list(arms), ['L0', 'S2', 'S4', 'S6', 'S8', 'S12', 'S16'])
        self.assertTrue(all(a['temperature'] == 0.0 and not a['sampled'] for a in arms.values()))
        self.assertIsNone(arms['L0']['rule'])
        for g in (2, 4, 6, 8, 12, 16):
            c = ADM.AdmissionConfig.from_file(ROOT / arms[f'S{g}']['rule'])
            self.assertEqual((c.max_gap, c.budget_rate, c.budget_base, c.k_min, c.loop_guard, c.per_block),
                             (float(g), 0.3, 2, 0, 8, 16))
            self.assertEqual(arms[f'S{g}']['level'], 0.3)
        self.assertIs(LD.ARM_SETS['sweep'], LD.SWEEP_ARMS)

    def test_check_source(self):
        LD.check_source(dict(source_run='a'), 'a')
        LD.check_source(dict(), 'b')
        with self.assertRaises(SystemExit):
            LD.check_source(dict(source_run='a'), 'b')

    def test_paired_vs_l0(self):
        g = lambda v: dict(passed=v, kind='gsm8k', status='x')  # noqa: E731
        arm = {'a': g(True), 'b': g(False), 'c': g(True), 'd': g(False), 'e': g(True)}
        l0 = {'a': g(True), 'b': g(True), 'c': g(False), 'd': g(False)}
        self.assertEqual(LQ.paired_vs_l0(arm, l0), dict(n=4, both=1, l0_only=1, arm_only=1, neither=1))

    def test_reference_rows_do_not_change_grading_picks(self):
        base = ([dict(id=f'c{i}', partition='train', domain=d, prompt='p') for i, d in
                 enumerate(['chat'] * 5 + ['stem'] * 4 + ['math'] * 4 + ['code'] * 4)]
                + [dict(id=f'mbpp:train:{i}', partition='validation', domain='code', prompt='p') for i in range(3)]
                + [dict(id=f'gsm8k:train:{i}', partition='validation', domain='math', prompt='p') for i in range(3)]
                + [dict(id='alpaca:1', partition='validation', domain='general', prompt='p')])
        ref = ([dict(id=f'mbpp:validation:{i}', partition='reference', domain='code', prompt='p') for i in range(9)]
               + [dict(id=f'gsm8k:train:{100 + i}', partition='reference', domain='math', prompt='p') for i in range(9)])
        self.assertEqual(LQ.grading_prompts(base + ref), LQ.grading_prompts(base))

    def test_arm_table_paired_and_dev(self):
        by_id = {'gsm8k:1': dict(id='gsm8k:1', partition='validation', answer='#### 7', prompt='q'),
                 'gsm8k:2': dict(id='gsm8k:2', partition='reference', answer='#### 5', prompt='q'),
                 'gsm8k:3': dict(id='gsm8k:3', partition='reference', answer='#### 4', prompt='q')}
        plan = [dict(arm='L0', level=0.0, temperature=0.0), dict(arm='S8', level=0.3, temperature=0.0)]
        texts = dict(L0=dict(zip(by_id, ('\\boxed{7}', '\\boxed{5}', '\\boxed{0}'))),
                     S8=dict(zip(by_id, ('\\boxed{7}', '\\boxed{0}', '\\boxed{4}'))))
        by_arm = {a: {i: fake_rec(a, i, by_id[i]['partition'], text=t) for i, t in texts[a].items()} for a in texts}
        t = LQ.arm_table(plan, by_arm, by_id, {}, {})
        self.assertEqual((t['L0']['correct'], t['S8']['correct']), (2, 2))
        self.assertEqual((t['L0']['correct_dev'], t['S8']['correct_dev']), ('1/1', '1/1'))
        self.assertIsNone(t['L0']['paired_l0'])
        self.assertEqual(t['S8']['paired_l0'], dict(n=3, both=1, l0_only=1, arm_only=1, neither=0))
        md = LQ.table_md(t, *LQ.best_level(t))
        self.assertIn('| 1/1 | 1/1/1 |', md)

    @unittest.skipUnless(PILOT.is_file() and (DATA / 'fresh-pools' / 'math-train.jsonl').is_file(),
                         'pilot prompts and pools not on this machine')
    def test_prompt_builder_rebuilds_dev_rows(self):
        """The 8 GSM8K, 8 MATH and 16 MBPP dev rows of the pilot are rebuilt byte for byte (prompt, input_ids)."""
        import gap_sweep_prompts as G
        import common
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(common.BASE))
        dev = [r for r in LD.read_jsonl(PILOT) if r['partition'] != 'train']
        gsm = G.load_arrow(G.pinned_arrow('gsm8k', 'main', 'train'))
        san = G.load_arrow(G.pinned_arrow('mbpp', 'sanitized', 'train'))
        pool = {r['id']: r for r in LD.read_jsonl(DATA / 'fresh-pools' / 'math-train.jsonl')}
        n = dict(gsm8k=0, math=0, mbpp=0)
        for r in dev:
            head, _, idx = r['id'].partition(':')
            if head == 'gsm8k':
                x = G.gsm8k_row(int(idx.split(':')[1]), gsm[int(idx.split(':')[1])], tok, 'validation')
            elif head == 'math':
                x = G.math_row(pool[r['id']], tok, 'validation')
            elif head == 'mbpp':
                i = int(idx.split(':')[1])
                x = G.mbpp_row('sanitized', 'train', i, san[i], tok, 'validation')
                self.assertEqual((x['test_list'], x['test_setup_code']), (r['test_list'], r['test_setup_code']))
            else:
                continue
            n[head] += 1
            self.assertEqual((x['id'], x['prompt'], x['input_ids'], x['answer']),
                             (r['id'], r['prompt'], r['input_ids'], r['answer']))
        self.assertEqual(n, dict(gsm8k=8, math=8, mbpp=16))
        with self.assertRaises(ValueError):
            G.pinned_arrow('gsm8k', 'main', 'test')

    @unittest.skipUnless(SWEEP_SRC.is_file() and PILOT.is_file(), 'sweep prompts not on this machine')
    def test_sweep_source_run(self):
        raw, pilot = SWEEP_SRC.read_bytes(), PILOT.read_bytes()
        self.assertTrue(raw.startswith(pilot))
        rows = LD.read_jsonl(SWEEP_SRC)
        ref = [r for r in rows if r['partition'] == 'reference']
        self.assertEqual(len(rows), len(LD.read_jsonl(PILOT)) + 150)
        self.assertEqual(sorted({LQ.ref_kind(r) for r in ref}), ['gsm8k', 'math', 'mbpp'])
        for k in ('gsm8k', 'math', 'mbpp'):
            self.assertEqual(sum(1 for r in ref if LQ.ref_kind(r) == k), 50)
        old_ids = {r['id'] for r in LD.read_jsonl(PILOT)}
        co = DATA / 'co-align-v1' / 'prompts.jsonl'
        if co.is_file():
            old_ids |= {r['id'] for r in LD.read_jsonl(co)}
        self.assertFalse(old_ids & {r['id'] for r in ref})
        self.assertEqual(len({r['id'] for r in rows}), len(rows))
        sel = LD.select_prompts(rows)
        self.assertEqual(sel[:176], LD.select_prompts(LD.read_jsonl(PILOT)))
        self.assertEqual(len(sel), 326)
        if GAP_KEY.is_file():
            self.assertEqual(LQ.grading_prompts(sel), json.loads(GAP_KEY.read_text())['prompts'])


if __name__ == '__main__':
    unittest.main()
