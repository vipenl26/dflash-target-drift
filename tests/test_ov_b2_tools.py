"""Overnight 2026-10-29, agent B2: decision logic of steps 50 (refit pick) and 90 (speed plan), and G-PA helpers (CPU)."""
from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import ov_b2_refit as RF
import ov_b2_speed_plan as SP
import ov_b2_pa_summary as PS


def write(d, name, obj):
    p = Path(d) / 'decisions' / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


class RefitPick(unittest.TestCase):
    def test_skip_rules(self):
        with tempfile.TemporaryDirectory() as o:
            self.assertIsNone(RF.pick(o, '/m')[0])                      # no G-P
            write(o, 'G-P.json', dict(verdict='NO-GO'))
            plan, reason = RF.pick(o, '/m')
            self.assertIsNone(plan)
            self.assertIn('NO-GO', reason)
            write(o, 'G-P.json', dict(verdict='GO'))
            self.assertIsNone(RF.pick(o, '/m')[0])                      # no G-T file
            write(o, 'G-T-T1-sel-lora.json', dict(S1=dict(rounds_ratio=0.99)))
            write(o, 'G-T-T3-sel-full.json', dict(S1=dict(rounds_ratio=0.985)))
            self.assertIsNone(RF.pick(o, '/m')[0])                      # best 0.985 > 0.98
            write(o, 'G-T-T2-rand-lora.json', dict(S1=dict(rounds_ratio=0.97)))
            plan, _ = RF.pick(o, '/m')
            self.assertEqual((plan['arm'], plan['kind'], plan['path']), ('T2-rand-lora', 'target_adapter', '/m/T2-rand-lora'))
            write(o, 'G-T-T3-sel-full.json', dict(S1=dict(rounds_ratio=0.95)))
            plan, _ = RF.pick(o, '/m')
            self.assertEqual((plan['arm'], plan['kind']), ('T3-sel-full', 'target_checkpoint'))

    def test_smoke_selection_keeps_evaluation_rows(self):
        rows = [dict(id=i, partition='validation' if i % 50 == 7 else 'train') for i in range(400)]
        self.assertEqual(len(RF.selected(rows, 4)), 400)
        sel = RF.selected(rows, 4, 2)
        self.assertEqual({i for i, _ in sel}, set(range(8)) | {i for i in range(400) if i % 50 == 7})


class SpeedPlan(unittest.TestCase):
    def test_only_full_passes_count(self):
        with tempfile.TemporaryDirectory() as o:
            spec, arms, _ = SP.plan(o, '/m', '/auf')
            self.assertEqual((spec, arms), ([], []))
            for name, v in (('G-T-F1-oldfull.json', 'FAIL'), ('G-R-R1-relaxcut.json', 'PASS-MATH-ONLY'),
                            ('G-R-R2-relaxset.json', 'INCOMPLETE'), ('G-PA.json', 'INCOMPLETE')):
                write(o, name, dict(verdict=v))
            self.assertEqual(SP.plan(o, '/m', '/auf')[0], [])
            write(o, 'G-PA.json', dict(verdict='PASS'))
            write(o, 'G-R-R2-relaxset.json', dict(verdict='PASS'))
            write(o, 'G-T-F1-oldfull.json', dict(verdict='PASS'))
            spec, arms, _ = SP.plan(o, '/m', '/auf')
            self.assertEqual(arms, ['strict', 'hook-strict', 'delta-4', 'auf-delta4', 'F1-oldfull', 'R2-relaxset-delta4',
                                    'PA-delta4'])
            by = {s['name']: s for s in spec}
            self.assertEqual(by['F1-oldfull']['target_checkpoint'], '/m/F1-oldfull')
            self.assertEqual(by['F1-oldfull']['reference'], 'strict')
            self.assertEqual(by['R2-relaxset-delta4']['drafter'], '/m/R2-relaxset/checkpoint-006280')
            self.assertEqual(by['R2-relaxset-delta4']['reference'], 'auf-delta4')
            self.assertEqual(by['auf-delta4']['drafter'], '/auf')
            self.assertIsNone(by['auf-delta4']['reference'])
            self.assertTrue(by['PA-delta4']['post_answer'])
            self.assertEqual(by['PA-delta4']['reference'], 'delta-4')


STACK = dict(verdict='REPORT', post_hoc=True, plan='docs/overnight-2026-10-29-plan.md section 8')


def plan_main(o, auf, *extra):
    """SP.main plan with the outputs in o; (exit code, stdout)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = SP.main(['plan', '--o', str(o), '--models', '/m', '--auf', str(auf), '--out', str(Path(o) / 'spec.json'),
                      '--arms-out', str(Path(o) / 'arms.txt'), *extra])
    return rc, buf.getvalue()


class SpeedPlanStack(unittest.TestCase):
    """Plan section 8: the post-hoc arm STACK (auf-strict, auf-delta4) runs with or without a pre-registered pass."""

    def test_stack_without_a_pass(self):
        with tempfile.TemporaryDirectory() as o:
            for name, v in (('G-R-R1-relaxcut.json', 'FAIL'), ('G-R-R2-relaxset.json', 'FAIL'), ('G-PA.json', 'FAIL')):
                write(o, name, dict(verdict=v))
            write(o, 'STACK.json', STACK)
            spec, arms, notes = SP.plan(o, '/m', '/auf')
            self.assertEqual(arms, ['strict', 'hook-strict', 'delta-4', 'auf-strict', 'auf-delta4'])
            self.assertIn('STACK: REPORT', notes)
            by = {s['name']: s for s in spec}
            self.assertEqual(set(by), {'auf-strict', 'auf-delta4'})
            self.assertEqual((by['auf-strict']['rule'], by['auf-delta4']['rule']), ('strict', 'delta-4-k1-m2-ledger'))
            for s in spec:
                self.assertEqual(s['drafter'], '/auf')
                self.assertTrue(s['post_hoc'])
                self.assertIsNone(s['gate'])
                self.assertIsNone(s['reference'])        # not a pre-registered candidate
                self.assertIsNone(s['target_adapter'])
                self.assertIsNone(s['target_checkpoint'])
                self.assertFalse(s['post_answer'])
                self.assertEqual(s['compare_with'][:2], ['strict', 'delta-4'])
            self.assertEqual(by['auf-strict']['compare_with'], ['strict', 'delta-4', 'hook-strict'])
            self.assertEqual(by['auf-delta4']['compare_with'], ['strict', 'delta-4'])

    def test_no_stack_and_no_pass_is_skip(self):
        with tempfile.TemporaryDirectory() as o, tempfile.TemporaryDirectory() as auf:
            write(o, 'G-PA.json', dict(verdict='FAIL'))
            rc, text = plan_main(o, auf)
            self.assertEqual(rc, 3)
            self.assertIn('SKIP: no arm passed', text)
            self.assertFalse((Path(o) / 'spec.json').exists())
            self.assertFalse((Path(o) / 'arms.txt').exists())
            write(o, 'STACK.json', dict(STACK, verdict='HOLD'))      # another verdict is not a trigger
            self.assertEqual(plan_main(o, auf)[0], 3)
            write(o, 'STACK.json', STACK)
            rc, text = plan_main(o, auf)
            self.assertEqual(rc, 0)
            self.assertEqual((Path(o) / 'arms.txt').read_text(), 'strict hook-strict delta-4 auf-strict auf-delta4\n')
            self.assertIn('arms: strict hook-strict delta-4 auf-strict auf-delta4', text)
            self.assertIn('STACK (post-hoc, no gate): auf-strict auf-delta4', text)
            spec = json.loads((Path(o) / 'spec.json').read_text())
            self.assertEqual([s['name'] for s in spec], ['auf-strict', 'auf-delta4'])
            self.assertEqual(spec[0]['drafter'], auf)

    def test_stack_does_not_change_the_pre_registered_arms(self):
        with tempfile.TemporaryDirectory() as o:
            write(o, 'G-PA.json', dict(verdict='PASS'))
            write(o, 'G-R-R2-relaxset.json', dict(verdict='PASS'))
            write(o, 'G-T-F1-oldfull.json', dict(verdict='PASS'))
            before_spec, before_arms, _ = SP.plan(o, '/m', '/auf')
            self.assertFalse(any('post_hoc' in s or 'compare_with' in s for s in before_spec))
            write(o, 'STACK.json', STACK)
            spec, arms, _ = SP.plan(o, '/m', '/auf')
            # the pre-registered order stays; auf-strict (STACK) is added once, auf-delta4 is not duplicated
            self.assertEqual(arms, ['strict', 'hook-strict', 'delta-4', 'auf-delta4', 'auf-strict', 'F1-oldfull',
                                    'R2-relaxset-delta4', 'PA-delta4'])
            self.assertEqual(len(arms), len(set(arms)))
            by = {s['name']: s for s in spec}
            for s in before_spec:
                if s['name'] == 'auf-delta4':           # the shared reference entry only gets the STACK fields
                    extra = {k: v for k, v in by[s['name']].items() if k not in s}
                    self.assertEqual(set(extra), {'post_hoc', 'stack', 'compare_with'})
                    self.assertEqual({k: by[s['name']][k] for k in s}, s)
                else:
                    self.assertEqual(by[s['name']], s)
            self.assertIsNone(by['auf-delta4']['reference'])
            self.assertEqual(by['R2-relaxset-delta4']['reference'], 'auf-delta4')


SPEEDS = {'strict': 400.0, 'hook-strict': 392.0, 'delta-4': 440.0, 'auf-strict': 424.0, 'auf-delta4': 480.0,
          'PA-delta4': 450.0}
LENGTH = {'auf-delta4': 0.9}


def fake_speed_run(d, arms, sets=(('gsm8k', 4), ('mbpp', 4)), passes=3, t0=1000.0):
    """A speed output directory (records, schedule, manifest, events) where each arm decodes at SPEEDS[arm] tok/s."""
    import numpy as np
    recs, t = [], t0
    for k in range(passes):
        for name, n in sets:
            for i in range(n):
                for arm in arms:
                    tokens = int(round((60 + 10 * i) * LENGTH.get(arm, 1.0)))
                    sec = tokens / SPEEDS[arm]
                    rounds = -(-tokens // 5)
                    recs.append({'arm': arm, 'pass': k, 'set': name, 'index': i, 'turn': 1, 'gid': i,
                                 'input_hash': f'{name}-{i}', 'output_ids': [(i + j) % 90 for j in range(tokens)],
                                 'output_tokens': tokens, 'wall_seconds': sec, 't_start_unix': t, 't_end_unix': t + sec,
                                 'tpot_seconds': sec / tokens, 'ttft_seconds': 0.01, 'rounds': rounds,
                                 'acceptance_lengths': [tokens // rounds] * rounds, 'admission': None})
                    t += sec + 0.01
    t1 = recs[-1]['t_end_unix']
    samples = [dict(kind='sample', t=float(x), ok=True, bad=[], own_seen=True, sm_clock_mhz=2400.0, temp_c=60.0,
                    power_w=300.0, load1=3.0) for x in np.arange(t0 - 0.5, t1 + 1.0, 0.5)]
    events = [dict(kind='start', t=t0 - 100, exclusive=True), dict(kind='gate-open', t=t0 - 60),
              dict(kind='models-loaded', t=t0 - 30)] + samples
    manifest = dict(gpu='test', host='h', watcher=dict(seconds=0.5),
                    settings=dict(passes=passes, ar_passes=0, max_new_tokens=2048, warmup_tokens=2048,
                                  arms=['ar'] + list(arms)), arms={a: {} for a in arms if a != 'strict'})
    sched = [{'seq': n, 'pass': r['pass'], 'set': r['set'], 'index': r['index'], 'turn': r['turn'], 'arm': r['arm'],
              'gid': r['gid'], 'slot': 0, 'position': 0} for n, r in enumerate(recs)]
    d = Path(d)
    (d / 'manifest.json').write_text(json.dumps(manifest))
    (d / 'schedule.json').write_text(json.dumps(dict(calls=sched)))
    (d / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
    (d / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))


class SpeedSummaryStack(unittest.TestCase):
    def summary(self, decisions):
        with tempfile.TemporaryDirectory() as o:
            for name, obj in decisions.items():
                write(o, name, obj)
            spec, arms, _ = SP.plan(o, '/m', '/auf')
            run = Path(o) / 'speed'
            run.mkdir()
            fake_speed_run(run, arms)
            (Path(o) / 'spec.json').write_text(json.dumps(spec))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = SP.main(['summary', '--input-dir', str(run), '--spec', str(Path(o) / 'spec.json'),
                              '--fullset-dir', str(Path(o) / 'nofull'), '--output', str(Path(o) / 'speed.json'),
                              '--report-json', str(Path(o) / 'report.json'), '--resamples', '200'])
            self.assertEqual(rc, 0)
            return json.loads((Path(o) / 'speed.json').read_text()), buf.getvalue()

    def check_rows(self, dec):
        ph = dec['post_hoc']
        self.assertTrue(ph['post_hoc'])
        self.assertIsNone(ph['gate'])
        self.assertEqual(ph['arm'], 'STACK')
        rows = {(r['candidate'], r['reference']): r for r in ph['rows']}
        self.assertEqual(set(rows), {('auf-strict', 'strict'), ('auf-strict', 'delta-4'), ('auf-strict', 'hook-strict'),
                                     ('auf-delta4', 'strict'), ('auf-delta4', 'delta-4')})
        for (cand, ref), r in rows.items():
            self.assertTrue(r['post_hoc'])
            self.assertIsNone(r['gate'])
            t, w, n = r['throughput_vs_reference'], r['wall_time_vs_reference'], r['length_vs_reference']
            self.assertEqual((t['num'], t['den'], t['prompts']), (cand, ref, 8))
            self.assertAlmostEqual(t['ratio'], SPEEDS[cand] / SPEEDS[ref])
            self.assertEqual(set(t['per_set']), {'gsm8k', 'mbpp'})
            self.assertLessEqual(t['ci'][0], t['ratio'] + 1e-9)
            self.assertGreaterEqual(t['ci'][1], t['ratio'] - 1e-9)
            self.assertAlmostEqual(w['ratio'], n['ratio'] * SPEEDS[ref] / SPEEDS[cand], places=6)
            self.assertNotIn('clean_prompts_throughput_vs_reference', r)
        self.assertAlmostEqual(rows[('auf-strict', 'strict')]['length_vs_reference']['ratio'], 1.0)
        self.assertAlmostEqual(rows[('auf-delta4', 'delta-4')]['length_vs_reference']['ratio'], 0.9, places=2)
        self.assertIn('note', rows[('auf-strict', 'hook-strict')])
        return rows

    def test_stack_only(self):
        dec, text = self.summary({'G-PA.json': dict(verdict='FAIL'), 'STACK.json': STACK})
        self.assertEqual(dec['candidates'], {})
        self.assertEqual(dec['status'], 'FINAL')
        self.check_rows(dec)
        self.assertIn('post-hoc STACK auf-delta4 / delta-4: throughput x1.0909', text)
        self.assertIn('wall time x', text)

    def test_stack_beside_a_pre_registered_candidate(self):
        dec, _ = self.summary({'G-PA.json': dict(verdict='PASS'), 'STACK.json': STACK})
        self.assertEqual(set(dec['candidates']), {'PA-delta4'})
        pa = dec['candidates']['PA-delta4']
        self.assertEqual((pa['gate'], pa['reference']), ('G-PA', 'delta-4'))
        self.assertAlmostEqual(pa['throughput_vs_reference']['ratio'], 450.0 / 440.0)
        self.check_rows(dec)

    def test_no_stack_no_post_hoc_section(self):
        dec, text = self.summary({'G-PA.json': dict(verdict='PASS')})
        self.assertNotIn('post_hoc', dec)
        self.assertEqual(set(dec['candidates']), {'PA-delta4'})
        self.assertNotIn('STACK', text)


class PaSummaryHelpers(unittest.TestCase):
    def test_ratio_and_parse(self):
        r = PS.ratio_boot({'a': [(2, 4), (2, 4)], 'b': [(1, 2)]}, resamples=200)
        self.assertAlmostEqual(r['ratio'], 0.5)
        self.assertEqual(r['ci'], [0.5, 0.5])
        d = PS.mean_diff_boot({'a': [(3.0, 3, 1.0, 2)]}, resamples=50)
        self.assertAlmostEqual(d['diff'], 0.5)
        self.assertTrue(PS.tail_parses('\n\nUsage:\n```python\nprint(1)\n```\n'))
        self.assertTrue(PS.tail_parses('\nno code here'))
        self.assertFalse(PS.tail_parses('\n```python\ndef f(:\n```\n'))


if __name__ == '__main__':
    unittest.main()
