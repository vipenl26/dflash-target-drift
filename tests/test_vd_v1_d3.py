"""vd-v1 D3: judge arms online (CPU, tiny models): the judge and token_class reach the hook, a theta = +inf judge
equals strict, arm loading with and without a spec, the omega-rank control, the N-arm speed schedule and report,
the judge parity check, the strict identity check and the grader with a second run directory."""
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import itertools
import json
import math
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import admission as A
import vd_v1_fullset as F
import vd_v1_speed as S
import vd_v1_speed_report as R
import vd_v1_d1_labels as L
import vd_v1_d3_parity as P
from dflash import model as M
from test_levers import tiny_models, VOCAB, BLOCK, HIDDEN, MASK
from test_vd_v1_fullset import cpu_generate

STOP = [48]
LOCAL = all(find_spec(m) is not None for m in ('vd_v1_fullset_grade', 'vd_v1_d2_judge', 'sklearn'))
D1_DEV = ROOT / 'results' / 'vd-v1-d1' / 'record' / 'dev'


def quiet(*args, **kwargs):
    pass


def token_class(tok):
    return int(tok) % 6


def tiny_mlp_judge(seed=0, hidden=HIDDEN, proj=4):
    """An MlpJudge on the scalars, the class one-hots and both hidden states (output 'value'), random weights."""
    rng = np.random.default_rng(seed)
    n = len(P.SCALARS)
    arrays = dict(scalar_mean=np.zeros(n), scalar_std=np.ones(n), h_t_mean=np.zeros(hidden), h_t_std=np.ones(hidden),
                  h_a_mean=np.zeros(hidden), h_a_std=np.ones(hidden), proj_t_w=rng.normal(size=(proj, hidden)),
                  proj_t_b=np.zeros(proj), proj_a_w=rng.normal(size=(proj, hidden)), proj_a_b=np.zeros(proj),
                  w0=rng.normal(size=(6, n + 12 + 2 * proj)), b0=np.zeros(6), w1=rng.normal(size=(1, 6)), b1=np.zeros(1))
    spec = dict(type='mlp', scalars=list(P.SCALARS), class_onehot=True, use_hidden=True, output='value', weights='unused')
    return A.MlpJudge(spec, arrays)


def judge_cfg(theta, name='judge', k_min=1):
    return A.AdmissionConfig(enabled=True, max_gap=8.0, per_block=2, k_min=k_min, theta=theta, budget_rate=0.028,
                             budget_base=2, name=name)


# ---------------------------------------------------------------------------
# admission.py: scored candidates, judge time, the linear judge
# ---------------------------------------------------------------------------

class AdmissionParts(unittest.TestCase):
    def test_walk_block_records_every_scored_candidate(self):
        exact = [1, 0, 1, 1, 0, 1, 0, 1]
        gap = [0.0, 0.5, 0.0, 0.0, 0.7, 0.0, 0.2, 0.0]
        cfg = judge_cfg(0.5)
        cfg.budget_base = 100
        scores = {1: 0.9, 4: 0.1}
        w = A.walk_block(exact, gap, cfg, score_fn=lambda t, o: scores[t])
        self.assertEqual([a['t'] for a in w['admissions']], [1])
        self.assertEqual([(s['t'], s['omega'], s['score'], s['admit']) for s in w['scored']],
                         [(1, 2, 0.9, True), (4, 1, 0.1, False)])
        self.assertNotIn('scored', A.walk_block(exact, gap, cfg))
        rec = A._round_record(w, 3)
        self.assertEqual(rec['scored'], w['scored'])
        self.assertNotIn('scored', A._round_record(A.walk_block(exact, gap, cfg), 3))

    def test_linear_judge(self):
        j = A.judge_from_spec(dict(type='linear', bias=0.5, weights=dict(omega=1.0, gap=-0.01)))
        self.assertIsInstance(j, A.LinearJudge)
        self.assertFalse(j.use_hidden)
        self.assertAlmostEqual(j(dict(omega=2, gap=3.0, class_c=1)), 0.5 + 2 - 0.03)
        with self.assertRaises(KeyError):
            j(dict(omega=2))
        with self.assertRaises(ValueError):
            A.judge_from_spec(dict(type='linear', weights={}))
        # omega first, then the lower gap (gap <= 8 nats never crosses an omega step)
        rank = A.judge_from_spec(dict(type='linear', weights=dict(omega=1.0, gap=-0.01)))
        self.assertGreater(rank(dict(omega=2, gap=8.0)), rank(dict(omega=1, gap=0.0)))
        self.assertGreater(rank(dict(omega=1, gap=0.5)), rank(dict(omega=1, gap=1.0)))

    def test_hook_counts_the_judge_time_and_scored_candidates(self):
        torch.manual_seed(7)
        logits = torch.randn(1, 16, 50)
        post = logits.argmax(-1)
        cand = post.clone()
        cand[0, 1:] = post[0, :-1]
        for t in (2, 6, 11):
            cand[0, t + 1] = (post[0, t] + 1) % 50
        hidden = (torch.randn(1, 16, 8),)
        calls = []

        def judge(feats):
            calls.append((feats['class_c'], feats['class_r']))
            return float(feats['omega'])
        hook = A.AdmissionHook(A.AdmissionConfig(max_gap=float('inf'), per_block=2, k_min=1, theta=3.5,
                                                 budget_base=100), judge=judge, token_class=token_class)
        hook(logits, cand, post, hidden)
        self.assertEqual(hook.judge_calls, len(calls))
        self.assertEqual(len(hook.rounds[0]['scored']), len(calls))
        self.assertGreater(hook.judge_seconds, 0.0)
        self.assertTrue(all(c >= 0 and r >= 0 for c, r in calls))
        hook.reset()
        self.assertEqual((hook.judge_calls, hook.judge_seconds, hook.rounds), (0, 0.0, []))
        plain = A.AdmissionHook(A.AdmissionConfig.delta(8.0, k_min=1, per_block=2))
        plain(logits, cand, post, hidden)
        self.assertEqual(plain.judge_calls, 0)
        self.assertNotIn('scored', plain.rounds[0])


# ---------------------------------------------------------------------------
# vd_v1_fullset.py: arms, judges, hooks, records (tiny models)
# ---------------------------------------------------------------------------

class FullsetJudgeArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cuda_before = torch.cuda.is_initialized()
        torch.manual_seed(31)
        cls.target, cls.draft = tiny_models()
        cls.generate = staticmethod(cpu_generate())
        g = torch.Generator().manual_seed(5)
        cls.prompts = []
        for i in range(6):
            ids = torch.randint(0, VOCAB - 2, (1, 5 + i % 3), generator=g)
            cls.prompts.append(dict(dataset='seta', index=i, input_ids=ids, input_hash=F.input_hash(ids),
                                    input_tokens=ids.shape[1]))
        cls.seen = []

        def recording_judge(feats):
            cls.seen.append((feats['class_c'], feats['class_r'], feats['h_t'].shape))
            return float(feats['omega']) - 0.01 * float(feats['gap'])

        cls.linear = A.judge_from_spec(dict(type='linear', weights=dict(omega=1.0, gap=-0.01)))
        cls.arms = {'strict': A.AdmissionConfig.strict(), 'judge-inf': judge_cfg(math.inf, 'judge-inf'),
                    'omega-rank': judge_cfg(1.5, 'omega-rank'), 'delta-8': A.AdmissionConfig.delta(8.0, 1, 2, True)}
        cls.judges = {'strict': None, 'judge-inf': recording_judge, 'omega-rank': cls.linear, 'delta-8': None}
        cls.tmp = Path(tempfile.mkdtemp(prefix='vd-d3-full-'))
        F.run_loop(cls.target, cls.draft, cls.prompts, cls.arms, cls.tmp / 'run', max_new_tokens=40,
                   stop_token_ids=STOP, block_size=BLOCK, generate=cls.generate, log=quiet, judges=cls.judges,
                   token_class=token_class)
        cls.records = {}
        for path in sorted((cls.tmp / 'run').glob('*/*.jsonl')):
            for line in path.read_text().splitlines():
                rec = json.loads(line)
                cls.records[(rec['arm'], rec['index'])] = rec

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_judge_and_token_class_reach_the_hook(self):
        hooks = F.make_hooks(self.arms, self.judges, token_class)
        self.assertIs(hooks['judge-inf'].judge, self.judges['judge-inf'])
        self.assertIs(hooks['judge-inf'].token_class, token_class)
        self.assertIs(hooks['omega-rank'].judge, self.linear)
        self.assertIsNone(hooks['strict'].judge)
        self.assertIsNone(hooks['strict'].token_class)
        self.assertIsNone(hooks['delta-8'].token_class)
        with self.assertRaises(ValueError):
            F.make_hooks(self.arms, self.judges, None)
        self.assertEqual(set(F.make_hooks(self.arms).keys()), set(self.arms))  # no judges: as before
        # The run gave the judge the token classes (not -1) and the hidden states.
        self.assertGreater(len(self.seen), 0)
        self.assertTrue(all(c >= 0 and r >= 0 and shape == (HIDDEN,) for c, r, shape in self.seen))

    def test_theta_inf_judge_equals_strict(self):
        scored = 0
        for p in self.prompts:
            strict, inf = self.records[('strict', p['index'])], self.records[('judge-inf', p['index'])]
            self.assertEqual(inf['output_ids'], strict['output_ids'])
            self.assertEqual(inf['acceptance_lengths'], strict['acceptance_lengths'])
            self.assertEqual(inf['admission']['admissions'], 0)
            entries = [s for r in inf['scored'] for s in r['scored']]
            self.assertTrue(all(not s['admit'] for s in entries))
            self.assertEqual(inf['judge']['calls'], len(entries))
            scored += len(entries)
        self.assertGreater(scored, 0)

    def test_judge_arm_equals_admitted_decoder_and_admits(self):
        admitted = 0
        for p in self.prompts:
            rec = self.records[('omega-rank', p['index'])]
            with torch.no_grad():
                out, rounds = A.admitted_speculative(self.target, self.draft, p['input_ids'], 40, torch.tensor(STOP),
                                                     self.arms['omega-rank'], judge=self.linear, token_class=token_class)
            self.assertEqual(rec['output_ids'], out[0, p['input_tokens']:].tolist())
            n = sum(len(r['admissions']) for r in rounds)
            self.assertEqual(rec['admission']['admissions'], n)
            for r in rec['scored']:
                for s in r['scored']:
                    self.assertEqual(s['admit'], s['score'] >= self.arms['omega-rank'].theta)
            admitted += n
        self.assertGreater(admitted, 0)

    def test_record_keys(self):
        for (arm, _), rec in self.records.items():
            want = F.RECORD_KEYS + (F.JUDGE_RECORD_KEYS if self.judges[arm] is not None else ())
            self.assertEqual(tuple(rec), want, arm)

    def test_identity_check(self):
        other = self.tmp / 'other'
        shutil.copytree(self.tmp / 'run', other)
        res = F.identity_check(self.tmp / 'run', other, ['strict'], self.prompts)
        self.assertEqual((res['compared'], res['equal'], res['mismatches'], res['missing']), (6, 6, [], []))
        path = other / 'strict' / 'seta.shard0of1.jsonl'
        lines = path.read_text().splitlines()
        rec = json.loads(lines[2])
        rec['output_ids'][3] = (rec['output_ids'][3] + 1) % 90
        lines[2] = json.dumps(rec)
        path.write_text('\n'.join(lines[:-1]) + '\n')  # one changed output and one missing prompt
        res = F.identity_check(self.tmp / 'run', other, ['strict'], self.prompts)
        self.assertEqual(res['compared'], 5)
        self.assertEqual(res['mismatches'], [['strict', 'seta', 2, 3, len(rec['output_ids']), len(rec['output_ids'])]])
        self.assertEqual(res['missing'], [['strict', 'seta', 5]])

    def test_runs_do_not_touch_cuda(self):
        if not self.cuda_before:
            self.assertFalse(torch.cuda.is_initialized())


class ArmLoading(unittest.TestCase):
    def test_real_configs_with_and_without_spec(self):
        names = ['strict', 'delta-4-k1-m2-ledger', 'judge-A_v', 'judge-B_v', 'omega-rank-k1-m2-ledger']
        arms = F.load_arms(names)
        judges, info = F.load_judges(arms)
        self.assertEqual(list(judges), names)
        self.assertIsNone(judges['strict'])
        self.assertIsNone(judges['delta-4-k1-m2-ledger'])
        self.assertIsInstance(judges['judge-A_v'], A.MlpJudge)
        self.assertFalse(judges['judge-A_v'].use_hidden)
        self.assertIsInstance(judges['judge-B_v'], A.MlpJudge)
        self.assertTrue(judges['judge-B_v'].use_hidden)
        self.assertIsInstance(judges['omega-rank-k1-m2-ledger'], A.LinearJudge)
        self.assertEqual(set(info), {'judge-A_v', 'judge-B_v', 'omega-rank-k1-m2-ledger'})
        self.assertEqual(info['judge-B_v']['weights_file'], 'configs/vd-v1/judge-B_v.npz')
        self.assertEqual(info['judge-B_v']['weights_sha256'], F.file_sha256(ROOT / 'configs/vd-v1/judge-B_v.npz'))
        self.assertEqual(info['judge-A_v']['spec_sha256'], F.file_sha256(ROOT / 'configs/vd-v1/judge-A_v.spec.json'))
        self.assertNotIn('weights_file', info['omega-rank-k1-m2-ledger'])
        for name in ('judge-A_v', 'judge-B_v', 'omega-rank-k1-m2-ledger'):
            cfg = arms[name]
            self.assertEqual((cfg.enabled, cfg.max_gap, cfg.per_block, cfg.k_min, cfg.budget_rate, cfg.budget_base),
                             (True, 8.0, 2, 1, 0.028, 2))
        # speed arm names map to the same configs
        configs = S.load_configs(S.D3_ARMS)
        self.assertEqual(list(configs), list(S.D3_ARMS[1:]))
        sj, sinfo = S.load_judges(configs)
        self.assertIsNone(sj['hook-strict'])
        self.assertIsInstance(sj['omega-rank'], A.LinearJudge)
        self.assertEqual(sinfo['judge-B_v']['spec_file'], 'configs/vd-v1/judge-B_v.spec.json')
        self.assertEqual(list(S.load_configs()), ['hook-strict', 'delta-4'])  # default unchanged

    def test_missing_spec_stops_and_fixed_rules_need_none(self):
        tmp = Path(tempfile.mkdtemp(prefix='vd-d3-arms-'))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / 'needs-judge.json').write_text(json.dumps(judge_cfg(2.5, 'needs-judge').to_dict()))
        (tmp / 'fixed.json').write_text(json.dumps(A.AdmissionConfig.delta(4.0, 1, 2, True).to_dict()))
        (tmp / 'with-spec.json').write_text(json.dumps(judge_cfg(0.98, 'with-spec').to_dict()))
        (tmp / 'with-spec.spec.json').write_text(json.dumps(dict(type='linear', weights=dict(omega=1.0))))
        with mock.patch.object(F, 'ARM_DIR', str(tmp)):
            judges, info = F.load_judges(F.load_arms(['fixed', 'with-spec']))
            self.assertIsNone(judges['fixed'])
            self.assertIsInstance(judges['with-spec'], A.LinearJudge)
            self.assertEqual(info['with-spec']['type'], 'linear')
            with self.assertRaises(FileNotFoundError):
                F.load_judges(F.load_arms(['needs-judge']))

    def test_manifest_has_judges_only_with_a_judge_arm(self):
        a = SimpleNamespace(datasets=['gsm8k'], arms=['strict'], max_new_tokens=2048, num_shards=3, limit=None)
        sets = {'gsm8k': dict(revision='r', lines=1)}
        with mock.patch.object(torch.cuda, 'get_device_name', return_value='test-gpu'):
            plain = F.build_manifest(a, {'strict': A.AdmissionConfig.strict()}, sets, [1], 'v')
            judged = F.build_manifest(a, {'strict': A.AdmissionConfig.strict()}, sets, [1], 'v',
                                      {'j': dict(spec_file='x')})
        self.assertNotIn('judges', plain)
        self.assertNotIn('token_class', plain['settings'])
        self.assertEqual(judged['judges'], {'j': dict(spec_file='x')})
        self.assertEqual(judged['settings']['token_class'], F.TOKEN_CLASS)
        tmp = Path(tempfile.mkdtemp(prefix='vd-d3-man-'))
        self.addCleanup(shutil.rmtree, tmp, True)
        F.ensure_manifest(tmp / 'manifest.json', plain)
        F.ensure_manifest(tmp / 'manifest.json', dict(plain, started_utc='later'))  # an old run resumes
        with self.assertRaises(F.ManifestMismatch):
            F.ensure_manifest(tmp / 'manifest.json', judged)

    def test_fullset_arguments(self):
        a = F.parse_args([])
        self.assertEqual((a.identity_dir, a.identity_arms), (None, []))
        for bad in (['--identity-arms', 'strict'], ['--identity-dir', 'x'],
                    ['--identity-dir', 'x', '--identity-arms', 'judge-A_v'],
                    ['--identity-dir', 'results/vd-v1-fullset', '--identity-arms', 'strict']):
            with self.assertRaises(SystemExit):
                F.parse_args(bad)
        a = F.parse_args(['--arms', 'strict', 'judge-A_v', '--identity-dir', 'results/vd-v1-fullset',
                          '--identity-arms', 'strict', '--output-dir', 'results/vd-v1-d3-smoke'])
        self.assertEqual(a.identity_arms, ['strict'])


# ---------------------------------------------------------------------------
# The omega-rank control (needs the D1 dev files, local only)
# ---------------------------------------------------------------------------

@unittest.skipUnless(LOCAL and D1_DEV.is_dir(), 'needs the D2 script and the D1 dev records')
class OmegaRank(unittest.TestCase):
    def test_theta_matches_the_gate_count_on_dev(self):
        import vd_v1_d3_omega_rank as O
        res = O.build(ROOT / 'results' / 'vd-v1-d1', ROOT / 'configs' / 'vd-v1')
        self.assertEqual((res['n_dev'], res['n_gap4'], res['n_at_theta']), (732, 609, 609))
        cfg = A.AdmissionConfig.from_file(ROOT / 'configs' / 'vd-v1' / 'omega-rank-k1-m2-ledger.json')
        self.assertEqual(cfg.theta, res['theta'])
        self.assertEqual(O.check(ROOT / 'configs' / 'vd-v1', res), [])
        # every candidate with omega >= 2 is admitted; omega 1 only below a gap cut
        for omega, (chosen, total) in res['admitted_by_omega'].items():
            if omega >= 2:
                self.assertEqual(chosen, total)
        self.assertEqual(res['gap_cut_at_lowest_omega']['omega'], 1)
        spec = json.loads((ROOT / 'configs' / 'vd-v1' / 'omega-rank-k1-m2-ledger.spec.json').read_text())
        self.assertIn('POST-HOC', spec['note'])


# ---------------------------------------------------------------------------
# vd_v1_speed.py: N-arm schedule, arguments, judge arms in the timed loop
# ---------------------------------------------------------------------------

def speed_prompts(sizes=(('gsm8k', 10), ('mt-bench', 2)), seed=5):
    g = torch.Generator().manual_seed(seed)
    prompts = []
    for name, n in sizes:
        for i in range(n):
            ids = torch.randint(0, VOCAB - 2, (1, 5 + len(prompts) % 3), generator=g)
            turns = ['first', 'second'] if name == 'mt-bench' else ['only']
            prompts.append(dict(set=name, index=i, line=100 + i, gid=len(prompts), turns=turns, input_ids=ids,
                                input_hash=S.F.input_hash(ids), input_tokens=int(ids.shape[1])))
    return prompts


class SpeedSchedule(unittest.TestCase):
    def test_default_three_arm_order_is_the_d4_order(self):
        for g in range(24):
            for k in range(4):
                old = tuple(S.DFLASH_ARMS[i] for i in S.LATIN[g % 2][(g // 2 + k) % 3])
                self.assertEqual(S.arm_order(g, k), old)
                self.assertEqual(S.arm_order(g, k, S.DFLASH_ARMS, 3), old)
                self.assertEqual(S.arm_order(g, 0, S.DFLASH_ARMS, 1), tuple(S.DFLASH_ARMS[i] for i in S.LATIN[g % 2][(g // 2) % 3]))

    def test_williams_squares(self):
        for n in (2, 4, 6, 8):
            sq = S.williams_square(n)
            self.assertTrue(all(sorted(row) == list(range(n)) for row in sq))
            self.assertTrue(all(sorted(col) == list(range(n)) for col in zip(*sq)))
            pairs = [(row[j], row[j + 1]) for row in sq for j in range(n - 1)]
            self.assertEqual(len(set(pairs)), n * (n - 1))  # each ordered pair adjacent once
        a, b = S.latin_squares(5)
        self.assertEqual(b, tuple(tuple(reversed(r)) for r in a))
        self.assertIs(S.latin_squares(3), S.LATIN)

    def test_six_arm_schedule_is_balanced(self):
        prompts = speed_prompts((('gsm8k', 10), ('mt-bench', 2)))
        sched = S.build_schedule(prompts, 3, 0, 0, S.D3_ARMS)
        self.assertFalse(any(c['arm'] == 'ar' for c in sched))
        self.assertEqual(set(S.schedule_arms(sched)), set(S.D3_ARMS))
        self.assertEqual(len(sched), 3 * 6 * sum(len(p['turns']) for p in prompts))
        for k in range(3):  # every 6 consecutive prompt ids: each arm once in each position
            for start in (0, 6):
                orders = [S.arm_order(g, k, S.D3_ARMS, 3) for g in range(start, start + 6)]
                for pos in range(6):
                    self.assertEqual(sorted(o[pos] for o in orders), sorted(S.D3_ARMS))
        counts, latin = S.balance(sched)
        self.assertFalse(latin)  # 3 passes cannot put 6 arms in all 6 positions
        self.assertEqual(set(counts.values()), {6})  # 12 prompts x 3 passes / 6 positions
        self.assertLessEqual(S.position_spread(sched), 1)  # 3 different positions per prompt and arm
        for p in prompts:
            for arm in S.D3_ARMS:
                pos = [c['position'] for c in sched if c['gid'] == p['gid'] and c['arm'] == arm and c['turn'] == 1]
                self.assertEqual(len(set(pos)), 3)
        pairs = S.adjacency_counts(sched)
        self.assertEqual(len(pairs), 30)  # every ordered pair of the 6 arms occurs next to each other
        self.assertEqual(sorted(S.balance(S.build_schedule(prompts, 3, 1, 0))[0].values()), [12] * 9)
        self.assertTrue(S.balance(S.build_schedule(prompts, 3, 1, 0))[1])
        six = S.build_schedule(prompts, 6, 0, 0, S.D3_ARMS)
        self.assertTrue(S.balance(six)[1])  # 6 passes: every position once per prompt

    def test_speed_arguments(self):
        a = S.parse_args([])
        self.assertEqual(a.arms, list(S.DFLASH_ARMS))
        self.assertEqual(S.run_arms(a), S.ARMS)
        self.assertEqual(S.warm_names(a), S.ARMS)
        d3 = S.parse_args(['--arms', *S.D3_ARMS, '--ar-passes', '0', '--require-identity'])
        self.assertEqual(S.warm_names(d3), S.D3_ARMS)
        self.assertEqual(S.run_arms(d3), ('ar',) + S.D3_ARMS)
        for bad in (['--arms', 'hook-strict', 'delta-4'], ['--arms', 'strict', 'strict'], ['--arms', 'strict', 'ar'],
                    ['--arms', 'strict', 'delta-4', '--require-identity']):
            with self.assertRaises(SystemExit):
                S.parse_args(bad)

    def test_estimate_uses_delta4_for_judge_arms(self):
        rows = {('gsm8k', 0, 1): {'strict': (100, 100), 'delta-4': (90, 90)}}
        est = S.estimate_calls(rows, 3, 0, 'point', dict(point=0.0, high=0.0), ('ar',) + S.D3_ARMS)
        self.assertEqual(est['ar']['calls'], 0)
        self.assertEqual(est['judge-B_v']['tokens_per_pass'], 90)
        self.assertAlmostEqual(est['judge-B_v']['rate'], est['delta-4']['rate'] * (1 - S.JUDGE_SHARE))
        measured = {'strict': dict(tokens=1000, seconds=3.0), 'delta-4': dict(tokens=900, seconds=2.5)}
        same = S.estimate_calls(rows, 3, 0, 'point', dict(point=0.0, high=0.0), S.D3_ARMS, measured, True)
        self.assertAlmostEqual(same['strict']['seconds'], 9.0)
        self.assertAlmostEqual(same['omega-rank']['seconds'], 3 * 2.5 / (1 - S.JUDGE_SHARE))


class SpeedJudgeArms(unittest.TestCase):
    """make_arms with judges and token_class, on tiny CPU models, as the run calls them."""

    @classmethod
    def setUpClass(cls):
        cls.cuda_before = torch.cuda.is_initialized()
        torch.manual_seed(31)
        cls.target, cls.draft = tiny_models()
        cls.linear = A.judge_from_spec(dict(type='linear', weights=dict(omega=1.0, gap=-0.01)))
        arms = ('strict', 'hook-strict', 'judge-inf', 'omega-rank')
        cls.configs = {'hook-strict': A.AdmissionConfig.strict(), 'judge-inf': judge_cfg(math.inf, 'judge-inf'),
                       'omega-rank': judge_cfg(0.5, 'omega-rank')}
        judges = {'hook-strict': None, 'judge-inf': cls.linear, 'omega-rank': cls.linear}
        cls.prompts = speed_prompts((('gsm8k', 3), ('mt-bench', 1)), seed=9)
        cls.schedule = S.build_schedule(cls.prompts, 1, 0, 0, arms)
        cls.tmp = Path(tempfile.mkdtemp(prefix='vd-d3-speed-'))

        def follow_up(prompt, answers, turn):
            answer = [int(x) % (VOCAB - 2) for x in answers[0][:6]]
            return torch.cat([prompt['input_ids'], torch.tensor([answer + [7, 8]])], dim=1)
        with mock.patch.object(M, '_cuda_time', time.perf_counter):
            cls.arms = S.make_arms(cls.target, cls.draft, cls.configs, STOP, block_size=BLOCK,
                                   admitted_generate=cpu_generate(), judges=judges, token_class=token_class)
            cls.result = S.run_schedule(cls.schedule, cls.prompts, cls.arms, cls.tmp, max_new_tokens=32,
                                        stop_token_ids=STOP, follow_up=follow_up, log=quiet)
        cls.records = S.read_records(cls.tmp / 'records.jsonl')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_judge_arms_have_judge_records_and_inf_equals_strict(self):
        self.assertIs(self.arms['omega-rank'].hook.token_class, token_class)
        self.assertIsNone(self.arms['hook-strict'].hook.judge)
        self.assertEqual(self.result['mismatches'], [])
        calls = 0
        for key, r in self.records.items():
            self.assertEqual('judge' in r, r['arm'] in ('judge-inf', 'omega-rank'))
            if 'judge' in r:
                self.assertEqual(r['judge']['calls'], r['judge']['scored'])
                self.assertGreaterEqual(r['judge']['seconds'], 0.0)
                calls += r['judge']['calls']
            if r['arm'] == 'judge-inf':
                self.assertEqual(r['output_ids'], self.records[('strict',) + key[1:]]['output_ids'])
        self.assertGreater(calls, 0)
        self.assertGreater(sum(r['admission']['admissions'] for r in self.records.values() if r['arm'] == 'omega-rank'), 0)

    def test_no_cuda_use(self):
        if not self.cuda_before:
            self.assertFalse(torch.cuda.is_initialized())


# ---------------------------------------------------------------------------
# vd_v1_speed_report.py with six arms
# ---------------------------------------------------------------------------

SPEEDS = {'strict': 400.0, 'hook-strict': 398.0, 'delta-4': 440.0, 'judge-A_v': 452.0, 'judge-B_v': 448.0,
          'omega-rank': 446.0}
JUDGE_SHARE = {'judge-A_v': 0.01, 'judge-B_v': 0.03, 'omega-rank': 0.005}


def six_arm_records(sets=(('gsm8k', 4), ('mbpp', 4), ('mt-bench', 2)), passes=3, t0=1000.0):
    recs, t = [], t0
    for k in range(passes):
        for name, n in sets:
            for i in range(n):
                for turn in ((1, 2) if name == 'mt-bench' else (1,)):
                    for arm in S.D3_ARMS:
                        tokens = 50 + 10 * i + 5 * turn
                        sec = tokens / SPEEDS[arm]
                        out = [(i * 7 + turn + j) % 90 for j in range(tokens)]
                        rounds = -(-tokens // (4 if arm in ('strict', 'hook-strict') else 5))
                        rec = {'arm': arm, 'pass': k, 'set': name, 'index': i, 'turn': turn, 'gid': i,
                               'input_hash': f'{name}-{i}-{turn}', 'output_ids': out, 'output_tokens': tokens,
                               'wall_seconds': sec, 't_start_unix': t, 't_end_unix': t + sec,
                               'tpot_seconds': sec / tokens, 'ttft_seconds': 0.01, 'rounds': rounds,
                               'acceptance_lengths': [tokens // rounds] * rounds,
                               'admission': None if arm == 'strict' else
                               dict(committed_tokens=tokens, admissions=0 if arm == 'hook-strict' else 2)}
                        if arm in JUDGE_SHARE:
                            rec['judge'] = dict(calls=3, seconds=JUDGE_SHARE[arm] * sec, scored=3)
                        recs.append(rec)
                        t += sec + 0.01
    return recs


class SpeedReportSixArms(unittest.TestCase):
    def test_ratios_judge_time_and_render(self):
        tmp = Path(tempfile.mkdtemp(prefix='vd-d3-report-'))
        self.addCleanup(shutil.rmtree, tmp, True)
        recs = six_arm_records()
        for r in recs:  # hook-strict equals strict
            if r['arm'] == 'hook-strict':
                r['output_ids'] = list(next(x for x in recs if x['arm'] == 'strict' and S.call_key(x)[1:] ==
                                            S.call_key(r)[1:])['output_ids'])
        t0, t1 = recs[0]['t_start_unix'], recs[-1]['t_end_unix']
        samples = [dict(kind='sample', t=float(t), ok=True, bad=[], own_seen=True, sm_clock_mhz=2400.0, temp_c=60.0,
                        power_w=300.0, load1=3.0) for t in np.arange(t0 - 0.5, t1 + 1.0, 0.5)]
        events = [dict(kind='start', t=t0 - 100, exclusive=True), dict(kind='gate-open', t=t0 - 60),
                  dict(kind='models-loaded', t=t0 - 30)] + samples
        judge = {'judge': dict(spec_file='x')}
        manifest = dict(gpu='test', host='h', watcher=dict(seconds=0.5),
                        settings=dict(passes=3, ar_passes=0, max_new_tokens=2048, warmup_tokens=2048,
                                      arms=['ar'] + list(S.D3_ARMS)),
                        arms={'hook-strict': {}, 'delta-4': {}, 'judge-A_v': judge, 'judge-B_v': judge,
                              'omega-rank': judge})
        sched = [{'seq': n, 'pass': r['pass'], 'set': r['set'], 'index': r['index'], 'turn': r['turn'],
                  'arm': r['arm'], 'gid': r['gid'], 'slot': 0, 'position': 0} for n, r in enumerate(recs)]
        (tmp / 'manifest.json').write_text(json.dumps(manifest))
        (tmp / 'schedule.json').write_text(json.dumps(dict(calls=sched)))
        (tmp / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
        (tmp / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
        self.assertEqual(R.manifest_judge_arms(manifest), ('judge-A_v', 'judge-B_v', 'omega-rank'))
        res = R.run(tmp, [tmp / 'nofull'], tmp / 'noref', n=300)
        a = res['all_prompts']
        self.assertEqual(res['status'], 'FINAL')
        self.assertEqual(res['arms'], list(S.D3_ARMS))
        self.assertAlmostEqual(a['primary']['ratio'], 1.1)
        self.assertEqual(set(a['vs_strict']), set(S.D3_ARMS) - {'strict'})
        for arm, v in a['vs_strict'].items():
            self.assertAlmostEqual(v['ratio'], SPEEDS[arm] / 400.0)
            self.assertAlmostEqual(v['ci'][0], SPEEDS[arm] / 400.0)
        self.assertEqual(set(a['vs_delta4']), set(JUDGE_SHARE))
        for arm, v in a['vs_delta4'].items():
            self.assertAlmostEqual(v['ratio'], SPEEDS[arm] / 440.0)
            self.assertAlmostEqual(a['vs_delta4_time'][arm]['ratio'], 440.0 / SPEEDS[arm])
        for arm, share in JUDGE_SHARE.items():
            jt = a['judge_time'][arm]
            self.assertAlmostEqual(jt['share'], share)
            self.assertEqual(jt['gate5'], share <= 0.02)
            self.assertAlmostEqual(jt['extra_ms_per_round_vs_delta4'], jt['ms_per_round'] - a['arms']['delta-4']['ms_per_round'])
        self.assertNotIn('delta-4', a['judge_time'])
        self.assertIsNotNone(a['arms']['judge-B_v']['admissions_per_100'])
        md = R.render(res)
        for text in ('vd-v1 D3 speed', 'Each arm against strict', 'Judge arms against delta-4', 'Judge time (gate 5)',
                     'Throughput judge-B_v / delta-4', '| judge-B_v | 10 | 12 |', 'No ar arm in this run'):
            self.assertIn(text, md)
        self.assertIn('UTC', md)
        self.assertIn('IST', md)

    def test_fullset_dirs_search_order(self):
        tmp = Path(tempfile.mkdtemp(prefix='vd-d3-dirs-'))
        self.addCleanup(shutil.rmtree, tmp, True)
        for d, arm in (('d4', 'strict'), ('d4', 'delta-4-k1-m2-ledger'), ('d3', 'judge-B_v'),
                       ('d3', 'omega-rank-k1-m2-ledger')):
            (tmp / d / arm).mkdir(parents=True)
        got = R.fullset_dirs_for(S.D3_ARMS, [tmp / 'd4', tmp / 'd3'])
        self.assertEqual(got, {'strict': (tmp / 'd4', 'strict'), 'delta-4': (tmp / 'd4', 'delta-4-k1-m2-ledger'),
                               'judge-B_v': (tmp / 'd3', 'judge-B_v'),
                               'omega-rank': (tmp / 'd3', 'omega-rank-k1-m2-ledger')})
        self.assertEqual(R.fullset_dirs_for(tuple(S.FULLSET_ARMS), tmp / 'none'),
                         {'strict': (tmp / 'none', 'strict'), 'delta-4': (tmp / 'none', 'delta-4-k1-m2-ledger')})


# ---------------------------------------------------------------------------
# Judge parity on D1-style dev records (tiny models in bfloat16, as the real decoder)
# ---------------------------------------------------------------------------

class Parity(unittest.TestCase):
    MAX_NEW = 40

    @classmethod
    def setUpClass(cls):
        cls.cuda_before = torch.cuda.is_initialized()
        torch.manual_seed(31)
        target, draft = tiny_models()
        cls.target, cls.draft = target.to(torch.bfloat16), draft.to(torch.bfloat16)
        cls.generate = staticmethod(cpu_generate())
        g = torch.Generator().manual_seed(5)
        cls.prompts = []
        for k in range(8):
            ids = torch.randint(0, VOCAB - 2, (1, 5 + k % 3), generator=g)[0].tolist()
            cls.prompts.append(dict(prompt_id=f'math:dev:{k}', domain='math', split='dev', input_ids=ids, order=k))
        cls.tmp = Path(tempfile.mkdtemp(prefix='vd-d3-parity-'))
        cls.d1 = cls.tmp / 'd1'
        L.run_labels(cls.target, cls.draft, cls.prompts, cls.d1, split='dev', stop_token_ids=STOP, hidden_size=HIDDEN,
                     max_new_tokens=cls.MAX_NEW, block_size=BLOCK, token_class=token_class, generate=cls.generate,
                     log=quiet)
        cls.records = P.load_d1_records(cls.d1)
        cls.mlp = tiny_mlp_judge()
        cls.linear = A.judge_from_spec(dict(type='linear', weights=dict(omega=1.0, gap=-0.01)))
        scores = np.concatenate([P.offline_scores(cls.mlp, r['candidates'], *P.load_features(cls.d1, pid))
                                 for pid, r in cls.records.items()])
        cls.n_candidates = len(scores)
        cls.arms = {'mlp': judge_cfg(float(np.median(scores)), 'mlp'), 'rank': judge_cfg(1.5, 'rank')}
        cls.judges = {'mlp': cls.mlp, 'rank': cls.linear}
        cls.report = cls.parity(cls.d1, token_class)

    @classmethod
    def parity(cls, d1, tc, max_new=24):
        return P.run_parity(cls.target, cls.draft, cls.prompts, P.load_d1_records(d1), d1, cls.arms, cls.judges, tc,
                            stop_token_ids=STOP, max_new_tokens=max_new, block_size=BLOCK, generate=cls.generate,
                            log=quiet)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_features_are_stored_exactly(self):
        self.assertGreater(self.n_candidates, 20)
        for pid in self.records:
            h_t, h_after = P.load_features(self.d1, pid)
            t = torch.from_numpy(np.concatenate([h_t, h_after]).astype(np.float32))
            self.assertTrue(torch.equal(t.to(torch.bfloat16).to(torch.float32), t))

    def test_parity_passes(self):
        rep = self.report
        self.assertTrue(rep['ok'], [rep['arms'][a][m]['problems'] for a in rep['arms'] for m in ('shadow', 'real')])
        for name in self.arms:
            s, r = rep['arms'][name]['shadow'], rep['arms'][name]['real']
            self.assertGreater(s['compared'], 10)
            self.assertLess(s['compared'], self.n_candidates)  # cap 24 < 40: only candidates inside the cap
            self.assertEqual(s['prefix_equal'], len(self.prompts))
            self.assertEqual(s['prompts_with_admission'], 0)
            self.assertEqual(s['class_mismatches'], 0)
            self.assertEqual(s['max_hidden_diff'], 0.0)
            self.assertLessEqual(s['max_score_diff'], 1e-5)
            self.assertGreater(r['prompts_with_admission'], 0)
            self.assertGreater(r['compared'], 0)
            self.assertLessEqual(r['compared'], s['compared'])

    def test_wrong_token_classes_fail(self):
        rep = self.parity(self.d1, lambda tok: 0)
        self.assertFalse(rep['ok'])
        self.assertGreater(rep['arms']['mlp']['shadow']['class_mismatches'], 0)
        self.assertGreater(rep['arms']['mlp']['shadow']['max_score_diff'], P.SCORE_TOL)
        self.assertGreater(rep['arms']['rank']['shadow']['class_mismatches'], 0)  # the rank score ignores classes

    def test_changed_features_fail(self):
        d1 = self.tmp / 'd1-changed'
        shutil.copytree(self.d1, d1)
        for path in (d1 / 'features' / 'dev').glob('*.npz'):
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            arrays['h_t'] = np.roll(arrays['h_t'], 1, axis=1)
            np.savez(path, **arrays)
        rep = self.parity(d1, token_class)
        self.assertFalse(rep['arms']['mlp']['ok'])
        self.assertGreater(rep['arms']['mlp']['shadow']['max_hidden_diff'], 0.0)
        self.assertTrue(rep['arms']['rank']['ok'])  # no hidden input: the rank judge does not see the change

    def test_compare_finds_a_changed_path(self):
        pid = next(p for p, r in self.records.items() if r['candidates'])
        rec = dict(self.records[pid])
        rec['output_ids'] = list(rec['output_ids'])
        rec['output_ids'][0] = (rec['output_ids'][0] + 1) % 90
        h_t, h_after = P.load_features(self.d1, pid)
        rounds = [dict(r, admissions=[]) for r in rec['rounds']]
        row = P.compare(rec, h_t, h_after, self.linear, rounds, [], self.records[pid]['output_ids'][:24], 'shadow')
        self.assertFalse(row['prefix_equal'])
        self.assertTrue(any('output differs' in x for x in row['problems']))
        self.assertTrue(any('candidate sets differ' in x for x in row['problems']))  # nothing was scored online
        rounds[0]['admissions'] = [dict(t=0)]
        row = P.compare(self.records[pid], h_t, h_after, self.linear, rounds, [], self.records[pid]['output_ids'][:24],
                        'shadow')
        self.assertTrue(any('shadow call admitted' in x for x in row['problems']))

    def test_no_cuda_use(self):
        if not self.cuda_before:
            self.assertFalse(torch.cuda.is_initialized())


# ---------------------------------------------------------------------------
# vd_v1_fullset_grade.py with a second run directory and a reference rule (local only)
# ---------------------------------------------------------------------------

@unittest.skipUnless(LOCAL, 'needs the grader modules (local machine)')
class GraderSecondDir(unittest.TestCase):
    def setUp(self):
        import vd_v1_fullset_grade as G
        from test_vd_v1_fullset_grade import make_rows, record, write_shard, stub_graders, decode, good, STOP as GSTOP
        self.G, self.decode, self.stub = G, decode, stub_graders
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.base, self.run = root / 'base', root / 'run'
        self.rows = rows = make_rows()
        ok = lambda name, i: [good(rows, name, i), GSTOP]  # noqa: E731
        bad = [7, GSTOP]
        # strict passes all; ref fails index 0; judge fails index 1. Rounds: strict 10, ref 8, judge 6 (per prompt).
        for name in ('gsm8k', 'mbpp'):
            write_shard(self.base, 'strict', name, 0, 1, [record('strict', name, i, ok(name, i), rows, rounds=10,
                                                                 committed=40) for i in range(6)])
            write_shard(self.base, 'ref', name, 0, 1, [record('ref', name, i, bad if i == 0 else ok(name, i), rows,
                                                              rounds=8, committed=40, admissions=2, omega=2.0, kl=0.001)
                                                       for i in range(6)])
            write_shard(self.run, 'judge', name, 0, 1, [record('judge', name, i, bad if i == 1 else ok(name, i), rows,
                                                               rounds=6, committed=40, admissions=1, omega=3.0, kl=0.002)
                                                        for i in range(6)])
        settings = dict(max_new_tokens=2048, block_size=16, temperature=0.0, enable_thinking=False,
                        stop_token_ids=[151645], attention_implementation='sdpa', dtype='bfloat16', prompts='all')
        common = dict(models=dict(target='m'), vendor_revision='v', dataset_revisions=dict(gsm8k='r'), versions='x')
        (self.base / 'manifest.json').write_text(json.dumps(dict(settings=dict(settings, arms=['strict', 'ref']), **common)))
        (self.run / 'manifest.json').write_text(json.dumps(dict(settings=dict(settings, arms=['judge']), **common,
                                                                gpu='other')))

    def tearDown(self):
        self.tmp.cleanup()

    def test_second_dir_reference_and_gates(self):
        G = self.G
        loaded, missing = G.load_two_dirs(self.run, self.base, ['strict', 'ref', 'judge'], ['strict', 'ref'],
                                          ['gsm8k', 'mbpp'])
        self.assertEqual(list(loaded), ['strict', 'ref', 'judge'])
        self.assertEqual(missing, [])
        diff = G.compare_manifests(G.load_manifest(self.run), G.load_manifest(self.base))
        self.assertEqual(diff['fatal'], [])
        self.assertEqual(len(diff['other']), 1)
        bad = json.loads((self.run / 'manifest.json').read_text())
        bad['settings']['max_new_tokens'] = 512
        self.assertEqual(len(G.compare_manifests(bad, G.load_manifest(self.base))['fatal']), 1)
        report, graded = G.evaluate(loaded, 'strict', ['ref', 'judge'], ['gsm8k', 'mbpp'], self.decode,
                                    self.stub([]), self.rows, manifest=G.load_manifest(self.run), workers=1,
                                    run_dir=self.run, reference='ref',
                                    base=dict(run_dir=str(self.base), arms=['strict', 'ref'], manifest_differences=diff))
        v = report['vs_reference']['judge']
        self.assertEqual(list(report['vs_reference']), ['judge'])
        self.assertAlmostEqual(v['efficiency']['pooled']['rounds_ratio'], 6 / 8)
        self.assertAlmostEqual(v['all']['pooled']['diff'], 0.0)
        self.assertEqual((v['all']['pooled']['x_only'], v['all']['pooled']['y_only']), (2, 2))
        g = report['gates']['judge']
        self.assertAlmostEqual(g['rounds_vs_reference']['ratio'], 0.75)
        self.assertTrue(g['rounds_vs_reference']['ok_point'])
        self.assertTrue(g['rounds_vs_reference']['ci_below_1'])
        self.assertAlmostEqual(g['rounds_vs_reference']['admission_rate_ratio'], 0.5)
        self.assertAlmostEqual(g['rounds_vs_strict']['ratio'], 0.6)
        self.assertFalse(g['gate2']['ok'])  # -16.7 points on each set
        self.assertTrue(g['gate4']['ok'])
        self.assertNotIn('rounds_vs_reference', report['gates']['ref'])
        md = G.render(report)
        for text in ('vd-v1 D3 full-set correctness', '## 8. Each arm against the reference rule `ref`',
                     '## 9. Admission rate', '## 10. Gates', 'second run directory', 'x0.750'):
            self.assertIn(text, md)
        # the reference must be a rule
        with self.assertRaises(ValueError):
            G.evaluate(loaded, 'strict', ['judge'], ['gsm8k', 'mbpp'], self.decode, self.stub([]), self.rows,
                       workers=1, reference='ref')

    def test_report_without_reference_is_unchanged(self):
        G = self.G
        loaded, _ = G.load_two_dirs(self.run, self.base, ['strict', 'ref', 'judge'], ['strict', 'ref'],
                                    ['gsm8k', 'mbpp'])
        report, _ = G.evaluate(loaded, 'strict', ['ref', 'judge'], ['gsm8k', 'mbpp'], self.decode, self.stub([]),
                               self.rows, workers=1, run_dir=self.run)
        self.assertNotIn('vs_reference', report)
        md = G.render(report)
        self.assertTrue(md.startswith('# vd-v1 full-set correctness: do the admission rules keep answers correct?'))
        self.assertNotIn('## 8.', md)

    def test_cli_checks(self):
        G = self.G
        for argv in (['--base-arms', 'strict'], ['--base-run-dir', str(self.base)],
                     ['--rules', 'judge', '--reference', 'ref'], ['--output-name', '../x'],
                     ['--rules', 'judge', '--base-run-dir', str(self.base), '--base-arms', 'ref']):
            with self.assertRaises(SystemExit):
                G.main(['--run-dir', str(self.run)] + argv)


if __name__ == '__main__':
    unittest.main()
