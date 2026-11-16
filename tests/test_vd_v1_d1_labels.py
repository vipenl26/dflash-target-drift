"""vd-v1 D1 labeller and prompts (CPU, tiny models): recording equals strict, one admission per branch,
candidate definition and offsets, tier sample, resume, output schema, prompt file, dry run."""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import contextlib
import io
import json
import random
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

import common
import admission as A
import vd_v1_fullset as F
import vd_v1_d1_labels as L
import vd_v1_d1_prompts as P
from dflash import model as M
from test_levers import tiny_models, VOCAB, BLOCK, HIDDEN, MASK

MAX_NEW = 40
STOP = [48]  # not the mask token, so the decoder runs many verify rounds
BUDGETS = {'gsm8k': 2, 'math': 2, 'mbpp': 3}
DOMAINS = ('gsm8k', 'math', 'mbpp')


def cpu_generate():
    """The official decoder with admission, with the CUDA timer replaced: the tests must not touch a GPU."""
    gen = A._build_generate_with_admission()
    getattr(gen, '__wrapped__', gen).__globals__['_cuda_time'] = time.perf_counter
    return gen


def quiet(message):
    pass


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def no_seconds(rows):
    return sorted(json.dumps({k: v for k, v in r.items() if k != 'seconds'}, sort_keys=True) for r in rows)


def synthetic_rows(spec):
    """Prompt rows for the dry run: spec = {(split, domain): n}."""
    rows = []
    for (split, domain), n in spec.items():
        for k in range(n):
            rows.append(dict(prompt_id=f'{domain}:{split}:{k}', id=f'{domain}:{split}:{k}', domain=domain, split=split,
                             source=f'{domain}:{split}:{k}', pool='test', prompt='p', input_ids=[1, 2, 3 + k],
                             answer='1', test_list=None, test_setup_code=None, alias_function=None, order=None))
    out = []
    for split in L.SPLITS:
        out += P.interleave([r for r in rows if r['split'] == split], 17)
    return out


class Labeller(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cuda_before = torch.cuda.is_initialized()
        torch.manual_seed(31)
        cls.target, cls.draft = tiny_models()
        cls.generate = staticmethod(cpu_generate())
        cls.timer = mock.patch.object(M, '_cuda_time', time.perf_counter)  # the plain decoder on the CPU
        cls.timer.start()
        g = torch.Generator().manual_seed(5)
        cls.prompts = []
        for k in range(8):
            ids = torch.randint(0, VOCAB - 2, (1, 5 + k % 3), generator=g)[0].tolist()
            cls.prompts.append(dict(prompt_id=f'{DOMAINS[k % 3]}:train:{k}', domain=DOMAINS[k % 3], split='train',
                                    input_ids=ids, order=k))
        cls.tmp = Path(tempfile.mkdtemp(prefix='vd-d1-'))
        cls.calls = []

        def counting(*args, **kwargs):
            cls.calls.append(type(kwargs['admission']).__name__)
            return cls.generate(*args, **kwargs)
        cls.counting = staticmethod(counting)
        cls.stats = cls.label(cls.tmp / 'full', require_identity=True)
        cls.records = {r['prompt_id']: r for r in lines(L.record_path(cls.tmp / 'full', 'train', 0, 1))}
        cls.branches = lines(L.branch_path(cls.tmp / 'full', 0, 1))

    @classmethod
    def tearDownClass(cls):
        cls.timer.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def label(cls, output_dir, prompts=None, split='train', generate=None, **kwargs):
        return L.run_labels(cls.target, cls.draft, prompts or cls.prompts, output_dir, split=split, stop_token_ids=STOP,
                            hidden_size=HIDDEN, branches=BUDGETS, max_new_tokens=MAX_NEW, block_size=BLOCK,
                            generate=generate or cls.counting, log=quiet, **kwargs)

    def strict_output(self, p):
        with torch.no_grad():
            out = M.dflash_generate(self.draft, self.target, torch.tensor([p['input_ids']]), MAX_NEW, STOP, 0.0)
        return out[0, len(p['input_ids']):].tolist()

    # (a) the recording run is the strict official decoder
    def test_recording_equals_official_strict_decoder(self):
        self.assertEqual(set(self.records), {p['prompt_id'] for p in self.prompts})
        for p in self.prompts:
            rec = self.records[p['prompt_id']]
            self.assertEqual(rec['output_ids'], self.strict_output(p), p['prompt_id'])
            self.assertEqual(len(rec['rounds']), len(rec['acceptance_lengths']))
            self.assertEqual([r['strict_accepted'] + 1 for r in rec['rounds']], rec['acceptance_lengths'])
        identity = lines(L.identity_path(self.tmp / 'full', 'train', 0, 1))
        self.assertEqual(len(identity), len(self.prompts))
        self.assertTrue(all(x['identical'] for x in identity))
        self.assertEqual(self.stats['failures'], [])
        self.assertEqual(L.exit_code(self.stats, True), 0)
        self.assertGreater(max(len(r['rounds']) for r in self.records.values()), 4)
        self.assertFalse(torch.cuda.is_initialized() and not self.cuda_before)

    # (b) a branch admits once, at its round, and is strict elsewhere
    def test_branch_admits_once_and_matches_strict_before_offset(self):
        self.assertGreater(len(self.branches), 3)
        for b in self.branches:
            rec = self.records[b['prompt_id']]
            cand = rec['candidates'][b['cid']]
            self.assertTrue(b['admitted'] and b['prefix_identical'], b)
            off = b['offset']
            self.assertEqual(b['output_ids'][:off], rec['output_ids'][:off])
            self.assertEqual(b['output_ids'][off], cand['token_c'])
            self.assertNotEqual(rec['output_ids'][off], cand['token_c'])
            self.assertEqual(b['acceptance_lengths'][:b['round']], rec['acceptance_lengths'][:b['round']])
            self.assertEqual(b['acceptance_lengths'][b['round']], cand['t'] + cand['omega'] + 2)
            self.assertEqual((b['round'], b['start'], b['t'], b['omega']), (cand['round'], cand['start'], cand['t'], cand['omega']))

    def test_branch_hook_is_strict_in_every_other_round(self):
        seen = []

        class Spy(L.BranchHook):
            def __call__(self, logits, block_ids, posterior, hidden_states, start=0):
                index = self.calls
                got = super().__call__(logits, block_ids, posterior, hidden_states, start)
                seen.append((index, L.strict_count(block_ids, posterior), got))
                return got
        checked = 0
        for b in self.branches[:4]:
            p = next(x for x in self.prompts if x['prompt_id'] == b['prompt_id'])
            cand = self.records[b['prompt_id']]['candidates'][b['cid']]
            seen.clear()
            hook = Spy(cand)
            out, lengths, _ = L.decode(self.generate, self.target, self.draft, torch.tensor([p['input_ids']]), hook,
                                       max_new_tokens=MAX_NEW, stop_token_ids=STOP, block_size=BLOCK)
            self.assertEqual(out, b['output_ids'])
            self.assertEqual([i for i, _, _ in seen], list(range(len(lengths))))
            admitted = [(i, s, g) for i, s, g in seen if g != s]
            self.assertEqual(admitted, [(cand['round'], cand['t'], cand['t'] + 1 + cand['omega'])])
            checked += 1
        self.assertGreater(checked, 0)

    def test_branch_with_a_wrong_token_does_not_admit(self):
        b = self.branches[0]
        p = next(x for x in self.prompts if x['prompt_id'] == b['prompt_id'])
        rec = self.records[b['prompt_id']]
        cand = dict(rec['candidates'][b['cid']], token_c=(rec['candidates'][b['cid']]['token_c'] + 1) % VOCAB)
        hook = L.BranchHook(cand)
        out, lengths, _ = L.decode(self.generate, self.target, self.draft, torch.tensor([p['input_ids']]), hook,
                                   max_new_tokens=MAX_NEW, stop_token_ids=STOP, block_size=BLOCK)
        self.assertFalse(hook.admitted)
        self.assertFalse(hook.checks['token'])
        self.assertEqual(out, rec['output_ids'])
        line = L.make_branch(p, rec, cand, dict(tier=0, incl_prob=1.0), hook, out, lengths, 0.0, STOP)
        self.assertFalse(line['admitted'] or line['prefix_identical'])

    # (c) candidate definition and offsets
    def test_candidate_definition_on_synthetic_arrays(self):
        self.assertIsNone(L.round_candidate([1, 1, 1], [0, 0, 0]))
        self.assertEqual(L.round_candidate([1, 0, 1, 1, 0], [0, 0.5, 0, 0, 0.1]), (1, 2))
        self.assertEqual(L.round_candidate([0, 1, 0], [8.0, 0, 3]), (0, 1))          # gap 8.0 is in
        self.assertIsNone(L.round_candidate([0, 1, 0], [8.01, 0, 0.1]))              # gap above 8
        self.assertIsNone(L.round_candidate([0, 0, 1, 1], [0.1, 0.2, 0, 0]))          # omega 0
        self.assertIsNone(L.round_candidate([1, 1, 0], [0, 0, 0.1]))                  # omega 0 at the block end
        self.assertEqual(L.round_candidate([0, 0, 1], [0.1, 0.2, 0], k_min=0), (0, 0))
        self.assertEqual(L.first_mismatch([1, 1, 0, 0]), 2)
        self.assertEqual(L.output_offset(start=20, t=3, input_tokens=17), 7)

    def test_recording_hook_on_a_hand_built_block(self):
        V, H = 10, 6
        argmax = [3, 4, 5, 6, 7]
        logits = torch.zeros(5, V)
        for i, a in enumerate(argmax):
            logits[i, a] = 5.0
        logits[1, 9] = 4.5                       # draft token at t = 1 trails the argmax by 0.5 nats
        cand = torch.tensor([1, 3, 9, 5, 6])     # exact = [1, 0, 1, 1]: t = 1, omega = 2
        posterior = logits.argmax(-1)
        hidden = torch.randn(1, 5, H)
        hook = L.RecordingHook()
        got = hook(logits[None], cand[None], posterior[None], (torch.zeros(1, 5, H), hidden), start=20)
        self.assertEqual(got, 1)
        r = hook.rounds[0]
        self.assertEqual(tuple(r), L.ROUND_KEYS)
        self.assertEqual((r['start'], r['strict_accepted'], r['first_mismatch'], r['omega_first'], r['exact']),
                         (20, 1, 1, 2, [1, 0, 1, 1]))
        self.assertAlmostEqual(r['gap_first'], 0.5, places=5)
        self.assertEqual(r['gaps'], [0.0, 0.5, 0.0, 0.0])
        c = hook.found[0]
        self.assertEqual((c['round'], c['t'], c['omega'], c['token_c'], c['token_r'], c['position']), (0, 1, 2, 9, 4, 1))
        self.assertAlmostEqual(c['gap'], 0.5, places=5)
        self.assertAlmostEqual(c['p_argmax'], float(torch.softmax(logits[1], -1).max()), places=5)
        self.assertAlmostEqual(c['kl_eq'], A.min_flip_kl(c['p_argmax'], c['gap']))
        np.testing.assert_array_equal(c['h_t'], hidden[0, 1].to(torch.float16).numpy())
        np.testing.assert_array_equal(c['h_after'], hidden[0, 2].to(torch.float16).numpy())
        # Gap above the limit, and no verified suffix: a round, but no candidate.
        for draft in ([1, 3, 8, 5, 6], [1, 3, 9, 0, 6]):
            hook = L.RecordingHook()
            lg = logits.clone()
            lg[1, 8] = -5.0
            hook(lg[None], torch.tensor(draft)[None], posterior[None], (hidden,), start=0)
            self.assertEqual((len(hook.rounds), len(hook.found)), (1, 0), draft)

    def test_offset_mapping_and_the_output_cut(self):
        hook = SimpleNamespace(rounds=[dict(strict_accepted=0)] * 3, found=[
            dict(round=0, start=3, t=0, token_c=1, token_r=8, gap=0.2, best_logp=-0.1, logp_c=-0.3, entropy=0.5,
                 rank_log=0.7, position=0, omega=1, class_c=-1, class_r=-1, p_argmax=0.9, kl_eq=0.01,
                 h_t=np.ones(4, np.float16), h_after=np.zeros(4, np.float16)),
            dict(round=2, start=5, t=1, token_c=1, token_r=8, gap=0.2, best_logp=-0.1, logp_c=-0.3, entropy=0.5,
                 rank_log=0.7, position=1, omega=1, class_c=-1, class_r=-1, p_argmax=0.9, kl_eq=0.01,
                 h_t=np.ones(4, np.float16), h_after=np.zeros(4, np.float16))])
        prompt = dict(prompt_id='x:1', domain='gsm8k', split='train', input_ids=[5, 6, 7])
        rec, feats = L.make_record(prompt, hook, [7, 8, 9], [1, 1, 1], 0.0, STOP, 4)
        self.assertEqual([(c['cid'], c['offset']) for c in rec['candidates']], [(0, 1)])  # offset 4 is past the output
        self.assertEqual(feats['h_t'].shape, (1, 4))
        self.assertEqual(feats['cid'].tolist(), [0])
        hook.found[0]['token_r'] = 5
        with self.assertRaises(RuntimeError):
            L.make_record(prompt, hook, [7, 8, 9], [1, 1, 1], 0.0, STOP, 4)
        hook.found = []
        rec, feats = L.make_record(prompt, hook, [7, 8, 9], [1, 1, 1], 0.0, STOP, 4)
        self.assertEqual((feats['h_t'].shape, feats['h_after'].dtype, feats['cid'].dtype), ((0, 4), np.float16, np.int32))
        with self.assertRaises(RuntimeError):
            L.make_record(prompt, hook, [7, 8, 9], [1, 2], 0.0, STOP, 4)

    def test_candidates_of_real_runs_map_to_the_strict_output(self):
        total = 0
        for rec in self.records.values():
            for c in rec['candidates']:
                self.assertEqual(c['offset'], c['start'] + c['t'] + 1 - rec['input_tokens'])
                self.assertEqual(rec['output_ids'][c['offset']], c['token_r'])
                r = rec['rounds'][c['round']]
                self.assertEqual((r['start'], r['first_mismatch'], r['omega_first']), (c['start'], c['t'], c['omega']))
                self.assertLessEqual(c['gap'], L.LABEL_MAX_GAP)
                self.assertGreaterEqual(c['omega'], L.K_MIN)
                total += 1
            # Every round with a first mismatch, gap <= 8 and omega >= 1 inside the output is a candidate.
            n = sum(1 for r in rec['rounds'] if L.round_candidate(r['exact'], [r['gap_first'] if i == r['first_mismatch']
                    else g for i, g in enumerate(r['gaps'])]) and
                    L.output_offset(r['start'], r['first_mismatch'], rec['input_tokens']) < rec['output_tokens'])
            self.assertEqual(n, len(rec['candidates']))
        self.assertGreater(total, 10)

    # (d) tier sample
    def test_gap_tiers(self):
        self.assertEqual([L.gap_tier(g) for g in (0.0, 0.999, 1.0, 1.99, 2.0, 3.99, 4.0, 8.0)], [0, 0, 1, 1, 2, 2, 3, 3])
        for bad in (-0.1, 8.01):
            with self.assertRaises(ValueError):
                L.gap_tier(bad)

    def test_allocation_is_equal_and_passes_unused_slots_on(self):
        rng = random.Random(0)
        self.assertEqual(L.allocate({0: 1, 1: 10, 2: 10, 3: 0}, 8, rng)[0], 1)
        a = L.allocate({0: 1, 1: 10, 2: 10, 3: 0}, 8, rng)
        self.assertEqual((sum(a.values()), sorted([a[1], a[2]])), (8, [3, 4]))
        self.assertEqual(L.allocate({0: 2, 1: 2, 2: 30, 3: 1}, 16, rng), {0: 2, 1: 2, 2: 11, 3: 1})
        self.assertEqual(L.allocate({0: 5, 1: 5, 2: 5, 3: 5}, 8, rng), {0: 2, 1: 2, 2: 2, 3: 2})
        a = L.allocate({0: 9, 2: 9, 3: 9}, 8, rng)
        self.assertEqual(sorted(a.values()), [2, 3, 3])

    def test_stratified_sample(self):
        gaps = [0.1] * 12 + [1.5] * 2 + [3.0] * 5 + [6.0] * 1
        cands = [dict(cid=i, gap=g) for i, g in enumerate(gaps)]
        few = L.sample_branches(cands[:6], 8, 'p:1')
        self.assertEqual([(x['cid'], x['incl_prob']) for x in few], [(i, 1.0) for i in range(6)])
        for pid in ('p:1', 'p:2', 'p:3'):
            pick = L.sample_branches(cands, 8, pid)
            self.assertEqual(pick, L.sample_branches(cands, 8, pid))   # deterministic
            self.assertEqual(len(pick), 8)
            self.assertEqual(len({x['cid'] for x in pick}), 8)
            self.assertEqual([x['cid'] for x in pick], sorted(x['cid'] for x in pick))
            by_tier = {t: sum(x['tier'] == t for x in pick) for t in range(4)}
            self.assertEqual((by_tier[1], by_tier[3]), (2, 1))          # small tiers keep all
            self.assertEqual(by_tier[0] + by_tier[2], 5)
            self.assertLessEqual(abs(by_tier[0] - by_tier[2]), 1)
            sizes = {0: 12, 1: 2, 2: 5, 3: 1}
            for x in pick:
                self.assertEqual(L.gap_tier(gaps[x['cid']]), x['tier'])
                self.assertAlmostEqual(x['incl_prob'], by_tier[x['tier']] / sizes[x['tier']])
        picks = {tuple(x['cid'] for x in L.sample_branches(cands, 8, f'p:{k}')) for k in range(20)}
        self.assertGreater(len(picks), 1)
        self.assertEqual(L.prompt_seed('gsm8k:train:1'), L.prompt_seed('gsm8k:train:1'))

    def test_real_branches_follow_the_sample(self):
        for pid, rec in self.records.items():
            pick = L.sample_branches(rec['candidates'], BUDGETS[rec['domain']], pid)
            got = sorted((b['cid'], b['tier'], b['incl_prob']) for b in self.branches if b['prompt_id'] == pid)
            self.assertEqual(got, [(x['cid'], x['tier'], x['incl_prob']) for x in pick])
            self.assertLessEqual(len(got), BUDGETS[rec['domain']])
        self.assertEqual(self.stats['branches'], len(self.branches))

    # (e) resume
    def test_resume_after_a_crash(self):
        out = self.tmp / 'resume'
        shutil.copytree(self.tmp / 'full', out)
        rpath, bpath = L.record_path(out, 'train', 0, 1), L.branch_path(out, 0, 1)
        rec_lines = rpath.read_text().splitlines(keepends=True)
        last = json.loads(rec_lines[-1])['prompt_id']
        rpath.write_text(''.join(rec_lines[:-1]) + rec_lines[-1][:25])          # truncated last line
        br_lines = bpath.read_text().splitlines(keepends=True)
        keep = br_lines[:len(br_lines) // 2]
        dropped = [json.loads(x) for x in br_lines[len(br_lines) // 2:]]
        bpath.write_text(''.join(keep) + br_lines[-1][:30])                       # partial branches + truncated line
        missing = len(dropped)
        self.calls.clear()
        stats = self.label(out)
        self.assertEqual(self.calls.count('RecordingHook'), 1)
        self.assertEqual(self.calls.count('BranchHook'), missing)
        self.assertEqual((stats['records'], stats['branches']), (1, missing))
        self.assertEqual(no_seconds(lines(rpath)), no_seconds(self.records.values()))
        self.assertEqual(no_seconds(lines(bpath)), no_seconds(self.branches))
        self.assertTrue(L.feature_path(out, 'train', last).is_file())
        self.calls.clear()
        stats = self.label(out)                                                       # complete: no decoder call
        self.assertEqual((self.calls, stats['records'], stats['branches']), ([], 0, 0))

    def test_existing_line_of_another_prompt_stops_the_run(self):
        out = self.tmp / 'foreign'
        shutil.copytree(self.tmp / 'full', out)
        with self.assertRaises(ValueError):
            self.label(out, prompts=self.prompts[:2])

    # (f) schema
    def test_record_branch_feature_schema(self):
        for p in self.prompts:
            rec = self.records[p['prompt_id']]
            self.assertEqual(tuple(rec), L.RECORD_KEYS)
            self.assertEqual((rec['domain'], rec['split'], rec['input_tokens']), (p['domain'], 'train', len(p['input_ids'])))
            self.assertEqual(rec['input_hash'], F.input_hash(torch.tensor([p['input_ids']])))
            self.assertEqual(rec['output_tokens'], len(rec['output_ids']))
            self.assertEqual(rec['completed'], any(t in STOP for t in rec['output_ids']))
            for r in rec['rounds']:
                self.assertEqual(tuple(r), L.ROUND_KEYS)
                self.assertEqual((len(r['exact']), len(r['gaps'])), (BLOCK - 1, BLOCK - 1))
                self.assertTrue(set(r['exact']) <= {0, 1})
            for k, c in enumerate(rec['candidates']):
                self.assertEqual(tuple(c), L.CANDIDATE_KEYS)
                self.assertEqual(c['cid'], k)
            with np.load(L.feature_path(self.tmp / 'full', 'train', p['prompt_id'])) as z:
                self.assertEqual(set(z.files), set(L.FEATURE_KEYS))
                n = len(rec['candidates'])
                self.assertEqual((z['h_t'].shape, z['h_after'].shape), ((n, HIDDEN), (n, HIDDEN)))
                self.assertEqual((z['h_t'].dtype, z['h_after'].dtype, z['cid'].dtype), (np.float16, np.float16, np.int32))
                self.assertEqual(z['cid'].tolist(), list(range(n)))
        self.assertEqual(L.feature_path('o', 'train', 'a:b/c').name, 'a_b_c.npz')
        for b in self.branches:
            self.assertEqual(tuple(b), L.BRANCH_KEYS)
            self.assertEqual(b['output_tokens'], len(b['output_ids']))
        for x in lines(L.identity_path(self.tmp / 'full', 'train', 0, 1)):
            self.assertEqual(tuple(x), L.IDENTITY_KEYS)

    def test_dev_split_records_without_branches(self):
        out = self.tmp / 'dev'
        dev = [dict(p, split='dev') for p in self.prompts[:2]]
        self.calls.clear()
        stats = self.label(out, prompts=dev, split='dev')
        self.assertEqual((stats['records'], stats['branches'], self.calls), (2, 0, ['RecordingHook'] * 2))
        self.assertTrue(L.record_path(out, 'dev', 0, 1).is_file())
        self.assertFalse((out / 'branch').exists())
        self.assertTrue(L.feature_path(out, 'dev', dev[0]['prompt_id']).is_file())

    def test_identity_failure_gives_exit_code_4(self):
        out = self.tmp / 'identity'

        def wrong(*args, **kwargs):
            r = M.dflash_generate(*args, **kwargs)
            r.output_ids = r.output_ids.clone()
            r.output_ids[0, -1] = (r.output_ids[0, -1] + 1) % VOCAB
            return r
        stats = self.label(out, prompts=self.prompts[:1], require_identity=True, plain_generate=wrong)
        self.assertEqual(len(stats['failures']), 1)
        self.assertEqual((L.exit_code(stats, True), L.exit_code(stats, False)), (4, 0))
        self.assertFalse(lines(L.identity_path(out, 'train', 0, 1))[0]['identical'])
        stats = self.label(out, prompts=self.prompts[:1], require_identity=True)   # a resume keeps the failure
        self.assertEqual(L.exit_code(stats, True), 4)

    def test_manifest_settings_and_mismatch(self):
        a = SimpleNamespace(max_new_tokens=2048, prompts='x.jsonl')
        m = L.build_manifest(a, L.budgets(), 'abc', [151645], 'rev', 'cpu')
        self.assertEqual(m['settings'], dict(max_new_tokens=2048, block_size=16, label_max_gap=8.0, k_min=1,
                                             branches=dict(gsm8k=8, math=8, mbpp=16), tiers=[0, 1, 2, 4, 8], seed=17))
        self.assertEqual(L.budgets(2), dict(gsm8k=2, math=2, mbpp=2))
        path = self.tmp / 'manifest' / 'manifest.json'
        L.ensure_manifest(path, m)
        L.ensure_manifest(path, dict(m, started_utc='later', host='other'))
        for change in (dict(prompts_sha256='def'), dict(settings=L.settings(2048, L.budgets(2))), dict(gpu='other')):
            with self.assertRaises(F.ManifestMismatch):
                L.ensure_manifest(path, dict(m, **change))

    def test_selection_and_shards(self):
        rows = synthetic_rows({('train', 'gsm8k'): 5, ('train', 'math'): 4, ('train', 'mbpp'): 3, ('dev', 'math'): 2})
        parts = [L.select(rows, 'train', k, 3) for k in range(3)]
        self.assertEqual(sorted(r['order'] for part in parts for r in part), list(range(12)))
        self.assertTrue(all(r['order'] % 3 == k for k, part in enumerate(parts) for r in part))
        self.assertEqual([r['order'] for r in L.select(rows, 'train', 0, 1, limit=4)], [0, 1, 2, 3])
        self.assertEqual([r['order'] for r in L.select(rows, 'train', 1, 2, limit=4)], [1, 3])
        self.assertEqual(len(L.select(rows, 'dev')), 2)

    # (h) dry run
    def test_dry_run_loads_no_model(self):
        rows = synthetic_rows({('train', 'gsm8k'): 3, ('train', 'math'): 2, ('train', 'mbpp'): 1, ('dev', 'math'): 1})
        path = self.tmp / 'dry' / 'prompts.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        out = self.tmp / 'dry' / 'out'
        buf = io.StringIO()
        with mock.patch.object(F, 'load_models', side_effect=AssertionError('model load in a dry run')), \
                contextlib.redirect_stdout(buf):
            self.assertEqual(L.main(['--dry-run', '--prompts', str(path), '--output-dir', str(out)]), 0)
        text = buf.getvalue()
        self.assertIn('estimate, all shards: 28,110 generated tokens', text)   # 3*300*9 + 2*800*9 + 330*17
        self.assertIn('dev recording estimate: 1 prompts', text)
        self.assertIn('800 tokens', text)
        self.assertIn('dry run: no model load', text)
        self.assertFalse(out.exists())
        self.assertFalse(torch.cuda.is_initialized() and not self.cuda_before)


class Prompts(unittest.TestCase):
    PATH = common.DATA / 'vd-v1-d1' / 'prompts.jsonl'

    def test_interleave_keeps_domain_shares_in_each_prefix(self):
        rows = [dict(prompt_id=f'{d}:{k}', domain=d) for d, n in (('gsm8k', 60), ('math', 40), ('mbpp', 25)) for k in range(n)]
        out = P.interleave([dict(r) for r in rows], 17)
        self.assertEqual([r['order'] for r in out], list(range(len(rows))))
        self.assertEqual([r['prompt_id'] for r in out], [r['prompt_id'] for r in P.interleave([dict(r) for r in rows], 17)])
        shares = {d: sum(r['domain'] == d for r in rows) / len(rows) for d in DOMAINS}
        seen = dict.fromkeys(DOMAINS, 0)
        for m, r in enumerate(out, 1):
            seen[r['domain']] += 1
            self.assertTrue(all(abs(seen[d] - m * shares[d]) <= 1.0 for d in DOMAINS), m)

    def test_disjoint_check(self):
        a = dict(prompt_id='a', source='s1', input_ids=[1, 2])
        b = dict(prompt_id='b', source='s2', input_ids=[1, 3])
        P.check_disjoint([a], [b])
        with self.assertRaises(ValueError):
            P.check_disjoint([a], [dict(b, source='s1')])
        with self.assertRaises(ValueError):
            P.check_disjoint([a], [dict(b, input_ids=[1, 2])])
        with self.assertRaises(ValueError):
            P.check_disjoint([a], [dict(b, prompt_id='a')])

    def test_used_ids_scan(self):
        tmp = Path(tempfile.mkdtemp(prefix='vd-d1-used-'))
        try:
            data, root = tmp / 'data', tmp / 'root'
            (data / 'old').mkdir(parents=True)
            (data / 'vd-v1-d1').mkdir()
            (data / 'fresh-pools').mkdir()
            (data / 'training').mkdir()
            (root / 'results' / 'x' / 'y').mkdir(parents=True)
            (data / 'old' / 'prompts.jsonl').write_text(json.dumps(dict(id='gsm8k:train:1')) + '\n')
            (data / 'old' / 'manifest.json').write_text(json.dumps(dict(validation_prompt_ids=['gsm8k:train:2'])))
            (data / 'vd-v1-d1' / 'prompts.jsonl').write_text(json.dumps(dict(id='gsm8k:train:3')) + '\n')
            (data / 'vd-v1-d1' / 'manifest.json').write_text(json.dumps(dict(train_prompt_ids=['gsm8k:train:4'])))
            (data / 'fresh-pools' / 'dev-x.jsonl').write_text(json.dumps(dict(id='dev-m:1', source_id='math:train:a:1')) + '\n')
            (data / 'training' / 'rollout-prompts.jsonl').write_text(json.dumps(dict(id='gsm8k:train:5')) + '\n')
            (root / 'results' / 'x' / 'y' / 'extra-prompts.jsonl').write_text(json.dumps(dict(id='mbpp-official:train:7:official')) + '\n')
            used = P.used_prompt_ids(data, root)
            self.assertEqual(used, {'gsm8k:train:1', 'gsm8k:train:2', 'dev-m:1', 'math:train:a:1', 'gsm8k:train:5',
                                    'mbpp-official:train:7'})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def rows(self):
        if not self.PATH.is_file():
            self.skipTest(f'{self.PATH} is missing (run scripts/vd_v1_d1_prompts.py)')
        return [json.loads(x) for x in self.PATH.read_text().splitlines()]

    def test_prompt_file_counts_disjoint_and_order(self):
        rows = self.rows()
        self.assertEqual({k: sum((r['split'], r['domain']) == k for r in rows) for k in
                          (('train', 'gsm8k'), ('train', 'math'), ('train', 'mbpp'), ('dev', 'math'), ('dev', 'mbpp'))},
                         {('train', 'gsm8k'): 600, ('train', 'math'): 400, ('train', 'mbpp'): 254, ('dev', 'math'): 16,
                          ('dev', 'mbpp'): 32})
        self.assertEqual(len(rows), 1302)
        self.assertEqual(tuple(rows[0]), P.FIELDS)
        train = [r for r in rows if r['split'] == 'train']
        dev = [r for r in rows if r['split'] == 'dev']
        self.assertFalse({r['source'] for r in train} & {r['source'] for r in dev})
        self.assertFalse({tuple(r['input_ids']) for r in train} & {tuple(r['input_ids']) for r in dev})
        self.assertEqual(len({r['prompt_id'] for r in rows}), len(rows))
        self.assertTrue(all(r['id'] == r['prompt_id'] for r in rows))
        self.assertEqual(L.load_prompts(self.PATH)[1], json.loads((self.PATH.parent / 'manifest.json').read_text())['prompts_sha256'])
        for r in rows:
            code = r['domain'] == 'mbpp'
            self.assertEqual(r['test_list'] is not None, code)
            self.assertEqual(r['alias_function'] is not None, code)
        # The first 12 train prompts in order hold each domain.
        first = sorted(train, key=lambda r: r['order'])[:12]
        self.assertEqual({r['domain'] for r in first}, set(DOMAINS))

    def test_answers_fit_the_graders(self):
        import answer_grading as G
        for r in self.rows():
            if r['domain'] == 'gsm8k':
                final = r['answer'].rsplit('####', 1)[1].strip()
                self.assertTrue(G.GRADERS['gsm8k'](dict(answer=r['answer']), f'\\boxed{{{final}}}')['passed'], r['prompt_id'])
            elif r['domain'] == 'math':
                self.assertTrue(G.GRADERS['math500'](dict(answer=r['answer']), f"\\boxed{{{r['answer']}}}")['passed'])
            else:
                self.assertIn('def ', r['answer'])
                self.assertTrue(r['test_list'])

    def test_official_format_on_a_few_rows(self):
        rows = self.rows()
        if not (common.BASE / 'tokenizer.json').is_file():
            self.skipTest('tokenizer files are missing')
        from transformers import AutoTokenizer
        from datasets import Dataset, load_dataset
        tok = AutoTokenizer.from_pretrained(str(common.BASE), local_files_only=True)
        B = F.official()
        try:
            gsm = Dataset.from_file(str(P.gsm8k_train_file()[0]))
            info = json.loads((common.DATA / 'dataset-manifest.json').read_text())['mbpp']
            cache = str(common.DATA / 'hf/datasets')
            full = {int(r['task_id']): r for r in load_dataset(info['repo'], 'full', split='train',
                                                                 revision=info['revision'], cache_dir=cache)}
            val = {int(r['task_id']): r for r in load_dataset(info['repo'], 'sanitized', split='validation',
                                                                revision=info['revision'], cache_dir=cache)}
            math_rows = P.math_rows_hf()
        except Exception as e:  # the pinned HF caches are not on this machine
            self.skipTest(f'HF caches are missing: {e}')

        def encode(text):
            return tok.encode(B._apply_chat_template(tok, [{'role': 'user', 'content': text}], False))
        checked = 0
        for split, domain in (('train', 'gsm8k'), ('train', 'math'), ('train', 'mbpp'), ('dev', 'math'), ('dev', 'mbpp')):
            for r in [x for x in rows if (x['split'], x['domain']) == (split, domain)][:3]:
                if domain == 'gsm8k':
                    src = gsm[int(r['source'].rsplit(':', 1)[1])]
                    text = B.DATASETS['gsm8k']['format'](src)
                    self.assertEqual(r['answer'], src['answer'])
                elif domain == 'math':
                    src = math_rows[P.math_key(r['source'])]
                    text = B.DATASETS['math500']['format'](src)
                else:
                    task = int(r['source'].rsplit(':', 1)[1])
                    src = dict(prompt=full[task]['text']) if split == 'train' else val[task]
                    text = B.DATASETS['mbpp']['format'](src)
                self.assertEqual(r['prompt'], text, r['prompt_id'])
                self.assertEqual(r['input_ids'], encode(text), r['prompt_id'])
                checked += 1
        self.assertEqual(checked, 15)


if __name__ == '__main__':
    unittest.main()
