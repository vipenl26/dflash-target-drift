"""drafter-rollouts-v1 collector (scripts/dr_v1_collect.py): layout, resume, dev rows, sample plan, free mode (CPU).

The decode step is injected: fake decode and sample functions for the layout and resume tests; the tiny CPU
models of tests/test_levers.py with the real admission.generate_with_admission for the free and delta4 modes.
"""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import common
import admission as A
import dr_v1_collect as D
import levers_train as T
from test_levers import tiny_models, VOCAB, BLOCK, MASK

SRC = 'src-run'
STOPS = (151645, 151643)


def make_source(root, n_train=11):
    """A fake co-align-like source run: train rows of three domains, validation rows, and rollouts. The dev
    lines are written with an odd key order and spacing, so a byte copy can be told from a re-serialisation."""
    rows, lines = [], []
    domains = ('math', 'code', 'general')
    for j in range(n_train):
        rows.append(dict(id=f'p{j}', domain=domains[j % 3], prompt=f'q{j}', answer=None,
                         input_ids=list(range(5 + j % 4)), source_split='train', partition='train', source='x'))
        lines.append(json.dumps(dict(prompt_id=f'p{j}', partition='train', step=0, output_ids=[1, 2, 3],
                                     completed=False, source='old')))
    for j in range(4):
        rows.append(dict(id=f'v{j}', domain=domains[j % 3], prompt=f'v{j}', answer='1', input_ids=[7, 8, 9],
                         source_split='train', partition='validation', source='y'))
        lines.append('{"step": 0, "prompt_id": "v%d",  "partition": "validation", "output_ids": [%d, 4, 151645], '
                     '"completed": true, "source": "dflash"}' % (j, 10 + j))
    folder = Path(root) / SRC
    folder.mkdir(parents=True)
    (folder / 'prompts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    # Interleave the dev lines with the train lines, as the dev order in the source must be kept.
    order = lines[:3] + lines[n_train:n_train + 2] + lines[3:n_train] + lines[n_train + 2:]
    (folder / 'rollouts.jsonl').write_text(''.join(x + '\n' for x in order))
    return rows


def fake_decode(row):
    """Deterministic fake decode: the output depends on the prompt id only."""
    j = int(row['id'][1:])
    out = [100 + j, 101 + j] + ([STOPS[0]] if j % 2 == 0 else [5] * 6)
    return dict(output_ids=out, trace=[len(out)], rounds=1, admission=dict(admissions=1, committed_tokens=len(out)),
                admissions=[dict(start=0, admissions=[dict(t=1)])], free=dict(drafted=15, mismatches=3))


def collect(root, run, rows, mode, num_shards, limit=None, decode=fake_decode, settings_extra=None):
    """Run the collect step of every shard (the GPU part of main, with an injected decode)."""
    for k in range(num_shards):
        mine = D.shard_rows(rows, k, num_shards, limit)
        out = D.shard_path(root, run, k, num_shards)
        done = D.read_done(out)
        s = dict(mode=mode, source_run=SRC, max_new_tokens=8, stop_ids=list(STOPS), num_shards=num_shards,
                 limit=limit, block_size=16, temperature=0.0, top_p=None, seed=None, batch_prompts=None,
                 drafter=dict(path='/d', sha256='ab'), rule=None)
        s.update(settings_extra or {})
        D.ensure_meta(D.meta_path(root, run, k, num_shards), dict(settings=s, starts=[dict(n=len(done))]))
        D.collect_rows([r for r in mine if r['id'] not in done], decode, out, mode, STOPS, log=lambda m: None)


class Layout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows = make_source(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_merge_is_readable_by_load_rollouts_and_dev_rows_are_unchanged(self):
        collect(self.root, 'new', self.rows, 'delta4', 3)
        m = D.merge(self.root, 'new', SRC, 3, log=lambda m: None)
        with mock.patch.object(common, 'DATA', self.root):
            train = T.load_rollouts('new', ('train',), 0)
            dev_new = T.load_rollouts('new', ('validation', 'monitor'), 0)
            dev_old = T.load_rollouts(SRC, ('validation', 'monitor'), 0)
        self.assertEqual(sorted(r['prompt_id'] for r in train), sorted(r['id'] for r in self.rows if r['partition'] == 'train'))
        for r in train:
            self.assertEqual(r['output_ids'], fake_decode(dict(id=r['prompt_id']))['output_ids'])
            self.assertEqual(r['completed'], r['output_ids'][-1] == STOPS[0])
        # The Evaluator reads exactly the same dev rows, in the same order.
        self.assertEqual(dev_new, dev_old)
        src_dev = [x for x in (self.root / SRC / 'rollouts.jsonl').read_bytes().split(b'\n')
                   if x.strip() and json.loads(x)['partition'] != 'train']
        new_dev = [x for x in (self.root / 'new' / 'rollouts.jsonl').read_bytes().split(b'\n')
                   if x.strip() and json.loads(x)['partition'] != 'train']
        self.assertEqual(new_dev, src_dev)  # byte for byte
        self.assertEqual((self.root / 'new' / 'prompts.jsonl').read_bytes(), (self.root / SRC / 'prompts.jsonl').read_bytes())
        rec = json.loads((self.root / 'new' / 'rollouts.jsonl').read_text().splitlines()[-1])
        for key in ('prompt_id', 'partition', 'step', 'output_ids', 'completed', 'trace', 'source', 'mode', 'admissions'):
            self.assertIn(key, rec)
        self.assertEqual(rec['mode'], 'delta4')
        self.assertEqual(m['mode'], 'delta4')
        self.assertEqual(m['dev_rows_copied'], 4)
        self.assertEqual(m['stats']['train_rollouts'], 11)
        self.assertEqual(m['drafter'], dict(path='/d', sha256='ab'))
        self.assertEqual(len(m['prompt_ids']), 15)

    def test_resume_skips_done_ids_and_repairs_a_truncated_line(self):
        rows = self.rows
        calls = []

        def counting(row):
            calls.append(row['id'])
            return fake_decode(row)
        mine = D.shard_rows(rows, 0, 2)
        out = D.shard_path(self.root, 'new', 0, 2)
        D.collect_rows(mine[:3], counting, out, 'free', STOPS, log=lambda m: None)
        with out.open('a') as f:
            f.write('{"prompt_id": "p9", "partit')  # a crash in the middle of a line
        self.assertEqual(set(D.read_done(out)), {r['id'] for r in mine[:3]})
        self.assertTrue(out.read_bytes().endswith(b'\n'))  # repaired
        calls.clear()
        collect(self.root, 'new', rows, 'free', 2, decode=counting)
        self.assertEqual(sorted(calls), sorted(r['id'] for r in rows if r['partition'] == 'train' and r not in mine[:3]))
        recs = [json.loads(x) for k in (0, 1) for x in D.shard_path(self.root, 'new', k, 2).read_text().splitlines()]
        self.assertEqual(len(recs), len({r['prompt_id'] for r in recs}))  # no duplicates
        D.merge(self.root, 'new', SRC, 2, log=lambda m: None)

    def test_merge_refuses_missing_rows_and_other_settings(self):
        collect(self.root, 'new', self.rows, 'free', 2, limit=2)
        with self.assertRaises(SystemExit):
            D.merge(self.root, 'new', SRC, 2, log=lambda m: None)  # no limit: rows are missing
        D.merge(self.root, 'new', SRC, 2, limit=2, log=lambda m: None)
        with mock.patch.object(common, 'DATA', self.root):
            self.assertEqual(len(T.load_rollouts('new', ('train',), 0)), 4)
        with self.assertRaises(SystemExit):  # a resume with other settings stops
            collect(self.root, 'new', self.rows, 'free', 2, limit=2, settings_extra=dict(max_new_tokens=9))

    def test_limit_selection_and_shards_cover_train_rows_once(self):
        ids = [r['id'] for k in range(3) for r in D.shard_rows(self.rows, k, 3)]
        self.assertEqual(sorted(ids), sorted(r['id'] for r in self.rows if r['partition'] == 'train'))
        self.assertEqual([r['id'] for r in D.shard_rows(self.rows, 1, 3, 2)], ['p1', 'p4'])
        self.assertEqual([r['id'] for r in D.selected_rows(self.rows, 3, 1)], ['p0', 'p1', 'p2'])

    def test_dry_run_writes_nothing(self):
        before = sorted(p for p in self.root.rglob('*'))
        self.assertEqual(D.main(['--mode', 'free', '--dry-run', '--data-root', str(self.root), '--source-run', SRC,
                                 '--run', 'new']), 0)
        self.assertEqual(D.main(['--mode', 'sample', '--dry-run', '--data-root', str(self.root), '--source-run', SRC,
                                 '--batch-prompts', '4']), 0)
        self.assertEqual(sorted(p for p in self.root.rglob('*')), before)


class SampleMode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows = make_source(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_plan_is_fixed_and_resume_reruns_only_unfinished_batches(self):
        mine = D.shard_rows(self.rows, 0, 1)
        plan = D.batch_plan(mine, 4, 17)
        self.assertEqual(plan, D.batch_plan(list(reversed(mine)), 4, 17))  # independent of the input order
        self.assertEqual(sum(len(rs) for _, _, rs in plan), len(mine))
        self.assertEqual(plan[0][1], D.batch_seed(17, plan[0][2][0]['id']))
        calls = []

        def sampler(prompts, seed):
            calls.append(seed)
            return [([seed % 97, len(p), STOPS[1]], True) if len(p) % 2 else ([3] * 8, False) for p in prompts]
        out = D.shard_path(self.root, 'smp', 0, 1)
        D.collect_sample(plan[:1], {}, sampler, out, STOPS, 8, log=lambda m: None)
        done = D.read_done(out)
        # Drop one row of batch 0: only batch 0 runs again, with its seed, and writes only that row.
        lines = out.read_text().splitlines()
        out.write_text('\n'.join(lines[:-1]) + '\n')
        done = D.read_done(out)
        calls.clear()
        n = D.collect_sample(plan, done, sampler, out, STOPS, 8, log=lambda m: None)
        self.assertEqual(calls, [s for _, s, _ in plan])
        self.assertEqual(n, len(mine) - len(done))
        recs = D.read_done(out)
        self.assertEqual(set(recs), {r['id'] for r in mine})
        for _, seed, rs in plan:
            for r in rs:
                self.assertEqual(recs[r['id']]['seed'], seed)
                self.assertEqual(recs[r['id']]['mode'], 'sample')
                self.assertEqual(recs[r['id']]['completed'], recs[r['id']]['output_ids'][-1] in STOPS)

    def test_fast_sampler_runs_in_the_loop(self):
        from test_ov_t_sampler import tiny
        model = tiny()
        mine = D.shard_rows(self.rows, 0, 1, 5)
        plan = D.batch_plan(mine, 3, 17)
        out = D.shard_path(self.root, 'smp', 0, 1)
        D.collect_sample(plan, {}, D.make_sampler(model, 100, 0.8, 6, (7,)), out, (7,), 6, log=lambda m: None)
        recs = D.read_done(out)
        self.assertEqual(len(recs), 5)
        for r in recs.values():
            self.assertLessEqual(len(r['output_ids']), 6)
            self.assertTrue(r['completed'] or len(r['output_ids']) == 6)


class DflashModes(unittest.TestCase):
    """free and delta4 with the real decoder on tiny CPU models (torch.cuda.synchronize stubbed for the CPU)."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3)
        cls.target, cls.draft = tiny_models()
        with torch.no_grad():  # the plain tiny drafter proposes only the mask token; noise gives varied blocks
            for q in cls.draft.parameters():
                q.add_(torch.randn_like(q) * 0.5)
        cls.row = dict(id='p0', partition='train', input_ids=torch.randint(0, VOCAB - 2, (7,)).tolist())
        cls.patch = mock.patch('torch.cuda.synchronize', lambda *a, **k: None)
        cls.patch.start()

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()

    def decode(self, mode, cap, stops, cfg=None):
        f = D.make_dflash_decode(mode, self.target, self.draft, cfg=cfg, max_new_tokens=cap, stop_ids=stops,
                                 block_size=BLOCK)
        with torch.no_grad():
            return f(self.row)

    def test_free_mode_accepts_every_block_and_stops_at_the_cap(self):
        got = self.decode('free', 22, (VOCAB + 5,))
        self.assertEqual(len(got['output_ids']), 22)
        self.assertTrue(all(n == BLOCK for n in got['trace']))  # every draft position accepted
        self.assertEqual(got['free']['drafted'], (BLOCK - 1) * got['rounds'])
        # Accept-all equals the open delta rule (infinite gap, no value gate, no ledger) on the same decoder.
        hook = A.AdmissionHook(A.AdmissionConfig.delta(float('inf'), k_min=0, per_block=64))
        with torch.no_grad():
            ref = A.generate_with_admission(self.draft, self.target, torch.tensor([self.row['input_ids']]), 22,
                                            [VOCAB + 5], 0.0, block_size=BLOCK, admission=hook)
        self.assertEqual(ref[0, len(self.row['input_ids']):].tolist(), got['output_ids'])
        self.assertGreater(got['free']['mismatches'], 0)  # the random drafter disagrees with the target

    def test_free_mode_stops_at_a_stop_token(self):
        full = self.decode('free', 30, (VOCAB + 5,))['output_ids']
        k = next(i for i in range(4, len(full)) if full[i] not in full[:i] and full[i] != MASK)
        got = self.decode('free', 30, (full[k],))
        self.assertEqual(got['output_ids'], full[:k + 1])
        rec = D.base_record(self.row, 'free', got['output_ids'], (full[k],))
        self.assertTrue(rec['completed'])

    def test_delta4_mode_records_admissions(self):
        cfg = A.AdmissionConfig.from_file(ROOT / D.DEFAULT_RULE)
        got = self.decode('delta4', 24, (VOCAB + 5,), cfg)
        self.assertEqual(len(got['output_ids']), 24)
        self.assertEqual(got['admission']['rounds'], got['rounds'])
        self.assertEqual(got['admission']['admissions'], sum(len(e['admissions']) for e in got['admissions']))
        strict = self.decode('delta4', 24, (VOCAB + 5,), A.AdmissionConfig.strict())
        self.assertEqual(strict['admission']['admissions'], 0)
        self.assertLessEqual(got['rounds'], strict['rounds'])


if __name__ == '__main__':
    unittest.main()
