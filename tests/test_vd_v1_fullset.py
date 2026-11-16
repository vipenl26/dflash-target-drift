"""vd-v1 full-set generator: arms equal their decoders, JSONL contract, shards, resume, manifest (CPU, tiny models)."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import time
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import admission as A
import vd_v1_fullset as F
from dflash.model import dflash_generate
from test_levers import tiny_models, VOCAB, BLOCK, MASK

MAX_NEW = 24
STOP = [48]  # some tiny-model outputs end with it, some do not; it is not the mask token
SIZES = (('seta', 5), ('setb', 4))


def cpu_generate():
    """The official decoder with admission, with the CUDA timer replaced: the tests must not touch a GPU."""
    gen = A._build_generate_with_admission()
    getattr(gen, '__wrapped__', gen).__globals__['_cuda_time'] = time.perf_counter
    return gen


def read_records(output_dir):
    out = {}
    for path in sorted(Path(output_dir).glob('*/*.jsonl')):
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            out[(rec['arm'], rec['dataset'], rec['index'])] = rec
    return out


def without_seconds(records):
    return {k: {f: v for f, v in r.items() if f != 'seconds'} for k, r in records.items()}


class FullsetLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert STOP[0] != MASK
        cls.cuda_before = torch.cuda.is_initialized()
        torch.manual_seed(31)
        cls.target, cls.draft = tiny_models()
        cls.generate = staticmethod(cpu_generate())
        g = torch.Generator().manual_seed(5)
        cls.prompts, k = [], 0
        for name, n in SIZES:
            for i in range(n):
                ids = torch.randint(0, VOCAB - 2, (1, 5 + k % 3), generator=g)
                cls.prompts.append(dict(dataset=name, index=i, input_ids=ids, input_hash=F.input_hash(ids),
                                        input_tokens=ids.shape[1]))
                k += 1
        cls.arms = {'strict': A.AdmissionConfig.strict(), 'delta-8-k0': A.AdmissionConfig.delta(8.0),
                    'delta-8-k1-m2-ledger': A.AdmissionConfig.delta(8.0, k_min=1, per_block=2, ledger=True)}
        for name, cfg in cls.arms.items():
            cfg.name = name
        cls.tmp = Path(tempfile.mkdtemp(prefix='vd-fullset-'))
        cls.calls = []

        def recording(*args, **kwargs):
            cls.calls.append((F.input_hash(kwargs['input_ids']), kwargs['admission'].cfg.name))
            return cls.generate(*args, **kwargs)
        cls.written = cls.run_loop(cls.tmp / 'full', generate=recording)
        cls.records = read_records(cls.tmp / 'full')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def run_loop(cls, output_dir, generate=None, **kwargs):
        return F.run_loop(cls.target, cls.draft, cls.prompts, cls.arms, output_dir, max_new_tokens=MAX_NEW,
                          stop_token_ids=STOP, block_size=BLOCK, generate=generate or cls.generate,
                          log=lambda message: None, **kwargs)

    def test_strict_arm_equals_official_decoder(self):
        for p in self.prompts:
            rec = self.records[('strict', p['dataset'], p['index'])]
            with torch.no_grad():
                out = dflash_generate(self.draft, self.target, p['input_ids'], MAX_NEW, STOP, 0.0)
            self.assertEqual(rec['output_ids'], out[0, p['input_tokens']:].tolist())
            self.assertEqual(rec['admission']['admissions'], 0)
            self.assertEqual(rec['admissions'], [])
        # The stop id is not the mask token, so the decoder runs many verify rounds.
        self.assertGreater(max(self.records[('strict', p['dataset'], p['index'])]['rounds'] for p in self.prompts), 4)

    def test_delta_arms_equal_admitted_decoder(self):
        admitted, differs = 0, 0
        for arm in ('delta-8-k0', 'delta-8-k1-m2-ledger'):
            for p in self.prompts:
                rec = self.records[(arm, p['dataset'], p['index'])]
                with torch.no_grad():
                    out, rounds = A.admitted_speculative(self.target, self.draft, p['input_ids'], MAX_NEW,
                                                         torch.tensor(STOP), self.arms[arm])
                self.assertEqual(rec['output_ids'], out[0, p['input_tokens']:].tolist(), (arm, p['index']))
                self.assertEqual(rec['acceptance_lengths'], [r['accepted'] + 1 for r in rounds])
                n = sum(len(r['admissions']) for r in rounds)
                self.assertEqual(rec['admission']['admissions'], n)
                self.assertEqual(sum(len(r['admissions']) for r in rec['admissions']), n)
                admitted += n
                differs += rec['output_ids'] != self.records[('strict', p['dataset'], p['index'])]['output_ids']
        self.assertGreater(admitted, 0)
        self.assertGreater(differs, 0)

    def test_records_follow_the_contract(self):
        self.assertEqual(len(self.records), len(self.prompts) * len(self.arms))
        self.assertEqual(sum(self.written.values()), len(self.records))
        for arm in self.arms:
            for name, n in SIZES:
                path = self.tmp / 'full' / arm / f'{name}.shard0of1.jsonl'
                text = path.read_text()
                self.assertTrue(text.endswith('\n'))
                self.assertEqual([json.loads(x)['index'] for x in text.splitlines()], list(range(n)))
        completed = set()
        by_key = {(p['dataset'], p['index']): p for p in self.prompts}
        for (arm, name, index), rec in self.records.items():
            p = by_key[(name, index)]
            self.assertEqual(tuple(rec), F.RECORD_KEYS)
            self.assertEqual((rec['dataset'], rec['index'], rec['arm']), (name, index, arm))
            self.assertEqual(rec['input_hash'], p['input_hash'])
            self.assertEqual(rec['input_tokens'], p['input_tokens'])
            self.assertTrue(all(isinstance(t, int) for t in rec['output_ids']))
            self.assertEqual(rec['output_tokens'], len(rec['output_ids']))
            self.assertLessEqual(rec['output_tokens'], MAX_NEW)
            self.assertIsInstance(rec['completed'], bool)
            self.assertEqual(rec['completed'], any(t in STOP for t in rec['output_ids']))
            completed.add(rec['completed'])
            self.assertTrue(all(isinstance(x, int) and 1 <= x <= BLOCK for x in rec['acceptance_lengths']))
            self.assertEqual(rec['rounds'], len(rec['acceptance_lengths']))
            self.assertEqual(rec['admission']['rounds'], rec['rounds'])
            self.assertEqual(rec['admission']['output_tokens'], rec['output_tokens'])
            for r in rec['admissions']:
                self.assertEqual(set(r), {'start', 'admissions'})
                self.assertTrue(r['admissions'])
            self.assertIsInstance(rec['seconds'], float)
        self.assertEqual(completed, {True, False})

    def test_order_is_prompt_major(self):
        expected = [(p['input_hash'], arm) for p in self.prompts for arm in self.arms]
        self.assertEqual(self.calls, expected)

    def test_shards_partition_prompts(self):
        out = self.tmp / 'shards'
        for k in range(3):
            self.run_loop(out, shard=k, num_shards=3)
        for arm in self.arms:
            for name, n in SIZES:
                seen = []
                for k in range(3):
                    path = out / arm / f'{name}.shard{k}of3.jsonl'
                    indices = [json.loads(x)['index'] for x in path.read_text().splitlines()]
                    self.assertTrue(all(i % 3 == k for i in indices))
                    seen += indices
                self.assertEqual(sorted(seen), list(range(n)))
        self.assertEqual(without_seconds(read_records(out)), without_seconds(self.records))
        self.assertEqual([p['index'] for p in F.select_shard(self.prompts, 1, 3)], [1, 4, 1])

    def test_resume_skips_finished_lines_and_redoes_a_truncated_line(self):
        out = self.tmp / 'resume'
        count = []

        def crash_on_eighth(*args, **kwargs):
            count.append(1)
            if len(count) == 8:
                raise RuntimeError('simulated failure')
            return self.generate(*args, **kwargs)
        with self.assertRaises(RuntimeError) as caught:
            self.run_loop(out, generate=crash_on_eighth)
        self.assertIn('STOP: RuntimeError on seta index 2 arm delta-8-k0', str(caught.exception))
        self.assertEqual(len(read_records(out)), 7)
        # Call 7 wrote the strict line of seta index 2. Cut it as a crash in the middle of the write does.
        path = out / 'strict' / 'seta.shard0of1.jsonl'
        data = path.read_bytes()
        path.write_bytes(data[:-20])
        self.assertEqual(path.read_bytes().count(b'\n'), 2)
        count.clear()

        def counting(*args, **kwargs):
            count.append(1)
            return self.generate(*args, **kwargs)
        self.run_loop(out, generate=counting)
        self.assertEqual(len(count), len(self.prompts) * len(self.arms) - 6)
        self.assertEqual(without_seconds(read_records(out)), without_seconds(self.records))
        count.clear()
        self.run_loop(out, generate=counting)
        self.assertEqual(count, [])
        # A bad line that is not the last line stops the run.
        lines = path.read_text().splitlines(keepends=True)
        path.write_text(lines[0] + '{"broken\n' + ''.join(lines[1:]))
        with self.assertRaises(ValueError):
            self.run_loop(out, generate=counting)

    def test_manifest_mismatch_raises(self):
        path = self.tmp / 'manifest' / 'manifest.json'
        m = dict(settings=dict(max_new_tokens=MAX_NEW, limit=None, num_shards=3), arms={'strict': A.AdmissionConfig.strict().to_dict()},
                 datasets={'seta': dict(revision='r', lines=5)}, models={'target': dict(repo_id='x', revision='y')},
                 vendor_revision='v', versions={'torch': '0'}, gpu='cpu', started_utc='2026-10-27T00:00:00+00:00')
        F.ensure_manifest(path, m)
        text = path.read_text()
        F.ensure_manifest(path, dict(m, started_utc='2026-10-28T00:00:00+00:00', host='other'))
        for key, value in (('settings', dict(m['settings'], max_new_tokens=MAX_NEW + 1)), ('gpu', 'other'),
                           ('arms', {'strict': A.AdmissionConfig.delta(1.0).to_dict()})):
            with self.assertRaises(F.ManifestMismatch):
                F.ensure_manifest(path, dict(m, **{key: value}))
        self.assertEqual(path.read_text(), text)
        self.assertEqual(sorted(x.name for x in path.parent.iterdir()), ['manifest.json'])

    def test_arguments_and_arm_files(self):
        with self.assertRaises(SystemExit):
            F.parse_args(['--shard', '3', '--num-shards', '3'])
        with self.assertRaises(SystemExit):
            F.parse_args(['--arms', 'strict', 'strict'])
        a = F.parse_args([])
        self.assertEqual((a.datasets, a.arms, a.max_new_tokens, a.output_dir, a.shard, a.num_shards, a.limit),
                         (list(F.DEFAULT_DATASETS), list(F.DEFAULT_ARMS), 2048, 'results/vd-v1-fullset', 0, 1, None))
        arms = F.load_arms(F.DEFAULT_ARMS)
        self.assertFalse(arms['strict'].enabled)
        self.assertTrue(all(arms[n].enabled for n in F.DEFAULT_ARMS[1:]))

    def test_runs_do_not_touch_cuda(self):
        self.run_loop(self.tmp / 'cuda-check', shard=0, num_shards=9)
        if not self.cuda_before:
            self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
