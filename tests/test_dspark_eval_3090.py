"""DSpark-drafter evaluation of the finetuned targets (2026-11-28, results/dspark-g4-3090), CPU only, tiny models.

1. vd_v1_fullset --drafter-kind: the default stays dflash (block 16, the same manifest keys as before); dspark gives
   block 8, settings.drafter_kind, the DSpark source and the dspark_drafter identity; a resume with the other drafter
   kind stops (ManifestMismatch); run_loop with dspark_generate and block 8 writes the same record contract and its
   strict outputs equal greedy decoding of the target; load_dspark_models wires target and shared drafter.
2. --identity-max-mismatches: identity_passes accepts up to N differing outputs, never a missing output.
3. ov_b2_speed DSpark spec arms: models_for loads each distinct target once (pinned target for a no-adapter arm) and
   one DSpark drafter per (target, directory); make_arms calls dspark_generate with block 8 (no hook for the strict
   rule, AdmissionHook for an enabled rule); the manifest entry records decoder, block 8 and the drafter identity;
   a DFlash spec arm keeps the old manifest entry; install refuses a bad drafter_kind and post_answer with DSpark.
4. scripts/dspark_eval_3090_report.py: the input check (good layout and the problems), and the report end to end on a
   tiny layout (tokens per round, rounds, accuracy, identity against DFlash, same-process and indirect speed ratios).
5. scripts/dspark_near_tie_check.py: first difference and the near-tie rule (the two best tokens, margin limit).
"""
from pathlib import Path
import argparse
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'third_party' / 'dflash'))

import admission as A
import vd_v1_fullset as F
from dspark_speculation import dspark_generate
from test_dspark_rollouts import tiny_pair, greedy, NEVER

torch.set_num_threads(2)
W3 = '/home/vipen/Documents/viplol/models/target-drift/dspark-g4-sft/w3'


def fake_drafter_dir(root, content=b'fake dspark weights'):
    d = Path(root) / 'dspark'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'config.json').write_text('{}')
    (d / 'model.safetensors').write_bytes(content)
    return d


def manifest(argv, drafter_dir=None):
    a = F.parse_args(argv)
    if drafter_dir is not None:
        a.drafter_checkpoint = str(drafter_dir)
    arms = F.load_arms(a.arms)
    with mock.patch.object(torch.cuda, 'get_device_name', lambda i=0: 'cpu-test'):
        return F.build_manifest(a, arms, {'gsm8k': dict(revision='r', lines=3)}, [151645], 'vendor')


class FullsetDrafterKind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='dspark-eval-'))
        cls.ddir = fake_drafter_dir(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_default_is_dflash_and_manifest_has_no_new_key(self):
        a = F.parse_args([])
        self.assertEqual((a.drafter_kind, a.identity_max_mismatches, F.block_size_of(a)), ('dflash', 0, 16))
        self.assertEqual(F.block_size_of(argparse.Namespace()), 16)  # old callers without the attribute
        m = manifest(['--arms', 'strict', '--arm-labels', 'x', '--target-adapter', W3])
        self.assertEqual(m['settings']['block_size'], 16)
        self.assertNotIn('drafter_kind', m['settings'])
        self.assertNotIn('dspark_drafter', m)
        self.assertNotIn('drafter_override', m)
        self.assertEqual(m['models']['drafter']['repo_id'], 'z-lab/Qwen3-4B-DFlash-b16')
        self.assertEqual(m['target_override']['kind'], 'lora-adapter')

    def test_dspark_manifest(self):
        m = manifest(['--arms', 'strict', '--arm-labels', 'dspark-w3-strict', '--target-adapter', W3,
                      '--drafter-kind', 'dspark'], self.ddir)
        self.assertEqual(m['settings']['block_size'], 8)
        self.assertEqual(m['settings']['drafter_kind'], 'dspark')
        src = json.loads((ROOT / 'configs/model-sources.json').read_text())['dspark_qwen3_4b_block7']
        self.assertEqual(m['models']['drafter'], dict(repo_id=src['repo_id'], revision=src['revision']))
        self.assertEqual(m['model_dirs']['drafter'], str(self.ddir.resolve()))
        d = m['dspark_drafter']
        self.assertEqual((d['kind'], d['block_size'], d['drafts_per_round'], d['path']),
                         ('dspark', 8, 7, str(self.ddir.resolve())))
        self.assertEqual(d['sha256']['model.safetensors'], F.file_sha256(self.ddir / 'model.safetensors'))
        self.assertEqual(d['source']['repo_id'], src['repo_id'])
        self.assertNotIn('drafter_override', m)  # the DSpark directory is not a DFlash drafter override
        self.assertEqual(m['target_override']['kind'], 'lora-adapter')

    def test_resume_with_the_other_drafter_kind_stops(self):
        md = manifest(['--arms', 'strict', '--drafter-kind', 'dspark'], self.ddir)
        mf = manifest(['--arms', 'strict'])
        for first, second in ((md, mf), (mf, md)):
            path = self.tmp / f'resume-{id(first)}' / 'manifest.json'
            F.ensure_manifest(path, first)
            F.ensure_manifest(path, dict(first, started_utc='later', host='other'))
            with self.assertRaises(F.ManifestMismatch):
                F.ensure_manifest(path, second)
        # another DSpark checkpoint (other sha256) also stops
        other = fake_drafter_dir(self.tmp / 'other', b'other weights')
        path = self.tmp / 'resume-sha' / 'manifest.json'
        F.ensure_manifest(path, md)
        with self.assertRaises(F.ManifestMismatch):
            F.ensure_manifest(path, manifest(['--arms', 'strict', '--drafter-kind', 'dspark'], other))

    def test_arguments(self):
        with self.assertRaises(SystemExit):
            F.parse_args(['--drafter-kind', 'eagle'])
        with self.assertRaises(SystemExit):
            F.parse_args(['--identity-max-mismatches', '-1'])
        a = F.parse_args(['--drafter-kind', 'dspark', '--identity-dir', 'x', '--identity-arms', 'strict',
                          '--arms', 'strict', '--identity-max-mismatches', '2'])
        self.assertEqual((a.drafter_kind, a.identity_max_mismatches, F.block_size_of(a)), ('dspark', 2, 8))

    def test_identity_passes(self):
        base = dict(compared=8, equal=8, missing=[], mismatches=[])
        self.assertTrue(F.identity_passes(base))
        two = dict(base, equal=6, mismatches=[['a', 'gsm8k', 0, 5, 9, 9], ['a', 'mbpp', 1, 3, 9, 9]])
        self.assertFalse(F.identity_passes(two))
        self.assertTrue(F.identity_passes(two, 2))
        three = dict(two, equal=5, mismatches=two['mismatches'] + [['a', 'math500', 0, 1, 2, 2]])
        self.assertFalse(F.identity_passes(three, 2))
        self.assertFalse(F.identity_passes(dict(base, missing=[['a', 'gsm8k', 1]]), 2))
        self.assertFalse(F.identity_passes(dict(base, compared=0, equal=0), 2))

    def test_load_dspark_models_wires_the_shared_drafter(self):
        target, draft = tiny_pair(seed=2)
        seen = {}

        def shared(path, t, device='cuda:0'):
            seen.update(path=path, target=t, device=device)
            return draft
        with mock.patch.object(F, 'load_target', lambda adapter=None, checkpoint=None: target), \
                mock.patch('dspark_model.load_dspark_shared', shared):
            t, d = F.load_dspark_models(W3, None, str(self.ddir))
        self.assertIs(t, target)
        self.assertIs(d, draft)
        self.assertIs(seen['target'], target)
        self.assertEqual(seen['path'], str(self.ddir))
        bad = tiny_pair(seed=2)[1]
        bad.block_size = 15
        with mock.patch.object(F, 'load_target', lambda adapter=None, checkpoint=None: target), \
                mock.patch('dspark_model.load_dspark_shared', lambda *x, **k: bad):
            with self.assertRaises(RuntimeError):
                F.load_dspark_models(None, None, str(self.ddir))


class FullsetLoopDSpark(unittest.TestCase):
    def test_run_loop_with_dspark_generate(self):
        target, draft = tiny_pair(seed=7)
        g = torch.Generator().manual_seed(3)
        prompts = []
        for name, n in (('seta', 3), ('setb', 2)):
            for i in range(n):
                ids = torch.randint(0, 90, (1, 6 + i), generator=g)
                prompts.append(dict(dataset=name, index=i, input_ids=ids, input_hash=F.input_hash(ids),
                                    input_tokens=ids.shape[1]))
        arms = {'dspark-base-strict': A.AdmissionConfig.strict()}
        new = 30
        with tempfile.TemporaryDirectory() as tmp:
            written = F.run_loop(target, draft, prompts, arms, tmp, max_new_tokens=new, stop_token_ids=[NEVER],
                                 block_size=F.DSPARK_BLOCK_SIZE, generate=dspark_generate, log=lambda m: None,
                                 rules={'dspark-base-strict': 'strict'})
            self.assertEqual(sum(written.values()), 5)
            recs = [json.loads(line) for f in sorted(Path(tmp, 'dspark-base-strict').glob('*.jsonl'))
                    for line in f.read_text().splitlines()]
            calls = []
            again = F.run_loop(target, draft, prompts, arms, tmp, max_new_tokens=new, stop_token_ids=[NEVER],
                               block_size=F.DSPARK_BLOCK_SIZE, log=lambda m: None,
                               generate=lambda *x, **k: calls.append(1), rules={'dspark-base-strict': 'strict'})
            self.assertEqual((sum(again.values()), calls), (0, []))  # resume: nothing to do
        self.assertEqual(len(recs), 5)
        by = {(p['dataset'], p['index']): p for p in prompts}
        for r in recs:
            self.assertEqual(tuple(r)[:len(F.RECORD_KEYS)], F.RECORD_KEYS)
            self.assertEqual(r['rule'], 'strict')
            ids = by[(r['dataset'], r['index'])]['input_ids']
            self.assertEqual(r['output_ids'], greedy(target, ids, new)[0, ids.shape[1]:].tolist())
            self.assertTrue(all(1 <= n <= 8 for n in r['acceptance_lengths']))
            self.assertEqual(r['rounds'], len(r['acceptance_lengths']))
            self.assertEqual(r['admission']['admissions'], 0)
        # block 16 is refused by the DSpark decoder (the verify block is 7 drafts + 1)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                F.run_loop(target, draft, prompts[:1], arms, tmp, max_new_tokens=new, stop_token_ids=[NEVER],
                           block_size=16, generate=dspark_generate, log=lambda m: None)


class SpeedDSparkArms(unittest.TestCase):
    def setUp(self):
        import ov_b2_speed as OV
        import vd_v1_speed as S
        self.OV, self.S = OV, S
        self.saved = (S.make_arms, S.timed_call, S.call_record, S.prepare_prompts, S.build_manifest,
                      dict(S.ARM_CONFIGS), list(OV.SPEC), {k: (dict(v) if isinstance(v, dict) else v)
                                                          for k, v in OV.STATE.items()})
        self.tmp = Path(tempfile.mkdtemp(prefix='dspark-speed-'))
        self.ddir = fake_drafter_dir(self.tmp)

    def tearDown(self):
        S, OV = self.S, self.OV
        (S.make_arms, S.timed_call, S.call_record, S.prepare_prompts, S.build_manifest) = self.saved[:5]
        S.ARM_CONFIGS.clear()
        S.ARM_CONFIGS.update(self.saved[5])
        OV.SPEC[:] = self.saved[6]
        OV.STATE.clear()
        OV.STATE.update(self.saved[7])
        shutil.rmtree(self.tmp, ignore_errors=True)

    def spec(self):
        return [dict(name='dspark-base', rule='strict', drafter_kind='dspark', drafter=str(self.ddir)),
                dict(name='dspark-w3', rule='strict', drafter_kind='dspark', target_adapter='/adapters/w3'),
                dict(name='dspark-w3-delta4', rule='delta-4-k1-m2-ledger', drafter_kind='dspark',
                     target_adapter='/adapters/w3'),
                dict(name='lora-dflash', rule='strict', target_adapter='/adapters/w1')]

    def test_install_refuses_bad_specs(self):
        with self.assertRaises(SystemExit):
            self.OV.install([dict(name='x', rule='strict', drafter_kind='eagle')])
        with self.assertRaises(SystemExit):
            self.OV.install([dict(name='x', rule='strict', drafter_kind='dspark', post_answer=True)])

    def test_models_arms_and_manifest(self):
        OV, S = self.OV, self.S
        OV.STATE.update(models={}, targets={}, dspark={})
        pinned_t, pinned_d = tiny_pair(seed=1)
        w3_t, _ = tiny_pair(seed=2)
        w1_t, w1_d = tiny_pair(seed=3)
        drafts = []
        loads = []

        def load_target(adapter=None, checkpoint=None):
            loads.append(('target', adapter))
            return w3_t

        def load_models(adapter=None, checkpoint=None, drafter=None):
            loads.append(('models', adapter))
            return w1_t, w1_d

        def shared(path, target, device='cuda:0'):
            d = tiny_pair(seed=1)[1]
            drafts.append((path, target, d))
            return d
        spec = self.spec()
        OV.install(spec)
        names = [s['name'] for s in spec]
        configs = S.load_configs(['strict'] + names)
        stop = [NEVER]
        with mock.patch.object(OV.F, 'load_target', load_target), mock.patch.object(OV.F, 'load_models', load_models), \
                mock.patch('dspark_model.load_dspark_shared', shared):
            arms = OV.make_arms(pinned_t, pinned_d, configs, stop, official_generate=lambda *x, **k: None)
        # one W3 target for both W3 arms; the DFlash spec arm loads its own pair as before
        self.assertEqual(sorted(loads), [('models', '/adapters/w1'), ('target', '/adapters/w3')])
        self.assertEqual(len(drafts), 2)  # (pinned, ddir) and (w3, default dir)
        self.assertEqual(drafts[0][0], str(self.ddir))
        self.assertIs(drafts[0][1], pinned_t)
        self.assertEqual(drafts[1][0], str(F.dspark_default_dir()))
        self.assertIs(drafts[1][1], w3_t)
        for name in ('dspark-base', 'dspark-w3', 'dspark-w3-delta4'):
            self.assertEqual(arms[name].block_size, 8)
        self.assertIsNone(arms['dspark-base'].hook)
        self.assertIsNone(arms['dspark-w3'].hook)
        self.assertIsInstance(arms['dspark-w3-delta4'].hook, A.AdmissionHook)
        self.assertIsInstance(arms['lora-dflash'].hook, A.AdmissionHook)
        self.assertEqual(arms['lora-dflash'].block_size, 16)
        # the DSpark call is the plain loop: greedy output of its target, block 8, through call_record
        ids = torch.randint(0, 90, (1, 7), generator=torch.Generator().manual_seed(4))
        result, timing = S.timed_call(arms['dspark-base'], ids, 25, lambda: None)
        self.assertTrue(torch.equal(result.output_ids, greedy(pinned_t, ids, 25)))
        self.assertTrue(all(1 <= n <= 8 for n in result.acceptance_lengths))
        call = dict(arm='dspark-base', **{'pass': 0}, set='gsm8k', index=0, gid=0, turn=1, slot=0, position=0, seq=0)
        rec = S.call_record(call, dict(line=3), arms['dspark-base'], result, timing, ids, None, stop)
        self.assertEqual(rec['rounds'], len(result.acceptance_lengths))
        self.assertNotIn('admission', rec)
        result, timing = S.timed_call(arms['dspark-w3-delta4'], ids, 25, lambda: None)
        rec = S.call_record(dict(call, arm='dspark-w3-delta4'), dict(line=3), arms['dspark-w3-delta4'], result,
                            timing, ids, None, stop)
        self.assertIn('admission', rec)
        # manifest entries
        a = S.parse_args(['--arms', 'strict'] + names)
        with mock.patch.object(torch.cuda, 'get_device_name', lambda i=0: 'cpu-test'), \
                mock.patch.object(OV.F, 'dir_identity', lambda path, files: dict(path=str(path), sha256={'f': 'x'})):
            m = S.build_manifest(a, {}, configs, [], stop, 'vendor')
        for name in ('dspark-base', 'dspark-w3'):
            e = m['arms'][name]
            self.assertEqual((e['decoder'], e['block_size']), ('dspark_speculation.dspark_generate', 8))
            self.assertTrue(e['hook'].startswith('none'))
            self.assertEqual(e['b2_spec']['drafter_kind'], 'dspark')
            self.assertEqual(e['b2_spec']['drafter_identity']['kind'], 'dspark')
        self.assertEqual(m['arms']['dspark-base']['b2_spec']['drafter_identity']['path'], str(self.ddir))
        self.assertEqual(m['arms']['dspark-w3-delta4']['hook'], 'admission.AdmissionHook(rule)')
        old = m['arms']['lora-dflash']
        self.assertEqual((old['decoder'], old['block_size']), ('admission.generate_with_admission', 16))
        self.assertNotIn('drafter_kind', old['b2_spec'])
        self.assertNotIn('drafter_identity', old['b2_spec'])
        self.assertEqual(m['settings']['block_size'], 16)


if __name__ == '__main__':
    unittest.main()


# ---------------------------------------------------------------- report (scripts/dspark_eval_3090_report.py)

import dspark_eval_3090_report as R
import vd_v1_correctness as C
import vd_v1_fullset_grade as G

N = 6
SIZES = {n: N for n in R.DATASETS}
STOP = 151645
SHA_W3, SHA_W1, SHA_D = 'a3' * 32, 'b1' * 32, 'dd' * 32
LABELS = ('dspark-base-strict', 'dspark-w3-strict', 'dspark-w1-strict')
ROUNDS = {'strict': 4, 'dspark-base-strict': 5, 'dspark-w3-strict': 4, 'dspark-w1-strict': 5}


def frec(arm, name, i, rounds=4, ids=None):
    ids = list(ids) if ids is not None else list(range(19)) + [STOP]
    acc = [len(ids) // rounds + (1 if k < len(ids) % rounds else 0) for k in range(rounds)]
    return dict(dataset=name, index=i, arm=arm, input_hash=f'h-{name}-{i}', output_ids=ids, output_tokens=len(ids),
                completed=STOP in ids, acceptance_lengths=acc, rounds=rounds)


def records(arm, name, i):
    # one base output differs from DFlash strict (gsm8k index 0); W3 fails index 1 of each set (text '7 ...')
    ids = None
    if arm == 'dspark-base-strict' and name == 'gsm8k' and i == 0:
        ids = list(range(10)) + [99] + list(range(11, 19)) + [STOP]
    if arm == 'dspark-w3-strict' and i == 1:
        ids = [7] + list(range(1, 19)) + [STOP]
    return frec(arm, name, i, ROUNDS[arm], ids)


def dflash_manifest():
    return dict(settings=dict(max_new_tokens=2048, block_size=16, temperature=0.0, enable_thinking=False,
                              stop_token_ids=[STOP], attention_implementation='sdpa', dtype='bfloat16', prompts='all'),
                models=dict(target=dict(repo_id='Qwen/Qwen3-4B', revision='r'), drafter=dict(repo_id='z', revision='d')),
                vendor_revision='v', dataset_revisions=dict(gsm8k='r'))


def dspark_manifest(label, sha=None):
    m = dflash_manifest()
    m['settings'].update(block_size=8, drafter_kind='dspark')
    m['models']['drafter'] = R.dspark_source()
    m['arm_labels'] = {label: 'strict'}
    m['dspark_drafter'] = dict(kind='dspark', sha256={'model.safetensors': SHA_D})
    if sha:
        m['target_override'] = dict(kind='lora-adapter', sha256={'adapter_model.safetensors': sha})
    return m


def write_arm(top, arm, shards=1, manifest=None, n=N):
    d = Path(top) / arm
    d.mkdir(parents=True)
    for name in R.DATASETS:
        for k in range(shards):
            lines = [json.dumps(records(arm, name, i)) for i in range(n) if i % shards == k]
            (d / f'{name}.shard{k}of{shards}.jsonl').write_text(''.join(x + '\n' for x in lines))
    if manifest is not None:
        (d / 'manifest.json').write_text(json.dumps(manifest))


def write_layout(root):
    root = Path(root)
    (root / 'dflash').mkdir(parents=True)
    (root / 'dflash' / 'manifest.json').write_text(json.dumps(dflash_manifest()))
    write_arm(root / 'dflash', 'strict', shards=2)
    for label, sha in zip(LABELS, (None, SHA_W3, SHA_W1)):
        write_arm(root / 'run', label, manifest=dspark_manifest(label, sha))
    return root / 'run', root / 'dflash'


def write_grades(root, run, dflash):
    loaded, _ = G.load_two_dirs(run, dflash, ['strict'] + list(LABELS), ['strict'], list(R.DATASETS),
                                allow_partial=True, set_sizes=SIZES)
    rows = {n: [dict(task_id=f'{n}/{i}') for i in range(N)] for n in R.DATASETS}
    graders = {n: (lambda row, text: dict(passed=not text.startswith('7'), status='ok')) for n in R.DATASETS}
    report, graded = G.evaluate(loaded, 'strict', list(LABELS), list(R.DATASETS),
                                lambda x: ' '.join(str(t) for t in C.cut_at_stop(x)[0]), graders, rows)
    out = Path(root) / 'grades'
    (out / 'g').mkdir(parents=True)
    for arm, sets in graded.items():
        recs = [r for n in R.DATASETS for r in sets[n].values()]
        (out / 'g' / f'grades-{arm}.json').write_text(json.dumps(dict(arm=arm, records=recs)))
    (out / 'g.json').write_text(json.dumps(report))
    return out / 'g.json'


SPEED_FACTOR = {'ar': 0.25, 'strict': 1.0, 'dspark-base': 1.1, 'dspark-w3': 1.2, 'dspark-w1': 1.1}
SPEED_ROUND = {'ar': 1, 'strict': 5, 'dspark-base': 5, 'dspark-w3': 6, 'dspark-w1': 5}


def write_speed(d, arms, ar=True, passes=2):
    d = Path(d)
    d.mkdir(parents=True)
    calls, recs, t = [], [], 1000.0
    for p in range(passes):
        for s in ('gsm8k', 'mbpp'):
            for i in range(3):
                for arm in arms + (['ar'] if ar and p == 0 else []):
                    c = {'pass': p, 'set': s, 'index': i, 'turn': 1, 'arm': arm}
                    calls.append(c)
                    tokens = 120 + 30 * i
                    sec = tokens / 100 / SPEED_FACTOR[arm] * (1 + 0.01 * ((i + p) % 3))
                    n_rounds = tokens // SPEED_ROUND[arm]
                    recs.append(dict(c, output_tokens=tokens, wall_seconds=sec, rounds=n_rounds,
                                     acceptance_lengths=[SPEED_ROUND[arm]] * n_rounds, tpot_seconds=sec / tokens,
                                     ttft_seconds=0.01, output_ids=[1, 2, 3], input_hash=f'{s}-{i}', t_start_unix=t,
                                     t_end_unix=t + sec, contaminated=False, contamination=[]))
                    t += sec + 0.5
    (d / 'manifest.json').write_text(json.dumps(dict(
        settings=dict(arms=(['ar'] if ar else []) + arms, passes=passes, ar_passes=1 if ar else 0, limit=None,
                      b2_spec=[]), gpu='TEST GPU', host='test', watcher=dict(seconds=1.0))))
    (d / 'schedule.json').write_text(json.dumps(dict(calls=calls)))
    (d / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
    (d / 'events.jsonl').write_text(json.dumps(dict(kind='start', t=999.0, exclusive=True)) + '\n')
    return d


class Report(unittest.TestCase):
    def test_check_good_and_problems(self):
        with tempfile.TemporaryDirectory() as d:
            run, dflash = write_layout(d)
            shas = {'dspark-w3-strict': SHA_W3, 'dspark-w1-strict': SHA_W1}
            self.assertEqual(R.check_inputs(run, dflash, LABELS[0], shas, dspark_sha=SHA_D, sizes=SIZES), [])
            bad = dspark_manifest('dspark-w1-strict', SHA_W3)
            bad['settings']['block_size'] = 16
            bad['settings']['max_new_tokens'] = 512
            (Path(run) / 'dspark-w1-strict' / 'manifest.json').write_text(json.dumps(bad))
            base = dspark_manifest('dspark-base-strict', SHA_W3)
            base['vendor_revision'] = 'other'
            (Path(run) / 'dspark-base-strict' / 'manifest.json').write_text(json.dumps(base))
            (Path(run) / 'dspark-w3-strict' / 'mbpp.shard0of1.jsonl').unlink()
            text = '\n'.join(R.check_inputs(run, dflash, LABELS[0], shas, dspark_sha='ee' * 32, sizes=SIZES))
            for item in ('settings.block_size is 16', 'adapter sha256', 'settings.max_new_tokens: 512 vs 2048',
                         'the base label has a target override', 'differ in vendor_revision', 'DSpark sha256',
                         'missing: run: dspark-w3-strict/mbpp.shard*of*.jsonl', 'dspark-w3-strict/mbpp: 0 of 6'):
                self.assertIn(item, text)

    def test_report_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            run, dflash = write_layout(d)
            grades = write_grades(d, run, dflash)
            sa = write_speed(Path(d) / 'speed-a', ['strict', 'dspark-base', 'dspark-w3'])
            sb = write_speed(Path(d) / 'speed-b', ['strict', 'dspark-base', 'dspark-w1'], ar=False)
            check = Path(d) / 'check-w3.json'
            check.write_text(json.dumps(dict(ok=True, problems=[], lora_parameters=7, trainable_parameters_in_record=7,
                                             layers_changed=[34, 35], min_cosine=0.9995, time='t IST')))
            smoke = Path(d) / 'smoke'
            write_arm(smoke, 'dspark-base-strict', n=2)
            out = Path(d) / 'out'
            argv = ['report', '--fullset-dir', str(run), '--dflash-dir', str(dflash), '--grades-json', str(grades),
                    '--speed-dir', str(sa), '--speed-dir', str(sb), '--smoke-dir', str(smoke),
                    '--adapter-arm', 'dspark-w3-strict=/a/w3', '--adapter-arm', 'dspark-w1-strict=/a/w1',
                    '--adapter-check', f'dspark-w3-strict={check}', '--adapter-check', 'dspark-w1-strict=-',
                    '--near-tie', '-',
                    '--md', str(out / 'r.md'), '--json', str(out / 'r.json'), '--summary', str(out / 's.json'),
                    '--resamples', '400']
            with mock.patch.object(R.T, 'SET_SIZES', SIZES), mock.patch.object(R, 'SET_SIZES', SIZES):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(R.main(argv), 0)
            rep = json.loads((out / 'r.json').read_text())
            s = json.loads((out / 's.json').read_text())
            md = (out / 'r.md').read_text()
        self.assertTrue(rep['fullset_complete'])
        self.assertEqual(rep['compare'], ['dspark-w3-strict / dspark-base-strict', 'dspark-w1-strict / dspark-base-strict',
                                          'dspark-w3-strict / dspark-w1-strict'])
        c = s['comparisons']
        # W3: 4 rounds against 5 for the same length -> tokens per round x1.25, rounds x0.8; W1 = base
        self.assertAlmostEqual(c['dspark-w3-strict / dspark-base-strict']['tokens_per_round'], 1.25)
        self.assertAlmostEqual(c['dspark-w3-strict / dspark-base-strict']['rounds'], 0.8)
        self.assertLess(c['dspark-w3-strict / dspark-base-strict']['tokens_per_round_p'], 0.01)
        self.assertAlmostEqual(c['dspark-w1-strict / dspark-base-strict']['tokens_per_round'], 1.0)
        self.assertAlmostEqual(c['dspark-w3-strict / dspark-w1-strict']['tokens_per_round'], 1.25)
        # accuracy: W3 fails one prompt per set -> -4/24 against base
        acc = c['dspark-w3-strict / dspark-base-strict']['accuracy']['pooled']
        self.assertAlmostEqual(acc['diff'], -100 * 4 / 24)
        self.assertEqual(acc['n'], 24)
        self.assertIsNotNone(acc['mcnemar_p'])
        # identity of the base against DFlash strict: 23 of 24 (one output differs at token 10)
        ident = s['identity_vs_dflash']
        self.assertEqual((ident['identical'], ident['paired'], ident['first_difference_min']), (23, 24, 10))
        self.assertEqual(rep['smoke_identity'], dict(available=True, compared=8, equal=7))
        # speed: same-process pairs and the indirect W3 / W1
        sp = s['speed']
        self.assertAlmostEqual(sp['speed-a']['pairs']['dspark-w3 / dspark-base']['throughput'], 1.2 / 1.1, places=2)
        self.assertIsNone(sp['speed-b']['pairs']['dspark-w1 / ar'])
        self.assertIsNotNone(sp['speed-a']['pairs']['dspark-base / ar'])
        self.assertIn('dspark-w1 / dspark-base', sp['speed-b']['pairs'])
        ind = s['speed_indirect']['dspark-w3 / dspark-w1']
        self.assertAlmostEqual(ind['ratio'], 1.2 / 1.1, places=2)
        self.assertEqual(ind['prompts'], 6)
        self.assertEqual(s['adapter_checks_ok'], {'dspark-w3-strict': True, 'dspark-w1-strict': None})
        for text in ('### dspark-w3-strict / dspark-base-strict', 'Tokens per round x1.250', 'INDIRECT',
                     'Identical outputs 23 of 24', '7 of 8 outputs identical', 'speed-a', 'Per set: dspark-w3-strict'):
            self.assertIn(text, md)


class NearTie(unittest.TestCase):
    def test_first_difference_and_classify(self):
        import dspark_near_tie_check as NT
        self.assertEqual(NT.first_difference([1, 2, 3], [1, 2, 4]), 2)
        self.assertIsNone(NT.first_difference([1, 2], [1, 2, 3]))
        self.assertIsNone(NT.first_difference([1, 2], [1, 2]))
        logits = torch.full((10,), -5.0)
        logits[3], logits[7], logits[1] = 33.0, 32.8, 30.0
        c = NT.classify(logits, 7, 3, 1.0)
        self.assertEqual(c['kind'], 'near-tie')
        self.assertAlmostEqual(c['margin'], 0.2, places=5)
        self.assertEqual([t for t, _ in c['top']], [3, 7, 1])
        self.assertEqual(NT.classify(logits, 1, 3, 1.0)['kind'], 'problem')  # not the two best tokens
        self.assertEqual(NT.classify(logits, 7, 3, 0.1)['kind'], 'problem')  # margin above the limit
