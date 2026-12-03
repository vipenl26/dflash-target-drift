"""DSpark drafter with a relaxed rule on the RTX 3090 (2026-11-29, results/dspark-relax-3090), CPU only, tiny models.

1. vd_v1_fullset with --drafter-kind dspark and two relaxed arms in one process: the hooks get the rule configs
   (loop_guard included), run_loop writes both label folders with dspark_generate and block 8, the admissions stay in
   the ledger, and the manifest of the chain arguments maps each label to its rule.
2. results/dspark-relax-3090/spec.json in ov_b2_speed: the spec checks pass; make_arms gives the pinned target to the
   AUF arm and to the three DSpark arms (no second target), one DSpark drafter, the AUF drafter once; the hooks carry
   the rule configs; the auf-delta4 entry equals the one of results/stack-3090/spec.json.
3. scripts/dspark_relax_3090_report.py: the decision rule (limits included), the smoke admission check, the input
   check (good layout and the problems) and the report end to end on a small synthetic layout in four run folders.
"""
from pathlib import Path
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
import common
import dspark_relax_3090_report as RR
import vd_v1_correctness as C
import vd_v1_fullset as F
import vd_v1_fullset_grade as G
from dspark_speculation import dspark_generate
from test_dspark_rollouts import tiny_pair, NEVER

torch.set_num_threads(2)
D4 = 'delta-4-k1-m2-ledger'
G4 = 'sweep-g4-p30'
SPEC = ROOT / 'results/dspark-relax-3090/spec.json'
SPEED_ARMS = ['strict', 'delta-4', 'auf-delta4', 'dspark-base', 'dspark-g4', 'dspark-d4']


def tiny_prompts(n_sets=(('seta', 3), ('setb', 2)), seed=3):
    g = torch.Generator().manual_seed(seed)
    prompts = []
    for name, n in n_sets:
        for i in range(n):
            ids = torch.randint(0, 90, (1, 6 + i), generator=g)
            prompts.append(dict(dataset=name, index=i, input_ids=ids, input_hash=F.input_hash(ids),
                                input_tokens=ids.shape[1]))
    return prompts


# ---------------------------------------------------------------- 1. full sets: two relaxed arms, one process

class FullsetTwoRelaxedArms(unittest.TestCase):
    ARGV = ['--drafter-kind', 'dspark', '--arms', G4, D4, '--arm-labels', 'dspark-g4', 'dspark-d4',
            '--output-dir', 'results/dspark-relax-3090-fullset']

    def labelled_arms(self):
        a = F.parse_args(self.ARGV)
        arms = F.load_arms(a.arms)
        rules = dict(zip(a.arm_labels, a.arms))
        return a, {label: arms[name] for label, name in rules.items()}, rules

    def test_hooks_get_the_rules(self):
        _, arms, rules = self.labelled_arms()
        self.assertEqual(rules, {'dspark-g4': G4, 'dspark-d4': D4})
        hooks = F.make_hooks(arms)
        g4, d4 = hooks['dspark-g4'].cfg, hooks['dspark-d4'].cfg
        self.assertEqual((g4.enabled, g4.max_gap, g4.per_block, g4.k_min, g4.budget_rate, g4.loop_guard, g4.name),
                         (True, 4.0, 16, 0, 0.3, 8, G4))
        self.assertEqual((d4.enabled, d4.max_gap, d4.per_block, d4.k_min, d4.budget_rate, d4.loop_guard, d4.name),
                         (True, 4.0, 2, 1, 0.028, 0, D4))
        self.assertTrue(all(h.judge is None for h in hooks.values()))

    def test_manifest_of_the_chain_arguments(self):
        a, arms, _ = self.labelled_arms()
        self.assertEqual(F.block_size_of(a), 8)
        with mock.patch.object(torch.cuda, 'get_device_name', lambda i=0: 'cpu-test'):
            m = F.build_manifest(a, arms, {'gsm8k': dict(revision='r', lines=3)}, [151645], 'vendor')
        self.assertEqual(m['arm_labels'], {'dspark-g4': G4, 'dspark-d4': D4})
        self.assertEqual(m['arms']['dspark-g4']['loop_guard'], 8)
        self.assertEqual(m['arms']['dspark-d4']['budget_rate'], 0.028)
        self.assertEqual((m['settings']['drafter_kind'], m['settings']['block_size']), ('dspark', 8))
        self.assertEqual(m['arm_files'], {'dspark-g4': f'configs/vd-v1/{G4}.json', 'dspark-d4': f'configs/vd-v1/{D4}.json'})
        self.assertNotIn('target_override', m)
        # the report check accepts the rule configs of this manifest
        for label, rule in (('dspark-g4', G4), ('dspark-d4', D4)):
            self.assertEqual(RR.rule_problems('m', m['arms'][label], label, rule), [])

    def test_run_loop_writes_both_labels(self):
        target, draft = tiny_pair(seed=7)
        prompts = tiny_prompts()
        _, arms, rules = self.labelled_arms()
        new = 40
        with tempfile.TemporaryDirectory() as tmp:
            written = F.run_loop(target, draft, prompts, arms, tmp, max_new_tokens=new, stop_token_ids=[NEVER],
                                 block_size=F.DSPARK_BLOCK_SIZE, generate=dspark_generate, log=lambda m: None,
                                 rules=rules)
            recs = {label: [json.loads(line) for f in sorted(Path(tmp, label).glob('*.jsonl'))
                            for line in f.read_text().splitlines()] for label in rules}
        self.assertEqual(sum(written.values()), 10)
        cfgs = {label: arms[label] for label in rules}
        for label, rs in recs.items():
            self.assertEqual(len(rs), 5)
            for r in rs:
                self.assertEqual((r['arm'], r['rule']), (label, rules[label]))
                self.assertTrue(all(1 <= n <= 8 for n in r['acceptance_lengths']))
                m = G.record_metrics(r)
                self.assertLessEqual(m['admissions'], RR.ledger_limit(cfgs[label], m['committed_tokens']))
        # the gap-4 rule acts on the tiny pair (small logits: every mismatch is within 4 nats)
        self.assertGreater(sum(G.record_metrics(r)['admissions'] for r in recs['dspark-g4']), 0)


# ---------------------------------------------------------------- 2. spec.json in ov_b2_speed

class FakeDFlash:
    loads = []

    def __init__(self, path):
        self.path, self.block_size = path, 16

    def to(self, device):
        return self

    def eval(self):
        return self

    @classmethod
    def from_pretrained(cls, path, **kw):
        cls.loads.append(str(path))
        return cls(path)


class SpeedSpec(unittest.TestCase):
    def setUp(self):
        import ov_b2_speed as OV
        import vd_v1_speed as S
        self.OV, self.S = OV, S
        self.saved = (S.make_arms, S.timed_call, S.call_record, S.prepare_prompts, S.build_manifest,
                      dict(S.ARM_CONFIGS), list(OV.SPEC), {k: (dict(v) if isinstance(v, dict) else v)
                                                          for k, v in OV.STATE.items()})
        self.spec = json.loads(SPEC.read_text())

    def tearDown(self):
        S, OV = self.S, self.OV
        (S.make_arms, S.timed_call, S.call_record, S.prepare_prompts, S.build_manifest) = self.saved[:5]
        S.ARM_CONFIGS.clear()
        S.ARM_CONFIGS.update(self.saved[5])
        OV.SPEC[:] = self.saved[6]
        OV.STATE.clear()
        OV.STATE.update(self.saved[7])

    def test_spec_passes_the_checks(self):
        OV, S = self.OV, self.S
        names = [s['name'] for s in self.spec]
        self.assertEqual(names, ['auf-delta4', 'dspark-base', 'dspark-g4', 'dspark-d4'])
        self.assertEqual(len(set(names)), len(names))
        self.assertFalse(any(n in S.ARMS for n in names))  # ov_b2_speed.main: distinct and new
        OV.install(self.spec)
        for s in self.spec:
            self.assertTrue((ROOT / F.ARM_DIR / f'{s["rule"]}.json').is_file())
            self.assertIsNone(s['target_adapter'])
            self.assertIsNone(s['target_checkpoint'])
            if OV.is_dspark(s):
                self.assertIsNone(s['drafter'])  # the official checkpoint
                self.assertTrue(all((Path(OV.dspark_dir(s)) / f).is_file() for f in ('config.json', 'model.safetensors')))
        a = S.parse_args(['--arms'] + SPEED_ARMS + ['--ar-passes', '0', '--passes', '3'])
        self.assertEqual(a.arms, SPEED_ARMS)
        self.assertEqual(S.ARM_CONFIGS['dspark-g4'], G4)
        # the auf-delta4 entry is the one of the 13 Nov stack run
        stack = {s['name']: s for s in json.loads((ROOT / 'results/stack-3090/spec.json').read_text())}['auf-delta4']
        mine = self.spec[0]
        self.assertEqual({k: v for k, v in mine.items() if k != 'stack'}, {k: v for k, v in stack.items() if k != 'stack'})

    def test_one_target_for_all_arms(self):
        OV, S = self.OV, self.S
        OV.STATE.update(models={}, targets={}, dspark={})
        pinned_t, pinned_d = tiny_pair(seed=1)
        shared = []

        def load_shared(path, target, device='cuda:0'):
            d = tiny_pair(seed=2)[1]
            shared.append((path, target))
            return d

        def no_load(*args, **kwargs):
            raise AssertionError('a second target must not be loaded')
        OV.install(self.spec)
        configs = S.load_configs(SPEED_ARMS)
        FakeDFlash.loads = []
        with mock.patch.object(OV.F, 'load_target', no_load), mock.patch.object(OV.F, 'load_models', no_load), \
                mock.patch('dspark_model.load_dspark_shared', load_shared), \
                mock.patch('dflash.model.DFlashDraftModel', FakeDFlash):
            arms = OV.make_arms(pinned_t, pinned_d, configs, [NEVER], official_generate=lambda *x, **k: None)
        self.assertEqual(FakeDFlash.loads, [self.spec[0]['drafter']])  # the AUF drafter, once
        auf_t, auf_d = OV.STATE['models'][(None, None, self.spec[0]['drafter'])]
        self.assertIs(auf_t, pinned_t)
        self.assertEqual(len(shared), 1)  # one DSpark drafter for the three DSpark arms
        self.assertEqual(shared[0], (str(F.dspark_default_dir()), pinned_t))
        self.assertEqual(OV.STATE['targets'], {})
        self.assertEqual([a.block_size for a in arms.values() if a.name in ('dspark-base', 'dspark-g4', 'dspark-d4')],
                         [8, 8, 8])
        self.assertEqual([arms[n].block_size for n in ('strict', 'delta-4', 'auf-delta4')], [16, 16, 16])
        self.assertIsNone(arms['dspark-base'].hook)
        self.assertEqual(arms['dspark-g4'].hook.cfg.loop_guard, 8)
        self.assertEqual(arms['dspark-g4'].hook.cfg.budget_rate, 0.3)
        self.assertEqual((arms['dspark-d4'].hook.cfg.per_block, arms['dspark-d4'].hook.cfg.loop_guard), (2, 0))
        self.assertEqual(arms['delta-4'].hook.cfg.name, D4)
        self.assertEqual(arms['auf-delta4'].hook.cfg.name, D4)
        # a relaxed DSpark call through timed_call and call_record: admission record, ledger kept
        ids = torch.randint(0, 90, (1, 7), generator=torch.Generator().manual_seed(4))
        for name in ('dspark-g4', 'dspark-d4'):
            result, timing = S.timed_call(arms[name], ids, 30, lambda: None)
            call = dict(arm=name, **{'pass': 0}, set='gsm8k', index=0, gid=0, turn=1, slot=0, position=0, seq=0)
            rec = S.call_record(call, dict(line=3), arms[name], result, timing, ids, None, [NEVER])
            adm = rec['admission']
            self.assertLessEqual(adm['admissions'], RR.ledger_limit(arms[name].hook.cfg, adm['committed_tokens']))


# ---------------------------------------------------------------- 3. the report

def acc_cells(diff, lo, sets):
    cells = {n: dict(diff_points=v) for n, v in sets.items()}
    cells['pooled'] = dict(diff_points=diff, ci_points=[lo, diff + 1.0], n=2240, mcnemar_p=0.5)
    return dict(available=True, all=cells)


def fake_report(lo=1.05, wall=0.95, diff=-0.5, acc_lo=-1.5, sets=None, speed=True, final=True):
    sets = sets or dict(gsm8k=-0.5, math500=-1.0, humaneval=0.0, mbpp=-2.0)
    pairs = {}
    if speed:
        pairs['dspark-g4 / auf-delta4'] = dict(available=True, prompts=160, throughput=dict(ratio=lo + 0.05, ci=[lo, lo + 0.1]),
                                               wall_time=dict(ratio=wall, ci=[wall - 0.05, wall + 0.05]))
    return dict(fullset_complete=final, accuracy=dict(comparisons={'dspark-g4 / strict': acc_cells(diff, acc_lo, sets)}),
                speed=dict(status='FINAL', pairs=pairs, aliases={a: a for a in ('strict', 'auf-delta4', 'dspark-g4')})
                if speed is not None else None)


class Verdict(unittest.TestCase):
    def test_pass(self):
        v = RR.verdict(fake_report(), 'dspark-g4')
        self.assertEqual((v['status'], v['reasons'], v['missing'], v['final']), ('PASS', [], [], True))
        self.assertEqual(sorted(v['checks']), ['a', 'b', 'c'])

    def test_limits(self):
        # (a) the lower end must be ABOVE 1.00 and the wall time BELOW 1.00
        self.assertEqual(RR.verdict(fake_report(lo=1.00), 'dspark-g4')['status'], 'FAIL')
        self.assertEqual(RR.verdict(fake_report(lo=1.001), 'dspark-g4')['status'], 'PASS')
        self.assertEqual(RR.verdict(fake_report(wall=1.00), 'dspark-g4')['status'], 'FAIL')
        # (b) -1.0 points and a lower end of -2.0 points still pass; below them fail
        self.assertEqual(RR.verdict(fake_report(diff=-1.0, acc_lo=-2.0), 'dspark-g4')['status'], 'PASS')
        self.assertEqual(RR.verdict(fake_report(diff=-1.01), 'dspark-g4')['status'], 'FAIL')
        self.assertEqual(RR.verdict(fake_report(acc_lo=-2.01), 'dspark-g4')['status'], 'FAIL')
        # (c) a set at -3.0 passes, a set below fails, with the set in the reason
        ok = dict(gsm8k=-3.0, math500=0.0, humaneval=0.0, mbpp=0.0)
        self.assertEqual(RR.verdict(fake_report(sets=ok), 'dspark-g4')['status'], 'PASS')
        v = RR.verdict(fake_report(sets=dict(ok, humaneval=-3.05)), 'dspark-g4')
        self.assertEqual(v['status'], 'FAIL')
        self.assertIn('humaneval -3.05', v['reasons'][0])

    def test_missing_parts(self):
        v = RR.verdict(fake_report(speed=None), 'dspark-g4')
        self.assertEqual(v['status'], 'NO VERDICT')
        self.assertIn('no speed run', v['missing'][0])
        self.assertFalse(v['final'])
        v = RR.verdict(fake_report(speed=None, diff=-1.5), 'dspark-g4')  # a failed part decides without speed
        self.assertEqual(v['status'], 'FAIL')
        v = RR.verdict(fake_report(speed=False), 'dspark-g4')
        self.assertEqual(v['status'], 'NO VERDICT')
        self.assertFalse(RR.verdict(fake_report(final=False), 'dspark-g4')['final'])


# synthetic layout: six labels in four run folders
N = 6
SIZES = {n: N for n in RR.DATASETS}
STOP = 151645
SHA_D, SHA_AUF = 'dd' * 32, 'af' * 32
ROUNDS = {'strict': 4, D4: 3, 'auf-delta4': 2, 'dspark-base-strict': 4, 'dspark-g4': 2, 'dspark-d4': 3}
ADMIT = {'strict': 0, D4: 1, 'auf-delta4': 1, 'dspark-base-strict': 0, 'dspark-g4': 2, 'dspark-d4': 1}
FOLDER = {'strict': 'dflash', D4: 'dflash', 'auf-delta4': 'stack', 'dspark-base-strict': 'dsbase',
          'dspark-g4': 'new', 'dspark-d4': 'new'}


def out_ids(arm, name, i):
    if arm == 'dspark-d4' and i == 1:  # dspark-d4 fails index 1 of each set (text '7 ...')
        return [7] + list(range(1, 19)) + [STOP]
    return list(range(19)) + [STOP]


def rec(arm, name, i):
    ids = out_ids(arm, name, i)
    rounds = ROUNDS[arm]
    acc = [len(ids) // rounds + (1 if k < len(ids) % rounds else 0) for k in range(rounds)]
    return dict(dataset=name, index=i, arm=arm, input_hash=f'h-{name}-{i}', output_ids=ids, output_tokens=len(ids),
                completed=True, acceptance_lengths=acc, rounds=rounds,
                admission=dict(rounds=rounds, committed_tokens=len(ids), admissions=ADMIT[arm]))


def rule_dict(rule, old=False):
    d = RR.rule_config(rule).to_dict()
    if old:
        d.pop('loop_guard')  # manifests before 18 Nov have no loop_guard
    return d


def base_manifest(block=16):
    s = common.model_source('Qwen3-4B-DFlash-b16')
    return dict(settings=dict(max_new_tokens=2048, block_size=block, temperature=0.0, enable_thinking=False,
                              stop_token_ids=[STOP], attention_implementation='sdpa', dtype='bfloat16', prompts='all',
                              limit=None),
                models=dict(target=dict(repo_id='Qwen/Qwen3-4B', revision='r'),
                            drafter=dict(repo_id=s['repo_id'], revision=s['revision'])),
                vendor_revision='v', dataset_revisions=dict(gsm8k='r'), started_utc='2026-11-29T10:00:00+00:00')


def dspark_manifest(labels):
    m = base_manifest(8)
    m['settings']['drafter_kind'] = 'dspark'
    m['models']['drafter'] = RR.R.dspark_source()
    m['dspark_drafter'] = dict(kind='dspark', sha256={'model.safetensors': SHA_D})
    m['arm_labels'] = {label: RR.LABEL_INFO[label][1] for label in labels}
    m['arms'] = {label: rule_dict(RR.LABEL_INFO[label][1]) for label in labels}
    return m


def write_arm(top, arm, manifest=None):
    d = Path(top) / arm
    d.mkdir(parents=True)
    for name in RR.DATASETS:
        (d / f'{name}.shard0of1.jsonl').write_text(''.join(json.dumps(rec(arm, name, i)) + '\n' for i in range(N)))
    if manifest is not None:
        (d / 'manifest.json').write_text(json.dumps(manifest))


def write_layout(root):
    root = Path(root)
    dirs = {k: root / k for k in ('dflash', 'stack', 'dsbase', 'new')}
    m = base_manifest()
    m['arms'] = {'strict': rule_dict('strict', old=True), D4: rule_dict(D4, old=True)}
    dirs['dflash'].mkdir(parents=True)
    (dirs['dflash'] / 'manifest.json').write_text(json.dumps(m))
    write_arm(dirs['dflash'], 'strict')
    write_arm(dirs['dflash'], D4)
    auf = base_manifest()
    auf.update(arm_labels={'auf-delta4': D4}, arms={'auf-delta4': rule_dict(D4, old=True)},
               drafter_override=dict(kind='drafter-checkpoint', sha256={'model.safetensors': SHA_AUF}))
    write_arm(dirs['stack'], 'auf-delta4', auf)
    write_arm(dirs['dsbase'], 'dspark-base-strict', dspark_manifest(['dspark-base-strict']))
    for label in ('dspark-g4', 'dspark-d4'):
        write_arm(dirs['new'], label, dspark_manifest(['dspark-g4', 'dspark-d4']))
    return {label: str(dirs[FOLDER[label]]) for label in RR.LABELS}


def write_grades(root, arm_dirs):
    loaded = {}
    for label, d in arm_dirs.items():
        more, _ = G.load_arms(Path(d), [label], list(RR.DATASETS), allow_partial=True, set_sizes=SIZES)
        loaded.update(more)
    rules = [x for x in RR.LABELS if x != 'strict']
    rows = {n: [dict(task_id=f'{n}/{i}') for i in range(N)] for n in RR.DATASETS}
    graders = {n: (lambda row, text: dict(passed=not text.startswith('7'), status='ok')) for n in RR.DATASETS}
    report, graded = G.evaluate({a: loaded[a] for a in RR.LABELS}, 'strict', rules, list(RR.DATASETS),
                                lambda x: ' '.join(str(t) for t in C.cut_at_stop(x)[0]), graders, rows)
    out = Path(root) / 'grades'
    (out / 'g').mkdir(parents=True)
    for arm, sets in graded.items():
        recs = [r for n in RR.DATASETS for r in sets[n].values()]
        (out / 'g' / f'grades-{arm}.json').write_text(json.dumps(dict(arm=arm, records=recs)))
    (out / 'g.json').write_text(json.dumps(report))
    return out / 'g.json'


SPEED_FACTOR = {'strict': 1.0, 'delta-4': 1.1, 'auf-delta4': 1.16, 'dspark-base': 0.97, 'dspark-g4': 1.3,
                'dspark-d4': 1.05}
SPEED_FULL = {'strict': 'strict', 'delta-4': D4, 'auf-delta4': 'auf-delta4', 'dspark-base': 'dspark-base-strict',
              'dspark-g4': 'dspark-g4', 'dspark-d4': 'dspark-d4'}


def write_speed(d, passes=3):
    d = Path(d)
    d.mkdir(parents=True)
    calls, recs, t = [], [], 1000.0
    for p in range(passes):
        for s in ('gsm8k', 'mbpp'):
            for i in range(3):
                for arm in SPEED_ARMS:
                    c = {'pass': p, 'set': s, 'index': i, 'turn': 1, 'arm': arm}
                    calls.append(c)
                    ids = out_ids(SPEED_FULL[arm], s, i)
                    if arm == 'dspark-g4' and i == 2:  # one prompt differs from the full set (determinism count)
                        ids = ids[:-2] + [5, STOP]
                    tokens = 120 + 30 * i
                    sec = tokens / 100 / SPEED_FACTOR[arm] * (1 + 0.01 * ((i + p) % 3))
                    n_rounds = max(tokens // (2 * ROUNDS[SPEED_FULL[arm]]), 1)
                    recs.append(dict(c, output_tokens=tokens, wall_seconds=sec, rounds=n_rounds,
                                     acceptance_lengths=[tokens // n_rounds] * n_rounds, tpot_seconds=sec / tokens,
                                     ttft_seconds=0.01, output_ids=ids, input_hash=f'h-{s}-{i}', t_start_unix=t,
                                     t_end_unix=t + sec, contaminated=False, contamination=[]))
                    t += sec + 0.5
    (d / 'manifest.json').write_text(json.dumps(dict(
        settings=dict(arms=SPEED_ARMS, passes=passes, ar_passes=0, limit=None, b2_spec=[]), gpu='TEST GPU', host='test',
        watcher=dict(seconds=1.0))))
    (d / 'schedule.json').write_text(json.dumps(dict(calls=calls)))
    (d / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
    (d / 'events.jsonl').write_text(json.dumps(dict(kind='start', t=999.0, exclusive=True)) + '\n')
    return d


class Report(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='dspark-relax-'))
        self.patches = [mock.patch.object(RR, 'SET_SIZES', SIZES), mock.patch.object(RR.T, 'SET_SIZES', SIZES),
                        mock.patch.object(RR.R, 'SET_SIZES', SIZES)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_check_good_and_problems(self):
        dirs = write_layout(self.tmp)
        self.assertEqual(RR.check_inputs(dirs, dspark_sha=SHA_D, auf_sha=SHA_AUF, sizes=SIZES), [])
        new = Path(dirs['dspark-g4']) / 'dspark-g4' / 'manifest.json'
        m = json.loads(new.read_text())
        m['arms']['dspark-g4']['loop_guard'] = 0
        m['settings']['limit'] = 2
        new.write_text(json.dumps(m))
        (Path(dirs['dspark-d4']) / 'dspark-d4' / 'mbpp.shard0of1.jsonl').unlink()
        text = '\n'.join(RR.check_inputs(dirs, dspark_sha=SHA_D, auf_sha='00' * 32, sizes=SIZES))
        for item in ('arms[dspark-g4].loop_guard is 0, not 8', 'settings.limit is 2', 'AUF drafter sha256',
                     'dspark-d4/mbpp.shard*of*.jsonl', 'dspark-d4/mbpp: 0 of 6'):
            self.assertIn(item, text)
        self.assertNotIn('settings.limit', '\n'.join(RR.check_inputs(dirs, dspark_sha=SHA_D, auf_sha=SHA_AUF,
                                                                     allow_incomplete=True, sizes=SIZES)))

    def test_smoke_admission_check(self):
        dirs = write_layout(self.tmp)
        run = Path(dirs['dspark-g4'])
        counts, _ = RR.smoke_admissions(run, {'dspark-g4': G4, 'dspark-d4': D4}, SIZES)
        self.assertEqual((counts['dspark-g4']['admissions'], counts['dspark-d4']['admissions']), (48, 24))
        self.assertEqual(RR.smoke_problems(counts, ['dspark-g4']), [])
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(RR.main(['smoke', '--run-dir', str(run)]), 0)
        self.assertIn('smoke admissions dspark-g4 (sweep-g4-p30): 24 prompts, 480 output tokens, 48 admissions = '
                      '10.00 %', out.getvalue())
        # dspark-d4 above its ledger (floor(0.028 x 20 + 2) = 2): stop
        f = run / 'dspark-d4' / 'gsm8k.shard0of1.jsonl'
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        rows[0]['admission']['admissions'] = 3
        f.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        counts, _ = RR.smoke_admissions(run, {'dspark-g4': G4, 'dspark-d4': D4}, SIZES)
        self.assertIn('ledger', RR.smoke_problems(counts, ['dspark-g4'])[0])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(RR.main(['smoke', '--run-dir', str(run)]), 4)
        # dspark-g4 without admissions: stop; a missing folder: stop
        counts, _ = RR.smoke_admissions(Path(dirs['strict']), {'dspark-g4': 'strict'}, SIZES)
        self.assertIn('no smoke record', RR.smoke_problems(counts, ['dspark-g4'])[0])
        counts, _ = RR.smoke_admissions(Path(dirs['strict']), {'strict': 'strict'}, SIZES)
        self.assertIn('no admission', RR.smoke_problems(counts, ['strict'])[0])

    def test_report_end_to_end(self):
        dirs = write_layout(self.tmp)
        grades = write_grades(self.tmp, dirs)
        speed = write_speed(self.tmp / 'speed')
        out = self.tmp / 'out'
        out.mkdir()
        argv = ['report'] + [x for label, d in dirs.items() for x in ('--arm', f'{label}={d}')] + [
            '--grades-json', str(grades), '--speed-dir', str(speed), '--smoke-dir', dirs['dspark-g4'],
            '--md', str(out / 'r.md'), '--json', str(out / 'r.json'), '--summary', str(out / 's.json'),
            '--resamples', '400']
        with redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(RR.main(argv), 0)
        rep = json.loads((out / 'r.json').read_text())
        s = json.loads((out / 's.json').read_text())
        md = (out / 'r.md').read_text()
        self.assertTrue(rep['fullset_complete'])
        # verdict: dspark-g4 passes all three parts; dspark-d4 fails all three
        g4, d4 = s['verdict']['dspark-g4'], s['verdict']['dspark-d4']
        self.assertEqual((g4['status'], g4['final']), ('PASS', True))
        self.assertAlmostEqual(g4['checks']['a']['throughput'], 1.3 / 1.16, places=3)
        self.assertAlmostEqual(g4['checks']['a']['wall_time'], 1.16 / 1.3, places=3)
        self.assertEqual(d4['status'], 'FAIL')
        self.assertEqual([r[:3] for r in d4['reasons']], ['(a)', '(b)', '(c)'])
        self.assertAlmostEqual(d4['checks']['b']['diff_points'], -100 * 4 / 24)
        # full-set ratios: dspark-g4 2 rounds against auf-delta4 2 rounds; against strict 4 rounds -> x2.0 tokens per round
        c = s['comparisons']
        self.assertAlmostEqual(c['dspark-g4 / auf-delta4']['tokens_per_round'], 1.0)
        self.assertAlmostEqual(c['dspark-g4 / strict']['tokens_per_round'], 2.0)
        self.assertAlmostEqual(c['dspark-d4 / delta-4-k1-m2-ledger']['tokens_per_round'], 1.0)
        self.assertAlmostEqual(c['dspark-g4 / dspark-base-strict']['rounds'], 0.5)
        self.assertAlmostEqual(c['dspark-g4 / dspark-d4']['accuracy']['pooled']['diff'], 100 * 4 / 24)
        self.assertAlmostEqual(c['auf-delta4 / strict']['speed']['throughput'], 1.16, places=3)
        self.assertAlmostEqual(s['arms']['dspark-g4']['drafter_only_share'], 0.1)
        self.assertEqual(s['arms']['dspark-g4']['loops'], 0)
        # speed: one process, all pairs direct; determinism count
        agree = rep['speed']['fullset_agreement']
        self.assertEqual((agree['dspark-g4/gsm8k']['exact'], agree['dspark-g4/gsm8k']['found']), (6, 9))
        self.assertEqual((agree['auf-delta4/mbpp']['exact'], agree['auf-delta4/mbpp']['found']), (9, 9))
        self.assertEqual(rep['smoke']['counts']['dspark-g4']['admissions'], 48)
        for text in ('**dspark-g4: PASS**', '**dspark-d4: FAIL**', '### dspark-g4 / auf-delta4 (the main question',
                     '### dspark-d4 / delta-4-k1-m2-ledger', 'Speed: throughput x1.121', 'dspark-g4 12/18',
                     'BF16 near-ties', 'identical outputs on', '| dspark-g4 | DSpark | sweep-g4-p30 | 2026-11-29 15:30 IST',
                     'Throughput per set'):
            self.assertIn(text, md)
        self.assertIn('dspark-g4: PASS', printed.getvalue())

    def test_report_without_speed_and_grades(self):
        dirs = write_layout(self.tmp)
        out = self.tmp / 'out'
        out.mkdir()
        argv = ['report'] + [x for label, d in dirs.items() for x in ('--arm', f'{label}={d}')] + [
            '--grades-json', '-', '--speed-dir', '-', '--smoke-dir', '-', '--md', str(out / 'r.md'),
            '--json', str(out / 'r.json'), '--summary', str(out / 's.json'), '--resamples', '200']
        with redirect_stdout(io.StringIO()):
            self.assertEqual(RR.main(argv), 0)
        s = json.loads((out / 's.json').read_text())
        self.assertEqual(s['verdict']['dspark-g4']['status'], 'NO VERDICT')
        self.assertIn('not available (no speed run)', (out / 'r.md').read_text())

    def test_bad_options(self):
        with self.assertRaises(ValueError):
            RR.arm_dirs_of(['nolabel=/x'])
        with self.assertRaises(ValueError):
            RR.aliases_of(['a=strict', 'b=strict'])
        with self.assertRaises(ValueError):
            RR.aliases_of(['a=unknown'])
        self.assertEqual(RR.arm_dirs_of(['dspark-g4=/m'])['dspark-g4'], '/m')
        self.assertEqual(RR.arm_dirs_of(None)['auf-delta4'], 'results/stack-3090-fullset')


if __name__ == '__main__':
    unittest.main()
