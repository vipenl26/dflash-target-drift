"""Cap fix of dflash5-delta4 (CPU): id subset source run (scripts/dflash_prefix_subset.py --ids-file), the MAX_NEW
cap of results/dflash10-rollouts/chain-praj.sh (COLLECT string, preflight and smoke check on a subset source run) and
the replace-merge (scripts/dflash_replace_capped.py).

The tests build a tiny world in a temporary folder: a co-align-v1 run with 48 dev rows, a parent run with train rows
of two sources, a prefix subset (the dflash5-v1 role), a base collect with a small cap (fake decode through the real
collector loop and merge), an id subset of the cut rows and a regen collect with a larger cap.
"""
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import common
import dflash_prefix_subset as S
import dflash_replace_capped as RC
import dr_v1_collect as D
import levers_train as T

CHAIN = ROOT / 'results' / 'dflash10-rollouts' / 'chain-praj.sh'
STOPS = D.STOP_IDS
N_TRAIN = 24
N_DEV = 48
BASE_CAP, REGEN_CAP = 8, 20
QUIET = lambda m: None


def full_answer(pid):
    """The 'true' greedy answer of a prompt: its length depends on the id; it ends with a stop id."""
    j = int(pid.rsplit('u', 1)[-1]) if 'u' in pid else int(pid.split(':')[1])
    n = 3 + (j * 5) % 25
    return [100 + j + t for t in range(n - 1)] + [STOPS[0]]


def make_decode(cap, change=()):
    """Fake decode with a cap: the first `cap` tokens of the full answer. Ids in `change` get another token at 2."""
    def decode(row):
        out = full_answer(row['id'])[:cap]
        if row['id'] in change:
            out[2] = 7
        return dict(output_ids=out, trace=[len(out)], rounds=1, admissions=[],
                    admission=dict(admissions=1, committed_tokens=len(out)))
    return decode


def make_world(root):
    """co-align-v1 (dev rows), parent dflash10-like run, prefix subset 'd5-v1'. Returns the root."""
    root = Path(root)
    dev_prompts, dev_roll = [], []
    for k in range(N_DEV):
        dev_prompts.append(json.dumps(dict(id=f'math:validation:{k}', domain='math', prompt=f'v{k}', answer='1',
                                           input_ids=[7, 8, k], partition='validation', source='gsm8k')))
        dev_roll.append('{"prompt_id": "math:validation:%d",  "partition": "validation", "step": 0, '
                        '"output_ids": [%d, 151645], "completed": true, "source": "x"}' % (k, k))
    ca = root / 'co-align-v1'
    ca.mkdir(parents=True)
    (ca / 'prompts.jsonl').write_text(''.join(x + '\n' for x in dev_prompts))
    (ca / 'rollouts.jsonl').write_text(''.join(x + '\n' for x in dev_roll))
    train = []
    for j in range(N_TRAIN + 6):
        pid = f'nemotron-chat:u{j}' if j % 3 else f'codealpaca:{j}'
        train.append(json.dumps(dict(id=pid, domain='chat' if j % 3 else 'code', prompt=f'q{j}', answer=None,
                                     input_ids=list(range(4 + j % 5)), partition='train', source='dflash10-v1')))
    lines = train[:5] + dev_prompts[:10] + train[5:] + dev_prompts[10:]  # dev rows between train rows
    parent = root / 'd10-v1'
    parent.mkdir()
    (parent / 'prompts.jsonl').write_text(''.join(x + '\n' for x in lines))
    (parent / 'rollouts.jsonl').write_text(''.join(x + '\n' for x in dev_roll))
    (parent / 'manifest.json').write_text(json.dumps(dict(seed=17, counts=dict(chosen=dict(chat=20, codealpaca=10)))))
    S.main(['--src', 'd10-v1', '--dst', 'd5-v1', '--train-rows', str(N_TRAIN), '--data-root', str(root)])
    return root


def collect_shards(root, run, source_run, cap, num_shards=2, decode=None, settings_extra=None, only=None):
    """Shard files of a run (not merged). `only`: collect only these prompt ids (a run stopped part-way)."""
    rows, _, _ = D.load_source(root, source_run)
    for k in range(num_shards):
        s = dict(mode='delta4', source_run=source_run, max_new_tokens=cap, stop_ids=list(STOPS),
                 num_shards=num_shards, limit=None, block_size=16, temperature=0.0, top_p=None, seed=None,
                 batch_prompts=None, drafter=dict(path='/d', sha256='ff7ca834ab'), rule=dict(sha256='5edc'),
                 experiment_id='dflash10-rollouts')
        s.update(settings_extra or {})
        D.ensure_meta(D.meta_path(root, run, k, num_shards), dict(settings=s, starts=[dict(n=0)]))
        mine = [r for r in D.shard_rows(rows, k, num_shards) if only is None or r['id'] in only]
        D.collect_rows(mine, decode or make_decode(cap), D.shard_path(root, run, k, num_shards),
                       'delta4', STOPS, log=QUIET, experiment_id='dflash10-rollouts')


def collect_merge(root, run, source_run, cap, num_shards=2, decode=None, settings_extra=None):
    collect_shards(root, run, source_run, cap, num_shards, decode, settings_extra)
    return D.merge(root, run, source_run, num_shards, log=QUIET)


def cut_ids(root, run):
    return [json.loads(x)['prompt_id'] for x in (Path(root) / run / 'rollouts.jsonl').read_text().splitlines()
            if json.loads(x)['partition'] == 'train' and not json.loads(x)['completed']]


def train_ids(root, run):
    return [json.loads(x)['id'] for x in (Path(root) / run / 'prompts.jsonl').read_text().splitlines()
            if json.loads(x)['partition'] == 'train']


def heredoc(marker):
    """The python text of the chain heredoc that follows the line that contains `marker`."""
    text = CHAIN.read_text()
    start = text.index('\n', text.index(marker)) + 1
    return text[start:text.index('\nPYEOF', start)] + '\n'


def run_py(code, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT / 'scripts'))
    return subprocess.run([sys.executable, '-', *map(str, args)], input=code, text=True, capture_output=True, env=env)


class IdSubset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_world(self.tmp.name)
        self.ids = self.root / 'ids.txt'

    def tearDown(self):
        self.tmp.cleanup()

    def subset(self, ids, dst='sub'):
        self.ids.write_text(''.join(i + '\n' for i in ids))
        return S.main(['--src', 'd5-v1', '--dst', dst, '--ids-file', str(self.ids), '--data-root', str(self.root)])

    def test_prefix_mode_is_unchanged(self):
        m = json.loads((self.root / 'd5-v1' / 'manifest.json').read_text())
        self.assertEqual(m['kind'], 'dflash-prefix-subset')
        self.assertNotIn('ids_file', m)
        self.assertEqual(list(m), ['kind', 'run', 'parent_run', 'parent_prompts_sha256', 'parent_manifest_sha256', 'rule',
                                   'request', 'counts', 'outputs', 'created'])
        self.assertEqual(m['outputs']['train_rows'], N_TRAIN)
        self.assertEqual(train_ids(self.root, 'd5-v1'), train_ids(self.root, 'd10-v1')[:N_TRAIN])

    def test_rows_in_source_order_and_dev_rows_byte_for_byte(self):
        src_train = train_ids(self.root, 'd5-v1')
        pick = [src_train[k] for k in (17, 3, 9, 0, 22)]  # not in source order
        m = self.subset(pick + [''])                       # a blank line is ignored
        self.assertEqual(train_ids(self.root, 'sub'), [i for i in src_train if i in pick])
        src_lines = (self.root / 'd5-v1' / 'prompts.jsonl').read_bytes().split(b'\n')
        sub_lines = (self.root / 'sub' / 'prompts.jsonl').read_bytes().split(b'\n')
        keep = [x for x in src_lines if x.strip() and (json.loads(x)['partition'] != 'train' or json.loads(x)['id'] in pick)]
        self.assertEqual([x for x in sub_lines if x.strip()], keep)  # byte for byte, dev rows in place
        self.assertEqual((self.root / 'sub' / 'rollouts.jsonl').read_bytes(),
                         (self.root / 'd5-v1' / 'rollouts.jsonl').read_bytes())
        self.assertEqual(m['kind'], 'dflash-id-subset')
        self.assertEqual(m['ids_file']['name'], 'ids.txt')
        self.assertEqual(m['ids_file']['ids'], 5)
        self.assertEqual(m['ids_file']['sha256'], D.file_sha256(self.ids))
        self.assertEqual(m['outputs']['train_rows'], 5)
        self.assertEqual(m['outputs']['dev_rows'], N_DEV)
        self.assertEqual(m['outputs']['prompts_sha256'], D.file_sha256(self.root / 'sub' / 'prompts.jsonl'))
        self.assertEqual(sum(m['counts']['chosen'].values()), 5)
        self.assertEqual(set(m['counts']['chosen']), {'chat', 'codealpaca'})
        rows, dev_lines, _ = D.load_source(self.root, 'sub')  # the collector reads it
        self.assertEqual(len(D.train_rows(rows)), 5)
        self.assertEqual(len(dev_lines), N_DEV)

    def test_stops_on_missing_dev_or_repeated_ids(self):
        src_train = train_ids(self.root, 'd5-v1')
        for bad in ([src_train[0], 'nemotron-chat:nope'],             # not in the source
                    [src_train[0], 'math:validation:3'],              # not a train row
                    [src_train[0], src_train[1], src_train[0]],       # repeated
                    [train_ids(self.root, 'd10-v1')[N_TRAIN + 1]],    # in the parent but not in the source
                    []):                                              # empty
            with self.assertRaises(SystemExit, msg=str(bad)):
                self.subset(bad)
            self.assertFalse((self.root / 'sub').exists())
        with self.assertRaises(SystemExit):  # --train-rows and --ids-file together
            S.main(['--src', 'd5-v1', '--dst', 'x', '--train-rows', '3', '--ids-file', str(self.ids),
                    '--data-root', str(self.root)])


class Chain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_world(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def collect_line(self, env):
        script = (f'R=/x; eval "$(grep -E \'^(SRC|AUF|RULE_FILE|EXP|MAX_NEW|COLLECT)=\' {CHAIN})"; echo "$COLLECT"')
        e = {k: v for k, v in os.environ.items() if k not in ('MAX_NEW', 'SRC')}
        e.update(env)
        return subprocess.run(['bash', '-c', script], capture_output=True, text=True, env=e, check=True).stdout.strip()

    def test_bash_syntax_and_collect_string(self):
        subprocess.run(['bash', '-n', str(CHAIN)], check=True)
        old = ('scripts/dr_v1_collect.py --mode delta4 --source-run dflash10-v1 --drafter '
               '/x/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280 --rule '
               'configs/vd-v1/delta-4-k1-m2-ledger.json --max-new-tokens 512 --experiment-id dflash10-rollouts')
        self.assertEqual(self.collect_line({}), old)  # MAX_NEW unset: the old command
        self.assertEqual(self.collect_line(dict(MAX_NEW='2048')), old.replace('512', '2048'))
        # No other hard-coded 512 cap in the commands or the checks (the default of MAX_NEW only).
        code = [x for x in CHAIN.read_text().splitlines() if not x.lstrip().startswith('#')]
        self.assertEqual([x for x in code if re.search(r'\b512\b', x)], ['MAX_NEW=${MAX_NEW:-512}            '
                         '# answer cap (new tokens); 2048 for the regen of the cut rows (2026-11-17)'])

    def test_preflight_accepts_an_id_subset_source(self):
        src_train = train_ids(self.root, 'd5-v1')
        ids = self.root / 'ids.txt'
        ids.write_text('\n'.join(src_train[::3]) + '\n')
        S.main(['--src', 'd5-v1', '--dst', 'sub', '--ids-file', str(ids), '--data-root', str(self.root)])
        code = heredoc("cpu - $DATA $SRC $EXPECT_TRAIN <<'PYEOF'")
        n = len(src_train[::3])
        got = run_py(code, self.root, 'sub', n)
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        self.assertTrue(json.loads(got.stdout.strip().splitlines()[-1])['ok'])
        self.assertNotEqual(run_py(code, self.root, 'sub', n + 1).returncode, 0)  # wrong EXPECT_TRAIN

    def test_smoke_check_uses_the_cap(self):
        code = heredoc("cpu - $DATA $SMOKE $SHARDS $SRC $MAX_NEW <<'PYEOF'")
        rows, _, _ = D.load_source(self.root, 'd5-v1')
        run, n = 'smoke', 2
        for k in range(n):
            s = dict(mode='delta4', source_run='d5-v1', max_new_tokens=2048, stop_ids=list(STOPS), num_shards=n,
                     limit=2, block_size=16, temperature=0.0, top_p=None, seed=None, batch_prompts=None,
                     drafter=dict(path='/d', sha256='ff7ca834ab'), rule=dict(config=dict(max_gap=4.0)),
                     experiment_id='dflash10-rollouts')
            D.ensure_meta(D.meta_path(self.root, run, k, n), dict(settings=s, starts=[dict(n=0)]))
            D.collect_rows(D.shard_rows(rows, k, n, 2), lambda r: dict(output_ids=[5] * 600, trace=[600], rounds=1,
                                                                        admissions=[], admission=dict(admissions=0, committed_tokens=600)),
                           D.shard_path(self.root, run, k, n), 'delta4', STOPS, log=QUIET, experiment_id='dflash10-rollouts')
        D.merge(self.root, run, 'd5-v1', n, limit=2, log=QUIET)
        ok = run_py(code, self.root, run, n, 'd5-v1', 2048)
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        self.assertNotEqual(run_py(code, self.root, run, n, 'd5-v1', 512).returncode, 0)  # 600 tokens > 512, cap differs


class Replace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_world(self.tmp.name)
        self.base_m = collect_merge(self.root, 'base', 'd5-v1', BASE_CAP)
        self.cut = cut_ids(self.root, 'base')
        self.ids = self.root / 'cut-ids.txt'
        self.ids.write_text(''.join(i + '\n' for i in self.cut))
        S.main(['--src', 'd5-v1', '--dst', 'cut-src', '--ids-file', str(self.ids), '--data-root', str(self.root)])

    def tearDown(self):
        self.tmp.cleanup()

    def regen(self, run='regen', cap=REGEN_CAP, change=(), source='cut-src', **kw):
        return collect_merge(self.root, run, source, cap, num_shards=3, decode=make_decode(cap, change), **kw)

    def test_world(self):
        self.assertGreater(len(self.cut), 5)
        self.assertLess(len(self.cut), N_TRAIN)
        lens = [len(full_answer(i)) for i in self.cut]
        self.assertTrue(any(n > REGEN_CAP for n in lens) and any(n <= REGEN_CAP for n in lens))

    def test_replace_rows_order_bytes_and_stats(self):
        changed = self.cut[1]
        self.regen(change=(changed,))
        m = RC.replace(self.root, 'base', 'regen', 'dst', log=QUIET)
        base = (self.root / 'base' / 'rollouts.jsonl').read_bytes().split(b'\n')[:-1]
        regen = {json.loads(x)['prompt_id']: x for x in (self.root / 'regen' / 'rollouts.jsonl').read_bytes().split(b'\n')[:-1]}
        dst = (self.root / 'dst' / 'rollouts.jsonl').read_bytes().split(b'\n')[:-1]
        self.assertEqual(len(dst), len(base))
        cut = set(self.cut)
        for b, d in zip(base, dst):
            i = json.loads(b)['prompt_id']
            self.assertEqual(d, regen[i] if i in cut else b)  # byte for byte, base order
        self.assertEqual((self.root / 'dst' / 'prompts.jsonl').read_bytes(), (self.root / 'base' / 'prompts.jsonl').read_bytes())
        with mock.patch.object(common, 'DATA', self.root):
            train = T.load_rollouts('dst', ('train',), 0)
            self.assertEqual(T.load_rollouts('dst', ('validation', 'monitor'), 0),
                             T.load_rollouts('base', ('validation', 'monitor'), 0))
        self.assertEqual(len(train), N_TRAIN)
        for r in train:
            want = full_answer(r['prompt_id'])[:REGEN_CAP if r['prompt_id'] in cut else BASE_CAP]
            if r['prompt_id'] == changed:
                want[2] = 7
            self.assertEqual(r['output_ids'], want)
        s = m['stats']
        n_still = sum(1 for i in self.cut if len(full_answer(i)) > REGEN_CAP)
        self.assertEqual(s['train_rollouts'], N_TRAIN)
        self.assertEqual(s['replaced'], len(self.cut))
        self.assertEqual(s['replaced_still_at_new_cap'], n_still)
        self.assertEqual(s['still_cut'], n_still)
        self.assertEqual(s['completed'], N_TRAIN - n_still)
        self.assertEqual(s['output_tokens'], sum(len(r['output_ids']) for r in train))
        self.assertEqual(s['prefix_check']['same'], len(self.cut) - 1)
        self.assertEqual(s['prefix_check']['differ'], 1)
        self.assertEqual(s['prefix_check']['first_differences'], [dict(prompt_id=changed, index=2)])
        self.assertEqual(m['settings']['max_new_tokens'], REGEN_CAP)
        self.assertEqual(m['caps'], dict(base=BASE_CAP, regen=REGEN_CAP, settings_note=m['caps']['settings_note']))
        self.assertEqual(m['rollouts_sha256'], D.file_sha256(self.root / 'dst' / 'rollouts.jsonl'))
        self.assertEqual(m['inputs']['base']['rollouts_sha256'], D.file_sha256(self.root / 'base' / 'rollouts.jsonl'))
        self.assertEqual(m['inputs']['regen']['rollouts_sha256'], D.file_sha256(self.root / 'regen' / 'rollouts.jsonl'))
        self.assertEqual(m['source_run'], 'd5-v1')
        self.assertEqual(m['dev_rows_copied'], N_DEV)
        self.assertEqual(m['prompt_ids'], self.base_m['prompt_ids'])
        self.assertEqual(m['counts'], self.base_m['counts'])

    def test_stops(self):
        # A cut row without a regen row: the regen source misses one cut id.
        ids = self.root / 'less.txt'
        ids.write_text('\n'.join(self.cut[1:]) + '\n')
        S.main(['--src', 'd5-v1', '--dst', 'less-src', '--ids-file', str(ids), '--data-root', str(self.root)])
        self.regen('less', source='less-src')
        with self.assertRaises(SystemExit):
            RC.replace(self.root, 'base', 'less', 'dst', log=QUIET)
        # Regen ids that are not cut rows of the base.
        done = [i for i in train_ids(self.root, 'd5-v1') if i not in set(self.cut)]
        ids.write_text('\n'.join(self.cut + done[:1]) + '\n')
        S.main(['--src', 'd5-v1', '--dst', 'more-src', '--ids-file', str(ids), '--data-root', str(self.root)])
        self.regen('more', source='more-src')
        with self.assertRaises(SystemExit):
            RC.replace(self.root, 'base', 'more', 'dst', log=QUIET)
        # Other decoder settings, a smaller cap.
        self.regen('other', settings_extra=dict(drafter=dict(path='/d', sha256='other')))
        with self.assertRaises(SystemExit):
            RC.replace(self.root, 'base', 'other', 'dst', log=QUIET)
        self.regen('small', cap=BASE_CAP - 1)
        with self.assertRaises(SystemExit):
            RC.replace(self.root, 'base', 'small', 'dst', log=QUIET)
        self.assertFalse((self.root / 'dst').exists())
        # A repeated id in the regen file.
        self.regen()
        path = self.root / 'regen' / 'rollouts.jsonl'
        good = path.read_bytes()
        path.write_bytes(good + good.split(b'\n')[-2] + b'\n')
        with self.assertRaises(SystemExit):
            RC.replace(self.root, 'base', 'regen', 'dst', log=QUIET)
        path.write_bytes(good)
        # Dev lines that differ.
        lines = good.split(b'\n')
        lines[0] = lines[0].replace(b'"step": 0', b'"step":0')
        path.write_bytes(b'\n'.join(lines))
        with self.assertRaises(SystemExit):
            RC.replace(self.root, 'base', 'regen', 'dst', log=QUIET)
        path.write_bytes(good)
        # The same run names, an existing dst.
        with self.assertRaises(SystemExit):
            RC.replace(self.root, 'base', 'regen', 'base', log=QUIET)
        self.assertEqual(RC.main(['--base', 'base', '--regen', 'regen', '--dst', 'dst', '--data-root', str(self.root)]), 0)
        with self.assertRaises(SystemExit):
            RC.replace(self.root, 'base', 'regen', 'dst', log=QUIET)


def shard_lines(root, run):
    """{prompt_id: raw line} of all shard files of a run."""
    out = {}
    for p in sorted((Path(root) / run / 'shards').glob('rollouts.shard*.jsonl')):
        for raw in p.read_bytes().split(b'\n'):
            if raw.strip():
                out[json.loads(raw)['prompt_id']] = raw
    return out


class ReplacePartial(unittest.TestCase):
    """--partial: unmerged regen runs (shard files only), cut rows without a regen row are kept."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_world(self.tmp.name)
        collect_merge(self.root, 'base', 'd5-v1', BASE_CAP)
        self.cut = cut_ids(self.root, 'base')
        self.ids = self.root / 'cut-ids.txt'
        self.ids.write_text(''.join(i + '\n' for i in self.cut))
        S.main(['--src', 'd5-v1', '--dst', 'cut-src', '--ids-file', str(self.ids), '--data-root', str(self.root)])
        # Run A: 3 shards of cut-src, stopped part-way (the first half of the cut ids).
        # Run B: 2 shards of its own source (the last cut ids, overlap of 2 ids with A), stopped part-way.
        h = len(self.cut) // 2
        self.a_ids, self.b_ids = set(self.cut[:h]), set(self.cut[h - 2:-1])
        self.changed = self.cut[1]
        collect_shards(self.root, 'ra', 'cut-src', REGEN_CAP, 3, make_decode(REGEN_CAP, (self.changed,)), only=self.a_ids)
        ids = self.root / 'b-ids.txt'
        ids.write_text(''.join(i + '\n' for i in self.cut[h - 2:]))
        S.main(['--src', 'd5-v1', '--dst', 'cut-src-b', '--ids-file', str(ids), '--data-root', str(self.root)])
        collect_shards(self.root, 'rb', 'cut-src-b', REGEN_CAP, 2, only=self.b_ids)

    def tearDown(self):
        self.tmp.cleanup()

    def run_partial(self, regens=('ra', 'rb'), dst='dst'):
        return RC.replace_partial(self.root, 'base', list(regens), dst, log=QUIET)

    def test_replaced_and_kept_rows(self):
        m = self.run_partial()
        base = (self.root / 'base' / 'rollouts.jsonl').read_bytes().split(b'\n')[:-1]
        dst = (self.root / 'dst' / 'rollouts.jsonl').read_bytes().split(b'\n')[:-1]
        a, b = shard_lines(self.root, 'ra'), shard_lines(self.root, 'rb')
        self.assertEqual(len(dst), len(base))
        for x, y in zip(base, dst):
            i = json.loads(x)['prompt_id']
            self.assertEqual(y, a[i] if i in a else b[i] if i in b else x)  # byte for byte, base order, A wins
        self.assertEqual((self.root / 'dst' / 'prompts.jsonl').read_bytes(), (self.root / 'base' / 'prompts.jsonl').read_bytes())
        with mock.patch.object(common, 'DATA', self.root):
            train = T.load_rollouts('dst', ('train',), 0)
            self.assertEqual(T.load_rollouts('dst', ('validation', 'monitor'), 0),
                             T.load_rollouts('base', ('validation', 'monitor'), 0))
        self.assertEqual(len(train), N_TRAIN)
        done = self.a_ids | self.b_ids
        kept = [i for i in self.cut if i not in done]
        self.assertEqual(kept, self.cut[-1:])
        for r in train:
            want = full_answer(r['prompt_id'])[:REGEN_CAP if r['prompt_id'] in done else BASE_CAP]
            if r['prompt_id'] == self.changed:
                want[2] = 7
            self.assertEqual(r['output_ids'], want)
        s = m['stats']
        n_still = sum(1 for i in done if len(full_answer(i)) > REGEN_CAP)
        self.assertEqual(s['train_rollouts'], N_TRAIN)
        self.assertEqual(s['replaced'], len(done))
        self.assertEqual(s['kept_cut'], len(kept))
        self.assertEqual(s['replaced_per_run'], dict(ra=len(self.a_ids), rb=len(self.b_ids - self.a_ids)))
        self.assertEqual(s['duplicates_ignored'], dict(ra=0, rb=2))
        self.assertEqual(s['replaced_still_at_new_cap'], n_still)
        self.assertEqual(s['replaced_completed'], len(done) - n_still)
        self.assertEqual(s['still_cut'], n_still + len(kept))
        self.assertEqual(s['completed'], N_TRAIN - n_still - len(kept))
        self.assertEqual(s['replaced_output_tokens'], sum(len(r['output_ids']) for r in train if r['prompt_id'] in done))
        self.assertEqual(s['prefix_check']['same'], len(done) - 1)
        self.assertEqual(s['prefix_check']['first_differences'], [dict(prompt_id=self.changed, index=2)])
        self.assertEqual(m['kind'], 'dflash-replace-capped-partial')
        self.assertIs(m['partial'], True)
        self.assertEqual(m['settings']['max_new_tokens'], REGEN_CAP)
        self.assertEqual(m['rollouts_sha256'], D.file_sha256(self.root / 'dst' / 'rollouts.jsonl'))
        ra, rb = m['inputs']['regen']
        self.assertEqual((ra['run'], ra['source_run'], ra['num_shards'], ra['rows']), ('ra', 'cut-src', 3, len(self.a_ids)))
        self.assertEqual((rb['run'], rb['source_run'], rb['num_shards'], rb['rows']), ('rb', 'cut-src-b', 2, len(self.b_ids)))
        for k, f in enumerate(ra['shards']):
            p = D.shard_path(self.root, 'ra', k, 3)
            self.assertEqual(f['file'], p.name)
            self.assertEqual(f['sha256'], D.file_sha256(p))
            self.assertEqual(f['lines_used'], len(p.read_text().splitlines()))
            self.assertEqual(f['dropped_last_lines'], 0)

    def test_cut_last_line_is_ignored_and_shards_are_not_changed(self):
        p0, p1 = D.shard_path(self.root, 'ra', 0, 3), D.shard_path(self.root, 'ra', 1, 3)
        good0, good1 = p0.read_bytes(), p1.read_bytes()
        last1 = good1.split(b'\n')[-2]
        p0.write_bytes(good0 + b'{"prompt_id":"' + self.cut[-1].encode())        # no newline (killed mid-write)
        p1.write_bytes(good1[:-len(last1) - 1] + last1[:len(last1) // 2] + b'\n')  # last line does not parse
        before = {p: p.read_bytes() for p in (self.root / 'ra' / 'shards').iterdir()}
        m = self.run_partial(regens=('ra',))
        self.assertEqual({p: p.read_bytes() for p in (self.root / 'ra' / 'shards').iterdir()}, before)  # no writes
        f0, f1 = m['inputs']['regen'][0]['shards'][:2]
        self.assertEqual((f0['dropped_last_lines'], f0['bytes_used']), (1, len(good0)))
        self.assertEqual((f1['dropped_last_lines'], f1['bytes_used']), (1, len(good1) - len(last1) - 1))
        lost = json.loads(last1)['prompt_id']
        self.assertEqual(m['stats']['replaced'], len(self.a_ids) - 1)
        dst = {json.loads(x)['prompt_id']: x for x in (self.root / 'dst' / 'rollouts.jsonl').read_bytes().split(b'\n')[:-1]}
        base = {json.loads(x)['prompt_id']: x for x in (self.root / 'base' / 'rollouts.jsonl').read_bytes().split(b'\n')[:-1]}
        self.assertEqual(dst[lost], base[lost])  # its base line is kept
        # A line that does not parse and is not the last line: stop.
        p1.write_bytes(good1[:-len(last1) - 1] + last1[:len(last1) // 2] + b'\n' + last1 + b'\n')
        with self.assertRaises(SystemExit):
            self.run_partial(regens=('ra',), dst='dst2')

    def test_stops(self):
        # A regen id that is not a cut row of the base.
        done = [i for i in train_ids(self.root, 'd5-v1') if i not in set(self.cut)]
        collect_shards(self.root, 'rx', 'd5-v1', REGEN_CAP, 2, only={self.cut[0], done[0]})
        # Shard meta settings that differ inside one run.
        collect_shards(self.root, 'rm', 'cut-src', REGEN_CAP, 2, only=self.a_ids)
        mp = D.meta_path(self.root, 'rm', 1, 2)
        meta = json.loads(mp.read_text())
        meta['settings']['block_size'] = 8
        mp.write_text(json.dumps(meta))
        # A meta file is missing (num_shards differs from the meta count).
        collect_shards(self.root, 'rn', 'cut-src', REGEN_CAP, 3, only=self.a_ids)
        D.meta_path(self.root, 'rn', 2, 3).unlink()
        # Other decoder settings than the base (drafter sha256), a smaller cap, regen runs with other caps.
        collect_shards(self.root, 'rd', 'cut-src', REGEN_CAP, 2, settings_extra=dict(drafter=dict(path='/d', sha256='o')),
                       only=self.a_ids)
        collect_shards(self.root, 'rs', 'cut-src', BASE_CAP - 1, 2, make_decode(BASE_CAP - 1), only=self.a_ids)
        collect_shards(self.root, 'rc', 'cut-src', REGEN_CAP + 1, 2, make_decode(REGEN_CAP + 1), only=self.a_ids)
        # A repeated id inside one run.
        collect_shards(self.root, 'rr', 'cut-src', REGEN_CAP, 2, only=self.a_ids)
        p = D.shard_path(self.root, 'rr', 0, 2)
        p.write_bytes(p.read_bytes() + p.read_bytes().split(b'\n')[0] + b'\n')
        # A regen prompt line that differs from the base prompt line.
        S.main(['--src', 'd5-v1', '--dst', 'cut-src-p', '--ids-file', str(self.ids), '--data-root', str(self.root)])
        pp = self.root / 'cut-src-p' / 'prompts.jsonl'
        collect_shards(self.root, 'rp', 'cut-src-p', REGEN_CAP, 2, only=self.a_ids)
        lines = pp.read_text().splitlines()
        j = next(k for k, x in enumerate(lines) if json.loads(x)['id'] in self.a_ids)
        lines[j] = lines[j].replace('"prompt": ', '"prompt":')
        pp.write_text('\n'.join(lines) + '\n')
        for regens in (['rx'], ['rm'], ['rn'], ['rd'], ['rs'], ['ra', 'rc'], ['rr'], ['rp'], ['nope'], ['ra', 'ra'],
                       ['base'], ['dst']):
            with self.assertRaises(SystemExit, msg=str(regens)):
                self.run_partial(regens=regens)
            self.assertFalse((self.root / 'dst').exists(), str(regens))
        self.run_partial()
        with self.assertRaises(SystemExit):  # dst exists
            self.run_partial()

    def test_deterministic(self):
        m1, m2 = self.run_partial(dst='d1'), self.run_partial(dst='d2')
        for f in ('rollouts.jsonl', 'prompts.jsonl'):
            self.assertEqual((self.root / 'd1' / f).read_bytes(), (self.root / 'd2' / f).read_bytes())
        drop = lambda m: {k: v for k, v in m.items() if k not in ('run', 'merged')}
        self.assertEqual(drop(m1), drop(m2))
        self.assertEqual(json.loads((self.root / 'd1' / 'manifest.json').read_text())['stats'], m1['stats'])

    def test_cli_and_non_partial_unchanged(self):
        collect_merge(self.root, 'regen', 'cut-src', REGEN_CAP, num_shards=3)
        self.assertEqual(RC.main(['--base', 'base', '--regen', 'regen', '--dst', 'np', '--data-root', str(self.root)]), 0)
        m = json.loads((self.root / 'np' / 'manifest.json').read_text())
        self.assertEqual(m['kind'], 'dflash-replace-capped')
        self.assertNotIn('partial', m)
        self.assertEqual(list(m), ['experiment_id', 'kind', 'run', 'mode', 'source_run', 'source', 'settings', 'drafter',
                                   'rule', 'temperature', 'top_p', 'seed', 'prompts', 'dev_rows_copied', 'dev_rows_note',
                                   'rule_note', 'caps', 'inputs', 'counts', 'stats', 'base_stats', 'regen_stats',
                                   'prompt_ids', 'prompts_sha256', 'rollouts_sha256', 'merged'])
        self.assertNotIn('kept_cut', m['stats'])
        self.assertIsInstance(m['inputs']['regen'], dict)
        with self.assertRaises(SystemExit):  # two regen runs need --partial
            RC.main(['--base', 'base', '--regen', 'regen', 'ra', '--dst', 'np2', '--data-root', str(self.root)])
        with self.assertRaises(SystemExit):  # an unmerged run without --partial
            RC.main(['--base', 'base', '--regen', 'ra', '--dst', 'np2', '--data-root', str(self.root)])
        self.assertFalse((self.root / 'np2').exists())
        self.assertEqual(RC.main(['--partial', '--base', 'base', '--regen', 'ra', 'rb', '--dst', 'p',
                                  '--data-root', str(self.root)]), 0)
        self.assertEqual(json.loads((self.root / 'p' / 'manifest.json').read_text())['stats']['replaced'],
                         len(self.a_ids | self.b_ids))


if __name__ == '__main__':
    unittest.main()
