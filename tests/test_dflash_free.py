"""dflash5-free (CPU): MODE and DRAFTER of results/dflash10-rollouts/chain-praj.sh (the old defaults stay the same;
free mode has no --rule; the smoke check of a free run), and scripts/dflash_free_budget.py (size math, build-sft
budget stop, loop measure, the ov_t_train.py input).

The tests build a tiny world in a temporary folder: co-align-v1 with 48 dev rows, a source run 'd5' with 12 train
rows (dflash5-v1 role), a pilot source run (the first 4 train rows, scripts/dflash_prefix_subset.py) and free-mode
runs written through the real collector loop and merge with a fake decode.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import dflash_free_budget as B
import dflash_prefix_subset as S
import dr_v1_collect as D

CHAIN = ROOT / 'results' / 'dflash10-rollouts' / 'chain-praj.sh'
STOPS = D.STOP_IDS
N_DEV, N_TRAIN, N_PILOT, CAP = 48, 12, 4, 200
AUF_SHA = 'ff7ca83407ff3a7d16ba12b22cbe7456125da27ddd2d95f117bd1be059001495'
PINNED_SHA = 'a21d0ffe5970c84e9a0710ccb12087d1a4bcbedf979e623476c92c9d005a9cd4'
QUIET = lambda m: None


def prompt_len(j):
    return 10 * (j + 1)                      # train row j: 10, 20, 30, ... prompt tokens


def answer(j):
    """Fake free-run answer of train row j: every 4th row is a loop at the cap; the others end with a stop id."""
    if j % 4 == 0:
        return [7, 8, 9, 10] * (CAP // 4)    # 200 tokens, period 4: a loop, at the cap, not completed
    n = 20 + 5 * j
    return [1000 * (j + 1) + t for t in range(n - 1)] + [STOPS[0]]


def make_world(root):
    root = Path(root)
    dev_prompts, dev_roll = [], []
    for k in range(N_DEV):
        dev_prompts.append(json.dumps(dict(id=f'math:validation:{k}', domain='math', prompt=f'v{k}', answer='1',
                                           input_ids=[7, 8, k], partition='validation', source='gsm8k')))
        dev_roll.append(json.dumps(dict(prompt_id=f'math:validation:{k}', partition='validation', step=0,
                                        output_ids=[k, 151645], completed=True, source='x')))
    ca = root / 'co-align-v1'
    ca.mkdir(parents=True)
    (ca / 'prompts.jsonl').write_text(''.join(x + '\n' for x in dev_prompts))
    (ca / 'rollouts.jsonl').write_text(''.join(x + '\n' for x in dev_roll))
    train = [json.dumps(dict(id=f'nemotron-chat:u{j}', domain='chat', prompt=f'q{j}', answer=None,
                             input_ids=list(range(prompt_len(j))), partition='train', source='dflash10-v1'))
             for j in range(N_TRAIN)]
    d5 = root / 'd5'
    d5.mkdir()
    (d5 / 'prompts.jsonl').write_text(''.join(x + '\n' for x in dev_prompts + train))
    (d5 / 'rollouts.jsonl').write_text(''.join(x + '\n' for x in dev_roll))
    (d5 / 'manifest.json').write_text(json.dumps(dict(seed=17, counts=dict(chosen=dict(chat=N_TRAIN)))))
    S.main(['--src', 'd5', '--dst', 'd5-pilot-v1', '--train-rows', str(N_PILOT), '--data-root', str(root)])
    return root


def decode(row):
    j = int(row['id'].rsplit('u', 1)[1])
    out = answer(j)
    m = j % 3
    return dict(output_ids=out, trace=[len(out)], rounds=1, admissions=[], seconds=2.0,
                free=dict(drafted=15, mismatches=m, target_agreement=1 - m / 15))


def free_run(root, run, source_run, num_shards=2, limit=None, sha=PINNED_SHA):
    rows, _, _ = D.load_source(root, source_run)
    for k in range(num_shards):
        s = dict(mode='free', source_run=source_run, max_new_tokens=CAP, stop_ids=list(STOPS), num_shards=num_shards,
                 limit=limit, block_size=16, temperature=0.0, top_p=None, seed=None, batch_prompts=None,
                 drafter=dict(path='/m/Qwen3-4B-DFlash-b16', sha256=sha), rule=None, experiment_id='dflash10-rollouts')
        D.ensure_meta(D.meta_path(root, run, k, num_shards), dict(settings=s, starts=[dict(n=0)]))
        D.collect_rows(D.shard_rows(rows, k, num_shards, limit), decode, D.shard_path(root, run, k, num_shards), 'free',
                       STOPS, log=QUIET, experiment_id='dflash10-rollouts')
    return D.merge(root, run, source_run, num_shards, limit=limit, log=QUIET)


def heredoc(marker):
    text = CHAIN.read_text()
    start = text.index('\n', text.index(marker)) + 1
    return text[start:text.index('\nPYEOF', start)] + '\n'


def chain_vars(env, names):
    """Evaluate the variable block of the chain (SRC= ... COLLECT=) with R=/x; print the named variables."""
    lines = CHAIN.read_text().splitlines()
    a = next(i for i, x in enumerate(lines) if x.startswith('SRC='))
    b = next(i for i, x in enumerate(lines) if x.startswith('COLLECT='))
    block = '\n'.join(lines[a:b + 1])
    script = 'R=/x\n' + block + '\n' + ''.join(f'printf "%s\\n" "${n}"\n' for n in names)
    e = {k: v for k, v in os.environ.items() if k not in ('MODE', 'DRAFTER', 'DRAFTER_SHA', 'RUN', 'SMOKE', 'SRC',
                                                           'MAX_NEW')}
    e.update(env)
    out = subprocess.run(['bash', '-c', script], capture_output=True, text=True, env=e, check=True).stdout
    return dict(zip(names, out.split('\n')))


def args(**kw):
    a = dict(data_root=None, budget_tokens=B.BUDGET_TOKENS, loop_window=B.LOOP_WINDOW, loop_n=B.LOOP_N,
             loop_threshold=B.LOOP_THRESHOLD)
    a.update(kw)
    return a


class Chain(unittest.TestCase):
    OLD = ('scripts/dr_v1_collect.py --mode delta4 --source-run dflash10-v1 --drafter '
           '/x/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280 --rule '
           'configs/vd-v1/delta-4-k1-m2-ledger.json --max-new-tokens 512 --experiment-id dflash10-rollouts')

    def test_syntax_and_defaults_unchanged(self):
        subprocess.run(['bash', '-n', str(CHAIN)], check=True)
        v = chain_vars({}, ['COLLECT', 'MODE', 'RUN', 'SMOKE', 'DRAFTER', 'DRAFTER_SHA', 'CHAIN_MODE'])
        self.assertEqual(v['COLLECT'], self.OLD)
        self.assertEqual((v['MODE'], v['RUN'], v['SMOKE'], v['CHAIN_MODE']),
                         ('delta4', 'dflash10-delta4', 'dflash10-delta4-smoke', 'delta4'))
        self.assertEqual(v['DRAFTER'], '/x/models/target-drift/co-align-v1/drafter-auf/checkpoint-006280')
        self.assertEqual(v['DRAFTER_SHA'], AUF_SHA)
        # MODE=delta4 given explicitly: the same command.
        self.assertEqual(chain_vars(dict(MODE='delta4'), ['COLLECT'])['COLLECT'], self.OLD)

    def test_free_mode_command(self):
        v = chain_vars(dict(MODE='free', DRAFTER='/x/models/Qwen3-4B-DFlash-b16', SRC='dflash5-free-v1',
                            MAX_NEW='2048'), ['COLLECT', 'RUN', 'SMOKE', 'DRAFTER_SHA', 'CHAIN_DRAFTER_SHA'])
        self.assertEqual(v['COLLECT'], 'scripts/dr_v1_collect.py --mode free --source-run dflash5-free-v1 --drafter '
                         '/x/models/Qwen3-4B-DFlash-b16 --max-new-tokens 2048 --experiment-id dflash10-rollouts')
        self.assertNotIn('--rule', v['COLLECT'])
        self.assertEqual((v['RUN'], v['SMOKE']), ('dflash5-free', 'dflash5-free-smoke'))
        self.assertEqual(v['DRAFTER_SHA'], PINNED_SHA)
        self.assertEqual(v['CHAIN_DRAFTER_SHA'], PINNED_SHA)
        v = chain_vars(dict(MODE='free', RUN='dflash5-free-pilot', DRAFTER='/x/models/Qwen3-4B-DFlash-b16/'),
                       ['SMOKE', 'DRAFTER_SHA'])
        self.assertEqual(v, dict(SMOKE='dflash5-free-pilot-smoke', DRAFTER_SHA=PINNED_SHA))
        self.assertEqual(chain_vars(dict(DRAFTER='/other'), ['DRAFTER_SHA'])['DRAFTER_SHA'], '')
        self.assertEqual(chain_vars(dict(DRAFTER='/other', DRAFTER_SHA='abc'), ['DRAFTER_SHA'])['DRAFTER_SHA'], 'abc')
        # The free command line parses; free mode keeps no rule in its settings.
        a = D.parse_args(v_collect_args(chain_vars(dict(MODE='free', DRAFTER='/d'), ['COLLECT'])['COLLECT'])
                         + ['--run', 'r'])
        self.assertEqual(a.mode, 'free')
        self.assertIsNone(D.settings(a, dict(path='/d'), None)['rule'])

    def run_chain(self, env):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / 'target-drift').mkdir()
        e = {k: v for k, v in os.environ.items() if k not in ('MODE', 'DRAFTER', 'DRAFTER_SHA', 'RUN', 'SMOKE')}
        e.update(DR_R=tmp.name, DR_PY=sys.executable, DR_SQUEUE='true', DF_JOB='1', **env)
        p = subprocess.run(['bash', str(CHAIN)], capture_output=True, text=True, env=e, timeout=60)
        return p.returncode, (Path(tmp.name) / 'logs' / 'dflash10' / 'chain.log').read_text()

    def test_preflight_guards(self):
        rc, log = self.run_chain(dict(MODE='sample'))
        self.assertEqual(rc, 1)
        self.assertIn('MODE must be delta4 or free', log)
        rc, log = self.run_chain(dict(MODE='free', RUN='dflash5-delta4'))
        self.assertEqual(rc, 1)
        self.assertIn('delta4 run name', log)
        rc, log = self.run_chain(dict(MODE='free', DRAFTER='/somewhere/else'))
        self.assertEqual(rc, 1)
        self.assertIn('no known sha256', log)
        # A good free setting passes the guards and stops at the Slurm check (the stub squeue prints nothing).
        rc, log = self.run_chain(dict(MODE='free', DRAFTER='/m/Qwen3-4B-DFlash-b16'))
        self.assertEqual(rc, 2, log)
        self.assertIn('mode=free run=dflash5-free smoke=dflash5-free-smoke drafter=/m/Qwen3-4B-DFlash-b16', log)
        rc, log = self.run_chain({})  # default: delta4, the old names
        self.assertEqual(rc, 2, log)
        self.assertIn('mode=delta4 run=dflash10-delta4 smoke=dflash10-delta4-smoke', log)

    def test_smoke_check_free(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = make_world(tmp.name)
        free_run(root, 'smoke', 'd5', num_shards=2, limit=2)
        code = heredoc("cpu - $DATA $SMOKE $SHARDS $SRC $MAX_NEW <<'PYEOF'")

        def check(env, cap=CAP):
            e = {k: v for k, v in os.environ.items() if not k.startswith('CHAIN_')}
            e.update(CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT / 'scripts'), **env)
            return subprocess.run([sys.executable, '-', str(root), 'smoke', '2', 'd5', str(cap)], input=code, text=True,
                                  capture_output=True, env=e)
        ok = check(dict(CHAIN_MODE='free', CHAIN_DRAFTER_SHA=PINNED_SHA))
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        self.assertNotEqual(check({}).returncode, 0)                                             # delta4 check
        self.assertNotEqual(check(dict(CHAIN_MODE='free', CHAIN_DRAFTER_SHA=AUF_SHA)).returncode, 0)  # other drafter
        self.assertNotEqual(check(dict(CHAIN_MODE='free', CHAIN_DRAFTER_SHA=PINNED_SHA), cap=100).returncode, 0)


def v_collect_args(collect):
    return collect.split()[1:]


class Loop(unittest.TestCase):
    def test_distinct_ratio(self):
        self.assertIsNone(B.distinct_ratio(list(range(31))))
        self.assertFalse(B.is_loop(list(range(31))))
        self.assertEqual(B.distinct_ratio(list(range(40))), 1.0)
        two = list(range(100)) * 2               # 169 positions; the grams at i and i + 100 (i <= 68) are equal
        self.assertAlmostEqual(B.distinct_ratio(two), 100 / 169)
        self.assertFalse(B.is_loop(two))
        three = list(range(60)) * 3              # 149 positions, 60 distinct
        self.assertAlmostEqual(B.distinct_ratio(three), 60 / 149)
        self.assertTrue(B.is_loop(three))
        self.assertTrue(B.is_loop([7, 8, 9, 10] * 50))
        # Only the last window counts: a loop at the start, then 600 distinct tokens.
        self.assertFalse(B.is_loop([1, 2] * 300 + list(range(100, 700))))
        self.assertTrue(B.is_loop(list(range(100, 700)) + [1, 2] * 300))


class Budget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_world(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_size_math(self):
        free_run(self.root, 'pilot', 'd5-pilot-v1')
        out = Path(self.tmp.name) / 'size.json'
        outs = [len(answer(j)) for j in range(N_PILOT)]           # 200, 25, 30, 35
        o = sum(outs) / N_PILOT                                   # 72.5
        cum = [sum(prompt_len(i) + o for i in range(k + 1)) for k in range(N_TRAIN)]
        budget = 300                                              # cum: 82.5, 175, 277.5, 385, ...
        r = B.size(B.argparse.Namespace(**args(data_root=self.root, pilot_run='pilot', source_run='d5',
                                                budget_tokens=budget, margin=0.05, shards=2, out=out)))
        self.assertEqual(r['pilot']['rows'], N_PILOT)
        self.assertAlmostEqual(r['pilot']['mean_output_tokens'], o)
        self.assertAlmostEqual(r['pilot']['mean_prompt_tokens'], sum(prompt_len(j) for j in range(N_PILOT)) / N_PILOT)
        self.assertEqual((r['pilot']['at_cap'], r['pilot']['completed'], r['pilot']['loops']), (1, 3, 1))
        self.assertAlmostEqual(r['pilot']['mean_target_agreement'], sum(1 - (j % 3) / 15 for j in range(N_PILOT)) / 4)
        self.assertEqual(r['K_without_margin'], next(k + 1 for k, c in enumerate(cum) if c >= budget))   # 4
        self.assertEqual(r['K'], next(k + 1 for k, c in enumerate(cum) if c >= budget * 1.05))           # 4
        r2 = B.size(B.argparse.Namespace(**args(data_root=self.root, pilot_run='pilot', source_run='d5',
                                                 budget_tokens=270, margin=0.05, shards=2, out=out)))
        self.assertEqual((r2['K_without_margin'], r2['K']), (3, 4))   # 277.5 >= 270 but < 283.5
        self.assertAlmostEqual(r2['expected_tokens_at_K'], cum[3])
        self.assertAlmostEqual(r2['estimate_collect_hours'], 4 * 2.0 / 2 / 3600)
        self.assertFalse(r2['K_capped'])
        big = B.size(B.argparse.Namespace(**args(data_root=self.root, pilot_run='pilot', source_run='d5',
                                                  budget_tokens=10 ** 6, margin=0.05, shards=2, out=out)))
        self.assertEqual(big['K'], N_TRAIN)
        self.assertTrue(big['K_capped'])
        self.assertEqual(json.loads(out.read_text())['K'], N_TRAIN)

    def build(self, **kw):
        a = args(data_root=self.root, run='full', source_run=None, drop_loops=False, max_context=B.MAX_CONTEXT,
                 out_dir=Path(self.tmp.name) / 'sft')
        a.update(kw)
        return B.build_sft(B.argparse.Namespace(**a))

    def test_build_sft_budget_stop(self):
        free_run(self.root, 'full', 'd5', num_shards=3)
        tok = [prompt_len(j) + len(answer(j)) for j in range(N_TRAIN)]
        budget = sum(tok[:5]) - 1                 # crossed by row 4 (0-based): keep rows 0..4
        st = self.build(budget_tokens=budget)
        rows = [json.loads(x) for x in (Path(self.tmp.name) / 'sft' / 'train.jsonl').read_text().splitlines()]
        self.assertEqual([r['prompt_id'] for r in rows], [f'nemotron-chat:u{j}' for j in range(5)])
        self.assertEqual(st['kept']['total_tokens'], sum(tok[:5]))
        self.assertTrue(st['budget_reached'])
        self.assertEqual(rows[1]['input_ids'], list(range(prompt_len(1))))
        self.assertEqual(rows[1]['output_ids'], answer(1))
        self.assertEqual(st['kept']['loops'], 2)                   # rows 0 and 4
        self.assertEqual(st['loops_flagged_in_walk'], 2)
        self.assertEqual(st['kept']['at_cap'], 2)
        self.assertEqual(st['kept']['completed'], 3)
        self.assertEqual(st['dev_rows'], N_DEV)
        dev = (Path(self.tmp.name) / 'sft' / 'dev.jsonl').read_text().splitlines()
        self.assertEqual(len(dev), N_DEV)
        # Exactly on the budget: stop after that row too.
        st = self.build(budget_tokens=sum(tok[:5]))
        self.assertEqual(st['kept']['rows'], 5)
        # Not reachable: every row, budget_reached false.
        st = self.build(budget_tokens=10 ** 6)
        self.assertEqual((st['kept']['rows'], st['budget_reached']), (N_TRAIN, False))
        # --drop-loops: rows 0 and 4 are skipped and do not count; the walk goes on to row 6.
        st = self.build(budget_tokens=sum(tok[j] for j in (1, 2, 3, 5)), drop_loops=True)
        rows = [json.loads(x)['prompt_id'] for x in (Path(self.tmp.name) / 'sft' / 'train.jsonl').read_text().splitlines()]
        self.assertEqual(rows, [f'nemotron-chat:u{j}' for j in (1, 2, 3, 5)])
        self.assertEqual((st['skipped']['loops'], st['loops_flagged_in_walk'], st['kept']['loops']), (2, 2, 0))
        # --max-context: rows over it are skipped (ov_t_train.py would drop them).
        st = self.build(budget_tokens=10 ** 6, max_context=100)
        self.assertEqual(st['skipped']['over_max_context'], sum(1 for t in tok if t > 100))

    def test_source_run_order_and_ov_t_train_reads_it(self):
        free_run(self.root, 'full', 'd5-pilot-v1')            # a run over the first 4 rows only
        st = self.build(source_run='d5', budget_tokens=10 ** 6)  # walk d5: rows without a rollout are skipped
        self.assertEqual((st['kept']['rows'], st['source_rows_without_rollout']), (N_PILOT, N_TRAIN - N_PILOT))
        import ov_t_train
        rows, dropped = ov_t_train.read_rows(Path(self.tmp.name) / 'sft' / 'train.jsonl', 3072)
        self.assertEqual((len(rows), dropped), (N_PILOT, 0))
        with self.assertRaises(SystemExit):                    # a source without these prompt ids
            self.build(source_run='co-align-v1', budget_tokens=10)

    def test_cli(self):
        free_run(self.root, 'pilot', 'd5-pilot-v1')
        out = Path(self.tmp.name) / 's.json'
        p = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'dflash_free_budget.py'), 'size', '--pilot-run', 'pilot',
                            '--source-run', 'd5', '--data-root', str(self.root), '--budget-tokens', '300', '--out',
                            str(out)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('| K (with margin', p.stdout)
        self.assertEqual(json.loads(out.read_text())['budget_tokens'], 300)
        self.assertEqual(B.parse_args(['size', '--pilot-run', 'x']).budget_tokens, 42_000_000)


if __name__ == '__main__':
    unittest.main()
