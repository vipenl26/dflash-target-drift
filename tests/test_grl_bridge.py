"""guarded-rl-v1 (line 16): the MBPP grading bridge (trainer side in guarded_rl.py / grl_reward.Bridge, friday side in
scripts/grl_bridge.py). CPU only, no network: the "remote" folder is a local folder (grl_bridge --local-remote mode,
LocalSync), and the friday loop runs in a thread. The MBPP grader is a stub, except in the bwrap test (g).

(a) default config = local grading, no bridge keys or files; (b) a bridge run equals a local run; (c) timeouts;
(d) a stale graded file is ignored; (e) handshake; (f) the friday loop; (g) real bwrap grading through the loop.
"""
from pathlib import Path
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import grl_bridge as GB
import grl_data as GD
import grl_reward as R
import guarded_rl as G
from test_guarded_rl import (HAS_BWRAP, MBPP_ROW, STUBS, lora_state, read_log, stub_pass, tiny_base, tiny_builder,
                             tiny_cfg, write_tiny_data)
from peft import PeftModel

CODE = 'def f(x):\n    return x\n'


def mbpp_stub(row, text):
    """Handshake texts (a fenced block): pass when the text holds the reference code. Other texts: stub_pass."""
    if text.startswith('```python'):
        return dict(passed=row['code'] in text, status='hs-stub')
    return stub_pass(row, text)


def all_pass(row, text):
    return dict(passed=True, status='always')


GRADERS = dict(STUBS, mbpp=mbpp_stub)


def write_data(folder):
    """The tiny data of test_guarded_rl, with reference code in the MBPP grader rows (for the handshake)."""
    write_tiny_data(folder)
    for name in ('train.jsonl', 'dev.jsonl'):
        rows = G.read_jsonl(folder / name)
        for r in rows:
            if r['domain'] == 'mbpp':
                r['grader'] = dict(r['grader'], code=CODE)
        (folder / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))


class Responder:
    """The friday loop (grl_bridge.run_loop, LocalSync) in a thread, on <remote> = the trainer's bridge folder."""

    def __init__(self, remote, local, graders=None, poll=0.02):
        self.remote, self.local = Path(remote), Path(local)
        self.remote.mkdir(parents=True, exist_ok=True)
        self.stop_file = self.local / 'STOP'
        self.logs, self.reason = [], None
        self.graders = graders or {'mbpp': mbpp_stub}
        self.poll = poll
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        self.reason = GB.run_loop(self.local, GB.LocalSync(self.remote, self.local), poll=self.poll, workers=2,
                                  stop_file=self.stop_file, max_idle_s=300, graders=self.graders, log=self.logs.append)

    def join(self, timeout=20):
        self.thread.join(timeout)
        return not self.thread.is_alive()

    def close(self):
        if self.thread.is_alive():
            self.stop_file.parent.mkdir(parents=True, exist_ok=True)
            self.stop_file.write_text('stop\n')
            self.thread.join(20)


def bridge_cfg(tmp, **kw):
    base = dict(mbpp_grader='bridge', bridge_poll_s=0.02, bridge_timeout_s=60, bridge_handshake_timeout_s=60)
    base.update(kw)
    return tiny_cfg(tmp, **base)


class BridgeBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='grl-bridge-test-'))
        write_data(self.tmp / 'data')
        self.responders = []

    def tearDown(self):
        for r in self.responders:
            r.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def respond(self, name, graders=None):
        r = Responder(self.tmp / name / 'logs' / 'bridge', self.tmp / name / 'friday', graders)
        self.responders.append(r)
        return r

    def run_train(self, cfg, name, graders=GRADERS, capture=None):
        out, log_dir = self.tmp / name / 'out', self.tmp / name / 'logs'
        real = G.rollout_step

        def cap(env, rows, cfg_, step):
            samples, secs = real(env, rows, cfg_, step)
            if capture is not None:
                capture.append([(s['domain'], s['id'], s['correct'], s['status'], s['reward'], s['adv'])
                                for s in samples])
            return samples, secs
        buf = io.StringIO()
        with mock.patch.object(G, 'rollout_step', cap), contextlib.redirect_stdout(buf):
            code = G.train(cfg, out, log_dir, name, builder=tiny_builder(graders), check_memory=False)
        return code, out, log_dir, buf.getvalue()


# ---------------------------------------------------------------- (a) default config: nothing changes

class DefaultIsLocal(BridgeBase):
    def test_default_config_is_local_and_writes_no_bridge_keys_or_files(self):
        cfg = G.load_config()
        self.assertEqual((cfg['mbpp_grader'], cfg['bridge_dir'], cfg['bridge_timeout_s'], cfg['bridge_poll_s'],
                          cfg['bridge_handshake_timeout_s']), ('local', None, 900, 2, 1800))
        cfg = tiny_cfg(self.tmp, steps=1, dev_every=1, ckpt_every=1)
        code, out, log_dir, text = self.run_train(cfg, 'local')
        self.assertEqual(code, 0)
        recs = read_log(log_dir)
        self.assertEqual([r['kind'] for r in recs], ['dev', 'dev', 'train', 'dev'])
        self.assertFalse([k for r in recs for k in r if 'bridge' in k])
        self.assertFalse((log_dir / 'bridge').exists())
        self.assertNotIn('MBPP bridge', text)
        record = json.loads((out / 'training-record.json').read_text())
        self.assertNotIn('bridge_root', record['config'])

    def test_config_checks(self):
        with self.assertRaises(SystemExit):
            G.load_config(overrides=['mbpp_grader=remote'])
        with self.assertRaises(SystemExit):
            G.load_config(overrides=['mbpp_grader=bridge', 'bridge_timeout_s=0'])
        cfg = G.load_config(overrides=['mbpp_grader=bridge', 'bridge_dir=/x/y'])
        self.assertEqual((cfg['mbpp_grader'], G.bridge_root(cfg, '/logs/run')), ('bridge', Path('/x/y')))
        self.assertEqual(G.bridge_root(G.load_config(), '/logs/run'), Path('/logs/run/bridge'))
        self.assertEqual(G.bridge_root(dict(cfg, bridge_dir='b2'), '/logs/run'), Path('/logs/run/b2'))
        # The bridge keys are operational: a checkpoint without them (or with other values) can resume.
        old = {k: v for k, v in G.load_config().items() if 'bridge' not in k and k != 'mbpp_grader'}
        self.assertEqual(G.method_keys(old), G.method_keys(cfg))

    def test_dry_run_shows_the_domains_per_step_only_in_bridge_mode(self):
        def dry(cfg):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(G.cmd_dry_run(None, cfg), 0)
            return buf.getvalue()
        local = dry(tiny_cfg(self.tmp))
        self.assertNotIn('MBPP grading', local)
        text = dry(bridge_cfg(self.tmp, steps=2))
        self.assertIn('MBPP grading: bridge', text)
        self.assertIn('domains of steps 1-2: 1: math gsm8k mbpp | 2: math gsm8k mbpp', text)
        old, new = local.rstrip('\n').split('\n'), text.rstrip('\n').split('\n')
        self.assertEqual(new[1:len(old)], old[1:])   # the old lines are the same (line 0 has the time)


# ---------------------------------------------------------------- (b) a bridge run equals a local run

class BridgeEqualsLocal(BridgeBase):
    def test_bridge_run_gives_the_rewards_advantages_and_weights_of_a_local_run(self):
        cfg = tiny_cfg(self.tmp, steps=2, dev_every=2, ckpt_every=0)
        cap_local, cap_bridge = [], []
        code, out_l, log_l, _ = self.run_train(cfg, 'local', capture=cap_local)
        self.assertEqual(code, 0)
        resp = self.respond('bridge')
        code, out_b, log_b, text = self.run_train(dict(cfg, mbpp_grader='bridge', bridge_poll_s=0.02,
                                                       bridge_timeout_s=60, bridge_handshake_timeout_s=60),
                                                  'bridge', capture=cap_bridge)
        self.assertEqual(code, 0, text[-2000:])
        self.assertTrue(resp.join(), 'the friday loop did not stop on DONE')
        self.assertEqual(resp.reason, 'done')
        # The same samples, grades, rewards and advantages in each step.
        self.assertEqual(cap_bridge, cap_local)
        mbpp = [s for step in cap_bridge for s in step if s[0] == 'mbpp']
        self.assertTrue(any(s[3] == 'stub' for s in mbpp), 'no MBPP sample went through the bridge')
        self.assertTrue(any(s[2] == 1 for s in mbpp) and any(s[2] == 0 and s[3] == 'stub' for s in mbpp))
        # The same dev records (dev-0 base and policy, dev-2) and the same final weights.
        for f in sorted((log_l / 'dev').glob('*.jsonl')):
            a = [(r['id'], r['correct'], r['status']) for r in G.read_jsonl(f)]
            b = [(r['id'], r['correct'], r['status']) for r in G.read_jsonl(log_b / 'dev' / f.name)]
            self.assertEqual(a, b, f.name)
        wa = lora_state(PeftModel.from_pretrained(tiny_base()[0], str(out_l)))
        wb = lora_state(PeftModel.from_pretrained(tiny_base()[0], str(out_b)))
        for n in wa:
            self.assertTrue(torch.equal(wa[n], wb[n]), n)
        # Log: the handshake record, the bridge keys per step and per dev eval, the files on both sides, DONE.
        recs = read_log(log_b)
        self.assertEqual(recs[0]['kind'], 'bridge')
        self.assertIn('handshake_s', recs[0])
        train = [r for r in recs if r['kind'] == 'train']
        self.assertEqual(len(train), 2)
        for r in train:
            self.assertGreater(r['bridge_items'], 0)
            self.assertEqual((r['bridge_timeouts'], r['bridge_timeouts_in_row']), (0, 0))
            self.assertGreaterEqual(r['bridge_wait_s'], 0.0)
        dev = [r for r in recs if r['kind'] == 'dev']
        self.assertTrue(all(r[f'{"dev" if r["tag"] == "policy" else "dev_base"}/bridge_items'] == 2 for r in dev))
        names = {f.stem for f in (log_b / 'bridge' / 'graded').glob('*.jsonl')}
        self.assertTrue({'train-00001', 'train-00002', 'dev-00000-base', 'dev-00000-policy',
                         'dev-00002-policy'} <= names, names)
        self.assertTrue(any(n.startswith('handshake-') for n in names))
        done = json.loads((log_b / 'bridge' / 'DONE').read_text())
        self.assertEqual((done['reason'], done['step']), ('complete', 2))
        self.assertTrue(any(l.startswith('graded train-00001: ') for l in resp.logs))
        self.assertEqual(text.count('MBPP bridge handshake OK'), 1)

    def test_stop_file_writes_done_and_the_loop_stops(self):
        cfg = bridge_cfg(self.tmp, steps=3, dev_every=0, ckpt_every=0, dev_limit=2)
        stop = Path(cfg['stop_file'])
        resp = self.respond('stopped')
        real = G.train_on

        def stop_after(*a, **k):
            stop.write_text('stop\n')
            return real(*a, **k)
        with mock.patch.object(G, 'train_on', stop_after):
            code, out, log_dir, text = self.run_train(cfg, 'stopped')
        self.assertEqual(code, 0)
        self.assertTrue(resp.join())
        self.assertEqual(resp.reason, 'done')
        done = json.loads((log_dir / 'bridge' / 'DONE').read_text())
        self.assertEqual((done['reason'], done['step']), ('stopped', 1))


# ---------------------------------------------------------------- (c) timeouts

class Timeouts(BridgeBase):
    def test_timeouts_give_zero_and_three_in_a_row_stop_with_exit_4(self):
        # Steps of math + mbpp; the dev eval has no MBPP rows (dev_limit 2), so only the steps send files.
        cfg = bridge_cfg(self.tmp, steps=6, dev_every=0, ckpt_every=0, dev_limit=2, prompts_per_step=2,
                         domain_mix={'math': 0.5, 'gsm8k': 0.0, 'mbpp': 0.5}, bridge_timeout_s=0.3)
        cap = []
        with mock.patch.object(R.Bridge, 'handshake', lambda self, *a, **k: (True, 'mocked', 0.0)):
            code, out, log_dir, text = self.run_train(cfg, 'dead', capture=cap)
        self.assertEqual(code, G.EXIT_BRIDGE)
        train = [r for r in read_log(log_dir) if r['kind'] == 'train']
        sent = [r for r in train if r['bridge_items']]
        self.assertEqual([r['bridge_timeouts_in_row'] for r in sent], [1, 2, 3])
        self.assertTrue(all(r['bridge_timeouts'] == 1 for r in sent))
        self.assertTrue(all(r['bridge_wait_s'] >= 0.25 for r in sent))
        self.assertEqual(text.count('WARNING: MBPP bridge: no grades for train-'), 3)
        # Every MBPP sample scores 0 and every MBPP group has A = 0; the math samples are graded as usual.
        for step in cap:
            m = [s for s in step if s[0] == 'mbpp']
            self.assertEqual(len(m), 4)
            self.assertTrue(all(s[2] == 0 and s[4] == 0.0 and s[5] == 0.0 for s in m))
            self.assertTrue(all(s[3] in ('bridge-timeout', 'cut') for s in m))
        self.assertTrue(any(s[3] == 'bridge-timeout' for step in cap for s in step))
        self.assertTrue(any(s[3] == 'stub' for step in cap for s in step if s[0] == 'math'))
        # The state of the last finished step is saved; the run is not complete; no DONE.
        state = torch.load(out / 'ckpt-latest' / 'state.pt', weights_only=False)
        self.assertEqual(state['step'], train[-1]['step'])
        self.assertIn('MBPP bridge', json.loads((out / 'ckpt-latest' / 'state.json').read_text())['reason'])
        self.assertFalse((out / 'training-record.json').exists())
        self.assertFalse((log_dir / 'bridge' / 'DONE').exists())
        # With a working bridge the same command continues and completes the run.
        resp = self.respond('dead')
        code, out, log_dir, text = self.run_train(cfg, 'dead')
        self.assertEqual(code, 0, text[-2000:])
        self.assertTrue(resp.join())
        train2 = [r for r in read_log(log_dir) if r['kind'] == 'train']
        self.assertEqual([r['step'] for r in train2], list(range(1, 7)))
        self.assertTrue(all(r['bridge_timeouts'] == 0 for r in train2[len(train):]))
        self.assertTrue((out / 'training-record.json').is_file())

    def test_bridge_finish_after_a_timeout(self):
        b = R.Bridge(self.tmp / 'b', timeout_s=0.1, poll_s=0.02, log=lambda m: None)
        items = [('math', {}, 'a', True), ('mbpp', {}, 'b', True), ('mbpp', {}, 'c', False), ('gsm8k', {}, 'd', True)]
        grades, ticket = b.start('train-00001', items, ['m', 'p', 'p', 'g'], graders=STUBS)
        self.assertEqual(ticket['idx'], [1])          # the cut MBPP item is not sent
        self.assertEqual(grades[2], (0, 'cut'))
        self.assertEqual(grades[0], R.grade('math', {}, 'a', graders=STUBS))
        grades, st = b.finish(grades, ticket)
        self.assertEqual(grades[1], (0, 'bridge-timeout'))
        self.assertEqual((st['items'], st['timeouts'], st['timeouts_in_row']), (1, 1, 1))
        # grade_cut (dev eval) sends the cut MBPP item too.
        _, ticket = b.start('dev-00000-policy', items, ['m', 'p', 'p', 'g'], graders=STUBS, grade_cut=True)
        self.assertEqual(ticket['idx'], [1, 2])
        lines = G.read_jsonl(b.to_grade / 'dev-00000-policy.jsonl')
        self.assertEqual([(l['idx'], l['id'], l['text'], l['complete']) for l in lines],
                         [(1, 'p', 'b', True), (2, 'p', 'c', False)])
        # An answer sets the counter to 0.
        data = (b.to_grade / 'dev-00000-policy.jsonl').read_bytes()
        R.write_atomic(b.graded / 'dev-00000-policy.jsonl', R.jsonl_bytes(
            [dict(idx=i, id='p', passed=1, status='passed', input_sha256=R.sha256_hex(data)) for i in (1, 2)]))
        grades, st = b.finish([None] * 4, ticket)
        self.assertEqual((grades[1], grades[2], st['timeouts_in_row']), ((1, 'passed'), (1, 'passed'), 0))


# ---------------------------------------------------------------- (d) a stale graded file is ignored

class StaleFiles(BridgeBase):
    def test_stale_or_incomplete_graded_file_is_ignored(self):
        logs = []
        b = R.Bridge(self.tmp / 'b', timeout_s=0.2, poll_s=0.02, log=logs.append)
        recs = [dict(idx=0, id='a', row={}, text='x', complete=True), dict(idx=3, id='b', row={}, text='y',
                                                                           complete=True)]
        t = b.submit('train-00007', recs)
        self.assertEqual(t['sha'], R.sha256_hex((b.to_grade / 'train-00007.jsonl').read_bytes()))
        path = b.graded / 'train-00007.jsonl'

        def graded(sha, idxs, passed=1):
            R.write_atomic(path, R.jsonl_bytes([dict(idx=i, id='z', passed=passed, status='s', input_sha256=sha)
                                                for i in idxs]))
        graded('0' * 64, [0, 3])                         # an earlier attempt with other content
        self.assertIsNone(b.collect(t))
        self.assertTrue(any('is stale' in m for m in logs))
        graded(t['sha'], [0])                            # one line is missing
        self.assertEqual(b.read(t), (None, 'incomplete'))
        path.write_text('{"idx": 0, "inp')               # not JSON
        self.assertEqual(b.read(t), (None, 'unreadable'))
        # The stale file is there first; the right answer comes later: collect returns the right answer.
        graded('f' * 64, [0, 3], passed=1)
        threading.Timer(0.15, graded, args=(t['sha'], [3, 0], 0)).start()
        self.assertEqual(b.collect(t, 5), {0: (0, 's'), 3: (0, 's')})

    def test_trainer_ignores_a_stale_graded_file_of_an_earlier_attempt(self):
        # graded/train-00001.jsonl of an earlier attempt (all passed, other input_sha256) is on the "remote" and in
        # the friday result folder before the run. The trainer must ignore it and wait for the answer to its file.
        cfg = bridge_cfg(self.tmp, steps=1, dev_every=0, ckpt_every=0, dev_limit=2)
        cap_local, cap_bridge = [], []
        self.assertEqual(self.run_train(dict(cfg, mbpp_grader='local'), 'ref', capture=cap_local)[0], 0)
        remote = self.tmp / 'stale' / 'logs' / 'bridge'
        stale = R.jsonl_bytes([dict(idx=i, id='old', passed=1, status='old', input_sha256='e' * 64)
                               for i in range(12)])
        for d in (remote / 'graded', self.tmp / 'stale' / 'friday' / 'graded'):
            R.write_atomic(d / 'train-00001.jsonl', stale)
        R.write_atomic(remote / 'to-grade' / 'train-00001.jsonl', b'{"old": 1}\n')
        resp = self.respond('stale')
        code, out, log_dir, text = self.run_train(cfg, 'stale', capture=cap_bridge)
        self.assertEqual(code, 0, text[-2000:])
        self.assertEqual(cap_bridge, cap_local)
        self.assertTrue(resp.join())


# ---------------------------------------------------------------- (e) handshake

class Handshake(BridgeBase):
    def rows(self):
        return G.read_jsonl(self.tmp / 'data' / 'train.jsonl'), G.read_jsonl(self.tmp / 'data' / 'dev.jsonl')

    def test_handshake_passes_with_a_correct_bridge(self):
        cfg = bridge_cfg(self.tmp)
        old_done = self.tmp / 'hs' / 'logs' / 'bridge' / 'DONE'
        old_done.parent.mkdir(parents=True)
        old_done.write_text('{"reason": "complete"}\n')   # from an earlier session: the loop must not stop on it
        resp = self.respond('hs')
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            bridge, secs = G.open_bridge(cfg, self.tmp / 'hs' / 'logs', *self.rows())
        self.assertIsNotNone(bridge, buf.getvalue())
        self.assertGreaterEqual(secs, 0.0)
        self.assertFalse(old_done.exists())              # an old DONE is removed at the start
        files = sorted((bridge.to_grade).glob('handshake-*.jsonl'))
        self.assertEqual(len(files), 1)
        lines = G.read_jsonl(files[0])
        self.assertEqual([l['idx'] for l in lines], [0, 1])
        first_mbpp = min(r['id'] for r in self.rows()[0] if r['domain'] == 'mbpp')
        self.assertEqual(lines[0]['id'], f'handshake:reference:{first_mbpp}')
        self.assertIn('handshake OK', buf.getvalue())
        bridge.write_done(reason='test')
        self.assertTrue(resp.join())

    def test_no_answer_or_a_wrong_answer_stops_with_exit_4(self):
        cfg = bridge_cfg(self.tmp, bridge_handshake_timeout_s=0.3)
        code, out, log_dir, text = self.run_train(cfg, 'silent')
        self.assertEqual(code, G.EXIT_BRIDGE)
        self.assertIn('handshake FAILED', text)
        self.assertIn('no answer', text)
        self.assertFalse(out.exists())                   # stopped before the models load: nothing written
        self.respond('liar', graders={'mbpp': all_pass})
        code, out, log_dir, text = self.run_train(bridge_cfg(self.tmp), 'liar')
        self.assertEqual(code, G.EXIT_BRIDGE)
        self.assertIn('wrong answers', text)
        self.assertFalse((log_dir / 'bridge' / 'DONE').exists())

    def test_bridge_needs_mbpp(self):
        cfg = bridge_cfg(self.tmp, dev_limit=2, domain_mix={'math': 0.5, 'gsm8k': 0.5, 'mbpp': 0.0})
        code, out, log_dir, text = self.run_train(cfg, 'nombpp')
        self.assertEqual(code, G.EXIT_BAD_CONFIG)
        self.assertIn('needs a domain_mix mbpp weight', text)
        # mbpp weight 0 but MBPP dev rows: valid.
        train, dev = self.rows()
        self.assertTrue(G.mbpp_in_use(dict(cfg, dev_limit=None), dev))


# ---------------------------------------------------------------- (f) the friday loop

def write_items(path, n, salt=''):
    R.write_atomic(path, R.jsonl_bytes([dict(idx=i, id=f'p{i}', row={'code': CODE}, text=f'{salt}text {i}',
                                             complete=True) for i in range(n)]))


class Counting:
    def __init__(self):
        self.calls, self.lock = [], threading.Lock()

    def __call__(self, row, text):
        with self.lock:
            self.calls.append(text)
        return stub_pass(row, text)


class FridayLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='grl-bridge-loop-'))
        self.remote, self.local = self.tmp / 'remote', self.tmp / 'local'
        (self.remote / 'to-grade').mkdir(parents=True)
        self.logs = []

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def once(self, grader, sync=None):
        return GB.run_loop(self.local, sync or GB.LocalSync(self.remote, self.local), poll=0.01, workers=2,
                           once=True, graders={'mbpp': grader}, log=self.logs.append)

    def test_grades_each_file_once_and_again_after_a_change(self):
        write_items(self.remote / 'to-grade' / 'train-00001.jsonl', 3)
        write_items(self.remote / 'to-grade' / 'dev-00000-base.jsonl', 2)
        g = Counting()
        for _ in range(3):
            self.assertEqual(self.once(g), 'once')
        self.assertEqual(len(g.calls), 5)
        for name, n in (('train-00001', 3), ('dev-00000-base', 2)):
            data = (self.remote / 'to-grade' / f'{name}.jsonl').read_bytes()
            recs = G.read_jsonl(self.remote / 'graded' / f'{name}.jsonl')
            self.assertEqual([r['idx'] for r in recs], list(range(n)))
            self.assertTrue(all(r['input_sha256'] == R.sha256_hex(data) for r in recs))
            self.assertEqual([r['passed'] for r in recs],
                             [int(stub_pass({}, f'text {i}')['passed']) for i in range(n)])
            self.assertEqual(set(recs[0]), {'idx', 'id', 'passed', 'status', 'input_sha256'})
        write_items(self.remote / 'to-grade' / 'train-00001.jsonl', 3, salt='new ')   # a new attempt of the step
        self.once(g)
        self.assertEqual(len(g.calls), 8)
        self.assertEqual(sorted(g.calls[-3:]), [f'new text {i}' for i in range(3)])
        data = (self.remote / 'to-grade' / 'train-00001.jsonl').read_bytes()
        recs = G.read_jsonl(self.remote / 'graded' / 'train-00001.jsonl')
        self.assertTrue(all(r['input_sha256'] == R.sha256_hex(data) for r in recs))
        self.assertTrue(any('graded again' in m for m in self.logs))
        self.assertTrue(any(m.startswith('graded train-00001: 3 items, ') for m in self.logs))

    def test_results_are_written_atomically(self):
        write_items(self.remote / 'to-grade' / 'train-00001.jsonl', 2)
        with mock.patch.object(R.os, 'replace', wraps=os.replace) as rep:
            self.once(Counting())
        targets = [(Path(a), Path(b)) for a, b in (c.args for c in rep.call_args_list)]
        graded = [(a, b) for a, b in targets if b == self.local / 'graded' / 'train-00001.jsonl']
        self.assertEqual(len(graded), 1)
        tmp, final = graded[0]
        self.assertEqual(tmp.parent, final.parent)
        self.assertTrue(tmp.name.startswith('.train-00001.jsonl.') and tmp.name.endswith('.tmp'))
        self.assertFalse(list(self.local.rglob('*.tmp')) + list(self.remote.rglob('*.tmp')))

    def test_exits_on_a_new_done_and_not_on_an_old_one(self):
        (self.remote / 'DONE').write_text('{"run": "old"}\n')
        write_items(self.remote / 'to-grade' / 'train-00001.jsonl', 2)
        inner = GB.LocalSync(self.remote, self.local)
        n = {'pull': 0}

        class Sync:
            def pull(self):
                n['pull'] += 1
                if n['pull'] == 4:
                    (inner.remote / 'DONE').write_text('{"run": "new"}\n')
                if n['pull'] > 20:
                    raise AssertionError('the loop did not stop')
                inner.pull()

            def push(self):
                inner.push()
        reason = GB.run_loop(self.local, Sync(), poll=0.0, workers=2, graders={'mbpp': stub_pass},
                             log=self.logs.append, sleep=lambda s: None)
        self.assertEqual((reason, n['pull']), ('done', 4))
        self.assertTrue(any('an old DONE is there' in m for m in self.logs))
        self.assertTrue((self.remote / 'graded' / 'train-00001.jsonl').is_file())

    def test_survives_sync_errors_with_backoff(self):
        write_items(self.remote / 'to-grade' / 'train-00001.jsonl', 2)
        inner = GB.LocalSync(self.remote, self.local)
        n = {'pull': 0, 'push': 0}
        sleeps = []

        class Flaky:
            def pull(self):
                n['pull'] += 1
                if n['pull'] in (1, 2):
                    raise GB.SyncError('ssh: connect to host praj port 22: Network is unreachable')
                if n['pull'] == 6:
                    (inner.remote / 'DONE').write_text('{"run": "x"}\n')
                inner.pull()

            def push(self):
                n['push'] += 1
                if n['push'] == 1:
                    raise OSError('rsync: connection unexpectedly closed')
                inner.push()
        reason = GB.run_loop(self.local, Flaky(), poll=1.0, workers=2, graders={'mbpp': stub_pass},
                             log=self.logs.append, sleep=sleeps.append)
        self.assertEqual(reason, 'done')
        errors = [m for m in self.logs if m.startswith('sync error')]
        self.assertEqual(len(errors), 3)
        self.assertIn('Network is unreachable', errors[0])
        self.assertEqual(sleeps[:4], [2.0, 4.0, 8.0, 1.0])   # pull, pull, push errors: x2 each; then the poll
        self.assertTrue((self.remote / 'graded' / 'train-00001.jsonl').is_file())

    def test_stop_file_idle_and_bad_files(self):
        stop = self.tmp / 'STOP'
        stop.write_text('x')
        self.assertEqual(GB.run_loop(self.local, GB.LocalSync(self.remote, self.local), stop_file=stop,
                                     log=self.logs.append), 'stop-file')
        stop.unlink()
        t = {'now': 0.0}

        def sleep(s):
            t['now'] += s
        (self.remote / 'to-grade' / 'bad.jsonl').write_text('{"idx": 0,\n')
        reason = GB.run_loop(self.local, GB.LocalSync(self.remote, self.local), poll=600, max_idle_s=3600,
                             graders={'mbpp': stub_pass}, log=self.logs.append, sleep=sleep, clock=lambda: t['now'])
        self.assertEqual(reason, 'idle')
        self.assertEqual(sum('cannot read bad.jsonl' in m for m in self.logs), 1)   # logged once, not each cycle
        self.assertFalse((self.local / 'graded' / 'bad.jsonl').exists())

    def test_rsync_commands_use_one_ssh_connection(self):
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0 if len(calls) < 3 else 23, '', 'change_dir failed: No such '
                                               'file or directory (2)')
        with mock.patch.object(GB.subprocess, 'run', fake_run):
            s = GB.RsyncSync('praj', '/data/x/bridge/', self.local)
            s.pull()
            s.push()
            with self.assertRaises(GB.SyncError) as e:
                s.pull()
            self.assertIn('exit 23', str(e.exception))
            s.close()
        pull, push = calls[0], calls[1]
        self.assertEqual(pull[:2], ['rsync', '-a'])
        ssh = pull[pull.index('-e') + 1]
        for opt in ('ControlMaster=auto', 'ControlPersist=600', 'ServerAliveInterval=30', f'ControlPath={s.ctl_dir}/cm-'):
            self.assertIn(opt, ssh)
        self.assertEqual(pull[-2:], ['praj:/data/x/bridge/', f'{self.local}/'])
        self.assertIn('--include=/to-grade/*.jsonl', pull)
        self.assertIn('--include=/DONE', pull)
        self.assertEqual(push[-2:], [f'{self.local}/graded/', 'praj:/data/x/bridge/graded/'])
        self.assertEqual(calls[-1][:2], ['ssh', '-o'])
        self.assertIn('-O', calls[-1])
        self.assertFalse(Path(s.ctl_dir).exists())

    def test_main_refuses_without_bwrap_and_on_a_busy_folder(self):
        args = ['--local-remote', str(self.remote), '--local-dir', str(self.local), '--once']
        with mock.patch.object(GB.shutil, 'which', lambda name: None), \
                contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(GB.main(args), 2)
        self.assertIn('bwrap is not installed', buf.getvalue())
        import fcntl
        self.local.mkdir(parents=True, exist_ok=True)
        with open(self.local / 'bridge.lock', 'w') as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(GB.main(args, graders={'mbpp': stub_pass}), 1)
        self.assertIn('another bridge', buf.getvalue())


# ---------------------------------------------------------------- (g) real bwrap grading through the loop

@unittest.skipUnless(HAS_BWRAP, 'bwrap is not installed')
class RealSandbox(unittest.TestCase):
    def test_reference_passes_and_broken_code_fails(self):
        tmp = Path(tempfile.mkdtemp(prefix='grl-bridge-bwrap-'))
        try:
            remote, local = tmp / 'remote', tmp / 'local'
            row = GD.mbpp_grader(MBPP_ROW)
            b = R.Bridge(remote, timeout_s=5, poll_s=0.05, log=lambda m: None)
            good, bad = R.handshake_texts(row)
            ticket = b.submit('handshake-1', [dict(idx=0, id='ref', row=row, text=good, complete=True),
                                              dict(idx=1, id='broken', row=row, text=bad, complete=True)])
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                code = GB.main(['--local-remote', str(remote), '--local-dir', str(local), '--once', '--workers', '2'])
            self.assertEqual(code, 0, buf.getvalue())
            self.assertIn('graded handshake-1: 2 items, 1 passed', buf.getvalue())
            self.assertEqual(b.collect(ticket, 1), {0: (1, 'passed'), 1: (0, 'syntax-error')})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_handshake_row_of_the_prepared_data_passes(self):
        data = G.data_dir(G.load_config()) / 'train.jsonl'
        if not data.is_file():
            self.skipTest('run scripts/grl_data.py prepare first')
        rows = [json.loads(l) for l in data.read_text().split('\n') if '"domain": "mbpp"' in l]
        first = min(rows, key=lambda r: r['id'])
        good, bad = R.handshake_texts(first['grader'])
        self.assertEqual(R.grade('mbpp', first['grader'], good), (1, 'passed'))
        self.assertEqual(R.grade('mbpp', first['grader'], bad)[0], 0)


if __name__ == '__main__':
    unittest.main()
