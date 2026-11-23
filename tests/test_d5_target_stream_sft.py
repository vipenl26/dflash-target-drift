"""d5 target streaming SFT (CPU): the pure helpers and the row stream of scripts/d5_target_stream_sft.py.

The tests write fake shards, a fake prompts file and a fake chain log in a temporary folder. No model loads.
"""
from pathlib import Path
import json
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import d5_target_stream_sft as S

QUIET = lambda m: None


def ids_with(holdout, n, start=0):
    """n prompt ids that are (or are not) held out."""
    out, i = [], start
    while len(out) < n:
        pid = f'p{i}'
        if S.is_holdout(pid) == holdout:
            out.append(pid)
        i += 1
    return out


def row(pid, n_out=5, partition='train', completed=True):
    return dict(prompt_id=pid, partition=partition, step=0, output_ids=list(range(10, 10 + n_out)),
                completed=completed, trace=[1, 2])


def write_prompts(path, pids, n_in=4):
    path.write_text(''.join(json.dumps(dict(id=p, input_ids=list(range(1, n_in + 1)), partition='train')) + '\n'
                            for p in pids))


def append(path, rows, partial=None):
    with open(path, 'a') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
        if partial is not None:
            f.write(partial)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(tmp_path, pids, **kw):
    prompts_file = tmp_path / 'prompts.jsonl'
    write_prompts(prompts_file, pids)
    kw.setdefault('accum', 2)
    kw.setdefault('chain_log', str(tmp_path / 'chain.log'))
    kw.setdefault('pull_log', str(tmp_path / 'pull.log'))
    clock = kw.pop('clock', Clock())
    st = S.Stream(str(tmp_path / 'rollouts.shard*of2.jsonl'), S.load_prompts(prompts_file), log=QUIET, clock=clock,
                  **kw)
    return st, clock


def test_read_new_lines_skips_bad_last_line_and_rereads_it(tmp_path):
    f = tmp_path / 'rollouts.shard0of2.jsonl'
    append(f, [row('a'), row('b')], partial='{"prompt_id": "c", "partit')
    rows, off, bad = S.read_new_lines(f, 0)
    assert [r['prompt_id'] for r in rows] == ['a', 'b'] and bad == 0
    assert off == len(f.read_bytes()) - len('{"prompt_id": "c", "partit')
    # the writer finishes the line: the next read starts at the offset and gets it
    f.write_text(f.read_text().rsplit('\n', 1)[0] + '\n' + json.dumps(row('c')) + '\n')
    rows, off2, bad = S.read_new_lines(f, off)
    assert [r['prompt_id'] for r in rows] == ['c'] and off2 == len(f.read_bytes())
    # a complete but broken line in the middle counts as bad and is passed
    append(f, [], partial='not json\n' + json.dumps(row('d')) + '\n')
    rows, _, bad = S.read_new_lines(f, off2)
    assert [r['prompt_id'] for r in rows] == ['d'] and bad == 1
    assert S.read_new_lines(tmp_path / 'missing.jsonl', 0) == ([], 0, 0)


def test_join_on_prompt_id_and_partial_last_line(tmp_path):
    pids = ids_with(False, 4)
    st, _ = make(tmp_path, pids[:3])  # pids[3] has no prompt row
    f = tmp_path / 'rollouts.shard0of2.jsonl'
    append(f, [row(pids[0], 3), row(pids[3])], partial=json.dumps(row(pids[1]))[:-5])
    st.poll()
    assert st.queue == [pids[0]]
    inp, out, completed = st.rows[pids[0]]
    assert list(inp) == [1, 2, 3, 4] and list(out) == [10, 11, 12] and completed
    assert st.stats['missing'] == 1 and st.stats['rows_read'] == 2
    f.write_text(f.read_text().rsplit('\n', 1)[0] + '\n' + json.dumps(row(pids[1])) + '\n')
    st.poll()
    assert sorted(st.queue) == sorted([pids[0], pids[1]])


def test_holdout_is_deterministic_and_about_one_percent():
    pids = [f'nemotron-stem:{i}' for i in range(20000)]
    first = [S.is_holdout(p) for p in pids]
    assert first == [S.is_holdout(p) for p in pids]
    assert 140 <= sum(first) <= 260
    import hashlib
    for p in pids[:200]:
        assert S.is_holdout(p) == (int(hashlib.sha1(p.encode()).hexdigest(), 16) % 100 == 0)


def test_holdout_rows_never_train_and_eval_set_freezes(tmp_path):
    held = ids_with(True, 5)
    train = ids_with(False, 6)
    st, _ = make(tmp_path, held + train, eval_size=3)
    f = tmp_path / 'rollouts.shard0of2.jsonl'
    append(f, [row(p) for p in held[:2] + train[:3]])
    st.poll()
    assert st.eval_ids == held[:2]
    append(f, [row(p) for p in held[2:] + train[3:]])
    st.poll()
    assert st.eval_ids == held[:3]  # frozen at eval_size, in arrival order
    assert not set(held) & set(st.queue) and sorted(st.queue) == sorted(train)
    assert st.stats['holdout'] == 5


def test_no_double_use_across_polls_and_shards(tmp_path):
    pids = ids_with(False, 12)
    st, _ = make(tmp_path, pids)
    f0, f1 = tmp_path / 'rollouts.shard0of2.jsonl', tmp_path / 'rollouts.shard1of2.jsonl'
    append(f0, [row(p) for p in pids[:4]])
    st.poll()
    group, _ = st.next_group(lambda s: s, lambda: False)
    assert len(group) == 2
    # the same rows again (another shard and a rewrite of the file), plus new rows
    append(f1, [row(p) for p in pids[:2] + pids[4:8]])
    f0.write_text(f0.read_text())
    st.poll()
    st.poll()
    seen = list(st.used) + list(st.queue)
    assert len(seen) == len(set(seen)) == 8
    while st.queue:
        st.next_group(lambda s: s, lambda: False)
    assert sorted(st.used) == sorted(pids[:8]) and len(st.used) == 8


def test_new_rows_of_a_poll_are_shuffled_with_seeded_rng(tmp_path):
    pids = ids_with(False, 30)
    a, _ = make(tmp_path, pids)
    append(tmp_path / 'rollouts.shard0of2.jsonl', [row(p) for p in pids])
    a.poll()
    b, _ = make(tmp_path, pids)
    b.poll()
    assert a.queue == b.queue and a.queue != pids and sorted(a.queue) == sorted(pids)
    q = ['x', 'y']
    S.update_queue(q, ['a', 'b', 'c'], random.Random(1))
    assert q[:2] == ['x', 'y'] and sorted(q[2:]) == ['a', 'b', 'c']


def test_dev_partition_excluded(tmp_path):
    pids = ids_with(False, 4)
    st, _ = make(tmp_path, pids)
    append(tmp_path / 'rollouts.shard0of2.jsonl', [row(pids[0], partition='dev'), row(pids[1]),
                                                   row(pids[2], partition='validation')])
    st.poll()
    assert st.queue == [pids[1]] and st.stats['dev'] == 2 and st.stats['rows_read'] == 1
    assert S.classify(row(pids[0], partition='dev'), st.prompts, 3072, False) == 'dev'


def test_drop_cut_flag_and_context_limit(tmp_path):
    pids = ids_with(False, 4)
    rows = [row(pids[0]), row(pids[1], completed=False), row(pids[2], n_out=200), row(pids[3], n_out=0)]
    keep, _ = make(tmp_path, pids, max_context=100)
    append(tmp_path / 'rollouts.shard0of2.jsonl', rows)
    keep.poll()
    assert sorted(keep.queue) == sorted(pids[:2])
    assert keep.stats['cut_kept'] == 1 and keep.stats['context'] == 1 and keep.stats['empty'] == 1
    drop, _ = make(tmp_path, pids, max_context=100, drop_cut=True)
    drop.poll()
    assert drop.queue == [pids[0]] and drop.stats['cut'] == 1 and drop.stats['cut_kept'] == 0
    # cut rows used are counted when they train
    keep.accum = 2
    keep.epoch1_done = True
    group, _ = keep.next_group(lambda s: s, lambda: False)
    assert sorted(group) == sorted(pids[:2]) and keep.cut_rows_used == 1


def test_chain_end_rule(tmp_path):
    log = tmp_path / 'chain.log'
    assert not S.chain_ended(log)
    log.write_text('[2026-11-18 11:19:33 UTC (16:49:33 IST)] chain end failed=0\n'
                   '[2026-11-18 11:38:42 UTC (17:08:42 IST)] group collect: 6 processes\n')
    assert not S.chain_ended(log)  # the old chain end is before the collect start
    with open(log, 'a') as f:
        f.write('[2026-11-19 20:01:00 UTC (01:31:00 IST)] chain end failed=0\n')
    assert S.chain_ended(log)
    pull = tmp_path / 'pull.log'
    assert not S.pull_stopped(pull) and not S.pull_stopped(None)
    pull.write_text('[x] praj chain ended: ...; last pull done, watcher stops\n')
    assert S.pull_stopped(pull)
    assert not S.collect_ended(False, True, None, 0, 10)
    assert S.collect_ended(True, True, None, 0, 10)
    assert not S.collect_ended(True, False, 100, 105, 10)
    assert S.collect_ended(True, False, 100, 110, 10)


def test_epoch1_over_rule():
    assert not S.epoch1_over(False, 0, 10, 100)
    assert not S.epoch1_over(True, 3, 10, 100)  # the read after the end still brought rows
    assert S.epoch1_over(True, 0, 10, 100)
    assert S.epoch1_over(False, 5, 100, 100)  # all expected rows came


def test_stream_waits_then_ends_epoch1_and_runs_epoch2(tmp_path):
    pids = ids_with(False, 8)
    st, clock = make(tmp_path, pids, accum=4, epochs=2, settle_seconds=10_000, poll_seconds=60)
    f = tmp_path / 'rollouts.shard0of2.jsonl'
    append(f, [row(p) for p in pids[:5]])
    waits = []

    def sleep(s):
        clock.t += s
        waits.append(s)
        if len(waits) == 2:  # rows arrive during the wait
            append(f, [row(p) for p in pids[5:]])
        if len(waits) == 3:  # the collect ends and the copy loop stops
            (tmp_path / 'chain.log').write_text('[2026-11-20 00:00:00 UTC] chain end failed=0\n')
            (tmp_path / 'pull.log').write_text('last pull done, watcher stops\n')
        return s

    g1, w1 = st.next_group(sleep, lambda: False)
    assert len(g1) == 4 and w1 == 0
    g2, w2 = st.next_group(sleep, lambda: False)  # queue 1 < 4: wait, rows come, train
    assert len(g2) == 4 and w2 == 120 and not st.epoch1_done
    g3, w3 = st.next_group(sleep, lambda: False)  # queue 0: wait until the collect ends
    assert st.epoch1_done and st.epoch == 2 and len(g3) == 4
    assert sorted(g1 + g2) == sorted(st.used) and len(set(st.used)) == 8
    rest = []
    while True:
        g, _ = st.next_group(sleep, lambda: False)
        if not g:
            break
        rest += g
    epoch2 = g3 + rest
    assert sorted(epoch2) == sorted(pids) and st.epoch == 2  # every row once in epoch 2, then stop


def test_stream_stops_on_signal_while_waiting(tmp_path):
    pids = ids_with(False, 2)
    st, clock = make(tmp_path, pids, accum=4)
    append(tmp_path / 'rollouts.shard0of2.jsonl', [row(p) for p in pids])
    flag = {'n': 0}

    def sleep(s):
        clock.t += s
        flag['n'] += 1
        return s
    group, waited = st.next_group(sleep, lambda: flag['n'] >= 3)
    assert group is None and waited == 180 and len(st.queue) == 2


def test_expected_rows_end_epoch1(tmp_path):
    pids = ids_with(False, 3)
    st, _ = make(tmp_path, pids, accum=2, expected_rows=3, epochs=1)
    append(tmp_path / 'rollouts.shard0of2.jsonl', [row(p) for p in pids])
    st.poll()
    assert st.epoch1_done
    g1, _ = st.next_group(lambda s: s, lambda: False)
    g2, _ = st.next_group(lambda s: s, lambda: False)
    g3, _ = st.next_group(lambda s: s, lambda: False)
    assert len(g1) == 2 and len(g2) == 1 and g3 == []


def test_state_round_trip_and_resume_rereads_rows(tmp_path):
    pids = ids_with(False, 10) + ids_with(True, 2)
    st, _ = make(tmp_path, pids, accum=3)
    f = tmp_path / 'rollouts.shard0of2.jsonl'
    append(f, [row(p) for p in pids[:8] + pids[10:]])
    st.poll()
    st.next_group(lambda s: s, lambda: False)
    state = st.state_dict()
    nxt, _ = st.next_group(lambda s: s, lambda: False)
    # a new process: load the state, read the shards again (plus rows that came after the checkpoint)
    append(f, [row(p) for p in pids[8:10]])
    back, _ = make(tmp_path, pids, accum=3)
    back.load_state_dict(state)
    back.poll()
    back.check_rows()
    assert back.eval_ids == st.eval_ids and len(back.used) == 3
    g, _ = back.next_group(lambda s: s, lambda: False)
    assert g == nxt  # the same next group as without the restart
    assert sorted(back.queue[-2:]) == sorted(pids[8:10])
    all_ids = back.used + back.queue
    assert len(all_ids) == len(set(all_ids)) == 10


def test_schedule_total():
    assert S.expected_trainable(40000) == 39600
    assert S.total_steps(40000, 2, 8) == 9900
    assert S.total_steps(40000, 2, 8, max_steps=30) == 30
    assert S.total_steps(1001, 1, 8) == 124  # ceil(991 / 8)


def test_dry_run_and_args(tmp_path, capsys):
    pids = ids_with(False, 3) + ids_with(True, 1)
    write_prompts(tmp_path / 'prompts.jsonl', pids)
    append(tmp_path / 'rollouts.shard0of2.jsonl', [row(p) for p in pids] + [row(pids[0], partition='dev')],
           partial='{"bad')
    rc = S.main(['--dry-run', '--shards', str(tmp_path / 'rollouts.shard*of2.jsonl'),
                 '--prompts', str(tmp_path / 'prompts.jsonl'), '--chain-log', str(tmp_path / 'none.log'),
                 '--pull-log', ''])
    assert rc == 0
    out = capsys.readouterr().out
    counts = json.loads(out.split('dry run: ', 1)[1])
    assert counts['train_rows_read'] == 4 and counts['held_out'] == 1 and counts['trainable'] == 3
    assert counts['dev_rows'] == 1 and counts['response_tokens'] == 15 and counts['total_steps'] == 9900
    with pytest.raises(SystemExit):
        S.parse_args(['--out', 'x'])  # --log-dir is necessary for a real run
