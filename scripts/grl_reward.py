"""guarded-rl-v1 reward (line 16): correctness gate, draftability bonus and group advantages. Pure functions (CPU),
and the file protocol of the MBPP grading bridge (class Bridge, at the end).

Correct. A sample is correct (1) when the grader of its domain passes it, else 0:
  math   answer_grading.grade_math500 (row {answer})
  gsm8k  answer_grading.grade_gsm8k (row {question, answer})
  mbpp   code_grading.grade_mbpp (bwrap sandbox; row {task_id, code, test_list, test_imports})
The text is the output cut before the first stop id, decoded with skip_special_tokens=True (as the full-set grader
vd_v1_fullset_grade.py does). A sample without a stop id (cut at max_new) is 0 and is not graded. A grader error or a
grader timeout gives 0; the status says which, and the trainer counts them. Math graders run with a SIGALRM limit
(only in the main thread); the MBPP sandbox has its own wall-clock limit of 10 s (code_grading.TIMEOUT_SECONDS).

Reward. r = correct * (1 + lam * ln(tpr)). tpr = tokens per round of the sample under the pinned DFlash drafter
(ov_t_draftability.score_texts). tpr >= 1, thus ln(tpr) >= 0 and a correct sample always gets r >= 1, a wrong sample
always gets 0. A correct sample without a tpr (no rounds) gets r = 1.

Advantage. A_i = r_i - mean of r over the group (the G samples of one prompt). No division by the standard deviation:
a correctness difference stays 1 and a 10 % tpr difference stays about 0.1 * lam. A group with equal rewards has A = 0.

MBPP grading bridge (class Bridge; config mbpp_grader = "bridge"). A host without bwrap (praj) cannot grade MBPP, and
model code never runs outside the sandbox. The trainer then writes the MBPP items of a step to a file and a second
host with bwrap (friday, scripts/grl_bridge.py) grades them. Files in the bridge folder:
  to-grade/<name>.jsonl  written by the trainer (temporary file, then os.replace). One line per item:
                         idx (index in the step), id (prompt id), row (the grader row), text (cut text), complete.
  graded/<name>.jsonl    written by the bridge (temporary file, then os.replace). One line per item:
                         idx, id, passed (0/1), status, input_sha256 (sha256 of the bytes of to-grade/<name>.jsonl).
  DONE                   written by the trainer at a clean end; the bridge then stops.
The trainer accepts a graded file only when it has one line per sent item and each input_sha256 equals the sha256 of
the file it sent. Thus a graded file of an earlier attempt with other content is ignored.
"""
import hashlib
import json
import math
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DOMAINS = ('math', 'gsm8k', 'mbpp')
MATH_TIMEOUT_S = 10


class GraderTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise GraderTimeout()


def cut_text(output_ids, stop_ids, decode):
    """(text before the first stop id, complete). decode: list of ids -> str."""
    stops = set(int(s) for s in stop_ids)
    for k, t in enumerate(output_ids):
        if int(t) in stops:
            return decode(list(output_ids[:k])), True
    return decode(list(output_ids)), False


def _grader(domain):
    if domain == 'math':
        import answer_grading
        return answer_grading.grade_math500
    if domain == 'gsm8k':
        import answer_grading
        return answer_grading.grade_gsm8k
    if domain == 'mbpp':
        import code_grading
        return code_grading.grade_mbpp
    raise ValueError(f'unknown domain {domain!r}')


def grade(domain, row, text, timeout_s=MATH_TIMEOUT_S, graders=None):
    """(correct 0/1, status). Status 'grader-error' or 'grader-timeout' when the grader fails (correct 0).

    graders: optional {domain: fn(row, text) -> dict with 'passed'} (tests inject stubs).
    """
    fn = (graders or {}).get(domain) or _grader(domain)
    use_alarm = domain != 'mbpp' and timeout_s and threading.current_thread() is threading.main_thread()
    old = None
    if use_alarm:
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
    try:
        g = fn(row, text)
        return int(bool(g.get('passed'))), str(g.get('status'))
    except GraderTimeout:
        return 0, 'grader-timeout'
    except Exception:  # noqa: BLE001 - a grader failure is a 0 and is counted
        return 0, 'grader-error'
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)


def grade_sample(domain, row, text, complete, timeout_s=MATH_TIMEOUT_S, graders=None):
    """grade() for a sample; a sample without a stop id is (0, 'cut') and is not graded."""
    if not complete:
        return 0, 'cut'
    return grade(domain, row, text, timeout_s, graders)


def grade_many(items, workers=8, timeout_s=MATH_TIMEOUT_S, graders=None, grade_cut=False):
    """Grade items (domain, row, text, complete). Math in this thread (SIGALRM limit), mbpp in a thread pool.

    grade_cut True grades a cut text too (the full-set eval rule); False gives a cut sample (0, 'cut').
    Returns a list of (correct, status) in the input order.
    """
    out = [None] * len(items)
    code = []
    for i, (domain, row, text, complete) in enumerate(items):
        if not complete and not grade_cut:
            out[i] = (0, 'cut')
        elif domain == 'mbpp':
            code.append(i)
        else:
            out[i] = grade(domain, row, text, timeout_s, graders)
    if code:
        def job(i):
            domain, row, text, _ = items[i]
            return grade(domain, row, text, timeout_s, graders)
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            for i, res in zip(code, pool.map(job, code)):
                out[i] = res
    return out


def reward(correct, tpr, lam):
    """r = correct * (1 + lam * ln(tpr)); 0 for a wrong sample; 1 for a correct sample without a tpr."""
    if not correct:
        return 0.0
    if tpr is None:
        return 1.0
    if tpr < 1.0 - 1e-9 or not math.isfinite(tpr):
        raise ValueError(f'tokens per round must be >= 1, not {tpr}')
    return 1.0 + float(lam) * math.log(max(float(tpr), 1.0))


def group_advantages(rewards):
    """A_i = r_i - mean(r) over one group."""
    if not rewards:
        return []
    if all(r == rewards[0] for r in rewards):
        return [0.0] * len(rewards)  # exact zeros (a float mean of equal values can differ in the last bit)
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def advantages(rewards, group_size):
    """Advantages of a flat list of rewards in consecutive groups of group_size."""
    if len(rewards) % group_size:
        raise ValueError(f'{len(rewards)} rewards is not a multiple of the group size {group_size}')
    out = []
    for k in range(0, len(rewards), group_size):
        out += group_advantages(rewards[k:k + group_size])
    return out


# ---------------------------------------------------------------- MBPP grading bridge (file protocol)

HANDSHAKE_BROKEN = '```python\ndef handshake_broken(x)\n    return x\n```\n'   # a syntax error: it must fail


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def jsonl_bytes(records):
    """One JSON line per record (ASCII only, so a line never holds a line separator)."""
    return ''.join(json.dumps(r) + '\n' for r in records).encode('ascii')


def read_jsonl_bytes(data):
    return [json.loads(l) for l in data.decode('utf-8').split('\n') if l.strip()]


def write_atomic(path, data):
    """Write the bytes to a temporary file in the same folder, then os.replace: a reader sees the old or the new file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def handshake_texts(grader_row):
    """(text that must pass, text that must fail) for the MBPP row: its reference code, and a syntax error."""
    return '```python\n' + grader_row['code'].replace('\r', '') + '\n```\n', HANDSHAKE_BROKEN


class Bridge:
    """Trainer side of the MBPP grading bridge: send the MBPP items to <root>/to-grade, read <root>/graded.

    timeouts_in_row counts the sent files without an answer in timeout_s, one after the other (an answer sets it to 0).
    """

    def __init__(self, root, timeout_s=900, poll_s=2, handshake_timeout_s=1800, log=print, clock=time.monotonic,
                 sleep=time.sleep):
        self.root = Path(root)
        self.to_grade, self.graded = self.root / 'to-grade', self.root / 'graded'
        self.to_grade.mkdir(parents=True, exist_ok=True)
        self.graded.mkdir(parents=True, exist_ok=True)
        self.timeout_s, self.poll_s = float(timeout_s), float(poll_s)
        self.handshake_timeout_s = float(handshake_timeout_s)
        self.log, self.clock, self.sleep = log, clock, sleep
        self.timeouts_in_row = 0

    def submit(self, name, records):
        """Write to-grade/<name>.jsonl. Returns the ticket {name, sha, idx}."""
        data = jsonl_bytes(records)
        write_atomic(self.to_grade / f'{name}.jsonl', data)
        return dict(name=name, sha=sha256_hex(data), idx=[int(r['idx']) for r in records])

    def read(self, ticket):
        """({idx: (correct, status)}, 'ok') when graded/<name>.jsonl answers the ticket, else (None, reason)."""
        try:
            data = (self.graded / f'{ticket["name"]}.jsonl').read_bytes()
        except FileNotFoundError:
            return None, 'missing'
        try:
            recs = read_jsonl_bytes(data)
            if any(r.get('input_sha256') != ticket['sha'] for r in recs):
                return None, 'stale'
            if len(recs) != len(ticket['idx']) or sorted(int(r['idx']) for r in recs) != sorted(ticket['idx']):
                return None, 'incomplete'
            return {int(r['idx']): (int(bool(r['passed'])), str(r['status'])) for r in recs}, 'ok'
        except (ValueError, KeyError, TypeError, AttributeError):
            return None, 'unreadable'

    def collect(self, ticket, timeout_s=None):
        """Wait for the answer to the ticket (poll every poll_s). Returns {idx: (correct, status)}, or None on timeout."""
        timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        deadline = self.clock() + timeout
        told = set()
        while True:
            got, why = self.read(ticket)
            if got is not None:
                return got
            if why in ('stale', 'incomplete', 'unreadable') and why not in told:
                told.add(why)
                self.log(f'MBPP bridge: graded/{ticket["name"]}.jsonl is {why} (another input_sha256 or another '
                         f'item count); ignored; wait for the answer to this file')
            left = deadline - self.clock()
            if left <= 0:
                return None
            self.sleep(min(self.poll_s, left))

    def start(self, name, items, ids, workers=8, timeout_s=MATH_TIMEOUT_S, graders=None, grade_cut=False):
        """Send the MBPP items that need a grade, then grade the other items here (grade_many rules).

        items: (domain, row, text, complete); ids: the prompt id of each item. A cut MBPP item is sent only with
        grade_cut (else it is (0, 'cut') as in grade_many). Returns (grades with None for the sent items, ticket or None).
        """
        send = [i for i, (d, _, _, complete) in enumerate(items) if d == 'mbpp' and (complete or grade_cut)]
        ticket = None
        if send:
            ticket = self.submit(name, [dict(idx=i, id=ids[i], row=items[i][1], text=items[i][2],
                                             complete=bool(items[i][3])) for i in send])
        sent = set(send)
        rest = [i for i in range(len(items)) if i not in sent]
        grades = [None] * len(items)
        for i, g in zip(rest, grade_many([items[i] for i in rest], workers, timeout_s, graders, grade_cut)):
            grades[i] = g
        return grades, ticket

    def finish(self, grades, ticket):
        """Wait for the sent items. On a timeout each sent item is (0, 'bridge-timeout'). Returns (grades, stats)."""
        grades = list(grades)
        if ticket is None:
            return grades, dict(items=0, wait_s=0.0, timeouts=0, timeouts_in_row=self.timeouts_in_row)
        t0 = self.clock()
        got = self.collect(ticket)
        wait = self.clock() - t0
        if got is None:
            self.timeouts_in_row += 1
            for i in ticket['idx']:
                grades[i] = (0, 'bridge-timeout')
            self.log(f'WARNING: MBPP bridge: no grades for {ticket["name"]} in {self.timeout_s:.0f} s; its '
                     f'{len(ticket["idx"])} MBPP items score 0 (bridge-timeout); {self.timeouts_in_row} timeouts in a row')
        else:
            self.timeouts_in_row = 0
            for i in ticket['idx']:
                grades[i] = got[i]
        return grades, dict(items=len(ticket['idx']), wait_s=round(wait, 1), timeouts=int(got is None),
                            timeouts_in_row=self.timeouts_in_row)

    def handshake(self, grader_row, row_id='', timeout_s=None):
        """Send handshake-<unix time>.jsonl: the reference code (must pass) and a syntax error (must fail).

        Returns (ok, message, seconds). It does not change timeouts_in_row.
        """
        good, bad = handshake_texts(grader_row)
        t0 = self.clock()
        ticket = self.submit(f'handshake-{int(time.time())}', [
            dict(idx=0, id=f'handshake:reference:{row_id}', row=grader_row, text=good, complete=True),
            dict(idx=1, id=f'handshake:broken:{row_id}', row=grader_row, text=bad, complete=True)])
        timeout = self.handshake_timeout_s if timeout_s is None else float(timeout_s)
        got = self.collect(ticket, timeout)
        secs = self.clock() - t0
        if got is None:
            return False, f'no answer to {ticket["name"]}.jsonl in {timeout:.0f} s', secs
        if got[0][0] == 1 and got[1][0] == 0:
            return True, f'{ticket["name"]}: reference passed ({got[0][1]}), broken code failed ({got[1][1]})', secs
        return False, (f'{ticket["name"]}: wrong answers: reference {got[0]}, broken code {got[1]} '
                       f'(want passed, failed)'), secs

    def clear_done(self):
        (self.root / 'DONE').unlink(missing_ok=True)

    def write_done(self, **info):
        write_atomic(self.root / 'DONE', (json.dumps(dict(info, unix=time.time())) + '\n').encode('ascii'))
