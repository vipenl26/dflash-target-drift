"""guarded-rl-v1 (line 16): the MBPP grading bridge on friday for a trainer on praj (mbpp_grader "bridge").

Why. praj has no bwrap, so it cannot grade MBPP, and model code never runs outside the sandbox. friday has bwrap and
can reach praj with ssh; praj cannot reach friday. Thus this loop on friday pulls the MBPP answers from praj, grades
them and pushes the grades back. The file protocol is in grl_reward.py (class Bridge).

Loop (every --poll seconds, default 3):
1. Pull: rsync <host>:<remote>/to-grade/*.jsonl and <remote>/DONE into <local> (only these files).
2. Grade each to-grade file that has no local graded result, or whose sha256 is not the input_sha256 of its result,
   the newest file first: grl_reward.grade('mbpp', ...) -> code_grading.grade_mbpp (bwrap), --workers sandboxes at
   the same time. A file that cannot be read is logged once and skipped until it changes.
   Write <local>/graded/<name>.jsonl (temporary file, then os.replace). One line per item:
   idx, id, passed (0/1), status, input_sha256 (sha256 of the bytes of the to-grade file).
3. Push: rsync <local>/graded/*.jsonl to <host>:<remote>/graded/ (when there is a new result, after a failed push,
   and every 5 minutes).
All rsync calls use one ssh connection (ControlMaster). A sync error is logged and the loop tries again with a
longer wait (poll x 2^n, at most 60 s). A sync error never stops the loop.

Stop: a new <remote>/DONE (the trainer writes it at a clean end; a DONE that was there at the first pull is from an
earlier session and does not count), the stop file (--stop-file, default <local>/STOP), SIGTERM / SIGINT, or
--max-idle-hours (default 12) without a new file to grade.
--local-remote PATH (tests): PATH is the remote folder on this machine; a local copy replaces rsync (no ssh).
--once: one cycle, then exit.
Log lines have IST times. Exit codes: 0 stopped (DONE, stop file, signal, idle, --once), 1 the folder is in use by
another bridge, 2 bwrap is missing.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grl_reward as R  # noqa: E402

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
MAX_BACKOFF_S = 60.0
PUSH_EVERY_S = 300.0


def stamp():
    return f'{dt.datetime.now(IST):%Y-%m-%d %H:%M:%S} IST'


def log(message):
    print(f'[{stamp()}] {message}', flush=True)


class SyncError(RuntimeError):
    pass


# ---------------------------------------------------------------- sync (rsync over one ssh connection, or a local copy)

class RsyncSync:
    """pull(): <host>:<remote>/{to-grade/*.jsonl, DONE} -> <local>/; push(): <local>/graded/*.jsonl -> remote."""

    def __init__(self, host, remote_dir, local_dir, timeout_s=60):
        self.host, self.remote, self.local = host, str(remote_dir).rstrip('/'), Path(local_dir)
        self.timeout_s = int(timeout_s)
        self.ctl_dir = tempfile.mkdtemp(prefix='grlb-')   # short path: a socket path has a length limit
        self.ssh = ['ssh', '-o', 'ControlMaster=auto', '-o', f'ControlPath={self.ctl_dir}/cm-%r@%h:%p',
                    '-o', 'ControlPersist=600', '-o', 'ServerAliveInterval=30', '-o', 'BatchMode=yes',
                    '-o', 'ConnectTimeout=30']

    def _rsync(self, args):
        cmd = ['rsync', '-a', f'--timeout={self.timeout_s}', '-e', ' '.join(self.ssh)] + args
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s * 3)
        except subprocess.TimeoutExpired:
            raise SyncError(f'rsync did not end in {self.timeout_s * 3} s') from None
        if p.returncode != 0:
            tail = ' '.join((p.stderr or '').strip().split())[-300:]
            raise SyncError(f'rsync exit {p.returncode}: {tail}')

    def pull(self):
        self._rsync(['--include=/to-grade/', '--include=/to-grade/*.jsonl', '--include=/DONE', '--exclude=*',
                     f'{self.host}:{self.remote}/', f'{self.local}/'])

    def push(self):
        self._rsync(['--include=*.jsonl', '--exclude=*', f'{self.local}/graded/', f'{self.host}:{self.remote}/graded/'])

    def close(self):
        subprocess.run(['ssh', '-o', f'ControlPath={self.ctl_dir}/cm-%r@%h:%p', '-O', 'exit', self.host],
                       capture_output=True, timeout=30)
        shutil.rmtree(self.ctl_dir, ignore_errors=True)


class LocalSync:
    """The same as RsyncSync, with a folder on this machine as the remote (tests; no ssh)."""

    def __init__(self, remote_dir, local_dir):
        self.remote, self.local = Path(remote_dir), Path(local_dir)

    @staticmethod
    def _copy(src, dst):
        data = src.read_bytes()
        if not dst.is_file() or dst.read_bytes() != data:
            R.write_atomic(dst, data)

    def pull(self):
        if not self.remote.is_dir():
            raise SyncError(f'remote folder {self.remote} does not exist')
        for f in sorted((self.remote / 'to-grade').glob('*.jsonl')):
            self._copy(f, self.local / 'to-grade' / f.name)
        if (self.remote / 'DONE').is_file():
            self._copy(self.remote / 'DONE', self.local / 'DONE')

    def push(self):
        if not self.remote.is_dir():
            raise SyncError(f'remote folder {self.remote} does not exist')
        for f in sorted((self.local / 'graded').glob('*.jsonl')):
            self._copy(f, self.remote / 'graded' / f.name)

    def close(self):
        pass


# ---------------------------------------------------------------- grading

def grade_file(path, workers=8, graders=None, timeout_s=R.MATH_TIMEOUT_S):
    """Grade every item of one to-grade file. Returns (graded records, sha256 of the file bytes)."""
    data = Path(path).read_bytes()
    sha = R.sha256_hex(data)
    items = R.read_jsonl_bytes(data)

    def job(it):
        return R.grade('mbpp', it['row'], it['text'], timeout_s, graders)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        res = list(pool.map(job, items))
    return [dict(idx=it['idx'], id=it['id'], passed=c, status=s, input_sha256=sha)
            for it, (c, s) in zip(items, res)], sha


def graded_sha(path):
    """input_sha256 of a graded file (None when it is missing, empty or unreadable)."""
    try:
        recs = R.read_jsonl_bytes(Path(path).read_bytes())
        shas = {r['input_sha256'] for r in recs}
        return shas.pop() if len(shas) == 1 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


class Grader:
    """Grades the to-grade files that have no current result. Keeps the sha256 of each file (by size and mtime)."""

    def __init__(self, local_dir, workers=8, graders=None, log=log):
        self.local = Path(local_dir)
        self.to_grade, self.graded = self.local / 'to-grade', self.local / 'graded'
        self.to_grade.mkdir(parents=True, exist_ok=True)
        self.graded.mkdir(parents=True, exist_ok=True)
        self.workers, self.graders, self.log = workers, graders, log
        self.done = {f.stem: graded_sha(f) for f in self.graded.glob('*.jsonl')}   # name -> input_sha256
        self.bad = {}            # name -> sha256 of a to-grade file that could not be read (try again when it changes)
        self._sha = {}           # name -> ((size, mtime_ns), sha256)

    def sha_of(self, f):
        st = f.stat()
        key = (st.st_size, st.st_mtime_ns)
        old = self._sha.get(f.stem)
        if old and old[0] == key:
            return old[1]
        sha = R.sha256_hex(f.read_bytes())
        self._sha[f.stem] = (key, sha)
        return sha

    def pending(self):
        """The files without a current result, the newest first (the trainer waits for the newest file)."""
        out = []
        for f in self.to_grade.glob('*.jsonl'):
            try:
                sha = self.sha_of(f)
                mtime = f.stat().st_mtime_ns
            except OSError:
                continue
            if self.done.get(f.stem) != sha and self.bad.get(f.stem) != sha:
                out.append((-mtime, f.name, f))
        return [f for _, _, f in sorted(out)]

    def run(self):
        """Grade the pending files. Returns the number of files graded."""
        n = 0
        for f in self.pending():
            t0 = time.time()
            again = self.done.get(f.stem) is not None
            try:
                recs, sha = grade_file(f, self.workers, self.graders)
            except Exception as exc:  # noqa: BLE001 - a bad file must not stop the loop
                try:
                    self.bad[f.stem] = R.sha256_hex(f.read_bytes())
                except OSError:
                    pass
                self.log(f'cannot read {f.name} ({type(exc).__name__}: {str(exc)[:200]}); skip it until it changes')
                continue
            try:
                R.write_atomic(self.graded / f.name, R.jsonl_bytes(recs))
            except OSError as exc:
                self.log(f'cannot write graded/{f.name} ({type(exc).__name__}: {str(exc)[:200]}); try again')
                continue
            self.done[f.stem] = sha
            n += 1
            self.log(f'graded {f.stem}: {len(recs)} items, {sum(r["passed"] for r in recs)} passed, '
                     f'{time.time() - t0:.1f} s' + (' (the to-grade file changed: graded again)' if again else ''))
        return n


# ---------------------------------------------------------------- the loop

def read_done(local_dir):
    try:
        return (Path(local_dir) / 'DONE').read_text()
    except OSError:
        return None


def run_loop(local_dir, sync, poll=3.0, workers=8, stop_file=None, max_idle_s=12 * 3600, once=False, graders=None,
             log=log, sleep=time.sleep, clock=time.monotonic, flag=None):
    """The bridge loop. sync has pull() and push() (they raise on an error). Returns the reason of the stop."""
    local = Path(local_dir)
    grader = Grader(local, workers, graders, log)
    stop_file = Path(stop_file) if stop_file else local / 'STOP'
    flag = flag if flag is not None else {}
    first_done, have_first = None, False
    fails, dirty, last_new, last_push = 0, bool(grader.done), clock(), None
    while True:
        if stop_file.exists():
            log(f'stop file {stop_file} found; stop')
            return 'stop-file'
        if flag.get('stop'):
            log('signal; stop')
            return 'signal'
        ok = True
        try:
            sync.pull()
        except Exception as exc:  # noqa: BLE001 - a sync error never stops the loop
            ok = False
            log(f'sync error (pull): {type(exc).__name__}: {str(exc)[:300]}')
        if ok and not have_first:
            have_first, first_done = True, read_done(local)
            if first_done is not None:
                log(f'an old DONE is there ({first_done.strip()[:200]}); it does not count; wait for a new one')
        n = grader.run()
        if n:
            dirty, last_new = True, clock()
        if dirty or (last_push is not None and clock() - last_push >= PUSH_EVERY_S):
            try:
                sync.push()
                dirty, last_push = False, clock()
            except Exception as exc:  # noqa: BLE001
                ok = False
                log(f'sync error (push): {type(exc).__name__}: {str(exc)[:300]}')
        fails = 0 if ok else fails + 1
        done = read_done(local) if have_first else None
        if done is not None and done != first_done:
            log(f'DONE from the trainer ({done.strip()[:200]}); stop')
            return 'done'
        if clock() - last_new >= max_idle_s:
            log(f'no new file in {max_idle_s / 3600:.1f} h; stop')
            return 'idle'
        if once:
            return 'once'
        sleep(min(poll * 2 ** min(fails, 16), MAX_BACKOFF_S) if fails else poll)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--remote-dir', help='bridge folder on the host (<logs>/guarded-rl-v1/<run>/bridge on praj)')
    p.add_argument('--local-dir', required=True, help='local mirror and results (log, pid file, stop file)')
    p.add_argument('--host', default='praj')
    p.add_argument('--poll', type=float, default=3.0, help='seconds between cycles (default 3)')
    p.add_argument('--workers', type=int, default=8, help='bwrap sandboxes at the same time (default 8)')
    p.add_argument('--stop-file', help='stop when this file exists (default <local-dir>/STOP)')
    p.add_argument('--max-idle-hours', type=float, default=12.0, help='stop after this time without a new file')
    p.add_argument('--once', action='store_true', help='one cycle, then exit (tests)')
    p.add_argument('--local-remote', metavar='PATH', help='tests: PATH is the remote folder; local copy, no ssh')
    a = p.parse_args(argv)
    if not a.remote_dir and not a.local_remote:
        p.error('--remote-dir is necessary (or --local-remote PATH for tests)')
    return a


def main(argv=None, graders=None):
    a = parse_args(argv)
    if graders is None and shutil.which('bwrap') is None:
        log('bwrap is not installed: MBPP cannot be graded in the sandbox here; stop (exit 2)')
        return 2
    local = Path(a.local_dir)
    local.mkdir(parents=True, exist_ok=True)
    lock = open(local / 'bridge.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        log(f'another bridge uses {local}; stop (exit 1)')
        return 1
    if a.local_remote:
        sync = LocalSync(a.local_remote, local)
        where = f'local folder {a.local_remote}'
    else:
        sync = RsyncSync(a.host, a.remote_dir, local)
        where = f'{a.host}:{a.remote_dir}'
    flag = {}

    def on_signal(signum, _frame):
        flag['stop'] = True
    old = {}
    if not a.once:
        old = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    log(f'MBPP bridge start: pid {os.getpid()}, remote {where}, local {local}, poll {a.poll} s, workers {a.workers}, '
        f'stop file {a.stop_file or local / "STOP"}, max idle {a.max_idle_hours} h')
    try:
        reason = run_loop(local, sync, a.poll, a.workers, a.stop_file, a.max_idle_hours * 3600, a.once, graders,
                          flag=flag)
    finally:
        sync.close()
        for s, h in old.items():
            signal.signal(s, h)
        lock.close()
    log(f'MBPP bridge end ({reason})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
