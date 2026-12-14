"""Seed processes of the training pipeline: launch, watch, interrupt, judge and set aside.

Each training seed of a stage is one ``train_sustaindc.py`` process under a small wrapper,
``pipeline.seed_wrapper``. ``launch_seed`` starts the wrapper in a session of its own, so the
wrapper leads a process group that holds the trainer and everything the trainer starts, the
vector-env workers and the validators included; the seed's pid and process group are the
wrapper's. ``terminate_seeds`` signals whole groups, SIGTERM first and SIGKILL after a grace
period, so no grandchild outlives its seed. Because a seed has its own session, a Ctrl-C at
the terminal reaches only the orchestrator; ``seed_interrupt_guard`` turns that SIGINT, or a
SIGTERM, into terminating every seed group and then ``KeyboardInterrupt``.

The seed directory, ``seed-<N>/``:

* ``train.log``, ``TRAIN_LOG_NAME``: the seed's stdout and stderr. The child runs with
  ``PYTHONUNBUFFERED=1``, so the runner's per-update lines land as they happen, and
  ``pipeline.console.read_seed_progress`` reads them from this file.
* ``launch.json``: seed, the wrapper's pid and process group, host, start time, the config's
  path and SHA-256, the command and its working directory. Written once, read only. The
  child's environment is a copy of this process's plus ``PYTHONUNBUFFERED``; no environment
  value is written here or in any log.
* ``exit.json``: the trainer's exit code, written once by the wrapper when the trainer ends,
  whether or not anyone watches: 0, a positive code, or minus the signal that ended it, so a
  seed stopped by SIGTERM records -15. A seed ended by SIGKILL takes its wrapper with it and
  leaves none, unless ``wait_for_seeds`` reaps it and writes the record as a fallback. The
  fallback never replaces the wrapper's record.
* ``harl/``: HARL's own tree, ``<env>/<location>/<algo>/<exp_name>/seed-<NNNNN>-<time>/`` as
  ``harl/utils/configs_tools.py:init_dir`` builds it, which ``harl_run_dir`` finds. A seed
  directory holds exactly one HARL run. ``launch_seed`` refuses a config whose
  ``algo_args.logger.log_dir`` is not this ``harl/`` or whose seed is not the one launched.

Clean exit. ``clean_exit`` asks for exit code 0, one HARL run, ``models/last/last.json`` with
the expected final ``validation_event``, and the candidates ``manifest.json`` with at least
one candidate, which the validation mixin writes after every validation event.

Set aside. ``prepare_seed_dir`` runs before a seed is launched. A seed dir whose
``launch.json`` names this host and a pid or process group that is alive here raises
``SeedStillRunning``. One whose ``exit.json`` records exit code 0 and whose tree passes every
check of ``clean_exit`` but the final event number stays as it is; the caller, which knows the
budget, confirms the final event with ``clean_exit``. No recorded exit code means not clean:
a whole tree and a dead pid are not enough, since ``last.json`` is written before validation
ends. Anything else is moved aside whole, to ``seed-<N>.aborted-<YYYYmmdd-HHMMSS>``, with
``pipeline.records.move_aside``. Nothing here deletes.

Another host. A ``launch.json`` written on another host names a pid this host cannot check;
probing it here would test an unrelated local process. So, as ``pipeline.records.RunLock``
refuses a holder on another host, ``prepare_seed_dir`` raises ``SeedOnOtherHost`` for such a
seed dir, naming the host and pid, and leaves the dir as it is: a person confirms on that host
that the seed has ended and moves the directory aside by hand.

Scoring. ``score_parallel`` runs one ``python -m pipeline.score_month`` child per request, at
most ``workers`` at a time, from the dc-rl root and without ``-I``, which would drop the
working directory from ``sys.path``. For an out ``<dir>/<stem>.json`` the request record is
``<dir>/score/<stem>.request.json`` and the child's log ``<dir>/score/<stem>.log``. An out
that exists is kept only when it was scored from this request: the request record holds this
request, the out's ``request_sha256`` is that record's SHA-256, and its smoke flag is the
request's. Otherwise ``ValueError`` names the out. A kept out gets no child and nothing is
written for it. A request file left by an earlier try is reused when it holds the same
request and refused when it holds another; the earlier log is moved aside. A child fails when
it exits nonzero or writes no out, and one error names every failed child with its out, its
log and the last lines of the log.

Limits. POSIX only. A pid in ``launch.json`` reused by an unrelated process makes a dead seed
look alive, which fails safe: ``SeedStillRunning``, and a person checks. A group id cannot
pass to another process while any member of the group lives. This module reaps each leader
itself and looks at its group in the same pass, so its signals reach only the seed's own
processes; once a leader is reaped and its group has been seen empty, that group is never
probed or signalled again. The one gap: when the last process left in a group whose leader is
already reaped exits between two looks, its id is free until the next look, normally 50 ms
later, sees the group empty; a reuse would have to land inside that gap. A group that refuses
a signal does not stop the others, and one error names it after the rest are done.
``launch_seed`` runs the wrapper with ``python -m`` from the trainer's working directory,
which must hold the ``pipeline`` package; the dc-rl root, the default, does. A crash between
starting a seed and writing its ``launch.json`` leaves a seed with no record, which
``prepare_seed_dir`` moves aside like a dead run.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pipeline.config import ROOT
from pipeline.records import SCHEMA_VERSION, move_aside, read_record, sha256_file, write_record

TRAIN_LOG_NAME = 'train.log'
LAUNCH_NAME = 'launch.json'
EXIT_NAME = 'exit.json'
HARL_DIR_NAME = 'harl'
SCORE_DIR_NAME = 'score'
GRACE_S = 30.0
# After SIGKILL a process still has to finish exiting, which can take seconds on a GPU.
KILL_WAIT_S = 15.0

_REAP_POLL_S = 0.05
_SCORE_POLL_S = 0.5
_SCORE_GRACE_S = 5.0
_LOG_TAIL_LINES = 20
_MAX_PID = 2 ** 31 - 1
# init_dir: <log_dir>/<env>/<task>/<algo>/<exp_name>/seed-{seed:0>5}-%Y-%m-%d-%H-%M-%S
_RUN_GLOB = '*/*/*/*/seed-*'
_RUN_NAME = re.compile(r'seed-\d+-\d{4}(?:-\d\d){5}')
_SEED_DIR = re.compile(r'seed-(\d+)')


class SeedStillRunning(Exception):
    """A seed dir's ``launch.json`` names a pid or process group alive on this host."""

    def __init__(self, seed, pid, *, pgid=None, host=None):
        super().__init__(seed, pid)
        self.seed = seed
        self.pid = pid
        self.pgid = pgid
        self.host = host

    def __str__(self):
        return (f'seed {self.seed} is still running on host {self.host}: pid {self.pid}, process group '
                f'{self.pgid}. When it ends it records its exit code, and the next launch keeps it if it '
                'finished cleanly. To train it again now, stop its process group first; a stopped seed '
                'is moved aside')


class SeedOnOtherHost(Exception):
    """A seed dir's ``launch.json`` was written on another host, whose pids this host cannot check."""

    def __init__(self, seed, pid, host, *, seed_dir=None):
        super().__init__(seed, pid, host)
        self.seed = seed
        self.pid = pid
        self.host = host
        self.seed_dir = seed_dir

    def __str__(self):
        return (f'seed {self.seed} in {self.seed_dir} was launched on host {self.host} as pid {self.pid}, '
                f'which this host cannot check. Confirm on {self.host} that pid {self.pid} has ended, then '
                'move the seed directory aside by hand')


@dataclass
class SeedProcess:
    """One launched process: the leader of its own process group, ``pgid``, and its log.

    ``ended`` turns true once the leader is reaped and the group has been seen empty; from
    then on the group id may belong to someone else, so it is never probed or signalled.
    """
    seed: int
    popen: subprocess.Popen
    pgid: int
    log_path: Path
    ended: bool = field(default=False, init=False, compare=False)


# --- Small helpers -------------------------------------------------------------

def _seconds(name, value, *, positive):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or value < 0 or (positive and value == 0):
        raise ValueError(f'{name} must be a {"positive" if positive else "non-negative"} number of seconds, '
                         f'not {value!r}')
    return float(value)


def _child_env():
    """This process's environment, plus unbuffered output for a child Python."""
    env = dict(os.environ)
    env['PYTHONUNBUFFERED'] = '1'
    return env


def _now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def _write_once(path, payload):
    """``payload`` as JSON in a new read-only file; ``FileExistsError`` if anything is there."""
    data = (json.dumps(payload, sort_keys=True, indent=2) + '\n').encode('utf-8')
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _read_json(path):
    """The JSON object at ``path``, or None when it is missing or not a readable JSON object."""
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def launch_config_sha256(seed_dir: Path) -> str | None:
    """The ``config_sha256`` a seed dir's ``launch.json`` recorded, or None when there is none to read."""
    launch = _read_json(Path(seed_dir) / LAUNCH_NAME)
    value = None if launch is None else launch.get('config_sha256')
    return value if isinstance(value, str) else None


def _is_pid(value):
    return type(value) is int and 0 < value <= _MAX_PID


def _pid_alive(pid):
    """True when ``pid`` exists here. Signal 0 only checks, it delivers nothing."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _killpg(pgid, signum):
    """The one place this module signals or probes a process group."""
    os.killpg(pgid, signum)


def _group_alive(pgid):
    """True when process group ``pgid`` has a member here. Signal 0 delivers nothing."""
    try:
        _killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _gone(proc):
    """True once the leader is reaped and its group has been seen empty, which is remembered.

    The group is probed only after ``poll()`` has reaped the leader: first in the same look
    that reaps it, and after that only until it is first seen empty.
    """
    if proc.ended:
        return True
    if proc.popen.poll() is not None and not _group_alive(proc.pgid):
        proc.ended = True
    return proc.ended


def _send(procs, signum, refused):
    """Send ``signum`` to each process's group; the processes it reached.

    A group that refuses with ``PermissionError`` is added to ``refused`` and the rest are
    still signalled. A group that emptied since the last look counts as reached; the next
    look sees it gone.
    """
    reached = []
    for proc in procs:
        try:
            _killpg(proc.pgid, signum)
        except ProcessLookupError:
            pass
        except PermissionError:
            refused.append(proc)
            continue
        reached.append(proc)
    return reached


def _wait_gone(procs, seconds):
    """The processes whose group still lives after up to ``seconds`` of waiting."""
    deadline = time.monotonic() + seconds
    while True:
        remaining = [proc for proc in procs if not _gone(proc)]
        if not remaining or time.monotonic() >= deadline:
            return remaining
        time.sleep(_REAP_POLL_S)


def _start(command, *, cwd, log_path):
    """``command`` in a new session, stdout and stderr to a new ``log_path``; the ``Popen``.

    ``start_new_session`` runs ``setsid`` in the child, so the child leads its own session
    and process group and the group id is its pid.
    """
    with open(log_path, 'xb') as log:
        return subprocess.Popen(command, cwd=os.fspath(cwd), stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, env=_child_env(), start_new_session=True)


# --- Seeds ---------------------------------------------------------------------

def _check_config(data, config_path, seed, seed_dir, cwd):
    """Refuse a config that trains another seed or writes its HARL tree outside ``seed_dir``."""
    try:
        config = json.loads(data)
        log_dir = config['algo_args']['logger']['log_dir']
        config_seed = config['algo_args']['seed']['seed']
    except (ValueError, KeyError, TypeError):
        raise ValueError(f'{config_path} is not a seed config with algo_args.logger.log_dir and '
                         'algo_args.seed.seed') from None
    if type(config_seed) is not int or config_seed != seed:
        raise ValueError(f'{config_path} trains seed {config_seed!r}, not seed {seed}')
    wanted = seed_dir / HARL_DIR_NAME
    if not isinstance(log_dir, str) or \
            os.path.realpath(os.path.join(cwd, log_dir)) != os.path.realpath(wanted):
        raise ValueError(f'{config_path} logs to {log_dir!r}; a seed launched in {seed_dir} must log to {wanted}')


def launch_seed(seed: int, config_path: Path, seed_dir: Path, *,
                trainer: Sequence[str] = (sys.executable, 'train_sustaindc.py'), cwd: Path = ROOT) -> SeedProcess:
    """Start ``trainer --load_config <config_path>`` for one seed, in its own process group.

    The process started is ``python -m pipeline.seed_wrapper``, which leads the group, runs
    the trainer inside it and records the trainer's exit code in ``seed_dir/exit.json``.
    ``seed_dir`` must be absent or empty, as ``prepare_seed_dir`` leaves it, and ``cwd`` must
    hold the ``pipeline`` package. Both run in ``cwd`` with a copy of this environment plus
    ``PYTHONUNBUFFERED=1``, their stdout and stderr go to ``seed_dir/train.log``, and
    ``launch.json`` records the wrapper's pid and process group, the host, the start time,
    the config's SHA-256 and the whole command.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError(f'seed must be a non-negative integer, not {seed!r}')
    config_path = Path(os.path.abspath(config_path))
    seed_dir = Path(os.path.abspath(seed_dir))
    cwd = Path(os.path.abspath(cwd))
    trainer = [os.fspath(part) for part in trainer]
    if not trainer:
        raise ValueError('trainer must name a program to run')
    data = config_path.read_bytes()
    config_sha256 = hashlib.sha256(data).hexdigest()
    _check_config(data, config_path, seed, seed_dir, cwd)
    if not (cwd / 'pipeline' / 'seed_wrapper.py').is_file():
        raise ValueError(f'{cwd} does not hold pipeline/seed_wrapper.py, which runs there with python -m')
    seed_dir.mkdir(parents=True, exist_ok=True)
    if any(seed_dir.iterdir()):
        raise FileExistsError(f'{seed_dir} is not empty; prepare_seed_dir moves an earlier run aside first')
    command = [sys.executable, '-m', 'pipeline.seed_wrapper', '--exit-record', str(seed_dir / EXIT_NAME), '--',
               *trainer, '--load_config', str(config_path)]
    log_path = seed_dir / TRAIN_LOG_NAME
    popen = _start(command, cwd=cwd, log_path=log_path)
    proc = SeedProcess(seed=seed, popen=popen, pgid=popen.pid, log_path=log_path)
    try:
        _write_once(seed_dir / LAUNCH_NAME, {
            'seed': seed, 'pid': popen.pid, 'pgid': proc.pgid, 'host': socket.gethostname(), 'started': _now(),
            'config_path': str(config_path), 'config_sha256': config_sha256, 'command': command, 'cwd': str(cwd)})
    except BaseException:
        # Never leave a seed running that no record names. The leader is unreaped here, so
        # the group id is still the seed's.
        with contextlib.suppress(ProcessLookupError):
            _killpg(proc.pgid, signal.SIGKILL)
        popen.wait()
        raise
    return proc


def _record_exit(proc, code):
    """The fallback ``exit.json``, for a seed whose wrapper wrote none; the wrapper's record stays."""
    with contextlib.suppress(FileExistsError):
        _write_once(proc.log_path.parent / EXIT_NAME, {
            'seed': proc.seed, 'pid': proc.popen.pid, 'pgid': proc.pgid, 'exit_code': code, 'ended': _now(),
            'written_by': 'launcher'})


def wait_for_seeds(procs: Sequence[SeedProcess], *, on_poll: Callable[[], None],
                   poll_s: float = 30.0) -> dict[int, int]:
    """Wait for every seed to exit and return ``{seed: exit code}``, the wrapper's exit codes.

    Each look reaps the seeds that have exited, writes the fallback ``exit.json`` for a seed
    whose wrapper wrote none, terminates any process an exited seed left behind in its group,
    and then calls ``on_poll()``, the last time after every seed has exited. An exception
    from ``on_poll`` propagates, and the seeds keep running.
    """
    procs = list(procs)
    poll_s = _seconds('poll_s', poll_s, positive=True)
    seeds = [proc.seed for proc in procs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f'each process must have a seed of its own, not {seeds}')
    codes = {}
    while True:
        for proc in procs:
            if proc.seed in codes:
                continue
            code = proc.popen.poll()
            if code is None:
                continue
            codes[proc.seed] = code
            _record_exit(proc, code)
            if not _gone(proc):
                terminate_seeds([proc])
        on_poll()
        if len(codes) == len(procs):
            return codes
        time.sleep(poll_s)


def terminate_seeds(procs, *, grace_s: float = GRACE_S) -> None:
    """SIGTERM to each live seed's process group, SIGKILL to those alive after ``grace_s``.

    Returns once every leader is reaped and every group is empty. A seed already gone is left
    alone, and a group seen empty after its leader was reaped is never signalled again. A
    group that refuses a signal with ``PermissionError`` is skipped while the rest are still
    signalled. Then one ``RuntimeError`` names every group that refused and every group still
    alive ``KILL_WAIT_S`` after SIGKILL.
    """
    procs = list(procs)
    grace_s = _seconds('grace_s', grace_s, positive=False)
    refused = []
    live = _send([proc for proc in procs if not _gone(proc)], signal.SIGTERM, refused)
    live = _wait_gone(live, grace_s)
    if live:
        live = _send(live, signal.SIGKILL, refused)
        live = _wait_gone(live, KILL_WAIT_S)
    if refused or live:
        raise RuntimeError('process groups not terminated: ' + '; '.join(
            [f'seed {proc.seed} group {proc.pgid} refused the signal' for proc in refused]
            + [f'seed {proc.seed} group {proc.pgid} alive after SIGKILL' for proc in live]))


@contextlib.contextmanager
def seed_interrupt_guard(procs):
    """Inside the block, SIGINT or SIGTERM terminates every seed group, then raises ``KeyboardInterrupt``.

    ``procs`` is read when a signal arrives, so seeds added to the list inside the block are
    covered. While the groups are terminated, a second SIGINT or SIGTERM is ignored, so it
    cannot cut the cleanup short. The handlers in place before the block come back after it.
    Signal handlers can be set only from the main thread.
    """
    signums = (signal.SIGINT, signal.SIGTERM)
    previous = {signum: signal.getsignal(signum) for signum in signums}

    def handler(signum, frame):
        for each in signums:
            signal.signal(each, signal.SIG_IGN)
        name = signal.Signals(signum).name
        try:
            terminate_seeds(list(procs))
        except Exception as error:
            raise KeyboardInterrupt(f'{name}: terminating the seed process groups failed: {error}') from error
        raise KeyboardInterrupt(f'{name}: every seed process group was terminated')

    for signum in signums:
        signal.signal(signum, handler)
    try:
        yield
    finally:
        for signum, old in previous.items():
            signal.signal(signum, signal.SIG_DFL if old is None else old)


# --- Judging a seed dir ----------------------------------------------------------

def harl_run_dir(seed_dir: Path) -> Path:
    """The one HARL run directory under ``seed_dir/harl``, at the depth ``init_dir`` gives.

    ``RuntimeError`` when there is none or more than one.
    """
    harl = Path(seed_dir) / HARL_DIR_NAME
    runs = sorted(path for path in harl.glob(_RUN_GLOB) if _RUN_NAME.fullmatch(path.name) and path.is_dir())
    if len(runs) != 1:
        found = ', '.join(str(run.relative_to(harl)) for run in runs) or 'none'
        raise RuntimeError(f'{seed_dir} must hold exactly one HARL run under {harl}; found {len(runs)}: {found}')
    return runs[0]


def _tree_problem(seed_dir):
    """``(problem, last event)`` of a seed's HARL tree; ``problem`` is None when it is whole."""
    try:
        run = harl_run_dir(seed_dir)
    except RuntimeError as error:
        return str(error), None
    last = _read_json(run / 'models' / 'last' / 'last.json')
    if last is None:
        return f'no readable models/last/last.json in {run}', None
    event = last.get('validation_event')
    if type(event) is not int:
        return f'models/last/last.json in {run} has no integer validation_event', None
    manifest = _read_json(run / 'models' / 'candidates' / 'manifest.json')
    if manifest is None or not isinstance(manifest.get('candidates'), list) or not manifest['candidates']:
        return f'no candidates manifest with a candidate at models/candidates/manifest.json in {run}', event
    return None, event


def clean_exit(seed_dir: Path, *, exit_code: int, expected_last_event: int) -> tuple[bool, str]:
    """``(True, '')`` for a seed that finished its run, else ``(False, reason)``.

    Clean means exit code 0, one HARL run, ``models/last/last.json`` with
    ``validation_event == expected_last_event``, and the candidates manifest the validation
    mixin writes, holding at least one candidate.
    """
    if exit_code != 0:
        return False, f'exit code {exit_code}'
    problem, event = _tree_problem(Path(seed_dir))
    if problem is not None:
        return False, problem
    if event != expected_last_event:
        return False, f'validation_event {event} in models/last/last.json, expected {expected_last_event}'
    return True, ''


def _seed_of(seed_dir, launch):
    seed = launch.get('seed')
    if type(seed) is int:
        return seed
    named = _SEED_DIR.fullmatch(seed_dir.name)
    return int(named.group(1)) if named else None


def _recorded_exit(seed_dir):
    record = _read_json(seed_dir / EXIT_NAME)
    code = None if record is None else record.get('exit_code')
    return code if type(code) is int else None


def prepare_seed_dir(seed_dir: Path) -> None:
    """Make way for a launch in ``seed_dir``: keep a finished seed, move anything else aside.

    Raises ``SeedOnOtherHost`` when ``launch.json`` names another host, whose pids are never
    probed here, and ``SeedStillRunning`` when it names this host and a pid or process group
    alive here; either way the dir stays as it is. A seed dir whose ``exit.json`` records
    exit code 0 and whose tree passes ``clean_exit``'s checks but the final event number
    stays in place, for the caller to confirm with ``clean_exit``. Anything else is moved
    aside whole to ``seed-<N>.aborted-<YYYYmmdd-HHMMSS>``. An absent ``seed_dir`` needs
    nothing.
    """
    seed_dir = Path(seed_dir)
    if not os.path.lexists(seed_dir):
        return
    launch = _read_json(seed_dir / LAUNCH_NAME)
    host = socket.gethostname()
    if launch is not None:
        named = launch.get('host')
        if isinstance(named, str) and named and named != host:
            raise SeedOnOtherHost(_seed_of(seed_dir, launch), launch.get('pid'), named, seed_dir=seed_dir)
        if named == host:
            pid, pgid = launch.get('pid'), launch.get('pgid')
            if (_is_pid(pid) and _pid_alive(pid)) or (_is_pid(pgid) and _group_alive(pgid)):
                raise SeedStillRunning(_seed_of(seed_dir, launch), pid, pgid=pgid, host=host)
    if _recorded_exit(seed_dir) == 0 and _tree_problem(seed_dir)[0] is None:
        return
    move_aside(seed_dir)


# --- Scoring children ---------------------------------------------------------------

@dataclass
class _ScoreJob:
    request: Mapping
    out: Path
    request_path: Path
    log_path: Path


def _same_request(job):
    """True when ``job``'s request file holds this request, False when there is none.

    A file holding another request raises ``ValueError``: a pending out keeps the request it
    was first given.
    """
    if not isinstance(job.request, Mapping):
        raise TypeError(f'the request for {job.out} must be a mapping, not {type(job.request).__name__}')
    smoke = job.request.get('smoke')
    if not isinstance(smoke, bool):
        raise ValueError(f'the request for {job.out} must set smoke to true or false, not {smoke!r}')
    if not os.path.lexists(job.request_path):
        return False
    wanted = json.loads(json.dumps({**job.request, 'schema_version': SCHEMA_VERSION}, allow_nan=False))
    if read_record(job.request_path, allow_smoke=True) != wanted:
        raise ValueError(f'{job.request_path} holds another request for {job.out}; '
                         'move it aside by hand to score this out with a new request')
    return True


def _check_scored(job, same):
    """Refuse an existing out unless it was scored from ``job``'s request.

    ``same`` says whether the request record holds this request. The out must also name that
    record's SHA-256 and carry the request's smoke flag.
    """
    if not same:
        problem = f'there is no request record for it at {job.request_path}'
    else:
        try:
            record = read_record(job.out, allow_smoke=True)
        except (OSError, ValueError) as error:
            problem = f'it is not a readable score record: {error}'
        else:
            if record.get('request_sha256') != sha256_file(job.request_path):
                problem = (f'it names request SHA-256 {record.get("request_sha256")!r}, not that of '
                           f'{job.request_path}')
            elif record['smoke'] is not job.request['smoke']:
                problem = f'it has smoke {record["smoke"]}, the request smoke {job.request["smoke"]}'
            else:
                return
    raise ValueError(f'{job.out} exists but was not scored from this request: {problem}. '
                     'Move it aside by hand to score it again')


def _tail(path):
    try:
        lines = Path(path).read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError as error:
        return [f'(log unreadable: {type(error).__name__})']
    return lines[-_LOG_TAIL_LINES:] or ['(log empty)']


def _failure_text(failures, total):
    lines = [f'{len(failures)} of {total} scoring children failed:']
    for job, code in failures:
        reason = f'exit code {code}' if code != 0 else 'exit code 0 but no record was written'
        lines.append(f'  {job.out}: {reason}, log {job.log_path}')
        lines += [f'    | {line}' for line in _tail(job.log_path)]
    return '\n'.join(lines)


def _run_scorers(jobs, workers):
    """Run every job, at most ``workers`` at once; the ``(job, exit code)`` of each failure.

    Each child is held as a ``SeedProcess`` whose ``seed`` is its job's index, so an
    interrupt ends every running child's group as ``terminate_seeds`` ends a seed's.
    """
    pending, running, failures = list(enumerate(jobs)), [], []
    try:
        while pending or running:
            while pending and len(running) < workers:
                index, job = pending.pop(0)
                popen = _start([sys.executable, '-m', 'pipeline.score_month', '--request', str(job.request_path),
                                '--out', str(job.out)], cwd=ROOT, log_path=job.log_path)
                running.append((job, SeedProcess(seed=index, popen=popen, pgid=popen.pid, log_path=job.log_path)))
            time.sleep(_SCORE_POLL_S)
            still = []
            for job, proc in running:
                code = proc.popen.poll()
                if code is None:
                    still.append((job, proc))
                elif code != 0 or not os.path.lexists(job.out):
                    failures.append((job, code))
            running = still
    except BaseException:
        terminate_seeds([proc for _, proc in running], grace_s=_SCORE_GRACE_S)
        raise
    return failures


def score_parallel(requests: Sequence[dict], outs: Sequence[Path], *, workers: int) -> None:
    """Score each request into its out, one ``pipeline.score_month`` child each, ``workers`` at a time.

    An out that exists is skipped when it was scored from its request, and refused with
    ``ValueError`` naming it otherwise. Every request and out is checked before anything is
    written or started. Raises ``RuntimeError`` naming each failed child with its out, its
    log and the log's last lines, after every child has ended.
    """
    requests = list(requests)
    outs = [Path(os.path.abspath(out)) for out in outs]
    if len(requests) != len(outs):
        raise ValueError(f'{len(requests)} requests for {len(outs)} outs')
    if type(workers) is not int or workers < 1:
        raise ValueError(f'workers must be a positive integer, not {workers!r}')
    if len(set(outs)) != len(outs):
        raise ValueError('two requests name the same out')
    jobs = [_ScoreJob(request=request, out=out,
                      request_path=out.parent / SCORE_DIR_NAME / f'{out.stem}.request.json',
                      log_path=out.parent / SCORE_DIR_NAME / f'{out.stem}.log')
            for request, out in zip(requests, outs)]
    if len({job.request_path for job in jobs}) != len(jobs):
        raise ValueError('two outs in one directory share a name before their suffix')
    pending, reuse = [], []
    for job in jobs:
        same = _same_request(job)
        if os.path.lexists(job.out):
            _check_scored(job, same)
            continue
        pending.append(job)
        reuse.append(same)
    jobs = pending
    for job, same in zip(jobs, reuse):
        job.request_path.parent.mkdir(parents=True, exist_ok=True)
        if not same:
            write_record(job.request_path, job.request, smoke=job.request['smoke'])
        if os.path.lexists(job.log_path):
            move_aside(job.log_path)
    failures = _run_scorers(jobs, workers)
    if failures:
        raise RuntimeError(_failure_text(failures, len(jobs)))
