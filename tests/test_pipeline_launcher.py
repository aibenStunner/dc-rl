"""Seed launcher and month scorer of the training pipeline.

``pipeline/launcher.py`` starts each seed's ``train_sustaindc.py`` in a process group of its
own, watches it, terminates whole groups on an interrupt, judges a clean exit from what the
validation mixin writes, and moves an unclean seed directory aside. ``score_parallel`` runs
one ``python -m pipeline.score_month`` child per month. ``pipeline/score_month.py`` scores one
month for a set of saved actors and writes one record.

No test trains or simulates. Seeds are ``tests/fixtures/pipeline/fake_train.py`` under the
real ``pipeline.seed_wrapper``; the fake builds HARL's run directory from a real seed config
and does what its ``FAKE_*`` variables say. The scorer tests pass a fake ``validate``, and the
``score_parallel`` children are refused at the actor SHA-256 check, before any environment
exists. Every test works in its own temporary directory, and every process a test starts is
dead when it ends: each test holds its processes in ``try``/``finally`` around
``terminate_seeds`` and a last SIGKILL, sent only to a group whose leader is still unreaped
or to a pid the fake printed that is still in the group the test created.
"""
import contextlib
import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from harl.algorithms.actors import ALGO_REGISTRY
from harl.envs.sustaindc.fixed_month_validation import TERMINAL_BACKLOG_KEY, ValidationCase, ValidationResult
from harl.utils.validation_scalars import SOURCE_GATE_KEYS
from pipeline import launcher, score_month
from pipeline.config import ROOT, THESIS_YAML, load_pipeline_config, pipeline_env_args, seed_config, stage_learners
from pipeline.console import SEED_LOG_NAME, read_seed_progress
from pipeline.launcher import (
    SeedOnOtherHost,
    SeedStillRunning,
    TRAIN_LOG_NAME,
    clean_exit,
    harl_run_dir,
    launch_seed,
    prepare_seed_dir,
    score_parallel,
    seed_interrupt_guard,
    terminate_seeds,
    wait_for_seeds,
)
from pipeline.records import read_record, sha256_file, write_record

CFG = load_pipeline_config(ROOT / THESIS_YAML)
FAKE = (sys.executable, str(_REPO_ROOT / 'tests' / 'fixtures' / 'pipeline' / 'fake_train.py'))
_FAKE_KEYS = ('FAKE_EVENT', 'FAKE_MANIFEST', 'FAKE_IGNORE_TERM', 'FAKE_GRANDCHILD', 'FAKE_SLEEP', 'FAKE_SELF_KILL',
              'FAKE_EXIT')
_RUN_NAME = re.compile(r'seed-\d{5}-\d{4}(?:-\d\d){5}')
_ASIDE = re.compile(r'seed-(\d+)\.aborted-\d{8}-\d{6}')
_WAIT_S = 30.0
_NATIVE = {'agent_ls': 43, 'agent_dc': 29, 'agent_bat': 32}


# --- Helpers ---------------------------------------------------------------------

def assert_raises(exc_type, fn, *args, **kwargs):
    """Fail unless ``fn(*args, **kwargs)`` raises ``exc_type``; return the error."""
    try:
        fn(*args, **kwargs)
    except exc_type as error:
        return error
    raise AssertionError(f'expected {exc_type.__name__} from {getattr(fn, "__name__", fn)}')


@contextlib.contextmanager
def _fake_env(**values):
    """``os.environ`` with only these ``FAKE_*`` values, restored afterwards."""
    saved = {key: os.environ.get(key) for key in _FAKE_KEYS}
    for key in _FAKE_KEYS:
        os.environ.pop(key, None)
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextlib.contextmanager
def _patched(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def _config(base, seed, stage='prior-battery'):
    """A real seed config whose HARL tree goes to ``base/seed-<seed>/harl``; its path."""
    config = seed_config(CFG, algo='happo', stage=stage, seed=seed, learners=stage_learners(CFG, stage),
                         log_dir=Path(base) / f'seed-{seed}' / 'harl', smoke=True)
    path = Path(base) / 'configs' / f'seed-{seed}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    return path


def _wait_for(predicate, timeout=_WAIT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _log_text(proc):
    try:
        return proc.log_path.read_text(encoding='utf-8', errors='replace')
    except FileNotFoundError:
        return ''


def _grandchild_pid(proc):
    match = re.search(r'^fake_train grandchild (\d+)$', _log_text(proc), re.MULTILINE)
    return int(match.group(1)) if match else None


def _member_pids(proc):
    """The pids the fake trainer printed under this seed: its own and its grandchild's."""
    return [int(pid) for pid in re.findall(r'^fake_train (?:pid|grandchild) (\d+)$', _log_text(proc), re.MULTILINE)]


def _pid_gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _cleanup(procs):
    """End every process a test started, even when the launcher under test is broken.

    ``terminate_seeds`` gets only the seeds whose leader is still unreaped, so even a broken
    launcher never probes a group that may have passed on. The last resort kills a group only
    while its leader is unreaped. After that it kills only a pid the fake trainer printed, and
    only while that pid is a member of the group this test created, or of this test's own
    group, where a launcher that made no new session would leave it.
    """
    try:
        terminate_seeds([proc for proc in procs if proc.popen.returncode is None], grace_s=1.0)
    finally:
        for proc in procs:
            if proc.popen.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pgid, signal.SIGKILL)
                proc.popen.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.popen.wait(timeout=_WAIT_S)
            for pid in _member_pids(proc):
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    if os.getpgid(pid) in (proc.pgid, os.getpgrp()):
                        os.kill(pid, signal.SIGKILL)


def _tree(directory):
    """``{relative path: SHA-256}`` of every file below ``directory``."""
    directory = Path(directory)
    return {str(path.relative_to(directory)): sha256_file(path)
            for path in sorted(directory.rglob('*')) if path.is_file()}


def _algo_args():
    return seed_config(CFG, algo='happo', stage='prior-battery', seed=1, learners=('agent_bat',),
                       log_dir=Path('/tmp/pipeline-launcher-test/harl'), smoke=False)['algo_args']


def _save_actor(path, width, seed):
    """A fresh happo actor of native ``width`` saved as the runners save one; its SHA-256."""
    torch.manual_seed(seed)
    args = _algo_args()
    agent = ALGO_REGISTRY['happo']({**args['model'], **args['algo']},
                                   spaces.Box(-np.inf, np.inf, (width,), np.float32), spaces.Discrete(3),
                                   torch.device('cpu'))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agent.actor.state_dict(), path)
    return sha256_file(path)


def _request(learners, actors, *, label='prior-battery-s1-winter', case=('winter', 0), event=7):
    return {
        'env_args': pipeline_env_args(CFG, learners=list(learners), workload_file=CFG.traces.train, smoke=False),
        'algo': 'happo',
        'algo_args': _algo_args(),
        'actors': actors,
        'case': list(case),
        'seed': 102,
        'event': event,
        'label': label,
        'smoke': False,
    }


def _month(*, drop=None):
    """One validator month as fmv reports it; ``drop`` leaves one summary reading out."""
    summary = {key: 0.0 for key in SOURCE_GATE_KEYS}
    summary.update({'episode/tariff/cost/total_c': 81234567.25, 'grid_peak_kw': 6123.5,
                    'episode/terminal/soc_restore_grid_kwh': 0.0, 'episode/terminal/soc_restore_cost_c': 0.0,
                    TERMINAL_BACKLOG_KEY: 0.0})
    if drop is not None:
        del summary[drop]
    aggregate = {'episode/tariff/cost/total_c': 81234567.25, 'grid_peak_kw': 6123.5,
                 'episode/service/queue_overflow_forced_steps': 0.0, 'episode/service/overdue_steps': 0.0,
                 'episode/thermal/clamp_steps': 0.0, 'episode/thermal/capacity_exceeded_steps': 0.0,
                 'episode/terminal/soc_restore_grid_kwh': 0.0, 'episode/terminal/soc_restore_cost_c': 0.0,
                 TERMINAL_BACKLOG_KEY: 0.0, 'restoration_adjusted_bill_c': 81234567.25}
    return {'name': 'winter', 'init_day': 0, 'steps': 2976, 'summary': summary}, aggregate


def _fake_validate(calls, *, drop=None):
    def validate(**kwargs):
        calls.append(kwargs)
        month, aggregate = _month(drop=drop)
        return ValidationResult(event=kwargs['event'], cases=(month,), aggregate=aggregate)
    return validate


# --- Tests -------------------------------------------------------------------------

def test_clean_exit_requires_final_event_and_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def _fake_run(name, *, event, manifest, exp_names=('installtest',)):
            """A seed dir whose HARL tree the fake trainer built, one run per ``exp_names`` entry."""
            config = _config(tmp / name, 1)
            env = {key: value for key, value in os.environ.items() if key not in _FAKE_KEYS}
            env.update(FAKE_EVENT='' if event is None else str(event), FAKE_MANIFEST='1' if manifest else '0')
            for exp_name in exp_names:
                subprocess.run([*FAKE, '--load_config', str(config), '--exp_name', exp_name], env=env, cwd=ROOT,
                               stdout=subprocess.DEVNULL, check=True, timeout=_WAIT_S)
            return tmp / name / 'seed-1'

        final = _fake_run('a', event=10, manifest=True)
        assert clean_exit(final, exit_code=0, expected_last_event=10) == (True, '')
        ok, reason = clean_exit(_fake_run('b', event=9, manifest=True), exit_code=0, expected_last_event=10)
        assert not ok and 'validation_event 9' in reason, reason
        ok, reason = clean_exit(_fake_run('c', event=10, manifest=False), exit_code=0, expected_last_event=10)
        assert not ok and 'manifest' in reason, reason

        # A nonzero exit is never clean, whatever the tree holds; nor is a run that died
        # before its first validation wrote last.json.
        ok, reason = clean_exit(final, exit_code=1, expected_last_event=10)
        assert not ok and 'exit code 1' in reason, reason
        ok, reason = clean_exit(_fake_run('d', event=None, manifest=False), exit_code=0, expected_last_event=10)
        assert not ok and 'last.json' in reason, reason

        # harl_run_dir finds the one run at HARL's depth; two runs, or none, raise, and a seed
        # dir with two runs is not clean.
        run = harl_run_dir(final)
        assert _RUN_NAME.fullmatch(run.name) and run.parents[4] == final / 'harl', run
        two = _fake_run('e', event=10, manifest=True, exp_names=('installtest', 'again'))
        assert 'HARL run' in str(assert_raises(RuntimeError, harl_run_dir, two))
        ok, reason = clean_exit(two, exit_code=0, expected_last_event=10)
        assert not ok and 'HARL run' in reason, reason
        (tmp / 'f' / 'seed-1').mkdir(parents=True)
        assert_raises(RuntimeError, harl_run_dir, tmp / 'f' / 'seed-1')


def test_interrupt_kills_seed_process_groups():
    assert TRAIN_LOG_NAME == SEED_LOG_NAME == 'train.log'
    marker = f'launcher-marker-{uuid.uuid4().hex}'
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        procs = []
        os.environ['PIPELINE_LAUNCHER_TEST_MARKER'] = marker
        try:
            # A config for another seed, or one that logs outside the seed dir, starts nothing.
            first = _config(tmp / 'a', 1)
            assert 'seed 1' in str(assert_raises(ValueError, launch_seed, 2, first, tmp / 'a' / 'seed-1',
                                                 trainer=FAKE, cwd=ROOT))
            assert 'must log to' in str(assert_raises(ValueError, launch_seed, 1, first, tmp / 'x' / 'seed-1',
                                                      trainer=FAKE, cwd=ROOT))
            # The wrapper runs with python -m from the trainer's working directory, so a working
            # directory without the pipeline package starts nothing either.
            assert 'seed_wrapper' in str(assert_raises(ValueError, launch_seed, 1, first, tmp / 'a' / 'seed-1',
                                                       trainer=FAKE, cwd=tmp))
            assert not os.path.lexists(tmp / 'a' / 'seed-1') and not os.path.lexists(tmp / 'x')
            # Seed 1 ignores SIGTERM, so only the escalation to SIGKILL ends its group.
            for seed, ignore in ((1, '1'), (2, '0')):
                config = _config(tmp / 'a', seed)
                with _fake_env(FAKE_SLEEP='600', FAKE_GRANDCHILD='1', FAKE_IGNORE_TERM=ignore):
                    procs.append(launch_seed(seed, config, tmp / 'a' / f'seed-{seed}', trainer=FAKE, cwd=ROOT))
            # A seed dir that already holds a launch is never launched into again.
            assert_raises(FileExistsError, launch_seed, 1, first, tmp / 'a' / 'seed-1', trainer=FAKE, cwd=ROOT)
            # The ready line arrives while the fake sleeps only when the child is unbuffered.
            for proc in procs:
                assert _wait_for(lambda: 'fake_train ready' in _log_text(proc)), _log_text(proc)
                assert proc.pgid == proc.popen.pid == os.getpgid(proc.popen.pid)
                assert proc.log_path == tmp / 'a' / f'seed-{proc.seed}' / TRAIN_LOG_NAME
                launch = json.loads((proc.log_path.parent / 'launch.json').read_text(encoding='utf-8'))
                assert (launch['seed'], launch['pid'], launch['pgid']) == (proc.seed, proc.popen.pid, proc.pgid)
                assert launch['host'] == socket.gethostname()
                config = tmp / 'a' / 'configs' / f'seed-{proc.seed}.json'
                assert launch['config_sha256'] == sha256_file(config)
                datetime.fromisoformat(launch['started'])
                # The launched pid is the wrapper, which leads the group; the trainer and its
                # grandchild run inside that group.
                assert launch['command'] == [sys.executable, '-m', 'pipeline.seed_wrapper', '--exit-record',
                                             str(proc.log_path.parent / 'exit.json'), '--', *FAKE,
                                             '--load_config', str(config)], launch['command']
                members = _member_pids(proc)
                assert len(members) == 2 and proc.popen.pid not in members, members
                assert all(os.getpgid(pid) == proc.pgid for pid in members), members
                for name in ('launch.json', TRAIN_LOG_NAME):
                    assert marker not in (proc.log_path.parent / name).read_text(encoding='utf-8'), name
                # The console reads the runner's update line from the log the launcher writes.
                progress = read_seed_progress(proc.log_path.parent, total_updates=2, now=datetime.now())
                assert progress.update == 1, progress
            grandchildren = [_grandchild_pid(proc) for proc in procs]
            assert all(grandchildren), grandchildren

            started = time.monotonic()
            terminate_seeds(procs, grace_s=2.0)
            assert time.monotonic() - started >= 2.0     # seed 1 outlived its grace
            for proc, grandchild in zip(procs, grandchildren):
                assert_raises(ProcessLookupError, os.killpg, proc.pgid, 0)
                assert proc.popen.returncode is not None
                assert _wait_for(lambda: _pid_gone(grandchild), timeout=5.0), grandchild
            # Seed 2's trainer died of the group SIGTERM, which its wrapper recorded as -15 and
            # passed on. Seed 1 needed SIGKILL, which ends the wrapper too: no record.
            assert procs[1].popen.returncode == -signal.SIGTERM
            stopped = json.loads((tmp / 'a' / 'seed-2' / 'exit.json').read_text(encoding='utf-8'))
            assert (stopped['exit_code'], stopped['written_by']) == (-15, 'seed_wrapper'), stopped
            assert procs[0].popen.returncode == -signal.SIGKILL
            assert not os.path.lexists(tmp / 'a' / 'seed-1' / 'exit.json')
        finally:
            os.environ.pop('PIPELINE_LAUNCHER_TEST_MARKER', None)
            _cleanup(procs)

        # SIGINT or SIGTERM inside the guard terminates every group and raises KeyboardInterrupt;
        # the handlers in place before the guard come back after it.
        before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        guarded = []
        try:
            for seed in (1, 2):
                config = _config(tmp / 'b', seed)
                with _fake_env(FAKE_SLEEP='600', FAKE_GRANDCHILD='1'):
                    guarded.append(launch_seed(seed, config, tmp / 'b' / f'seed-{seed}', trainer=FAKE, cwd=ROOT))
            for proc in guarded:
                assert _wait_for(lambda: 'fake_train ready' in _log_text(proc)), _log_text(proc)
            with seed_interrupt_guard(guarded):
                handler = signal.getsignal(signal.SIGINT)
                assert handler is signal.getsignal(signal.SIGTERM) and handler not in before.values()
                assert_raises(KeyboardInterrupt, handler, signal.SIGINT, None)
            for proc in guarded:
                assert_raises(ProcessLookupError, os.killpg, proc.pgid, 0)
            assert {sig: signal.getsignal(sig) for sig in before} == before
        finally:
            _cleanup(guarded)

        # A group that refuses a signal does not stop the rest: every other group is still
        # signalled, and one error names the group that refused.
        refusing = []
        try:
            for seed in (1, 2):
                with _fake_env(FAKE_SLEEP='600'):
                    refusing.append(launch_seed(seed, _config(tmp / 'c', seed), tmp / 'c' / f'seed-{seed}',
                                                trainer=FAKE, cwd=ROOT))
            for proc in refusing:
                assert _wait_for(lambda: 'fake_train ready' in _log_text(proc)), _log_text(proc)
            real_killpg = launcher._killpg

            def deny_seed_1(pgid, signum):
                if pgid == refusing[0].pgid and signum != 0:
                    raise PermissionError('denied by the test')
                real_killpg(pgid, signum)

            with _patched(launcher, '_killpg', deny_seed_1):
                error = assert_raises(RuntimeError, terminate_seeds, refusing, grace_s=_WAIT_S)
            text = str(error)
            assert f'seed 1 group {refusing[0].pgid}' in text and 'refused' in text, text
            assert 'seed 2' not in text, text
            assert refusing[1].popen.returncode == -signal.SIGTERM and refusing[0].popen.poll() is None
        finally:
            _cleanup(refusing)


def test_prepare_moves_aborted_seed_aside():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        procs = []
        try:
            # Seed 1 exits 1 and leaves a grandchild behind; its wrapper records the exit, and
            # the watcher reaps it and ends the grandchild with its group.
            with _fake_env(FAKE_EXIT='1', FAKE_EVENT='3', FAKE_MANIFEST='1', FAKE_GRANDCHILD='1'):
                procs.append(launch_seed(1, _config(tmp, 1), tmp / 'seed-1', trainer=FAKE, cwd=ROOT))
            # Seed 2 exits 0 at its final event with the manifest written: a clean exit.
            with _fake_env(FAKE_EVENT='10', FAKE_MANIFEST='1'):
                procs.append(launch_seed(2, _config(tmp, 2), tmp / 'seed-2', trainer=FAKE, cwd=ROOT))
            looks = []
            assert wait_for_seeds(procs, on_poll=lambda: looks.append(1), poll_s=0.05) == {1: 1, 2: 0}
            assert looks
            for proc in procs:
                assert_raises(ProcessLookupError, os.killpg, proc.pgid, 0)
                exit_record = json.loads((proc.log_path.parent / 'exit.json').read_text(encoding='utf-8'))
                # The wrapper wrote the record; the watcher's fallback replaced nothing.
                assert (exit_record['exit_code'], exit_record['pgid'], exit_record['written_by']) == \
                    (proc.popen.returncode, proc.pgid, 'seed_wrapper'), exit_record
            # A group whose leader was reaped and which was seen empty is never probed or
            # signalled again: its id may belong to someone else by now.
            sent = []

            def record_signal(pgid, signum):
                sent.append((pgid, signum))
                raise ProcessLookupError

            with _patched(launcher, '_killpg', record_signal):
                terminate_seeds(procs, grace_s=0.0)
            assert sent == [], sent

            # Seed 3 exits 0 with a clean tree while nobody watches. Its wrapper records the exit
            # before any launcher call looks at it, and the watcher replaces nothing.
            with _fake_env(FAKE_EVENT='10', FAKE_MANIFEST='1'):
                procs.append(launch_seed(3, _config(tmp, 3), tmp / 'seed-3', trainer=FAKE, cwd=ROOT))
            assert _wait_for(lambda: (tmp / 'seed-3' / 'exit.json').is_file())
            assert wait_for_seeds(procs[-1:], on_poll=lambda: None, poll_s=0.05) == {3: 0}
            unwatched = json.loads((tmp / 'seed-3' / 'exit.json').read_text(encoding='utf-8'))
            assert (unwatched['exit_code'], unwatched['written_by']) == (0, 'seed_wrapper'), unwatched

            # A seed stopped by a group SIGTERM records -15 even with a whole tree.
            with _fake_env(FAKE_EVENT='10', FAKE_MANIFEST='1', FAKE_SLEEP='600'):
                procs.append(launch_seed(1, _config(tmp / 't', 1), tmp / 't' / 'seed-1', trainer=FAKE, cwd=ROOT))
            assert _wait_for(lambda: 'fake_train ready' in _log_text(procs[-1])), _log_text(procs[-1])
            terminate_seeds(procs[-1:], grace_s=_WAIT_S)
            assert procs[-1].popen.returncode == -signal.SIGTERM
            stopped = json.loads((tmp / 't' / 'seed-1' / 'exit.json').read_text(encoding='utf-8'))
            assert (stopped['exit_code'], stopped['written_by']) == (-15, 'seed_wrapper'), stopped

            # A wrapper that cannot start its trainer exits 1 with no record of its own; the
            # watcher's fallback records that code.
            procs.append(launch_seed(1, _config(tmp / 'm', 1), tmp / 'm' / 'seed-1', trainer=(str(tmp / 'missing'),),
                                     cwd=ROOT))
            assert wait_for_seeds(procs[-1:], on_poll=lambda: None, poll_s=0.05) == {1: 1}
            fallback = json.loads((tmp / 'm' / 'seed-1' / 'exit.json').read_text(encoding='utf-8'))
            assert (fallback['exit_code'], fallback['written_by']) == (1, 'launcher'), fallback

            # A trainer SIGKILLed on its own, as the OOM killer picks the large trainer and not
            # the small wrapper: the wrapper records -9, ends by the same signal so the watcher
            # sees -9 too, and writes nothing to the log.
            with _fake_env(FAKE_EVENT='10', FAKE_MANIFEST='1', FAKE_SELF_KILL='1'):
                procs.append(launch_seed(1, _config(tmp / 'k', 1), tmp / 'k' / 'seed-1', trainer=FAKE, cwd=ROOT))
            assert wait_for_seeds(procs[-1:], on_poll=lambda: None, poll_s=0.05) == {1: -signal.SIGKILL}
            killed = json.loads((tmp / 'k' / 'seed-1' / 'exit.json').read_text(encoding='utf-8'))
            assert (killed['exit_code'], killed['written_by']) == (-9, 'seed_wrapper'), killed
            assert 'Traceback' not in _log_text(procs[-1]), _log_text(procs[-1])
        finally:
            _cleanup(procs)

        before = {seed: _tree(tmp / f'seed-{seed}') for seed in (1, 2, 3)}
        before_stopped = _tree(tmp / 't' / 'seed-1')
        for seed in (1, 2, 3):
            prepare_seed_dir(tmp / f'seed-{seed}')
        prepare_seed_dir(tmp / 't' / 'seed-1')
        aside = {int(_ASIDE.fullmatch(path.name).group(1)): path
                 for path in tmp.iterdir() if path.name.startswith('seed-') and '.aborted-' in path.name}
        assert sorted(aside) == [1], sorted(aside)
        assert not os.path.lexists(tmp / 'seed-1')
        assert _tree(aside[1]) == before[1]                     # moved whole, nothing deleted
        # The clean seeds stay as they were, the one that finished unwatched included.
        for seed in (2, 3):
            assert _tree(tmp / f'seed-{seed}') == before[seed]
            assert clean_exit(tmp / f'seed-{seed}', exit_code=0, expected_last_event=10) == (True, '')
        (moved,) = [path for path in (tmp / 't').iterdir() if path.name != 'configs']
        assert _ASIDE.fullmatch(moved.name) and _tree(moved) == before_stopped, moved
        assert clean_exit(moved, exit_code=-15, expected_last_event=10) == (False, 'exit code -15')

        # A seed dir that does not exist needs nothing.
        prepare_seed_dir(tmp / 'seed-9')
        assert not os.path.lexists(tmp / 'seed-9')


def test_prepare_refuses_live_seed_pid():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        procs = []
        try:
            with _fake_env(FAKE_SLEEP='600'):
                procs.append(launch_seed(1, _config(tmp, 1), tmp / 'seed-1', trainer=FAKE, cwd=ROOT))
            proc = procs[0]
            before = _tree(tmp / 'seed-1')
            error = assert_raises(SeedStillRunning, prepare_seed_dir, tmp / 'seed-1')
            assert (error.seed, error.pid) == (1, proc.popen.pid), (error.seed, error.pid)
            assert socket.gethostname() in str(error) and str(proc.popen.pid) in str(error), str(error)
            assert _tree(tmp / 'seed-1') == before
            assert [path.name for path in tmp.iterdir() if '.aborted-' in path.name] == []

            # The same live pid named by a launch.json from this host is running. From another
            # host it cannot be checked here, so that seed dir is refused by host and pid and
            # left in place for a person.
            launch = json.loads((tmp / 'seed-1' / 'launch.json').read_text(encoding='utf-8'))
            other = f'{socket.gethostname()}-other'
            for name, host in (('here', socket.gethostname()), ('elsewhere', other)):
                seed_dir = tmp / name / 'seed-2'
                seed_dir.mkdir(parents=True)
                (seed_dir / 'launch.json').write_text(json.dumps(dict(launch, seed=2, host=host)), encoding='utf-8')
            error = assert_raises(SeedStillRunning, prepare_seed_dir, tmp / 'here' / 'seed-2')
            assert (error.seed, error.pid) == (2, proc.popen.pid)
            assert (tmp / 'here' / 'seed-2' / 'launch.json').is_file()
            elsewhere = _tree(tmp / 'elsewhere')
            error = assert_raises(SeedOnOtherHost, prepare_seed_dir, tmp / 'elsewhere' / 'seed-2')
            assert (error.seed, error.pid, error.host) == (2, proc.popen.pid, other), (error.seed, error.pid, error.host)
            assert other in str(error) and str(proc.popen.pid) in str(error) and 'by hand' in str(error), str(error)
            assert _tree(tmp / 'elsewhere') == elsewhere and (tmp / 'elsewhere' / 'seed-2').is_dir()
        finally:
            _cleanup(procs)

        # Once the seed is gone its dir is an aborted run like any other.
        prepare_seed_dir(tmp / 'seed-1')
        assert not os.path.lexists(tmp / 'seed-1')
        assert len([path for path in tmp.iterdir() if _ASIDE.fullmatch(path.name)]) == 1


def test_score_month_writes_read_only_record_with_request_sha():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        actor_path = tmp / 'actors' / 'actor_agent0.pt'
        digest = _save_actor(actor_path, _NATIVE['agent_bat'], seed=5)
        request = _request(('agent_bat',), [{'path': str(actor_path), 'sha256': digest, 'obs_dim': 32}])
        request_path = tmp / 'request.json'
        request_sha = write_record(request_path, request, smoke=False)
        out = tmp / 'out.json'
        calls = []
        argv = ['--request', str(request_path), '--out', str(out)]
        assert score_month.main(argv, validate=_fake_validate(calls)) == 0

        month, _ = _month()
        assert read_record(out, allow_smoke=False) == {
            'request_sha256': request_sha, 'label': 'prior-battery-s1-winter', 'case': ['winter', 0],
            'summary': month['summary'], 'strict_eligible': True, 'schema_version': 1, 'smoke': False}
        assert stat.S_IMODE(out.stat().st_mode) == 0o444
        (kwargs,) = calls
        model = request['algo_args']['model']
        assert kwargs['env_args'] == request['env_args']
        assert (kwargs['seed'], kwargs['event'], kwargs['output_dir']) == (102, 7, None)
        assert tuple(kwargs['cases']) == (ValidationCase('winter', 0),)
        assert (kwargs['recurrent_n'], kwargs['rnn_hidden_size']) == (model['recurrent_n'], model['hidden_sizes'][-1])
        # The battery is the widest learner here, so its actor is built at 32 with no slice,
        # holding exactly the saved weights, as C1 loads a candidate.
        (agent,) = kwargs['actors']
        saved = torch.load(actor_path, map_location='cpu', weights_only=True)
        loaded = agent.actor.state_dict()
        assert type(agent.actor).__name__ != 'ObservationSlice' and not agent.actor.training
        assert list(loaded) == list(saved) and all(torch.equal(loaded[key], saved[key]) for key in saved)

        # A second run on the same out is refused before it scores, and the record stays.
        before = sha256_file(out)
        assert_raises(FileExistsError, score_month.main, argv, validate=_fake_validate(calls))
        assert len(calls) == 1 and sha256_file(out) == before

        # A month missing a gate reading is recorded as not eligible. The actor path may be
        # relative to the dc-rl root.
        relative = os.path.relpath(actor_path, ROOT)
        gap = dict(request, actors=[{'path': relative, 'sha256': digest, 'obs_dim': 32}])
        write_record(tmp / 'gap-request.json', gap, smoke=False)
        assert score_month.main(['--request', str(tmp / 'gap-request.json'), '--out', str(tmp / 'gap.json')],
                                validate=_fake_validate(calls, drop=SOURCE_GATE_KEYS[2])) == 0
        assert read_record(tmp / 'gap.json', allow_smoke=False)['strict_eligible'] is False

        # Neither module names the held-out trace.
        for module in (score_month, launcher):
            assert CFG.traces.heldout not in Path(module.__file__).read_text(encoding='utf-8'), module


def test_score_month_refuses_actor_sha_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        learners = stage_learners(CFG, 'pair-workload-battery')
        paths = [tmp / f'actor_agent{index}.pt' for index in range(2)]
        digests = [_save_actor(path, _NATIVE[agent], seed=index) for index, (path, agent) in
                   enumerate(zip(paths, learners))]
        built, calls = [], []

        def recorder(*args, **kwargs):
            built.append(kwargs)
            raise AssertionError('an actor was built before every SHA-256 was checked')

        for bad in (0, 1):
            actors = [{'path': str(path), 'sha256': '0' * 64 if index == bad else digest,
                       'obs_dim': _NATIVE[agent]}
                      for index, (path, digest, agent) in enumerate(zip(paths, digests, learners))]
            request_path = tmp / f'request-{bad}.json'
            write_record(request_path, _request(learners, actors), smoke=False)
            out = tmp / f'out-{bad}.json'
            with _patched(score_month, 'build_initial_actor', recorder):
                error = assert_raises(ValueError, score_month.main, ['--request', str(request_path), '--out', str(out)],
                                      validate=_fake_validate(calls))
            assert str(paths[bad]) in str(error) and 'sha256' in str(error), str(error)
            assert built == [] and calls == [] and not os.path.lexists(out)

        # Actors swapped between learners are refused on width, also before anything loads.
        swapped = [{'path': str(path), 'sha256': digest, 'obs_dim': _NATIVE[agent]}
                   for path, digest, agent in zip(paths[::-1], digests[::-1], learners[::-1])]
        write_record(tmp / 'request-swapped.json', _request(learners, swapped), smoke=False)
        with _patched(score_month, 'build_initial_actor', recorder):
            error = assert_raises(ValueError, score_month.main, ['--request', str(tmp / 'request-swapped.json'),
                                                                 '--out', str(tmp / 'out-swapped.json')],
                                  validate=_fake_validate(calls))
        assert 'agent_ls' in str(error) and built == [] and calls == [], str(error)


def test_score_parallel_skips_existing_records():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        final = tmp / 'final'
        final.mkdir()
        actor_path = tmp / 'actor_agent0.pt'
        _save_actor(actor_path, _NATIVE['agent_bat'], seed=3)
        wrong = [{'path': str(actor_path), 'sha256': '0' * 64, 'obs_dim': 32}]
        score_dir = final / 'score'
        score_dir.mkdir()
        requests = [_request(('agent_bat',), wrong, label=label) for label in ('kept', 'b', 'c')]

        def scored(stem, request, *, request_sha256, smoke=False):
            """A score record as score_month writes one, at ``final/<stem>.json``."""
            month, _ = _month()
            write_record(final / f'{stem}.json', {'request_sha256': request_sha256, 'label': request['label'],
                                                  'case': request['case'], 'summary': month['summary'],
                                                  'strict_eligible': True}, smoke=smoke)
            return final / f'{stem}.json'

        # An out scored from this very request is kept: its request record holds the request,
        # and the out names that record's SHA-256 and its smoke flag.
        kept_sha = write_record(score_dir / 'all-noop-viewed-march.request.json', requests[0], smoke=False)
        existing = scored('all-noop-viewed-march', requests[0], request_sha256=kept_sha)
        before = sha256_file(existing)
        outs = [existing, final / 'b.json', final / 'c.json']

        # The children run from the dc-rl root whatever this process's working directory is.
        here = os.getcwd()
        os.chdir(tmp)
        try:
            error = assert_raises(RuntimeError, score_parallel, requests, outs, workers=2)
        finally:
            os.chdir(here)
        text = str(error)
        assert str(outs[1]) in text and str(outs[2]) in text and str(existing) not in text, text
        assert text.count(str(actor_path)) >= 2 and 'sha256' in text, text
        assert sha256_file(existing) == before
        assert sorted(path.name for path in score_dir.iterdir()) == \
            ['all-noop-viewed-march.request.json', 'b.log', 'b.request.json', 'c.log', 'c.request.json']
        request_sha = sha256_file(score_dir / 'b.request.json')
        assert read_record(score_dir / 'b.request.json', allow_smoke=False) == {**requests[1], 'schema_version': 1}
        assert not os.path.lexists(outs[1]) and not os.path.lexists(outs[2])

        # A retry reuses the identical request, keeps the old log beside the new one, and
        # fails the same way. With one worker no child starts while another runs.
        started, busy = [], []

        def spy(command, **kwargs):
            busy.append(sum(popen.poll() is None for popen in started))
            started.append(real_start(command, **kwargs))
            return started[-1]

        real_start = launcher._start
        with _patched(launcher, '_start', spy):
            assert_raises(RuntimeError, score_parallel, requests, outs, workers=1)
        assert busy == [0, 0], busy
        assert sha256_file(score_dir / 'b.request.json') == request_sha
        for stem in ('b', 'c'):
            assert len(list(score_dir.glob(f'{stem}.log.aborted-*'))) == 1
            assert (score_dir / f'{stem}.log').is_file()
        assert sha256_file(existing) == before

        # A different request for a pending out is refused before any child starts.
        names = sorted(path.name for path in score_dir.iterdir())
        error = assert_raises(ValueError, score_parallel, [dict(requests[1], label='changed')], [outs[1]], workers=1)
        assert str(score_dir / 'b.request.json') in str(error), str(error)
        assert sorted(path.name for path in score_dir.iterdir()) == names

        # An out that exists but was not scored from this request is refused by name, before
        # anything is written for the pending out beside it: one scored from another request,
        # a smoke score for a real request, and one with no request record.
        stale_request, smoky_request, orphan_request = (_request(('agent_bat',), wrong, label=label)
                                                        for label in ('stale', 'smoky', 'orphan'))
        write_record(score_dir / 'stale.request.json', stale_request, smoke=False)
        smoky_sha = write_record(score_dir / 'smoky.request.json', smoky_request, smoke=False)
        bad = {scored('stale', stale_request, request_sha256='f' * 64): stale_request,
               scored('smoky', smoky_request, request_sha256=smoky_sha, smoke=True): smoky_request,
               scored('orphan', orphan_request, request_sha256='e' * 64): orphan_request}
        names = sorted(path.name for path in score_dir.iterdir())
        for out, request in bad.items():
            error = assert_raises(ValueError, score_parallel, [requests[1], request], [outs[1], out], workers=1)
            assert str(out) in str(error), str(error)
            assert sorted(path.name for path in score_dir.iterdir()) == names


# --- Refusals the first tests left open (Task 18 mutation checks) -----------------------

def _dead_pid():
    """A pid that is not alive here: spawn a short child, wait for it, check it is gone."""
    for _ in range(20):
        child = subprocess.Popen([sys.executable, '-I', '-c', 'pass'])
        child.wait()
        try:
            os.kill(child.pid, 0)
        except ProcessLookupError:
            return child.pid
        except PermissionError:
            continue
    raise AssertionError('could not find a dead pid')


def test_clean_exit_needs_a_candidate_in_the_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        config = _config(tmp, 1)
        env = {key: value for key, value in os.environ.items() if key not in _FAKE_KEYS}
        env.update(FAKE_EVENT='10', FAKE_MANIFEST='1')
        subprocess.run([*FAKE, '--load_config', str(config), '--exp_name', 'installtest'], env=env, cwd=ROOT,
                       stdout=subprocess.DEVNULL, check=True, timeout=_WAIT_S)
        seed_dir = tmp / 'seed-1'
        assert clean_exit(seed_dir, exit_code=0, expected_last_event=10) == (True, '')
        manifest = harl_run_dir(seed_dir) / 'models' / 'candidates' / 'manifest.json'
        manifest.chmod(0o644)
        written = json.loads(manifest.read_text(encoding='utf-8'))
        assert written['candidates'], 'the fake trainer is expected to list a candidate'
        manifest.write_text(json.dumps({**written, 'candidates': []}), encoding='utf-8')
        ok, reason = clean_exit(seed_dir, exit_code=0, expected_last_event=10)
        assert not ok and 'a candidate' in reason, reason


def test_launch_seed_refuses_a_dir_that_is_not_empty():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        config = _config(tmp, 1)
        seed_dir = tmp / 'seed-1'
        seed_dir.mkdir()
        (seed_dir / 'earlier.txt').write_text('an earlier try', encoding='utf-8')
        procs = []
        try:
            try:
                procs.append(launch_seed(1, config, seed_dir, trainer=FAKE, cwd=ROOT))
            except FileExistsError as error:
                assert str(seed_dir) in str(error) and 'prepare_seed_dir' in str(error), str(error)
            else:
                raise AssertionError('launch_seed started a seed in a directory that was not empty')
        finally:
            _cleanup(procs)
        assert [path.name for path in seed_dir.iterdir()] == ['earlier.txt']


def test_prepare_refuses_a_live_group_or_a_live_pid_on_its_own():
    leader = None
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            # A seed's wrapper may be gone while its trainer still lives in the group, and a record may
            # name a live pid with no group: either one alone is a running seed.
            leader = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(600)'],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      start_new_session=True)
            gone = _dead_pid()

            def seed_dir(name, **fields):
                directory = tmp / name / 'seed-1'
                directory.mkdir(parents=True)
                (directory / 'launch.json').write_text(json.dumps({'seed': 1, 'host': socket.gethostname(), **fields}),
                                                       encoding='utf-8')
                return directory

            group_only = seed_dir('group', pid=gone, pgid=leader.pid)
            before = _tree(group_only)
            error = assert_raises(SeedStillRunning, prepare_seed_dir, group_only)
            assert (error.seed, error.pid, error.pgid) == (1, gone, leader.pid), (error.seed, error.pid, error.pgid)
            assert _tree(group_only) == before and group_only.is_dir()

            pid_only = seed_dir('pid', pid=leader.pid)
            before = _tree(pid_only)
            error = assert_raises(SeedStillRunning, prepare_seed_dir, pid_only)
            assert (error.seed, error.pid) == (1, leader.pid), (error.seed, error.pid)
            assert _tree(pid_only) == before and pid_only.is_dir()

            # The control: with the pid and the group both gone, it is an aborted run and moves aside.
            both_gone = seed_dir('gone', pid=gone, pgid=gone)
            prepare_seed_dir(both_gone)
            assert not os.path.lexists(both_gone)
            assert len([path for path in both_gone.parent.iterdir() if _ASIDE.fullmatch(path.name)]) == 1
        finally:
            if leader is not None:
                leader.kill()
                leader.wait()


def test_score_parallel_fails_a_child_that_exits_zero_without_its_record():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def fake_root(name, body):
            root = tmp / name
            (root / 'pipeline').mkdir(parents=True)
            (root / 'pipeline' / '__init__.py').write_text('', encoding='utf-8')
            (root / 'pipeline' / 'score_month.py').write_text(body, encoding='utf-8')
            return root

        silent = fake_root('silent', 'import sys\nprint("scored nothing")\nsys.exit(0)\n')
        crashing = fake_root('crashing', 'import sys\nprint("scorer crashed")\nsys.exit(3)\n')
        writing = fake_root('writing', 'import pathlib, sys\nout = sys.argv[sys.argv.index("--out") + 1]\n'
                                       'pathlib.Path(out).write_text("{}", encoding="utf-8")\nsys.exit(0)\n')
        request = {'label': 'x', 'smoke': False}

        def run(name, root):
            out = tmp / name / 'a.json'
            out.parent.mkdir()
            with _patched(launcher, 'ROOT', root):
                try:
                    score_parallel([request], [out], workers=1)
                except RuntimeError as error:
                    return out, str(error)
            return out, None

        out, text = run('one', silent)
        assert text is not None, 'a child that exits 0 and writes no record is not a failure'
        assert '1 of 1 scoring children failed' in text and str(out) in text, text
        assert 'exit code 0 but no record was written' in text and 'scored nothing' in text, text
        out, text = run('two', crashing)
        assert text is not None and 'exit code 3' in text and 'scorer crashed' in text, text
        out, text = run('three', writing)
        assert text is None and out.is_file()


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
