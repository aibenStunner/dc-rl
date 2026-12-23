"""The command line of the training pipeline: ``train_pipeline.py`` and ``pipeline/preflight.py``.

One command wires preflight, the training stages, the final stage and the report into a run, so these
tests pin what would cost a run if it were wrong:

- importing the module runs nothing, and the command runs only under ``if __name__ == '__main__'``, because
  the gates start a spawn process pool that imports it again;
- the run lock is taken before the first write and held for the whole invocation, across every algorithm of
  an ``--algo`` list. A second invocation is refused with the holder's pid and host, and a stale lock needs
  ``--break-stale-lock``;
- ``run.json`` is written once, read only, with the frozen config text, its SHA-256 and both traces' SHA-256.
  A real run hashes the held-out trace once, at creation. A smoke run records ``null`` and never opens it.
  A run id whose config differs is refused;
- ``--dry-run`` and ``status`` write nothing and open no trace, and ``status`` never calls a stage's ``done``;
- a lineage refusal prints one exact line and exits 1, and the report step re-checks the locked records
  before it writes anything;
- preflight stops naming what is wrong, never opens the held-out trace, and freezes the manifest's inputs;
- a rerun resumes: the bare command resumes the newest unfinished run of the same config and kind, ``--new-run``
  starts a fresh one, and every message about resuming prints the exact command with ``--run-id``;
- git is provenance, not a gate: the first values are frozen, a later difference warns and the run continues,
  while source digests, the config and the package versions still stop a resume. ``--priors-from`` is frozen;
- a real run accepts the ``ready`` and ``port`` algorithm groups, and the ``opt_in`` group with
  ``--allow-continuous-adapter``, and an exit or an interrupt never turns into a success or a traceback.

The seams of ``main`` replace everything that would start a simulator, a process pool or a W&B run: the
trainer, the scorer, the workload folder with a stand-in trace of arbitrary bytes, the netrc, the stream, the
clock, the git runner and the CPU count. The end-to-end test reuses Task 13a and Task 14's canned rig, so the
real stages run against a canned trainer and a canned scorer. ``_watch_opens`` is Task 14's watcher: it
records every path opened and raises before the real held-out trace could be opened. Nothing here imports
wandb.
"""
import ast
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import yaml

from tests._harness import run_module_tests
from tests.test_pipeline_console import _SAMPLE_LOG
from tests.test_pipeline_final import (       # Task 14's rig: none of these names is collected as a test
    CFG,
    REAL_HELD_OUT,
    _FinalRig,
    _watch_opens,
    _workspace,
)
from tests.test_pipeline_pair_stages import _ctx as _plan_chain
from tests.test_pipeline_stages import _patched, assert_raises
import train_pipeline
from pipeline import config as pipeline_config
from pipeline import final, preflight, report, stages
from pipeline.config import ROOT, THESIS_YAML, stage_names
from pipeline.records import Manifest, RunLock, RunLocked, sha256_file
from pipeline.stages import PipelineStop

NOW = datetime(2026, 12, 10, 9, 30, 15)
THESIS_TEXT = (ROOT / THESIS_YAML).read_text(encoding='utf-8')
THESIS_SHA = hashlib.sha256(THESIS_TEXT.encode('utf-8')).hexdigest()
GIT = {ROOT: ('a' * 40, ''), ROOT.parent: ('b' * 40, ' M dc-rl')}
FAST_DIGESTS = {'pipeline/stages.py': 'a' * 64, 'harl/example.py': 'b' * 64}
ALL_STAGES = list(stage_names(CFG))
WANDB_MODE_IN_CONFIG = r'"mode": "(\w+)",\s+"name": "[\w-]+-s\d+"'    # the logger block, not other modes
SMOKE_ARGS = ('--smoke', '--wandb-mode', 'disabled', '--until-stage', 'preflight')


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fake_git(args, cwd):
    """The git runner: HEAD and ``status --porcelain`` of the two repos, with no subprocess."""
    sha, changed = GIT[Path(cwd)]
    return (0, sha) if args[0] == 'rev-parse' else (0, changed)


# --- Scratch area -------------------------------------------------------------------------

class _Env:
    """A temporary results root, a workload folder of stand-in traces, a netrc and a config file."""

    def __init__(self, *, workload_dir=None, results_root=None, **config):
        self.tmp = Path(tempfile.mkdtemp(prefix='cli-test-'))
        self.results = Path(results_root) if results_root else self.tmp / 'results'
        if workload_dir is None:
            workload_dir = self.tmp / 'workload'
            workload_dir.mkdir()
            (workload_dir / CFG.traces.train).write_bytes(b'a stand-in for the training trace\n')
            (workload_dir / CFG.traces.heldout).write_bytes(b'a stand-in for the held-out trace\n')
        self.workload = Path(workload_dir)
        self.netrc = self.tmp / 'netrc'
        self.netrc.write_text('', encoding='utf-8')
        self.config_path = self.tmp / 'pipeline.yaml'
        self.write_config(**config)

    def write_config(self, extra_text='', **changes):
        """The shipped config with ``changes`` on top and no locked records, unless the test names some."""
        raw = yaml.safe_load(THESIS_TEXT)
        raw['locked_records'] = {}
        raw.update(changes)
        self.config_path.write_text(yaml.safe_dump(raw, sort_keys=False) + extra_text, encoding='utf-8')

    def login(self):
        self.netrc.write_text('machine api.wandb.ai\n  login user\n  password not-a-real-secret\n', encoding='utf-8')

    def close(self):
        shutil.rmtree(self.tmp)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


@contextlib.contextmanager
def _env(**kwargs):
    with _Env(**kwargs) as env, _patched(stages, 'source_digests', lambda root, cfg: dict(FAST_DIGESTS)):
        yield env


@contextlib.contextmanager
def _no_wandb_key():
    """No W&B key in the environment for the block, restored after. Nothing is read, printed or logged."""
    with mock.patch.dict(os.environ):
        os.environ.pop('WANDB_API_KEY', None)
        yield


def _no_scorer(*args, **kwargs):
    raise AssertionError('a test reached the real scorer: pass scorer= to _run when a stage should score')


def _command(env, run_id, *flags, tail=''):
    """The resume command the CLI prints. ``flags`` come in the CLI's fixed order, then ``--run-id``, then ``tail``."""
    parts = ['python', 'train_pipeline.py', '--config', str(env.config_path), *flags, '--run-id', run_id]
    return ' '.join(shlex.quote(part) for part in parts) + (' ' + tail if tail else '')


def _run(env, *argv, config=True, **seams):
    """``main`` with the config and every seam pointed at ``env``. Returns ``(exit code, printed text)``.

    The scorer defaults to one that raises, so a regression cannot start a real ``score_month`` child.
    """
    out = io.StringIO()
    kwargs = dict(workload_dir=env.workload, netrc_path=env.netrc, stream=out, now=lambda: NOW,
                  results_root=env.results, git=fake_git, cpu_count=lambda: 64, trainer=('unused',),
                  scorer=_no_scorer)
    kwargs.update(seams)
    args = (['--config', str(env.config_path)] if config else []) + list(argv)
    try:
        code = train_pipeline.main(args, **kwargs)
    except KeyboardInterrupt:                       # a regression must fail this test, not end the whole module
        raise AssertionError('a KeyboardInterrupt escaped main()') from None
    return code, out.getvalue()


def _status(path, **seams):
    out = io.StringIO()
    code = train_pipeline.main(['status', '--run-dir', str(path)], stream=out, now=lambda: NOW, **seams)
    return code, out.getvalue()


class _Spy:
    """Replaces ``train_pipeline.run_stages``: records each call, and runs the real one unless ``run`` is false."""

    def __init__(self, *, run=True):
        self.calls, self.run = [], run

    def __call__(self, ctx, stage_list, *, from_stage, until_stage):
        lock = ctx.run_root / 'run.lock'
        token = json.loads(lock.read_text(encoding='utf-8'))['token'] if lock.exists() else None
        self.calls.append({'algo': ctx.algo, 'mode': ctx.tracker.mode, 'token': token, 'from': from_stage,
                           'until': until_stage, 'names': [stage.name for stage in stage_list],
                           'workers': ctx.workers, 'smoke': ctx.smoke, 'priors_from': ctx.priors_from,
                           'continue': ctx.continue_on_unready_prior, 'run_root': ctx.run_root})
        if self.run:
            stages.run_stages(ctx, stage_list, from_stage=from_stage, until_stage=until_stage)


def _snapshot(root, *, skip_logs=False):
    """Every path under ``root`` with its type, and for a file its SHA-256, mtime and mode.

    ``skip_logs`` leaves out ``pipeline.log``, which every invocation appends to, even one that stops at once.
    """
    state = {}
    for path in sorted(Path(root).rglob('*')):
        key = path.relative_to(root).as_posix()
        if skip_logs and path.name == 'pipeline.log':
            continue
        if path.is_dir():
            state[key] = ('dir',)
        else:
            info = path.stat()
            state[key] = ('file', sha256_file(path), info.st_mtime_ns, info.st_mode)
    return state


def _only_run(env):
    runs = [path for path in env.results.iterdir() if path.is_dir()]
    assert len(runs) == 1, runs
    return runs[0]


def _run_json(run_root):
    return json.loads((Path(run_root) / 'run.json').read_text(encoding='utf-8'))


def _opened_under(opened, folder):
    folder = os.path.abspath(folder)
    return [name for name in opened if os.path.abspath(name).startswith(folder + os.sep)]


def _expect_code(env, code, *argv, **seams):
    got, out = _run(env, *argv, **seams)
    assert got == code, f'exit {got}, wanted {code}: {out}'
    assert 'Traceback' not in out, out
    return out


# --- The ten tests the brief names ---------------------------------------------------------

def test_dry_run_writes_nothing():
    with _env() as env:
        before = _snapshot(env.tmp)
        out = _expect_code(env, 0, '--dry-run', '--run-id', 'a-fresh-run-id')
        assert _snapshot(env.tmp) == before, 'a dry run changed the scratch area'
        assert not env.results.exists(), 'a dry run created the results root'
        assert 'a-fresh-run-id' in out and 'nothing is written' in out
        out = _expect_code(env, 0, '--dry-run', '--smoke', '--algo', 'happo,mappo')
        assert _snapshot(env.tmp) == before and not env.results.exists()
        for algo in ('happo', 'mappo'):
            assert out.count(f'════ stage plan · {algo} · dry run') == 1

        # The real default roots are not created or touched either.
        roots = [ROOT / 'results' / 'pipeline', ROOT / 'results' / 'pipeline-smoke']
        seen = [(root.exists(), _snapshot(root) if root.exists() else None) for root in roots]
        for extra in ((), ('--smoke',)):
            got, text = _run(env, '--dry-run', *extra, results_root=None)
            assert got == 0, text
        assert [(root.exists(), _snapshot(root) if root.exists() else None) for root in roots] == seen


def test_status_is_read_only():
    for identical in (False, True):
        with _final_run(identical=identical) as (rig, run_root):
            before = _snapshot(run_root)
            code, out = _status(run_root)
            assert code == 0, out
            assert _snapshot(run_root) == before, 'status changed the run directory'
            assert 'happo' in out and 'pair/workload-battery' in out and 'Traceback' not in out
            # Nor does it touch the run when it is asked about one algorithm's folder.
            code, out = _status(run_root / 'happo')
            assert code == 0 and _snapshot(run_root) == before, out


def test_comma_algos_share_one_run_id():
    with _env() as env:
        _expect_code(env, 0, '--algo', 'happo,mappo', *SMOKE_ARGS)
        run_root = _only_run(env)
        algos = sorted(path.name for path in run_root.iterdir() if path.is_dir())
        assert algos == ['happo', 'mappo'], algos
        run = _run_json(run_root)
        assert run['run_id'] == run_root.name
        for algo in algos:
            manifest = Manifest.load_or_create(run_root / algo / 'manifest.json')
            assert manifest.inputs('started') is not None and manifest.inputs('config') is not None
            assert (run_root / algo / 'pipeline.log').is_file()
        assert sorted(os.listdir(run_root)) == ['happo', 'mappo', 'run.json']          # no lock left behind
        # Both algorithms share the one config SHA-256 that names the run.
        assert run_root.name.endswith(run['config_sha256'][:8])
        # A duplicate in the list is a usage error.
        _expect_code(env, 2, '--algo', 'happo,happo', *SMOKE_ARGS)


def test_existing_run_id_with_other_config_refused():
    with _env() as env:
        args = ('--run-id', 'keeps-its-config', *SMOKE_ARGS)
        _expect_code(env, 0, *args)
        run_root = env.results / 'keeps-its-config'
        first = _run_json(run_root)
        before = _snapshot(env.results)

        # A comment is enough: the SHA-256 is of the file's text.
        original = env.config_path.read_text(encoding='utf-8')
        env.write_config(extra_text='# one more comment\n')
        changed_sha = _sha(env.config_path.read_bytes())
        assert changed_sha != first['config_sha256']
        out = _expect_code(env, 1, *args)
        assert first['config_sha256'] in out and changed_sha in out and 'keeps-its-config' in out
        assert 'start a new run with --new-run' in out, out        # the way out is the new flag, not a bare rerun
        assert _snapshot(env.results) == before, 'a refused run id wrote something'
        # So is a changed value.
        env.write_config(seeds=[1, 2, 4])
        out = _expect_code(env, 1, *args)
        assert first['config_sha256'] in out
        assert _snapshot(env.results) == before

        # The same config resumes the same run.
        env.config_path.write_text(original, encoding='utf-8')
        _expect_code(env, 0, *args)
        assert _run_json(run_root) == first
        assert sorted(os.listdir(env.results)) == ['keeps-its-config']


def test_continuous_algos_refused_without_flag():
    with _env() as env:
        for algo in ('haddpg', 'hatd3', 'maddpg', 'matd3'):
            out = _expect_code(env, 2, '--algo', algo, *SMOKE_ARGS)
            assert '--allow-continuous-adapter' in out and algo in out
            assert not env.results.exists(), 'a refused algorithm still created a run'
            # A list that holds one is refused too, before the first algorithm starts.
            _expect_code(env, 2, '--algo', f'happo,{algo}', *SMOKE_ARGS)
            assert not env.results.exists()
        out = _expect_code(env, 2, '--algo', 'notanalgo', *SMOKE_ARGS)
        assert 'notanalgo' in out and 'happo' in out
        # With the flag a dry run accepts them, and the flag reaches the generated configs. Since Task 23 a real
        # run accepts them too, because the stages pass the flag on to every seed config.
        for algo in ('haddpg', 'matd3'):
            out = _expect_code(env, 0, '--algo', algo, '--allow-continuous-adapter', '--dry-run')
            assert f'════ stage plan · {algo} · dry run' in out
        # The port group needs no flag, and a dry run accepts it.
        _expect_code(env, 0, '--algo', 'hasac', '--dry-run')
        _expect_code(env, 0, '--algo', 'had3qn', '--dry-run')
        for algo in ('haddpg', 'matd3'):
            out = _expect_code(env, 0, '--algo', algo, '--allow-continuous-adapter', *SMOKE_ARGS)
            assert 'cannot run yet' not in out and algo in out


def test_real_runs_accept_only_the_ready_algorithms():
    ready = ('happo', 'hatrpo', 'haa2c', 'mappo')
    for algo in ready:
        assert train_pipeline.parse_algos(algo, allow_continuous_adapter=False) == [algo]
    for algo in ('hasac', 'had3qn'):
        assert train_pipeline.parse_algos(algo, allow_continuous_adapter=False, dry_run=True) == [algo]
        assert train_pipeline.parse_algos(algo, allow_continuous_adapter=False) == [algo]     # Task 22a: a real run takes it
    assert train_pipeline.parse_algos('haddpg', allow_continuous_adapter=True) == ['haddpg']     # Task 23
    # Without the flag the existing refusal comes first, in a real run and a dry run alike.
    for dry_run in (False, True):
        error = assert_raises(train_pipeline.UsageError, train_pipeline.parse_algos, 'haddpg',
                              allow_continuous_adapter=False, dry_run=dry_run)
        assert '--allow-continuous-adapter' in str(error)
    with _env() as env:
        for algo in ('hasac', 'had3qn'):
            _expect_code(env, 0, '--algo', algo, '--dry-run')                # writes nothing, so every one goes first
        for algo in ('hasac', 'had3qn'):
            out = _expect_code(env, 0, '--algo', algo, *SMOKE_ARGS)          # Task 22a: a smoke run takes the port group
            assert 'cannot run yet' not in out
            out = _expect_code(env, 0, '--algo', f'happo,{algo}', *SMOKE_ARGS)
            assert 'cannot run yet' not in out
    with _env() as env:
        for algo in ('haddpg', 'hatd3', 'maddpg', 'matd3'):                  # Task 23: the opt-in group, with the flag
            _expect_code(env, 0, '--algo', algo, '--allow-continuous-adapter', '--dry-run')
        for algo in ('haddpg', 'hatd3', 'maddpg', 'matd3'):
            out = _expect_code(env, 0, '--algo', f'happo,{algo}', '--allow-continuous-adapter', *SMOKE_ARGS)
            assert 'cannot run yet' not in out


def test_preflight_online_without_login_names_the_command():
    with _env() as env, _no_wandb_key():
        args = ('--until-stage', 'preflight')              # a real run, W&B mode from the config: online
        out = _expect_code(env, 1, *args)
        assert 'run `wandb login` on the lab' in out
        assert preflight.WANDB_LOGIN_TEXT == 'run `wandb login` on the lab'
        log = (_only_run(env) / 'happo' / 'pipeline.log').read_text(encoding='utf-8')
        assert 'run `wandb login` on the lab' in log
        # Only the netrc names a login here, and a netrc for another host is no login.
        env.netrc.write_text('machine example.org\n  login user\n  password not-a-real-secret\n', encoding='utf-8')
        _expect_code(env, 1, '--run-id', 'another', *args)
        # With a login it goes through. Disabled and offline modes never ask for one.
        env.login()
        out = _expect_code(env, 0, '--run-id', 'logged-in', *args)
        assert 'a W&B login is on this machine' in out and 'not-a-real-secret' not in out
        env.netrc.write_text('', encoding='utf-8')
        out = _expect_code(env, 0, '--run-id', 'offline', '--wandb-mode', 'offline', *args)
        assert 'W&B mode is offline, so no login is needed' in out
        _expect_code(env, 0, '--run-id', 'disabled', '--wandb-mode', 'disabled', *args)
        assert 'wandb' not in sys.modules or not hasattr(sys.modules['wandb'], 'init'), 'a test imported wandb'


def test_smoke_defaults_wandb_offline():
    online = dict(wandb={'mode': 'online', 'project': 'sustaindc-pipeline', 'entity': None})
    # The rule, on its own.
    resolve = train_pipeline.resolve_wandb_mode
    assert resolve(CFG, smoke=True, requested=None) == 'offline'            # the shipped config says online
    assert resolve(CFG, smoke=False, requested=None) == 'online'
    assert resolve(CFG, smoke=True, requested='online') == 'online'         # an explicit mode always wins
    assert resolve(CFG, smoke=False, requested='offline') == 'offline'
    assert resolve(CFG, smoke=True, requested='disabled') == 'disabled'
    offline = dataclasses.replace(CFG, wandb=dataclasses.replace(CFG.wandb, mode='offline'))
    disabled = dataclasses.replace(CFG, wandb=dataclasses.replace(CFG.wandb, mode='disabled'))
    assert resolve(offline, smoke=True, requested=None) == 'offline'
    assert resolve(disabled, smoke=True, requested=None) == 'disabled'      # only online is turned down
    # And through the command: the tracker every stage hands its seeds carries the resolved mode.
    with _env(**online) as env:
        spy = _Spy(run=False)
        with _patched(train_pipeline, 'run_stages', spy), _no_wandb_key():
            _expect_code(env, 0, '--smoke')
            assert [call['mode'] for call in spy.calls] == ['offline']
            env.login()
            _expect_code(env, 0, '--smoke', '--wandb-mode', 'online', '--run-id', 'explicit')
            assert spy.calls[-1]['mode'] == 'online'
            _expect_code(env, 0, '--run-id', 'real')
            assert spy.calls[-1]['mode'] == 'online' and spy.calls[-1]['smoke'] is False
        # The generated configs say so too.
        out = _expect_code(env, 0, '--smoke', '--dry-run', '--algo', 'happo')
        modes = set(re.findall(WANDB_MODE_IN_CONFIG, out))
        assert modes == {'offline'}, modes
        out = _expect_code(env, 0, '--smoke', '--dry-run', '--wandb-mode', 'online')
        assert set(re.findall(WANDB_MODE_IN_CONFIG, out)) == {'online'}


def test_algo_defaults_to_happo():
    with _env() as env:
        assert train_pipeline.parse_algos(None, allow_continuous_adapter=False) == ['happo']
        spy = _Spy(run=False)
        with _patched(train_pipeline, 'run_stages', spy):
            _expect_code(env, 0, '--smoke', '--wandb-mode', 'disabled')
        assert [call['algo'] for call in spy.calls] == ['happo']
        assert sorted(path.name for path in _only_run(env).iterdir() if path.is_dir()) == ['happo']
        out = _expect_code(env, 0, '--dry-run', '--run-id', 'real-dry-run')
        assert '════ stage plan · happo · dry run' in out and 'mappo' not in out


def test_stage_bounds_accept_pair_names():
    with _env() as env:
        pairs = [name for name in ALL_STAGES if name.startswith('pair-')]
        assert len(pairs) == 3
        for name in ALL_STAGES:                                 # every stage name, the pair stages included
            out = _expect_code(env, 0, '--dry-run', '--from-stage', name, '--until-stage', name)
            assert name in out
        out = _expect_code(env, 0, '--dry-run', '--from-stage', pairs[0], '--until-stage', pairs[-1])
        rows = {line.split()[0]: line.split()[1] for line in out.splitlines()
                if line.split() and line.split()[0] in ALL_STAGES}
        assert [rows[name] for name in ALL_STAGES] == [
            'no' if name in ('preflight', 'baselines', 'joint', 'final', 'report')
            or name.startswith('prior-') else 'yes' for name in ALL_STAGES], rows
        # A real invocation hands the same bounds to run_stages, which accepts them.
        spy = _Spy(run=False)
        with _patched(train_pipeline, 'run_stages', spy):
            _expect_code(env, 0, '--smoke', '--wandb-mode', 'disabled', '--from-stage', pairs[1],
                         '--until-stage', pairs[2])
        assert (spy.calls[0]['from'], spy.calls[0]['until']) == (pairs[1], pairs[2])
        assert spy.calls[0]['names'] == ALL_STAGES
        # Unknown names and an upside down range are usage errors, and nothing is created for them.
        shutil.rmtree(env.results)
        out = _expect_code(env, 2, '--dry-run', '--from-stage', 'pair-battery-workload')
        assert 'pair-battery-workload' in out and pairs[0] in out
        _expect_code(env, 2, '--smoke', '--until-stage', 'nonsense')
        _expect_code(env, 2, '--smoke', '--from-stage', 'joint', '--until-stage', pairs[0])
        assert not env.results.exists()


def test_status_shows_goes_forward_lines():
    with _final_run(identical=False) as (rig, run_root):
        code, out = _status(run_root)
        assert code == 0, out
        lines = [line.strip() for line in out.splitlines() if 'goes forward' in line]
        assert lines == [
            'goes forward: workload v1 and battery v1, both from s2 e6',
            'goes forward: workload v2 and cooling v1, both from s2 e6',
            'goes forward: cooling v2 and battery v2, both from s2 e6'], lines
        # Each finished pair stage is named above its line, with the seed and event it handed on.
        for stage in ('pair/workload-battery', 'pair/workload-cooling', 'pair/cooling-battery'):
            assert f'{stage} · carried its headline s2 e6' in out, out
    with _final_run(identical=True) as (rig, run_root):
        code, out = _status(run_root)
        assert code == 0, out
        lines = [line.strip() for line in out.splitlines() if 'goes forward' in line]
        assert lines == [
            'goes forward: workload prior and battery prior, the incoming pair unchanged '
            '(workload from prior/workload s1 e1, battery from prior/battery s1 e1)',
            'goes forward: workload prior and cooling prior, the incoming pair unchanged '
            '(workload from prior/workload s1 e1, cooling from prior/cooling s1 e1)',
            'goes forward: cooling prior and battery prior, the incoming pair unchanged '
            '(cooling from prior/cooling s1 e1, battery from prior/battery s1 e1)'], lines
        assert 'pair/workload-battery · carried its incoming pair' in out


def test_status_shows_a_stage_still_training_and_each_finished_stage():
    with _final_run(identical=False) as (rig, run_root):
        seed = run_root / 'happo' / 'stages' / 'joint' / 'seed-1'
        seed.mkdir(parents=True)
        (seed / 'train.log').write_bytes(_SAMPLE_LOG.read_bytes())          # a seed that is 6 updates in
        before = _snapshot(run_root)
        code, out = _status(run_root)
        assert code == 0 and 'Traceback' not in out, out
        assert _snapshot(run_root) == before, 'status changed the run directory'
        states = {}
        for line in out.splitlines():
            words = line.split()
            if words and words[0] in ALL_STAGES:
                states[words[0]] = ' '.join(words[1:3]) if words[1] == 'not' else words[1]
        finished = {name for name in ALL_STAGES if name.startswith(('prior-', 'pair-'))}
        assert states == {name: 'done' if name in finished else 'not run' for name in ALL_STAGES}, states
        assert out.count('carried its headline s2 e6') == 6, out       # three table rows, three pair chain lines
        assert '════ joint · happo · training' in out
        assert re.search(r's1\s+update\s+6/120', out), out


# --- Added: the import, the lock, the lineage refusal, the locked records ---------------------------

def test_import_has_no_side_effects():
    source = (_REPO_ROOT / 'train_pipeline.py').read_text(encoding='utf-8')
    last = ast.parse(source).body[-1]
    assert isinstance(last, ast.If), 'the command must end with an if __name__ guard'
    guard = ast.unparse(last.test)
    assert guard in ("__name__ == '__main__'", "'__main__' == __name__"), guard
    assert [ast.unparse(node) for node in last.body] == ['sys.exit(main())']
    with tempfile.TemporaryDirectory() as cwd:
        listing = sorted(os.listdir(ROOT / 'results'))
        environ = {**os.environ, 'PYTHONPATH': str(ROOT)}
        done = subprocess.run([sys.executable, '-c', 'import sys, train_pipeline; print(sorted(m for m in '
                                                     'sys.modules if m == "wandb"))'],
                              cwd=cwd, env=environ, capture_output=True, text=True, timeout=600, check=False)
        assert done.returncode == 0, done.stderr[-2000:]
        assert done.stdout.strip() == '[]', done.stdout           # nothing printed, and wandb not imported
        assert os.listdir(cwd) == [] and sorted(os.listdir(ROOT / 'results')) == listing


def test_comma_list_holds_the_run_lock_across_algorithms():
    with _env() as env:
        seen = []

        def spy(ctx, stage_list, *, from_stage, until_stage):
            lock = json.loads((ctx.run_root / 'run.lock').read_text(encoding='utf-8'))
            # While this algorithm runs, nobody else can take the run directory.
            assert_raises(RunLocked, RunLock.acquire, ctx.run_root, break_stale=False)
            seen.append((ctx.algo, lock['token'], lock['pid']))

        with _patched(train_pipeline, 'run_stages', spy):
            _expect_code(env, 0, '--algo', 'happo,mappo,hatrpo', '--smoke', '--wandb-mode', 'disabled')
        assert [algo for algo, _, _ in seen] == ['happo', 'mappo', 'hatrpo']
        assert len({token for _, token, _ in seen}) == 1, 'the lock changed hands between algorithms'
        assert {pid for _, _, pid in seen} == {os.getpid()}
        assert not (_only_run(env) / 'run.lock').exists(), 'the lock was left behind'
        # An algorithm that stops ends the invocation and still releases the lock.
        calls = []

        def stopping(ctx, stage_list, *, from_stage, until_stage):
            calls.append(ctx.algo)
            raise PipelineStop('baselines', 'a canned stop')

        with _patched(train_pipeline, 'run_stages', stopping):
            out = _expect_code(env, 1, '--algo', 'happo,mappo', '--smoke', '--wandb-mode', 'disabled',
                               '--run-id', 'stops')
        assert calls == ['happo'] and 'baselines: a canned stop' in out
        assert not (env.results / 'stops' / 'run.lock').exists()
        command = _command(env, 'stops', '--algo', 'happo,mappo', '--smoke', '--wandb-mode', 'disabled')
        assert f'after the cause is fixed, resume with: {command}\n' in out, out


def test_second_invocation_is_refused_with_the_holders_pid_and_host():
    with _env() as env:
        args = ('--run-id', 'busy', '--smoke', '--wandb-mode', 'disabled')
        nested = {}

        def spy(ctx, stage_list, *, from_stage, until_stage):
            nested['code'], nested['out'] = _run(env, *args)
            nested['snapshot'] = _snapshot(ctx.run_root)

        with _patched(train_pipeline, 'run_stages', spy):
            _expect_code(env, 0, *args)
        assert nested['code'] == 1, nested['out']
        assert f'pid {os.getpid()}' in nested['out'] and socket.gethostname() in nested['out']
        assert 'Traceback' not in nested['out']
        # A refused invocation took nothing and wrote nothing: the lock was the only difference.
        assert sorted(nested['snapshot']) == sorted(_snapshot(env.results / 'busy') | {'run.lock': 0})
        # A held lock refuses every command that writes, and none that only reads.
        with RunLock.acquire(env.results / 'busy', break_stale=False):
            assert _run(env, *args)[0] == 1
            assert _run(env, '--dry-run', '--smoke', '--run-id', 'busy')[0] == 0
            assert _status(env.results / 'busy')[0] == 0


def test_stale_lock_needs_break_stale_lock():
    with _env() as env:
        args = ('--run-id', 'stale', *SMOKE_ARGS)
        _expect_code(env, 0, *args)
        run_root = env.results / 'stale'
        gone = subprocess.Popen([sys.executable, '-c', 'pass'])
        gone.wait()
        lock = {'pid': gone.pid, 'host': socket.gethostname(), 'started': '2026-12-10T09:00:00', 'token': 'old'}
        (run_root / 'run.lock').write_text(json.dumps(lock), encoding='utf-8')
        out = _expect_code(env, 1, *args)
        assert '--break-stale-lock' in out and str(gone.pid) in out and socket.gethostname() in out
        command = _command(env, 'stale', '--smoke', '--wandb-mode', 'disabled', tail='--break-stale-lock')
        assert f'Resume with: {command}\n' in out, out
        assert (run_root / 'run.lock').is_file() and not list(run_root.glob('run.lock.stale-*'))
        _expect_code(env, 0, *args, '--break-stale-lock')
        assert len(list(run_root.glob('run.lock.stale-*'))) == 1 and not (run_root / 'run.lock').exists()


def test_lineage_refusal_prints_the_refused_line():
    with _env() as env:
        # A start past a pair stage whose predecessors have no record is refused, whatever the stage.
        out = _expect_code(env, 1, '--wandb-mode', 'disabled', '--from-stage', 'pair-cooling-battery')
        assert 'refused: pair-cooling-battery needs prior-workload, which has no record' in out
        log = (_only_run(env) / 'happo' / 'pipeline.log').read_text(encoding='utf-8')
        assert 'refused: pair-cooling-battery needs prior-workload, which has no record' in log
        assert 'Traceback' not in out
        # The refused line names the stage that was running, so a stage that raises a PipelineStop reads as one.
        out = _expect_code(env, 1, '--wandb-mode', 'disabled', '--from-stage', 'joint', '--run-id', 'joint')
        assert 'stopped: joint: the baselines record is missing' in out and 'refused:' not in out
        # A stage that raises the lineage error of its own: any stage, not only the first of the run.
        real = stages.PairStage.run

        def refusing(self, ctx):
            raise train_pipeline.LineageMissing('prior-cooling', 'its selection record does not exist')

        with _patched(stages.PairStage, 'run', refusing):
            out = _expect_code(env, 1, '--wandb-mode', 'disabled', '--from-stage', 'pair-workload-cooling',
                               '--run-id', 'again')
        assert 'refused: pair-workload-cooling needs prior-cooling, which has no record' in out
        assert stages.PairStage.run is real


def test_changed_locked_record_stops_before_the_report():
    with _env() as env:
        # The locked records of this test live in the scratch area, behind the seam that names the folder the
        # config's paths are relative to, so a crash leaves nothing under the real results folders.
        records = env.tmp / 'locked-root'
        (records / 'results').mkdir(parents=True)
        locked = records / 'results' / 'locked.json'
        locked.write_text('{"locked": true}\n', encoding='utf-8')
        rel = 'results/locked.json'
        env.write_config(locked_records={rel: sha256_file(locked), 'results/does/not/exist.json': 'e' * 64})
        order = []

        class FakeFinal:
            name = 'final'
            tamper = False

            def done(self, ctx):
                return False

            def run(self, ctx):
                order.append('final')
                if FakeFinal.tamper:                       # the record changes while the run is in progress
                    locked.write_text('{"locked": false}\n', encoding='utf-8')

        class FakeReport:
            name = 'report'

            def done(self, ctx):
                return False

            def run(self, ctx):
                order.append('report')

        with _patched(preflight, 'LOCKED_RECORD_ROOT', records), _patched(train_pipeline, 'FinalStage', FakeFinal), \
                _patched(train_pipeline, 'ReportStage', FakeReport):
            args = ('--smoke', '--wandb-mode', 'disabled', '--from-stage', 'final')
            out = _expect_code(env, 0, '--run-id', 'locked-ok', *args)
            assert order == ['final', 'report'], order
            assert 'locked records still match' in out and 'results/does/not/exist.json' in out
            assert 'not on this machine' in out                # preflight reported the absent one, and skipped it

            order.clear()
            FakeFinal.tamper = True
            out = _expect_code(env, 1, '--run-id', 'locked-bad', *args)
            assert order == ['final'], f'the report ran after a locked record changed: {order}'
            assert rel in out and 'locked record' in out and 'stopped:' in out
            assert not (env.results / 'locked-bad' / 'happo' / 'report.md').exists()

            # A record that is already different when the run starts stops in preflight, naming it.
            order.clear()
            out = _expect_code(env, 1, '--run-id', 'locked-start', *args)
            assert rel in out and order == [], order
            assert 'preflight' in out
    assert not (ROOT / 'results' / 'pipeline-smoke' / f'locked-{os.getpid()}').exists()


def test_smoke_records_null_heldout_sha_and_never_opens_it():
    with _env() as env:
        heldout = env.workload / CFG.traces.heldout
        with _watch_opens() as opened:
            _expect_code(env, 0, *SMOKE_ARGS)
        assert not [name for name in opened if os.path.abspath(name) == os.path.abspath(heldout)], opened
        run = _run_json(_only_run(env))
        assert run['smoke'] is True
        assert run['trace_sha256']['heldout'] == {'file': CFG.traces.heldout, 'sha256': None}
        assert run['trace_sha256']['train'] == {'file': CFG.traces.train,
                                                'sha256': _sha((env.workload / CFG.traces.train).read_bytes())}
        # Not even a missing held-out file is looked at beyond the existence check.
        heldout.unlink()
        out = _expect_code(env, 1, '--run-id', 'missing', *SMOKE_ARGS)
        assert 'the held-out trace is missing from' in out and CFG.traces.heldout not in out


def test_run_json_records_the_resolved_cooling_plant():
    """run.json holds the cooling plant the run resolved when it was created, so the report never re-reads the yaml."""
    from envs.sourced_cooling_plant import resolve_cooling_plant
    env_yaml = yaml.safe_load((ROOT / CFG.env_config).read_text(encoding='utf-8'))
    with _env() as env:
        _expect_code(env, 0, *SMOKE_ARGS)
        run = _run_json(_only_run(env))
        assert run['cooling_plant'] == resolve_cooling_plant(env_yaml['cooling_plant'])
        assert run['cooling_plant']['model'] == 'sourced'
        assert run['cooling_plant']['heat_rejection'] == 'dry_cooler'


def test_real_run_records_the_standin_sha_once():
    with _env() as env:
        heldout = env.workload / CFG.traces.heldout
        with _watch_opens() as opened:
            out = _expect_code(env, 0, '--wandb-mode', 'disabled', '--until-stage', 'preflight')
        hits = [name for name in opened if os.path.abspath(name) == os.path.abspath(heldout)]
        assert len(hits) == 1, hits
        # Run creation read it to record its SHA-256, so preflight claims only its own part: it never opens the file.
        assert 'the held-out trace exists, and preflight never opens it' in out, out
        assert 'nothing has opened it' not in out, out
        run_root = _only_run(env)
        run = _run_json(run_root)
        assert run['smoke'] is False
        assert run['trace_sha256']['heldout'] == {'file': CFG.traces.heldout, 'sha256': _sha(heldout.read_bytes())}
        # A resume of the same run reads the recorded digest and opens nothing again.
        with _watch_opens() as opened:
            _expect_code(env, 0, '--run-id', run_root.name, '--wandb-mode', 'disabled', '--until-stage', 'preflight')
        assert not [name for name in opened if os.path.abspath(name) == os.path.abspath(heldout)], opened
        assert os.path.abspath(REAL_HELD_OUT) not in [os.path.abspath(name) for name in opened]


def test_run_json_is_read_only_and_never_rewritten():
    with _env() as env:
        args = ('--wandb-mode', 'disabled', '--until-stage', 'preflight')
        _expect_code(env, 0, *args)
        run_root = _only_run(env)
        path = run_root / 'run.json'
        assert path.stat().st_mode & 0o222 == 0, 'run.json can be written'
        run = _run_json(run_root)
        text = env.config_path.read_text(encoding='utf-8')
        assert run['config_text'] == text
        assert run['config_sha256'] == _sha(env.config_path.read_bytes()) == _sha(run['config_text'].encode('utf-8'))
        assert run['run_id'] == run_root.name and run['schema_version'] == 1
        assert re.fullmatch(r'20261210-093015-[0-9a-f]{8}', run_root.name), run_root.name
        assert run_root.name.endswith(run['config_sha256'][:8])
        assert set(run['trace_sha256']) == {'train', 'heldout'}
        assert run['trace_sha256']['heldout']['file'] == CFG.traces.heldout
        # The file's SHA-256 is not the parsed config's: the manifest holds both, and says which is which.
        manifest = Manifest.load_or_create(run_root / 'happo' / 'manifest.json')
        config = manifest.inputs('config')
        assert config['config_file_sha256'] == run['config_sha256']
        assert config['config_sha256'] == stages._config_sha256(CFG.__class__(**{
            field.name: getattr(pipeline_config.load_pipeline_config(env.config_path), field.name)
            for field in dataclasses.fields(CFG)}))
        assert config['config_sha256'] != config['config_file_sha256']

        before = _snapshot(run_root)
        later = datetime(2026, 12, 11, 8, 0, 0)
        for extra in ((), ('--break-stale-lock',)):                  # the same run, resumed, never rewrites it
            _expect_code(env, 0, '--run-id', run_root.name, *args, *extra, now=lambda: later)
        after = _snapshot(run_root)
        assert after['run.json'] == before['run.json'], 'run.json was rewritten'
        assert after['happo/manifest.json'] == before['happo/manifest.json'], 'the frozen manifest was rewritten'


# --- Added: preflight --------------------------------------------------------------------------

def test_preflight_stops_name_what_is_wrong():
    with _env() as env, _no_wandb_key():
        args = ('--wandb-mode', 'disabled', '--until-stage', 'preflight')
        counter = iter(range(100))

        def stop_for(*extra, text, **seams):
            out = _expect_code(env, 1, '--run-id', f'case-{next(counter)}', *args, *extra, **seams)
            assert text in out and 'stopped: preflight' in out, out
            return out

        real_import = preflight._import_module

        def import_missing(name):
            if name == 'torch':
                raise ImportError('No module named torch')
            return real_import(name)

        with _patched(preflight, '_import_module', import_missing):
            stop_for(text='torch cannot be imported')

        class OldGym:
            __version__ = '1.0.0'

        with _patched(preflight, '_import_module', lambda name: OldGym if name == 'gymnasium' else real_import(name)):
            stop_for(text='gymnasium is 1.0.0, and the simulator needs 0.29.1')

        # Data files come from the list source_digests hashes, with the held-out trace left out of it.
        asked = []

        def named(root, cfg):
            asked.append(cfg.traces.heldout)
            return ['data/Workload/not-a-file.csv', 'data/Pricing/also-not-a-file.yaml']

        with _patched(pipeline_config, '_named_data_files', named):
            stop_for(text='2 data files are missing: data/Workload/not-a-file.csv, data/Pricing/also-not-a-file.yaml')
        assert asked == [CFG.traces.heldout]
        (env.workload / CFG.traces.train).unlink()
        stop_for(text='1 data file is missing: the training trace in ' + str(env.workload))
        (env.workload / CFG.traces.train).write_bytes(b'a stand-in for the training trace\n')

        heldout = env.workload / CFG.traces.heldout
        heldout.rename(heldout.with_suffix('.moved'))
        out = stop_for(text='the held-out trace is missing from ' + str(env.workload))
        assert CFG.traces.heldout not in out
        heldout.with_suffix('.moved').rename(heldout)

        # Threads are one seed's. Workers are the cap on gate and scoring processes.
        stop_for(text='each seed runs 16 rollout threads, and this machine has 8 CPUs', cpu_count=lambda: 8)
        out = stop_for('--smoke', text='workers is 12, and this machine has 8 CPUs', cpu_count=lambda: 8)
        assert '--workers N' in out
        _expect_code(env, 0, '--run-id', 'workers-fit', '--smoke', '--wandb-mode', 'disabled', '--until-stage',
                     'preflight', '--workers', '8', cpu_count=lambda: 8)
        out = _expect_code(env, 0, '--run-id', 'cpu-unknown', *args, cpu_count=lambda: None)
        assert 'the CPU count is unknown' in out
        out = _expect_code(env, 0, '--run-id', 'fits', *args, '--workers', '16', cpu_count=lambda: 16)
        assert '16 rollout threads per seed and 16 workers fit 16 CPUs' in out

        # A locked record that changed. The shipped config's own records, read only, hold today.
        present, absent = preflight.check_locked_records(CFG, ROOT, stage='preflight')
        assert len(present) + len(absent) == len(CFG.locked_records)
        with _patched(final, 'WORKLOAD_DIR', env.workload):
            changed = dataclasses.replace(CFG, locked_records=pipeline_config.FrozenMap(
                {path: '0' * 64 for path in list(CFG.locked_records)[:1]}))
        if present:
            error = assert_raises(PipelineStop, preflight.check_locked_records, changed, ROOT, stage='preflight')
            assert list(CFG.locked_records)[0] in str(error) and '0' * 64 in str(error)


def test_preflight_records_manifest_inputs_and_never_rewrites():
    with _env() as env:
        args = ('--run-id', 'frozen', '--wandb-mode', 'disabled', '--until-stage', 'preflight')
        out = _expect_code(env, 0, *args)
        assert 'manifest inputs recorded: git, config, source_digests, packages, priors_from, started' in out
        run_root = env.results / 'frozen'
        manifest = Manifest.load_or_create(run_root / 'happo' / 'manifest.json')
        assert manifest.inputs('git') == {
            'thesis_repo': {'sha': 'b' * 40, 'dirty': True, 'note': None},
            'dc_rl_repo': {'sha': 'a' * 40, 'dirty': False, 'note': None}}
        assert manifest.inputs('source_digests') == FAST_DIGESTS
        assert manifest.inputs('started') == {'time': '2026-12-10T09:30:15'}
        packages = manifest.inputs('packages')
        assert packages['gymnasium'] == '0.29.1' and packages['torch'] and packages['numpy']
        assert set(packages) == {'torch', 'gymnasium', 'numpy', 'pettingzoo', 'wandb', 'python'}
        before = _snapshot(run_root)
        before_quiet = _snapshot(run_root, skip_logs=True)
        later = datetime(2026, 12, 11, 8, 0, 0)

        out = _expect_code(env, 0, *args, now=lambda: later)
        assert 'the frozen manifest inputs match today' in out
        assert _snapshot(run_root)['happo/manifest.json'] == before['happo/manifest.json']

        # Each frozen input that differs stops the run, naming it, and rewrites nothing.
        def changed_git(args_, cwd):
            sha, dirty = fake_git(args_, cwd)
            return (0, 'c' * 40) if args_[0] == 'rev-parse' and Path(cwd) == ROOT else (0, dirty)

        with _patched(stages, 'source_digests', lambda root, cfg: {**FAST_DIGESTS, 'harl/example.py': 'c' * 64}):
            out = _expect_code(env, 1, *args)
            assert 'input source_digests differs' in out and 'harl/example.py' in out
        # Git is provenance, not a gate. A difference warns, names both values, goes to the log and the run
        # continues. The first values stay in the manifest.
        frozen = _snapshot(run_root)['happo/manifest.json']
        out = _expect_code(env, 0, *args, git=changed_git)
        moved = f'warning: dc_rl_repo sha was {"a" * 40} when the run started and is {"c" * 40} today.'
        assert moved + f' The manifest keeps {"a" * 40}, and the run continues' in out, out
        assert moved in (run_root / 'happo' / 'pipeline.log').read_text(encoding='utf-8')
        assert 'git SHAs were not recorded' not in out
        assert _snapshot(run_root)['happo/manifest.json'] == frozen, 'a git difference rewrote the manifest'

        def flipped_git(args_, cwd):                    # dc-rl was clean when the run started, and is dirty now
            sha, dirty = fake_git(args_, cwd)
            return (0, ' M README.md') if args_[0] == 'status' and Path(cwd) == ROOT else (0, dirty)

        out = _expect_code(env, 0, *args, git=flipped_git)
        assert ('warning: dc_rl_repo dirty flag was clean when the run started and is dirty today. '
                'The manifest keeps clean, and the run continues') in out, out
        assert 'warning: thesis_repo' not in out
        assert _snapshot(run_root)['happo/manifest.json'] == frozen
        with _patched(preflight, '_package_version', lambda name: '9.9.9'):
            out = _expect_code(env, 1, *args)
            assert 'input packages differs' in out
        env.write_config(extra_text='# a comment\n')
        out = _expect_code(env, 1, *args)
        assert 'refused: run frozen was created with a config whose SHA-256 is' in out, out
        assert _snapshot(run_root, skip_logs=True) == before_quiet

        # A missing git does not stop a run. The manifest says why there is no SHA.
        def no_git(args_, cwd):
            raise FileNotFoundError('git')

        env.config_path.write_text(json.loads((run_root / 'run.json').read_text(encoding='utf-8'))['config_text'],
                                   encoding='utf-8')
        out = _expect_code(env, 0, '--run-id', 'no-git', '--wandb-mode', 'disabled', '--until-stage', 'preflight',
                           git=no_git)
        assert 'git SHAs were not recorded for thesis_repo (git is not installed), dc_rl_repo' in out
        recorded = Manifest.load_or_create(env.results / 'no-git' / 'happo' / 'manifest.json').inputs('git')
        assert recorded['dc_rl_repo'] == {'sha': None, 'dirty': None, 'note': 'git is not installed'}
        # The real git runner is read only, and times out rather than hanging.
        calls = []

        class Done:
            returncode, stdout = 0, 'abc\n'

        def run(command, **kwargs):
            calls.append((command, kwargs))
            return Done()

        with _patched(preflight.subprocess, 'run', run):
            assert preflight._run_git(['status', '--porcelain'], ROOT) == (0, 'abc')
        command, kwargs = calls[0]
        assert command[:3] == ['git', '--no-optional-locks', '-C'] and command[-2:] == ['status', '--porcelain']
        assert kwargs['timeout'] == preflight.GIT_TIMEOUT_S and kwargs['check'] is False


def test_preflight_never_runs_in_a_dry_run_and_never_opens_a_trace():
    with _env() as env:
        ran = []
        with _patched(preflight, 'run_preflight', lambda ctx, **seams: ran.append(ctx)):
            with _watch_opens() as opened:
                _expect_code(env, 0, '--dry-run')
                _expect_code(env, 0, '--dry-run', '--smoke', '--algo', 'happo,mappo')
        assert ran == []
        assert not _opened_under(opened, env.workload), 'a dry run opened a trace'
        # Status opens no trace either, and no stage's done() is ever called.
    with _final_run(identical=False) as (rig, run_root):
        bomb = AssertionError('status called a stage done()')

        def boom(self, ctx):
            raise bomb

        with contextlib.ExitStack() as stack:
            for cls in (stages.BaselinesStage, stages.PriorStage, stages.PairStage, stages.JointStage,
                        final.FinalStage, report.ReportStage):
                stack.enter_context(_patched(cls, 'done', boom))
            with _watch_opens() as opened:
                code, out = _status(run_root)
        assert code == 0, out
        assert not [name for name in opened if os.path.abspath(name).startswith(str(rig.workload_dir))], opened


# --- Added: the report step, usage errors, roots and compare ----------------------------------------

def test_usage_errors_exit_2_and_create_nothing():
    with _env() as env:
        cases = [
            (['--algo', ''], 'happo'),
            (['--algo', 'happo,,mappo'], 'happo'),
            (['--run-id', 'a/b'], 'run id'),
            (['--run-id', '..'], 'run id'),
            (['--workers', '0'], '--workers'),
            (['--priors-from', str(env.tmp), '--algo', 'happo,mappo'], '--priors-from'),
            (['--priors-from', str(env.tmp / 'nowhere')], '--priors-from'),
            (['--wandb-mode', 'sometimes'], 'sometimes'),
        ]
        for extra, needle in cases:
            out = _expect_code(env, 2, *extra, '--smoke')
            assert needle in out, (extra, out)
        assert not env.results.exists()
        out = _expect_code(env, 2, config=False)
        assert '--config' in out
        out = _expect_code(env, 2, '--config', str(env.tmp / 'no-such.yaml'), config=False)
        assert 'no-such.yaml' in out
        env.config_path.write_text('schema_version: 1\n', encoding='utf-8')
        out = _expect_code(env, 2, '--dry-run')
        assert 'config' in out
        assert not env.results.exists()


def test_results_roots():
    assert train_pipeline.results_root_for(CFG, False) == ROOT / 'results' / 'pipeline'
    assert train_pipeline.results_root_for(CFG, True) == ROOT / 'results' / 'pipeline-smoke'
    assert train_pipeline.run_id_for('ab' * 32, NOW) == '20261210-093015-abababab'
    with _env() as env:
        spy = _Spy(run=False)
        with _patched(train_pipeline, 'run_stages', spy):
            _expect_code(env, 0, '--smoke', '--wandb-mode', 'disabled')
        assert spy.calls[0]['run_root'].parent == env.results


def test_flags_reach_the_context():
    with _env() as env:
        other = env.tmp / 'other-run' / 'happo'
        other.mkdir(parents=True)
        (other / 'manifest.json').write_text('{}', encoding='utf-8')
        spy = _Spy(run=False)
        with _patched(train_pipeline, 'run_stages', spy):
            _expect_code(env, 0, '--run-id', 'flags', '--smoke', '--wandb-mode', 'disabled', '--workers', '3',
                         '--priors-from', str(other), '--continue-on-unready-prior', '--from-stage', 'baselines',
                         '--until-stage', 'joint')
            _expect_code(env, 0, '--run-id', 'defaults', '--smoke', '--wandb-mode', 'disabled')
        flagged, plain = spy.calls
        assert flagged['workers'] == 3 and flagged['priors_from'] == other and flagged['continue'] is True
        assert (flagged['from'], flagged['until']) == ('baselines', 'joint')
        assert plain['workers'] == CFG.workers and plain['priors_from'] is None and plain['continue'] is True  # smoke implies the flag
        assert (plain['from'], plain['until']) == (None, None)


def test_interrupt_exits_130_and_releases_the_lock():
    with _env() as env:
        def interrupted(ctx, stage_list, *, from_stage, until_stage):
            raise KeyboardInterrupt

        with _patched(train_pipeline, 'run_stages', interrupted):
            out = _expect_code(env, 130, '--run-id', 'ctrl-c', '--smoke', '--wandb-mode', 'disabled')
        command = _command(env, 'ctrl-c', '--smoke', '--wandb-mode', 'disabled')
        assert f'interrupted: the seeds were stopped. Resume with: {command}\n' in out, out
        assert not (env.results / 'ctrl-c' / 'run.lock').exists(), 'an interrupt left the lock behind'


def test_full_run_through_main_then_status_and_compare():
    with _end_to_end() as (rig, env, run_root):
        ctx = rig.ctx
        out = _expect_code(env, 0, *_E2E_ARGS, trainer=ctx.trainer, scorer=rig.scorer)
        assert (run_root / 'happo' / 'report.md').is_file()
        assert (run_root / 'run.json').is_file() and not (run_root / 'run.lock').exists()
        # Stages ran in the order of the stage list, once each.
        banners = re.findall(r'════ (\S+) · happo · (\w+)', out)
        first = [stage for stage, _ in banners]
        order = [name.replace('/', '-') for name in dict.fromkeys(first)]
        assert order == ['run', *ALL_STAGES], order
        assert ALL_STAGES[0] == 'preflight' and ALL_STAGES[-1] == 'report'
        manifest = Manifest.load_or_create(run_root / 'happo' / 'manifest.json')
        assert manifest.verify_all(run_root) == []
        assert manifest.inputs('started') == {'time': '2026-12-10T09:30:15'}
        # Only algorithm folders and shared sit under the run: compare reads every other folder as an algorithm.
        assert sorted(path.name for path in run_root.iterdir() if path.is_dir()) == ['happo', 'shared']

        # A second pass finds every stage done and trains and scores nothing.
        calls = len(rig.scorer_calls)
        out = _expect_code(env, 0, *_E2E_ARGS, trainer=('unused',), scorer=rig.scorer)
        assert len(rig.scorer_calls) == calls and out.count('done, skipped') == len(ALL_STAGES) - 1, out

        code, text = _status(run_root)
        assert code == 0 and 'goes forward' in text and 'Traceback' not in text
        compared = io.StringIO()
        code = train_pipeline.main(['compare', '--run-id', run_root.name, '--results-root', str(env.results)],
                                   stream=compared)
        assert code == 0 and '# Cross-algorithm comparison' in compared.getvalue() and 'happo' in compared.getvalue()
        refused = io.StringIO()
        assert train_pipeline.main(['compare', '--run-id', 'no-such-run', '--results-root', str(env.results)],
                                   stream=refused) == 1
        assert 'stopped:' in refused.getvalue() and 'Traceback' not in refused.getvalue()


# --- Fix round 1: resume by default, frozen git and priors, the guard on algorithms, exits -----------

_PREFLIGHT_ONLY = ('--smoke', '--wandb-mode', 'disabled', '--until-stage', 'preflight')
_LATER = datetime(2026, 12, 11, 8, 0, 0)
_LATEST = datetime(2026, 12, 12, 8, 0, 0)


def _run_names(env):
    return sorted(path.name for path in env.results.iterdir() if path.is_dir())


def test_bare_command_resumes_the_unfinished_run():
    with _env() as env:
        _expect_code(env, 0, *_PREFLIGHT_ONLY)
        first = _only_run(env)
        before = _snapshot(first, skip_logs=True)
        out = _expect_code(env, 0, *_PREFLIGHT_ONLY, now=lambda: _LATER)
        assert _run_names(env) == [first.name], 'the bare command started a second run'
        created = _run_json(first)['created']
        assert (f'resuming run {first.name} started {created}; pass --new-run to start a fresh run instead'
                in out), out
        command = _command(env, first.name, '--smoke', '--wandb-mode', 'disabled')
        assert f'resume command: {command}\n' in out, out
        assert _snapshot(first, skip_logs=True) == before, 'a resume with nothing new rewrote something'
        # The dry run names the run it would resume and writes nothing.
        everything = _snapshot(env.tmp)
        out = _expect_code(env, 0, '--dry-run', '--smoke', '--wandb-mode', 'disabled', now=lambda: _LATER)
        assert f'would resume run {first.name} started {created}' in out, out
        assert f'resume command: {command}\n' in out
        assert _snapshot(env.tmp) == everything
        # A second default launch while the run is held is stopped by the lock, and told how to start another.
        with RunLock.acquire(first, break_stale=False):
            held = _snapshot(first)
            code, out = _run(env, *_PREFLIGHT_ONLY, now=lambda: _LATER)
            assert code == 1 and f'pid {os.getpid()}' in out and socket.gethostname() in out, out
            assert f'This command resumes the newest unfinished run, {first.name}. Pass --new-run' in out, out
            assert _snapshot(first) == held and _run_names(env) == [first.name], 'a refused launch wrote something'
        # A dry run of the continuous adapter names it in the command too.
        out = _expect_code(env, 0, '--dry-run', '--algo', 'haddpg', '--allow-continuous-adapter', '--smoke',
                           '--wandb-mode', 'disabled', now=lambda: _LATER)
        command = _command(env, first.name, '--algo', 'haddpg', '--smoke', '--wandb-mode', 'disabled',
                           '--allow-continuous-adapter')
        assert f'resume command: {command}\n' in out, out
        # An explicit run id resumes too, and says so without the hint about a fresh run.
        out = _expect_code(env, 0, '--run-id', first.name, *_PREFLIGHT_ONLY, now=lambda: _LATER)
        assert f'resuming run {first.name} started {created}\n' in out and '--new-run' not in out, out


def test_a_finished_run_is_not_resumed():
    with _env() as env:
        _expect_code(env, 0, *_PREFLIGHT_ONLY)
        first = _only_run(env)
        (first / 'happo' / 'report.md').write_text('# finished\n', encoding='utf-8')
        out = _expect_code(env, 0, *_PREFLIGHT_ONLY, now=lambda: _LATER)
        assert len(_run_names(env)) == 2 and first.name in _run_names(env) and 'resuming' not in out, out
    with _env() as env:
        # One requested algorithm without a report keeps the run unfinished.
        _expect_code(env, 0, *_PREFLIGHT_ONLY)
        first = _only_run(env)
        (first / 'happo' / 'report.md').write_text('# finished\n', encoding='utf-8')
        out = _expect_code(env, 0, '--algo', 'happo,mappo', *_PREFLIGHT_ONLY, now=lambda: _LATER)
        assert _run_names(env) == [first.name] and f'resuming run {first.name}' in out, out
        assert (first / 'mappo' / 'manifest.json').is_file()


def test_new_run_flag_starts_a_fresh_run():
    with _env() as env:
        _expect_code(env, 0, *_PREFLIGHT_ONLY)
        first = _only_run(env)
        out = _expect_code(env, 0, '--new-run', *_PREFLIGHT_ONLY, now=lambda: _LATER)
        second = train_pipeline.run_id_for(_sha(env.config_path.read_bytes()), _LATER)
        assert _run_names(env) == sorted([first.name, second]) and 'resuming' not in out, out
        # The newest unfinished run is the one a bare command resumes next.
        out = _expect_code(env, 0, *_PREFLIGHT_ONLY, now=lambda: _LATEST)
        assert _run_names(env) == sorted([first.name, second]) and f'resuming run {second} started' in out, out
        # A fresh run cannot take an id that is already in use: it is refused, and nothing changes.
        before = _snapshot(env.results)
        out = _expect_code(env, 1, '--new-run', *_PREFLIGHT_ONLY, now=lambda: _LATER)
        assert f'run id {second} is already in use' in out and _snapshot(env.results) == before, out


def test_new_run_conflicts_with_run_id():
    with _env() as env:
        out = _expect_code(env, 2, '--new-run', '--run-id', 'named', *_PREFLIGHT_ONLY)
        assert '--new-run' in out and '--run-id' in out
        assert not env.results.exists()


def test_a_run_of_another_config_or_kind_is_never_resumed():
    with _env() as env:
        _expect_code(env, 0, *_PREFLIGHT_ONLY)
        first = _only_run(env)
        before = _snapshot(first)
        original = env.config_path.read_text(encoding='utf-8')
        env.write_config(seeds=[1, 2, 4])                                  # another config, so another SHA-256
        out = _expect_code(env, 0, *_PREFLIGHT_ONLY, now=lambda: _LATER)
        assert len(_run_names(env)) == 2 and 'resuming' not in out, out
        assert _snapshot(first) == before, 'a run of another config was touched'
        # The same config, as a real run: a smoke run is not resumed by it.
        env.config_path.write_text(original, encoding='utf-8')
        out = _expect_code(env, 0, '--wandb-mode', 'disabled', '--until-stage', 'preflight', now=lambda: _LATEST)
        assert len(_run_names(env)) == 3 and 'resuming' not in out, out
        assert _snapshot(first) == before


def test_git_timeout_is_recorded_and_never_stops_a_run():
    with _env() as env:
        def slow_git(args_, cwd):
            raise subprocess.TimeoutExpired('git', preflight.GIT_TIMEOUT_S)

        args = ('--run-id', 'slow-git', *_PREFLIGHT_ONLY)
        out = _expect_code(env, 0, *args, git=slow_git)
        note = f'git took more than {preflight.GIT_TIMEOUT_S} seconds'
        assert f'git SHAs were not recorded for thesis_repo ({note}), dc_rl_repo ({note})' in out, out
        run_root = env.results / 'slow-git'
        manifest_path = run_root / 'happo' / 'manifest.json'
        recorded = Manifest.load_or_create(manifest_path).inputs('git')
        assert recorded == {name: {'sha': None, 'dirty': None, 'note': note} for name in ('thesis_repo', 'dc_rl_repo')}
        frozen = manifest_path.read_bytes()
        # A later invocation with a working git warns about the difference, and keeps the timeout note.
        out = _expect_code(env, 0, *args, now=lambda: _LATER)
        assert f'warning: dc_rl_repo sha was none when the run started and is {"a" * 40} today.' in out, out
        assert f'warning: thesis_repo note was {note} when the run started and is none today.' in out
        assert manifest_path.read_bytes() == frozen, 'the frozen git entries were rewritten'


def test_priors_from_is_frozen_for_the_run():
    with _env() as env:
        other, another = env.tmp / 'run-a' / 'happo', env.tmp / 'run-b' / 'happo'
        for folder in (other, another):
            folder.mkdir(parents=True)
            (folder / 'manifest.json').write_text('{}', encoding='utf-8')
        with_priors = ('--run-id', 'with-priors', '--priors-from', str(other), *_PREFLIGHT_ONLY)
        _expect_code(env, 0, *with_priors)
        manifest_path = env.results / 'with-priors' / 'happo' / 'manifest.json'
        assert Manifest.load_or_create(manifest_path).inputs('priors_from') == {'path': str(other)}
        frozen = manifest_path.read_bytes()
        _expect_code(env, 0, *with_priors, now=lambda: _LATER)                  # the same value resumes
        # A resume without it would retrain the priors, so it is refused and the original value is printed.
        out = _expect_code(env, 1, '--run-id', 'with-priors', *_PREFLIGHT_ONLY, now=lambda: _LATER)
        assert 'input priors_from differs' in out and f'started with --priors-from {other}' in out, out
        assert 'this invocation has no --priors-from' in out and '--new-run' in out
        # So is another folder, and the bare command refuses it the same way.
        out = _expect_code(env, 1, '--run-id', 'with-priors', '--priors-from', str(another), *_PREFLIGHT_ONLY)
        assert f'started with --priors-from {other}' in out and f'has --priors-from {another}' in out, out
        out = _expect_code(env, 1, *_PREFLIGHT_ONLY, now=lambda: _LATEST)
        assert 'input priors_from differs' in out and 'resuming run with-priors' in out, out
        assert manifest_path.read_bytes() == frozen, 'a refused resume rewrote the manifest'
        # The bare command with the same priors resumes the run, and its resume command repeats every flag that
        # matters, in the CLI's fixed order.
        out = _expect_code(env, 0, *_PREFLIGHT_ONLY, '--priors-from', str(other), '--workers', '2',
                           '--continue-on-unready-prior', now=lambda: _LATEST)
        command = _command(env, 'with-priors', '--smoke', '--priors-from', str(other), '--wandb-mode', 'disabled',
                           '--workers', '2', '--continue-on-unready-prior')
        assert f'resume command: {command}\n' in out, out
        # A run that started without priors refuses a resume that adds them.
        _expect_code(env, 0, '--run-id', 'no-priors', *_PREFLIGHT_ONLY)
        recorded = Manifest.load_or_create(env.results / 'no-priors' / 'happo' / 'manifest.json')
        assert recorded.inputs('priors_from') == {'path': None}
        out = _expect_code(env, 1, '--run-id', 'no-priors', '--priors-from', str(other), *_PREFLIGHT_ONLY)
        assert 'started with no --priors-from' in out and f'has --priors-from {other}' in out, out


def test_system_exit_is_not_swallowed_and_help_exits_zero():
    with _env() as env:
        def exits(*args, **kwargs):
            raise SystemExit('a canned exit')

        with _patched(train_pipeline, '_dry_run', exits):
            assert_raises(SystemExit, _run, env, '--dry-run')
        for argv in (['--help'], ['status', '--help'], ['compare', '--help']):
            shown = io.StringIO()
            with contextlib.redirect_stdout(shown):
                code = train_pipeline.main(argv, stream=io.StringIO())
            assert code == 0 and 'usage:' in shown.getvalue(), (argv, shown.getvalue())
        assert 'status --run-dir DIR' in _help_text()


def _help_text():
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        train_pipeline.main(['--help'], stream=io.StringIO())
    return shown.getvalue()


def test_interrupt_outside_the_locked_section_exits_130():
    with _env() as env:
        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt

        for name in ('_dry_run', '_load_config'):
            with _patched(train_pipeline, name, interrupted):
                out = _expect_code(env, 130, '--dry-run')
            assert out.strip().splitlines() == ['interrupted: nothing was started, so there is nothing to resume'], out
        assert not env.results.exists()
        shown = io.StringIO()
        with _patched(train_pipeline, '_status', interrupted):
            try:
                code = train_pipeline.main(['status', '--run-dir', str(env.tmp)], stream=shown)
            except KeyboardInterrupt:
                raise AssertionError('a KeyboardInterrupt escaped main()') from None
        assert code == 130 and 'Traceback' not in shown.getvalue()


# --- Fixtures ----------------------------------------------------------------------------------

_E2E_ARGS = ('--run-id', 'e2e', '--wandb-mode', 'disabled', '--workers', '2')


@contextlib.contextmanager
def _end_to_end():
    """Task 14's canned rig over a real (not smoke) run, and a config that parses to the shipped budgets."""
    with contextlib.ExitStack() as stack:
        ws = stack.enter_context(_workspace())
        rig = stack.enter_context(_FinalRig(ws, algo='happo', smoke=False))
        stack.enter_context(_watch_opens())
        stack.enter_context(_patched(stages, 'source_digests', lambda root, cfg: dict(FAST_DIGESTS)))
        (rig.workload_dir / CFG.traces.train).write_bytes(b'a stand-in for the training trace\n')
        env = stack.enter_context(_Env(workload_dir=rig.workload_dir, results_root=ws.base))
        _plan_chain(rig)
        yield rig, env, ws.base / 'e2e'


@contextlib.contextmanager
def _final_run(*, identical):
    """A run directory with canned prior and pair records, a ``run.json`` and one algorithm folder."""
    with _workspace() as ws:
        with _FinalRig(ws, algo='happo', smoke=False) as rig, _watch_opens():
            rig.chain(identical=identical)
            if (ws.run_root / 'run.json').exists():
                (ws.run_root / 'run.json').unlink()                  # the rig's own, which the command never wrote
            (rig.workload_dir / CFG.traces.train).write_bytes(b'a stand-in for the training trace\n')
            train_pipeline.write_run_json(
                ws.run_root, run_id=ws.run_root.name, cfg=CFG, config_text=THESIS_TEXT, config_sha256=THESIS_SHA,
                smoke=False, workload_dir=rig.workload_dir, now=lambda: NOW)
            yield rig, ws.run_root


# --- Edges the first tests left open (Task 18 mutation checks) ------------------------------

def test_preflight_compares_the_config_with_the_one_run_json_froze():
    # The command line already refuses a run id of another config, so this second line of defence is
    # reached only from preflight itself: a config in hand that is not the one run.json froze.
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory() as tmp:
        run_root = Path(tmp)
        path = run_root / 'run.json'

        def freeze(text, sha):
            path.write_text(json.dumps({'config_text': text, 'config_sha256': sha}), encoding='utf-8')

        ctx = SimpleNamespace(run_root=run_root, cfg=CFG)
        freeze(THESIS_TEXT, THESIS_SHA)
        assert preflight._frozen_config(ctx) == {'config_sha256': stages._config_sha256(CFG),
                                                 'config_file_sha256': THESIS_SHA}

        other = dataclasses.replace(CFG, workers=CFG.workers + 1)
        error = assert_raises(PipelineStop, preflight._frozen_config, SimpleNamespace(run_root=run_root, cfg=other))
        assert 'parsed SHA-256' in str(error)
        assert stages._config_sha256(other) in str(error) and stages._config_sha256(CFG) in str(error), str(error)

        freeze(THESIS_TEXT + '# edited after it was frozen\n', THESIS_SHA)
        error = assert_raises(PipelineStop, preflight._frozen_config, ctx)
        assert 'does not hold a config text that matches its own SHA-256' in str(error)

        broken = 'seeds: [1\n'
        freeze(broken, hashlib.sha256(broken.encode('utf-8')).hexdigest())
        error = assert_raises(PipelineStop, preflight._frozen_config, ctx)
        assert 'cannot be read' in str(error)


# --- The cooling exploration run's entropy_schedules scope (spec 2026-12-15-cooling-entropy-exploration) ----------

_SCHEDULED = dict(entropy_schedules={'cooling': {'start': 0.1, 'end': 0.001}},
                  prior_order=['cooling', 'workload', 'battery'])
_SMOKE = ('--smoke', '--wandb-mode', 'disabled')


def _refused_by_the_scope(env, *argv, config=True):
    everything = _snapshot(env.tmp)
    code, out = _run(env, *argv, config=config)
    assert code == 2 and 'Traceback' not in out, out
    assert 'usage error: entropy_schedules limits this config to preflight, baselines, prior-cooling, so ' in out, out
    assert 'Pass --until-stage prior-cooling' in out, out
    assert _snapshot(env.tmp) == everything, 'a refused command wrote something'


def test_entropy_schedules_refuse_every_stage_outside_their_scope_on_every_path():
    with _env(**_SCHEDULED) as env:
        _refused_by_the_scope(env, *_SMOKE, '--new-run')                                 # new run, no --until-stage
        _refused_by_the_scope(env, *_SMOKE, '--new-run', '--dry-run')                    # its dry run
        _refused_by_the_scope(env, *_SMOKE, '--new-run', '--until-stage', 'prior-workload')
        for stage in ('prior-workload', 'pair-cooling-battery', 'joint', 'final'):
            _refused_by_the_scope(env, *_SMOKE, '--new-run', '--from-stage', stage)      # --from-stage
        assert not env.results.exists()
        _expect_code(env, 0, *_PREFLIGHT_ONLY)                                          # an unfinished run
        run = _only_run(env)
        _refused_by_the_scope(env, *_SMOKE)                                             # the bare resume
        _refused_by_the_scope(env, *_SMOKE, '--run-id', run.name)                       # --run-id
        _refused_by_the_scope(env, *_SMOKE, '--run-id', run.name, '--from-stage', 'prior-battery')
        printed = shlex.split(_command(env, run.name, *_SMOKE))                         # the printed resume line
        assert printed[:2] == ['python', 'train_pipeline.py'] and '--until-stage' not in printed
        _refused_by_the_scope(env, *printed[2:], config=False)
        _expect_code(env, 0, *_SMOKE, '--until-stage', 'prior-cooling', '--dry-run')    # the scope itself runs
        _expect_code(env, 0, *_SMOKE, '--from-stage', 'baselines', '--until-stage', 'prior-cooling', '--dry-run')


def test_a_scheduled_real_run_never_opens_the_heldout_trace_and_records_no_sha():
    # The scope never reaches the final stage, the one reader of the held-out SHA-256, so a real run with
    # entropy_schedules records it as a smoke run does: the file name, sha256 null, the file never opened.
    with _env(**_SCHEDULED) as env:
        heldout = env.workload / CFG.traces.heldout
        with _watch_opens() as opened:
            _expect_code(env, 0, '--wandb-mode', 'disabled', '--until-stage', 'preflight')
        opened = [os.path.abspath(name) for name in opened]
        assert os.path.abspath(heldout) not in opened, opened
        assert os.path.abspath(REAL_HELD_OUT) not in opened
        run_root = _only_run(env)
        run = _run_json(run_root)
        assert run['smoke'] is False
        assert run['trace_sha256']['heldout'] == {'file': CFG.traces.heldout, 'sha256': None}
        code, out = _status(run_root)
        assert code == 0 and 'Traceback' not in out, out
        assert 'held-out trace SHA-256 not recorded, this config never reaches the final stage' in out, out


_EXPLORE =str(ROOT / 'harl/configs/pipeline/thesis-cooling-explore.yaml')
_EXPLORE_ARGS = ('--config', _EXPLORE, '--algo', 'happo', '--new-run', '--continue-on-unready-prior', '--dry-run')


def _plan_rows_that_run(out):
    """The stages the dry run's stage plan table marks ``yes`` in its ``runs`` column (``train_pipeline._stage_rows``:
    stage, runs, trains, budget)."""
    lines = out.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith('════ stage plan'))
    rows = []
    for line in lines[start + 1:]:
        if line.startswith('════'):
            break
        cells = line.split()
        if len(cells) >= 2 and cells[0] != 'stage' and cells[1] == 'yes':
            rows.append(cells[0])
    return rows


def test_dry_run_of_the_cooling_exploration_runs_preflight_baselines_and_prior_cooling_only():
    with _env() as env:
        before = _snapshot(env.tmp)
        code, out = _run(env, *_EXPLORE_ARGS, '--until-stage', 'prior-cooling', config=False)
        assert code == 0 and 'Traceback' not in out, out
        assert _plan_rows_that_run(out) == ['preflight', 'baselines', 'prior-cooling']
        assert out.count('"entropy_schedules": {') == 3              # prior-cooling seeds 1 to 3
        assert out.count('"setpoint_step": "fixed"') == 3
        assert '════ prior-cooling · happo · seed 3 config' in out
        assert '════ prior-workload · happo' not in out
        assert _snapshot(env.tmp) == before and not env.results.exists()


def test_the_exploration_config_refuses_every_stage_after_prior_cooling():
    with _env() as env:
        for extra in ((), ('--until-stage', 'prior-workload'), ('--from-stage', 'joint'), ('--until-stage', 'final')):
            everything = _snapshot(env.tmp)
            code, out = _run(env, *_EXPLORE_ARGS, *extra, config=False)
            assert code == 2 and 'Pass --until-stage prior-cooling' in out, (extra, out)
            assert _snapshot(env.tmp) == everything, extra


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
