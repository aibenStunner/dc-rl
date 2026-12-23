"""Preflight for the thesis pipeline: what every invocation checks before it trains or scores anything.

``run_preflight(ctx)`` stops with ``PipelineStop`` naming the first thing that is wrong, and prints one
check line for each thing that is right. It runs at the start of every real invocation, whatever
``--from-stage`` says, because it is the only place that compares today's machine and sources with what
the manifest froze. ``--dry-run`` never runs it. The checks, in order:

1. torch imports and gymnasium is the pinned 0.29.1. The stop names the package that is missing or the
   version found.
2. The environment yaml the config names (``cfg.env_config``) exists, every data file it names exists, and so
   does the training trace. The list comes from ``pipeline.config._named_data_files(ROOT, cfg)``, the same list
   ``source_digests`` hashes, so there is no second one. The held-out trace is never in it, and a yaml that
   names it stops here.
3. The held-out trace exists. ``os.path.exists`` only: nothing opens, reads or hashes it, and no message
   names the file.
4. In ``online`` mode a W&B login is on this machine (``tracking.wandb_logged_in``), or the stop says
   ``run `wandb login` on the lab``. Nothing here reads ``~/.netrc`` or any environment value.
5. Threads and workers. The largest ``n_rollout_threads`` of any stage this run could train, which is the
   smoke one in a smoke run, must not exceed ``os.cpu_count()``: that is the threads of ONE seed, because
   the design runs three seeds in parallel on a machine whose CPUs the one seed already fills. ``ctx.workers``,
   which is ``--workers`` or ``cfg.workers``, the cap on concurrent gate and scoring processes, must not
   exceed it either. An unknown CPU count skips both checks and says so.
6. Every ``cfg.locked_records`` entry that is on this machine has the SHA-256 the config pins. A file that is
   not there is skipped and reported. The report step checks them again, because they must not change
   while a run is in progress (``check_locked_records`` is the one function both call).
7. ``run.json`` still holds the config this run is judged by, then the manifest's inputs: the pipeline
   repo's (the thesis repo that holds dc-rl) and the dc-rl repo's git SHA and dirty flag, the source
   digests, the config's SHA-256s, the package versions, ``priors_from`` and the start time. A name the
   manifest does not hold yet is written. A name it holds is never rewritten. A difference in the source
   digests, the config, the package versions or ``priors_from`` raises ``InputMismatch`` naming it, in the
   wording the stages use. ``priors_from`` is ``{'path': <absolute path or None>}``: a resume that would
   retrain the priors, or take other ones, is refused with the original value printed. The start time is
   only ever set by the first invocation.

Git is provenance, not a gate. The first invocation records both repos' SHA, dirty flag and note, and later
invocations never rewrite them. A difference prints one ``warning:`` line naming both values, which the
console also writes to ``pipeline.log``, and the run continues, because a multi-day run sees commits, a repo
that flips between clean and dirty, and a slow ``git status`` under many rollout threads. Source digests,
the config SHA-256 and the package versions stay the gates.

Two read-only commands per repo run through ``subprocess`` with a timeout, ``git rev-parse HEAD`` and
``git status --porcelain``, with ``--no-optional-locks`` so ``status`` never refreshes the index. A
missing git, a directory that is not a repository and a timeout do not stop the run. They record
``{'sha': None, 'dirty': None, 'note': <why>}`` and print one line, because a lab checkout may have no
``.git``.

Seams a test may replace on this module: ``_import_module``, ``_package_version``, ``_run_git`` and
``LOCKED_RECORD_ROOT``, the folder the config's locked record paths are relative to (``ROOT``).
``run_preflight`` also takes ``netrc_path``, ``workload_dir``, ``now``, ``git`` and ``cpu_count`` as keywords.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import yaml

from pipeline import final, stages
from pipeline import config as pipeline_config
from pipeline.config import ROOT, PipelineConfig, parse_pipeline_config
from pipeline.records import sha256_file
from pipeline.stages import InputMismatch, PipelineContext, PipelineStop
from pipeline.tracking import wandb_logged_in

STAGE = 'preflight'
REQUIRED_GYMNASIUM = '0.29.1'           # requirements.txt pins it, and the simulator is written against it
WANDB_LOGIN_TEXT = 'run `wandb login` on the lab'
GIT_TIMEOUT_S = 30
PACKAGES = ('torch', 'gymnasium', 'numpy', 'pettingzoo', 'wandb')
_NO_CPU_COUNT = 'the CPU count is unknown, so the thread and worker checks were skipped'
LOCKED_RECORD_ROOT = ROOT               # the config's locked record paths are relative to this folder

_import_module = importlib.import_module


def _package_version(name: str) -> str | None:
    """The installed version of ``name`` from the package metadata alone, so nothing is imported."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _run_git(args: list[str], cwd: Path) -> tuple[int, str]:
    """``(exit code, stdout)`` of a read-only ``git`` command in ``cwd``. Raises ``OSError`` or ``TimeoutExpired``."""
    done = subprocess.run(['git', '--no-optional-locks', '-C', str(cwd), *args], capture_output=True, text=True,
                          timeout=GIT_TIMEOUT_S, check=False)
    return done.returncode, done.stdout.strip()


# --- Locked records -----------------------------------------------------------------------------

def check_locked_records(cfg: PipelineConfig, root: Path, *, stage: str) -> tuple[list[str], list[str]]:
    """``(present, absent)`` paths of ``cfg.locked_records``, after checking each present file's SHA-256.

    A present file whose SHA-256 is not the one the config pins raises ``PipelineStop`` naming it, as does one
    that cannot be read. A file that is not there is returned in ``absent`` and never stops anything.
    """
    present, absent = [], []
    for rel, expected in cfg.locked_records.items():
        path = Path(root) / rel
        if not os.path.lexists(path):
            absent.append(rel)
            continue
        try:
            actual = sha256_file(path)
        except OSError as error:
            raise PipelineStop(stage, f'locked record {rel} cannot be read: {type(error).__name__}') from error
        if actual != expected:
            raise PipelineStop(stage, f'locked record {rel} has SHA-256 {actual}, and the config pins {expected}. '
                                      'A locked record never changes')
        present.append(rel)
    return present, absent


def _check_locked(ctx: PipelineContext) -> None:
    present, absent = check_locked_records(ctx.cfg, LOCKED_RECORD_ROOT, stage=STAGE)
    ctx.console.check(True, f'{len(present)} locked records match their SHA-256')
    if absent:
        ctx.console.info(f'{len(absent)} locked records are not on this machine and were skipped: '
                         + ', '.join(absent))


# --- The checks ---------------------------------------------------------------------------------

def _stop(reason: str) -> PipelineStop:
    return PipelineStop(STAGE, reason)


def _missing_text(labels: list[str]) -> str:
    count = len(labels)
    return f'{count} data file{" is" if count == 1 else "s are"} missing: ' + ', '.join(labels)


def training_trace_missing(workload_dir: Path) -> PipelineStop:
    """The stop for a missing training trace. The command line raises it too, when a new run hashes the trace."""
    return _stop(_missing_text([_training_label(workload_dir)]))


def heldout_trace_missing(workload_dir: Path) -> PipelineStop:
    """The stop for a missing held-out trace. It names the folder, never the file."""
    return _stop(f'the held-out trace is missing from {workload_dir}')


def _training_label(workload_dir: Path) -> str:
    return f'the training trace in {workload_dir}'


def _check_packages(ctx: PipelineContext) -> None:
    try:
        _import_module('torch')
    except ImportError as error:
        raise _stop(f'torch cannot be imported: {error}') from error
    try:
        gymnasium = _import_module('gymnasium')
    except ImportError as error:
        raise _stop(f'gymnasium cannot be imported: {error}') from error
    found = getattr(gymnasium, '__version__', None)
    if found != REQUIRED_GYMNASIUM:
        raise _stop(f'gymnasium is {found}, and the simulator needs {REQUIRED_GYMNASIUM}')
    ctx.console.check(True, f'torch imports and gymnasium is {REQUIRED_GYMNASIUM}')


def _check_data_files(ctx: PipelineContext, workload_dir: Path) -> None:
    cfg = ctx.cfg
    if not os.path.exists(ROOT / cfg.env_config):
        raise _stop(_missing_text([cfg.env_config]))
    wanted = [(cfg.env_config, ROOT / cfg.env_config)]
    try:
        names = pipeline_config._named_data_files(ROOT, cfg)
    except PipelineStop as stop:
        raise _stop(stop.reason) from None
    wanted += [(name, ROOT / name) for name in names]
    wanted.append((_training_label(workload_dir), workload_dir / cfg.traces.train))
    missing = [label for label, path in wanted if not os.path.exists(path)]
    if missing:
        raise _stop(_missing_text(missing))
    ctx.console.check(True, f'{len(wanted)} data files exist')


def _check_heldout_exists(ctx: PipelineContext, workload_dir: Path) -> None:
    if not os.path.exists(workload_dir / ctx.cfg.traces.heldout):      # exists only: never opened, never named
        raise heldout_trace_missing(workload_dir)
    ctx.console.check(True, 'the held-out trace exists, and preflight never opens it')


def _check_login(ctx: PipelineContext, netrc_path: Path | None) -> None:
    if ctx.tracker.mode != 'online':
        ctx.console.check(True, f'W&B mode is {ctx.tracker.mode}, so no login is needed')
        return
    if not wandb_logged_in(netrc_path=netrc_path):
        raise _stop(WANDB_LOGIN_TEXT)
    ctx.console.check(True, 'a W&B login is on this machine')


def _largest_rollout_threads(cfg: PipelineConfig, smoke: bool) -> int:
    if smoke:
        return cfg.smoke.n_rollout_threads
    return max(cfg.budget.prior.n_rollout_threads, cfg.budget.pair.n_rollout_threads,
               cfg.budget.joint.n_rollout_threads)


def _check_threads(ctx: PipelineContext, cpu_count: Callable[[], int | None] | None) -> None:
    cpus = (cpu_count or os.cpu_count)()
    if cpus is None:
        ctx.console.info(_NO_CPU_COUNT)
        return
    threads = _largest_rollout_threads(ctx.cfg, ctx.smoke)
    if threads > cpus:
        raise _stop(f'each seed runs {threads} rollout threads, and this machine has {cpus} CPUs. '
                    'Run on the lab, or lower the budget in the config')
    if ctx.workers > cpus:
        raise _stop(f'workers is {ctx.workers}, and this machine has {cpus} CPUs. '
                    f'Pass --workers N with N at most {cpus}')
    ctx.console.check(True, f'{threads} rollout threads per seed and {ctx.workers} workers fit {cpus} CPUs')


# --- Run.json and the manifest's frozen inputs ----------------------------------------------------

def read_run_json(run_root: Path) -> dict:
    """``run.json`` of a run directory as a plain dict. ``PipelineStop`` when it is missing or unreadable."""
    path = Path(run_root) / 'run.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise PipelineStop('run', f'{path} cannot be read: {error}') from error
    if not isinstance(data, dict):
        raise PipelineStop('run', f'{path} is not a run record')
    return data


def _frozen_config(ctx: PipelineContext) -> dict:
    """The config's two SHA-256s, after checking ``run.json`` still holds the config this run uses.

    ``config_file_sha256`` is the SHA-256 of the yaml text ``run.json`` froze. ``config_sha256`` is the
    SHA-256 of the parsed config, which every stage record carries as its ``inputs.config_sha256``.
    """
    run = read_run_json(ctx.run_root)
    text, recorded = run.get('config_text'), run.get('config_sha256')
    if not isinstance(text, str) or hashlib.sha256(text.encode('utf-8')).hexdigest() != recorded:
        raise _stop('run.json does not hold a config text that matches its own SHA-256')
    try:
        frozen = stages._config_sha256(parse_pipeline_config(yaml.safe_load(text)))
    except (ValueError, yaml.YAMLError) as error:
        raise _stop(f'the config frozen in run.json cannot be read: {error}') from error
    today = stages._config_sha256(ctx.cfg)
    if frozen != today:
        raise _stop(f'the config this run uses has parsed SHA-256 {today}, and the one frozen in run.json has {frozen}')
    return {'config_sha256': today, 'config_file_sha256': recorded}


def _git_state(git: Callable, directory: Path) -> dict:
    """``{'sha', 'dirty', 'note'}`` for the repository that holds ``directory``. A failure is a note, never a stop."""
    try:
        code, sha = git(['rev-parse', 'HEAD'], directory)
        if code != 0 or not sha:
            return {'sha': None, 'dirty': None, 'note': 'not a git repository'}
        code, changed = git(['status', '--porcelain'], directory)
        if code != 0:
            return {'sha': sha, 'dirty': None, 'note': 'git status failed'}
    except subprocess.TimeoutExpired:
        return {'sha': None, 'dirty': None, 'note': f'git took more than {GIT_TIMEOUT_S} seconds'}
    except OSError:
        return {'sha': None, 'dirty': None, 'note': 'git is not installed'}
    return {'sha': sha, 'dirty': bool(changed), 'note': None}


def _packages() -> dict:
    versions = {name: _package_version(name) for name in PACKAGES}
    versions['python'] = '.'.join(str(part) for part in sys.version_info[:3])
    return versions


def _show(key: str, value) -> str:
    """A git entry's value in words: a SHA as it is, ``dirty`` as ``clean`` or ``dirty``, a missing one as a word."""
    if key == 'dirty':
        return {True: 'dirty', False: 'clean', None: 'unknown'}[value]
    return 'none' if value is None else str(value)


def _git_warnings(frozen: dict, today: dict) -> list[str]:
    """One ``warning:`` line for each git value that is not what the first invocation recorded."""
    lines = []
    for repo in sorted(set(frozen) | set(today)):
        old, new = frozen.get(repo) or {}, today.get(repo) or {}
        for key, label in (('sha', 'sha'), ('dirty', 'dirty flag'), ('note', 'note')):
            if old.get(key) != new.get(key):
                lines.append(f'warning: {repo} {label} was {_show(key, old.get(key))} when the run started and is '
                             f'{_show(key, new.get(key))} today. The manifest keeps {_show(key, old.get(key))}, '
                             'and the run continues')
    return lines


def _priors_text(entry: dict) -> str:
    return 'no --priors-from' if entry.get('path') is None else f'--priors-from {entry["path"]}'


def _record_inputs(ctx: PipelineContext, now: Callable[[], datetime], git: Callable) -> None:
    """Write each input the manifest lacks, and compare each one it holds. A recorded value is never overwritten."""
    manifest = ctx.manifest
    config = _frozen_config(ctx)
    digests = stages.source_digests(ROOT, ctx.cfg)
    today = {
        'git': {'thesis_repo': _git_state(git, ROOT.parent), 'dc_rl_repo': _git_state(git, ROOT)},
        'config': config,
        'source_digests': digests,
        'packages': _packages(),
        'priors_from': {'path': None if ctx.priors_from is None else os.path.abspath(ctx.priors_from)},
    }
    stored = {name: manifest.inputs(name) for name in today}
    if stored['git'] is None:                      # only what is about to be recorded can be missing
        unreadable = [f'{name} ({state["note"]})' for name, state in today['git'].items() if state['sha'] is None]
        if unreadable:
            ctx.console.info('git SHAs were not recorded for ' + ', '.join(unreadable))

    if stored['config'] is not None or stored['source_digests'] is not None:
        # The stages' own comparison, in its own wording: config SHA-256, algorithm, then every source digest.
        # A name the manifest does not hold yet compares equal to today's, because it is written below.
        old_config = stored['config'] or config
        stages._check_inputs(STAGE, {'inputs': {
            'config_sha256': old_config.get('config_sha256'), 'algo': ctx.algo,
            'source_digests': stored['source_digests'] if stored['source_digests'] is not None else digests}}, ctx)
        if old_config.get('config_file_sha256') != config['config_file_sha256']:
            raise InputMismatch(STAGE, 'config_file_sha256',
                                f'the manifest has {old_config.get("config_file_sha256")!r}, '
                                f'today it is {config["config_file_sha256"]!r}')
    if stored['packages'] is not None and stored['packages'] != today['packages']:
        changed = sorted(key for key in set(stored['packages']) | set(today['packages'])
                         if stored['packages'].get(key) != today['packages'].get(key))
        raise InputMismatch(STAGE, 'packages', f'{", ".join(changed)} changed since the manifest froze it')
    if stored['priors_from'] is not None and stored['priors_from'] != today['priors_from']:
        raise InputMismatch(STAGE, 'priors_from',
                            f'the run started with {_priors_text(stored["priors_from"])}, and this invocation has '
                            f'{_priors_text(today["priors_from"])}. A resume keeps the original: pass the same '
                            f'--priors-from, or start a new run with --new-run')
    if stored['git'] is not None:
        for line in _git_warnings(stored['git'], today['git']):
            ctx.console.info(line)

    written = [name for name, value in today.items() if stored[name] is None]
    for name in written:
        manifest.set_inputs(name, today[name])
    if manifest.inputs('started') is None:
        manifest.set_inputs('started', {'time': now().isoformat(timespec='seconds')})
        written.append('started')
    if written:
        manifest.save()
        ctx.console.check(True, 'manifest inputs recorded: ' + ', '.join(written))
    else:
        ctx.console.check(True, 'the frozen manifest inputs match today')


# --- Entry points ---------------------------------------------------------------------------------

def run_preflight(ctx: PipelineContext, *, netrc_path: Path | None = None, workload_dir: Path | None = None,
                  now: Callable[[], datetime] | None = None, git: Callable | None = None,
                  cpu_count: Callable[[], int | None] | None = None) -> None:
    """Run every preflight check, then record the manifest inputs. ``PipelineStop`` names the first failure."""
    workload_dir = Path(workload_dir if workload_dir is not None else final.WORKLOAD_DIR)
    now = now or (lambda: datetime.now().astimezone())
    ctx.console.banner(STAGE, ctx.algo, 'checks')
    _check_packages(ctx)
    _check_data_files(ctx, workload_dir)
    _check_heldout_exists(ctx, workload_dir)
    _check_login(ctx, netrc_path)
    _check_threads(ctx, cpu_count)
    _check_locked(ctx)
    _record_inputs(ctx, now, git or _run_git)


class PreflightStage:
    """Preflight as a stage, so ``--from-stage preflight`` and ``--until-stage preflight`` work.

    It is never ``done`` before it has run in this process, so every invocation checks. The command line
    runs it by hand first when ``--from-stage`` starts later, so a later start is still checked.
    """
    name = STAGE

    def __init__(self, **seams):
        self._seams = seams
        self.ran = False

    def done(self, ctx: PipelineContext) -> bool:
        return self.ran

    def run(self, ctx: PipelineContext) -> None:
        run_preflight(ctx, **self._seams)
        self.ran = True
