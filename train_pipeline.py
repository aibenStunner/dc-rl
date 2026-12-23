"""One command for the thesis training pipeline: preflight, the training stages, the final stage and the report.

    python train_pipeline.py --config harl/configs/pipeline/thesis.yaml
    python train_pipeline.py --config ... --algo happo,mappo --smoke --dry-run
    python train_pipeline.py status --run-dir results/pipeline/<run id>
    python train_pipeline.py compare --run-id <run id>

Run order. ``preflight``, then ``pipeline.stages.build_training_stages`` (baselines, three priors, three
pair stages, the joint stage), then ``FinalStage``, then the report step: it checks every
``cfg.locked_records`` SHA-256 again, and only then runs ``ReportStage``. The stage names are exactly
``pipeline.config.stage_names(cfg)``, and ``--from-stage`` and ``--until-stage`` take any of them. Preflight
runs at the start of every real invocation, even one that starts at a later stage.

Resume. A rerun resumes. With no ``--run-id`` the command looks under the results root (the smoke root for
``--smoke``) for a run whose ``run.json`` has this config's SHA-256 and the same kind (smoke or real), and
that is unfinished, meaning at least one requested algorithm has no ``report.md``. The newest such run, by
run id, is resumed, and the banner says so with the exact command that resumes it (``resume command:``, with
``--run-id``). ``--new-run`` never resumes and always starts a fresh run. It conflicts with ``--run-id``,
which resumes the named run if it exists. A run whose requested algorithms all have a report is finished,
so the same command then starts a new run. Every message that talks about resuming, an interrupt, a stop
and a stale lock, prints the exact command: ``python train_pipeline.py --config C [--algo A] [--smoke]
[--priors-from P] [--wandb-mode M] [--workers N] [--continue-on-unready-prior]
[--allow-continuous-adapter] --run-id ID``, each flag only when the original command had it.

Algorithms. A real run (smoke included) accepts the ``ready`` group of ``ALGORITHM_GROUPS``, happo, hatrpo,
haa2c and mappo, the ``port`` group, hasac and had3qn, whose off-policy runner takes current battery
timing, fixed-month validation, warm start and warm-up, and the ``opt_in`` group, haddpg, hatd3, maddpg and
matd3, which act on continuous actions and run only behind the three-bin adapter: they need
``--allow-continuous-adapter``, which ``PipelineContext.allow_continuous_adapter`` hands to every seed config
the stages build, and without it they are a usage error, in a dry run too.

Run directory. ``results/pipeline/<run id>/`` for a real run and ``results/pipeline-smoke/<run id>/`` for
``--smoke``, both named by the config's ``results_root``. A new run id is
``<YYYYmmdd-HHMMSS>-<first 8 hex of the SHA-256 of the config file's text>``. ``run.json`` is written once,
read only, under the run lock: the frozen config text, that text's SHA-256, and ``trace_sha256``, each
trace's file name and SHA-256. The SHA-256 here is of the yaml TEXT. ``pipeline.stages._config_sha256`` is a
different number: the SHA-256 of the parsed config, which every stage record carries as
``inputs.config_sha256``. The manifest freezes both. A real run hashes the held-out trace once, when the run
is created, and records ``null`` for it in a smoke run, which never opens it. An existing run id whose stored
SHA-256 is not the config's is refused, naming both.

The lock. ``RunLock`` takes ``run.lock`` in the run directory after the directory exists and before the
first file is written, and releases it after the last algorithm, so every algorithm of an ``--algo`` list
runs under one lock. ``--dry-run``, ``status`` and ``compare`` take no lock and write nothing.

Exit codes. 0 when the run, or the command, finished. 1 when the pipeline refused or stopped: a
``PipelineStop``, a lineage refusal, a locked run directory, a run id with another config, a failed preflight.
2 for a usage error: a bad flag, an unknown algorithm or stage name, an opt-in algorithm without
``--allow-continuous-adapter``, a config that cannot be read, a stage outside ``entropy_schedules``' scope.
130 after an interrupt, once the seeds are stopped.

Seams of ``main``, for tests: ``trainer``, ``scorer``, ``workload_dir``, ``netrc_path``, ``stream``, ``now``,
``results_root``, ``git`` and ``cpu_count``. Importing this module runs nothing. The gates start a spawn
process pool that imports the main module again, so the command runs only under ``if __name__ == '__main__'``.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shlex
import sys
import types
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import yaml

from pipeline import final, preflight, report, stages
from pipeline.config import (
    ALGORITHM_GROUPS,
    ROOT,
    PipelineConfig,
    check_entropy_schedule_scope,
    _training_budget,
    _validation_block,
    parse_pipeline_config,
    seed_config,
    stage_kind,
    stage_learners,
    stage_names,
)
from pipeline.console import Console, read_seed_progress
from pipeline.final import FinalStage
from pipeline.gates import NATIVE_OBS_DIM
from pipeline.launcher import score_parallel
from pipeline.lineage import ActorRef, CarryOutcome, LineageError, LineageMissing
from pipeline.preflight import PreflightStage, check_locked_records, read_run_json
from pipeline.records import Manifest, RunLock, RunLocked, StaleLock, sha256_file, write_record
from pipeline.report import ReportStage, compare
from pipeline.stages import PipelineContext, PipelineStop, build_training_stages, run_stages
from pipeline.tracking import PipelineTracker, seed_logger_args

EXIT_OK, EXIT_REFUSED, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130
DEFAULT_ALGO = 'happo'
_RUN_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
_SEED_DIR = re.compile(r'seed-\d+')


class UsageError(Exception):
    """The command line, or the config file it names, cannot be used. Exit code 2."""


# --- Small rules, each testable on its own ----------------------------------------------------------

# What is still pending for each group a real run cannot take. Nothing is: the ``ready`` group runs, the ``port``
# group since the off-policy port (Tasks 20 to 22a), and the ``opt_in`` group, behind --allow-continuous-adapter,
# since the three-bin adapter (Task 23). A group named here would again be refused outside --dry-run.
_PENDING: dict[str, str] = {}


def parse_algos(text: str | None, *, allow_continuous_adapter: bool, dry_run: bool = False) -> list[str]:
    """The algorithms of ``--algo``, in order. Absent means ``happo``.

    An unknown name, an empty one, a repeat, and an opt-in algorithm without ``--allow-continuous-adapter`` are
    usage errors. So is any algorithm of a group in ``_PENDING`` (none now) unless ``dry_run``, naming what is
    pending. The ``ready`` and ``port`` groups run, and the ``opt_in`` group with the flag.
    """
    names = [DEFAULT_ALGO] if text is None else [part.strip() for part in text.split(',')]
    if any(not name for name in names):
        raise UsageError(f'--algo has an empty entry in {text!r}. Write a comma list such as happo,mappo')
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise UsageError(f'--algo names {", ".join(repeated)} more than once')
    for name in names:
        group = ALGORITHM_GROUPS.get(name)
        if group is None:
            raise UsageError(f'--algo {name!r} is not an algorithm. Choose from {", ".join(sorted(ALGORITHM_GROUPS))}')
        if group == 'opt_in' and not allow_continuous_adapter:
            raise UsageError(f'{name} acts on continuous actions and runs only behind the three-bin adapter. '
                             'Pass --allow-continuous-adapter to use it')
        if group in _PENDING and not dry_run:
            raise UsageError(f'{name} cannot run yet: {_PENDING[group]}. A dry run still shows its plan and configs')
    return names


def resolve_wandb_mode(cfg: PipelineConfig, *, smoke: bool, requested: str | None) -> str:
    """``--wandb-mode`` when given, else ``offline`` for a smoke run whose config says ``online``, else the config's.

    D6: a smoke run does not upload unless the caller asks. This runs before anything builds a tracker or a
    logger block, because ``seed_logger_args`` always writes a mode.
    """
    if requested is not None:
        return requested
    if smoke and cfg.wandb.mode == 'online':
        return 'offline'
    return cfg.wandb.mode


def results_root_for(cfg: PipelineConfig, smoke: bool) -> Path:
    """``<dc-rl>/results/pipeline`` for a real run, and ``results/pipeline-smoke`` for a smoke run."""
    base = Path(cfg.results_root)
    return ROOT / (base.with_name(base.name + '-smoke') if smoke else base)


def run_id_for(config_sha256: str, moment: datetime) -> str:
    """``<YYYYmmdd-HHMMSS>-<first 8 hex of the config text's SHA-256>``."""
    return f'{moment:%Y%m%d-%H%M%S}-{config_sha256[:8]}'


@contextlib.contextmanager
def _patched_attr(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


# --- Arguments --------------------------------------------------------------------------------------

class _Parser(argparse.ArgumentParser):
    """argparse that raises ``UsageError`` where it would print to stderr and exit."""

    def error(self, message):
        raise UsageError(message)


class _Exit(Exception):
    """``--help`` asked for an exit. Only ``parse_args`` can raise it, so nothing else is read as one."""

    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


def _parse(parser: argparse.ArgumentParser, argv: Sequence[str]) -> argparse.Namespace:
    try:
        return parser.parse_args(list(argv))
    except SystemExit as stop:                    # argparse exits after printing --help, and nowhere else
        raise _Exit(stop.code if isinstance(stop.code, int) else EXIT_OK) from None


def _run_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog='train_pipeline.py', description='Run the thesis training pipeline.',
                     epilog='Also: train_pipeline.py status --run-dir DIR, which reads a run and changes nothing, '
                            'and train_pipeline.py compare --run-id ID [--results-root DIR], which ranks the '
                            'algorithms of one run.')
    parser.add_argument('--config', required=True, type=Path, help='the pipeline yaml')
    parser.add_argument('--algo', default=None, help='an algorithm, or a comma list run in order (default happo)')
    parser.add_argument('--run-id', default=None, help='resume this run, or create it if it does not exist')
    parser.add_argument('--new-run', action='store_true',
                        help='start a fresh run even when an unfinished run of this config exists '
                             '(without --run-id or --new-run, the newest unfinished run is resumed)')
    parser.add_argument('--from-stage', default=None)
    parser.add_argument('--until-stage', default=None)
    parser.add_argument('--dry-run', action='store_true', help='print the plan and the seed configs, write nothing')
    parser.add_argument('--smoke', action='store_true', help='tiny budgets into results/pipeline-smoke')
    parser.add_argument('--wandb-mode', default=None, choices=('online', 'offline', 'disabled'))
    parser.add_argument('--priors-from', default=None, type=Path, help='another run\'s <run id>/<algo> folder')
    parser.add_argument('--continue-on-unready-prior', action='store_true')
    parser.add_argument('--allow-continuous-adapter', action='store_true')
    parser.add_argument('--workers', default=None, type=int)
    parser.add_argument('--break-stale-lock', action='store_true')
    return parser


def _status_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog='train_pipeline.py status', description='Show a run without touching it.')
    parser.add_argument('--run-dir', required=True, type=Path)
    return parser


def _compare_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog='train_pipeline.py compare', description='Rank the algorithms of one run.')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--results-root', default=None, type=Path)
    return parser


def _check_run_id(run_id: str) -> None:
    if _RUN_ID.fullmatch(run_id) is None:
        raise UsageError(f'the run id {run_id!r} must be one folder name of letters, digits, dots, dashes and '
                         'underscores, not starting with a dot')


def _load_config(path: Path) -> tuple[PipelineConfig, str, str]:
    """``(config, the yaml text, the SHA-256 of that text)``. One read, so the text hashed is the text parsed."""
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise UsageError(f'--config {path} cannot be read: {error.strerror or error}') from error
    try:
        text = data.decode('utf-8')
        cfg = parse_pipeline_config(yaml.safe_load(text))
    except (UnicodeDecodeError, yaml.YAMLError, ValueError) as error:
        raise UsageError(f'--config {path} is not a pipeline config: {error}') from error
    return cfg, text, hashlib.sha256(data).hexdigest()


def _validate_bounds(names: Sequence[str], from_stage: str | None, until_stage: str | None) -> None:
    """Refuse a bad ``--from-stage`` or ``--until-stage`` with ``run_stages``' own check, before anything is written.

    The real ``run_stages`` runs over stand-in stages that are all done, with a context that prints nothing, so
    the one implementation of the rule is the one that runs the pipeline.
    """
    quiet = types.SimpleNamespace(console=types.SimpleNamespace(info=lambda text: None))
    noop = [types.SimpleNamespace(name=name, done=lambda ctx: True, run=lambda ctx: None) for name in names]
    try:
        stages.run_stages(quiet, noop, from_stage=from_stage, until_stage=until_stage)
    except PipelineStop as error:
        raise UsageError(error.reason) from error


# --- run.json ---------------------------------------------------------------------------------------

def _hash_trace(path: Path, missing: PipelineStop) -> str:
    """The SHA-256 of one trace. ``missing`` is raised when there is no such file, in preflight's own words.

    Nothing printed names the file: the folder is enough, and the held-out name lives in the config only.
    """
    try:
        return sha256_file(path)
    except FileNotFoundError:
        raise missing from None
    except OSError as error:
        raise PipelineStop('run', f'a trace in {path.parent} cannot be read: '
                                  f'{error.strerror or type(error).__name__}') from error


def write_run_json(run_root: Path, *, run_id: str, cfg: PipelineConfig, config_text: str, config_sha256: str,
                   smoke: bool, workload_dir: Path, now) -> None:
    """Write ``run.json`` once, read only: the frozen config text and SHA-256, each trace's file and SHA-256, and the
    cooling plant the run resolves.

    The training trace is hashed. The held-out trace is hashed here, once, in a real run, and in a smoke run its
    entry is the file name with ``sha256`` ``null``, and the file is never opened. A config with ``entropy_schedules``
    records it the smoke way too: its scope never reaches the final stage, the one reader of that SHA-256, so it never
    opens the file. ``cooling_plant`` is the block
    ``report.resolve_run_cooling_plant`` resolves from ``cfg.env_config``. The report reads it from here, so a later
    edit to the yaml never changes how a finished run says it was cooled.
    """
    plant = report.resolve_run_cooling_plant(cfg, smoke=smoke, stage='run')
    folder = Path(workload_dir)
    train = _hash_trace(folder / cfg.traces.train, preflight.training_trace_missing(folder))
    unread = smoke or bool(cfg.entropy_schedules)
    heldout = None if unread else _hash_trace(folder / cfg.traces.heldout, preflight.heldout_trace_missing(folder))
    payload = {
        'run_id': run_id,
        'created': now().isoformat(timespec='seconds'),
        'config_text': config_text,
        'config_sha256': config_sha256,
        'trace_sha256': {
            'train': {'file': cfg.traces.train, 'sha256': train},
            'heldout': {'file': cfg.traces.heldout, 'sha256': heldout},
        },
        'cooling_plant': plant,
    }
    write_record(Path(run_root) / 'run.json', payload, smoke=smoke)


def _check_run(run_root: Path, run_id: str, config_sha256: str, smoke: bool) -> dict | None:
    """The stored ``run.json`` of an existing run whose config is this one, or ``None`` for a new run.

    ``PipelineStop`` when the run id belongs to another config or another kind of run, or exists but is not a
    run this command made. Reads only.
    """
    if os.path.lexists(run_root / 'run.json'):
        stored = read_run_json(run_root)
        if stored.get('config_sha256') != config_sha256:
            raise PipelineStop('run', f'run {run_id} was created with a config whose SHA-256 is '
                                      f'{stored.get("config_sha256")}, and the config given has SHA-256 '
                                      f'{config_sha256}. A run id keeps its config: pass the original config, '
                                      'or start a new run with --new-run')
        if stored.get('smoke') is not smoke:
            kind = lambda flag: 'smoke' if flag else 'real'      # noqa: E731
            raise PipelineStop('run', f'run {run_id} is a {kind(stored.get("smoke"))} run, and this invocation '
                                      f'is a {kind(smoke)} run')
        return stored
    if run_root.is_dir():
        other = sorted(child.name for child in run_root.iterdir()
                       if child.name != 'run.lock' and not child.name.startswith('run.lock.stale-'))
        if other:
            raise PipelineStop('run', f'{run_root} exists but has no run.json, and holds {other}. It is not a run '
                                      'this command made')
    return None


def _find_unfinished(root: Path, config_sha256: str, smoke: bool, algos: Sequence[str]) -> tuple[str, dict] | None:
    """``(run id, run.json)`` of the newest unfinished run of this config and kind under ``root``, or ``None``.

    A run counts when its ``run.json`` has this config's SHA-256 and the same smoke flag. It is unfinished when
    at least one requested algorithm has no ``report.md``. The newest is the greatest run id. Reads only.
    """
    if not root.is_dir():
        return None
    found = []
    for child in root.iterdir():
        if not child.is_dir() or not os.path.lexists(child / 'run.json'):
            continue
        try:
            stored = read_run_json(child)
        except PipelineStop:
            continue
        if stored.get('config_sha256') != config_sha256 or stored.get('smoke') is not smoke:
            continue
        if all((child / algo / report.REPORT_NAME).is_file() for algo in algos):
            continue
        found.append((child.name, stored))
    return max(found, key=lambda item: item[0]) if found else None


def _resume_command(args, run_id: str, *, tail: str = '') -> str:
    """The exact command that resumes ``run_id``: the original flags that matter, in a fixed order, then ``--run-id``.

    ``--from-stage``, ``--until-stage``, ``--dry-run``, ``--new-run`` and ``--break-stale-lock`` are left out:
    a resume runs every stage that is not done. ``tail`` is added after ``--run-id``.
    """
    parts = ['python', 'train_pipeline.py', '--config', str(args.config)]
    if args.algo is not None:
        parts += ['--algo', args.algo]
    if args.smoke:
        parts.append('--smoke')
    if args.priors_from is not None:
        parts += ['--priors-from', str(args.priors_from)]
    if args.wandb_mode is not None:
        parts += ['--wandb-mode', args.wandb_mode]
    if args.workers is not None:
        parts += ['--workers', str(args.workers)]
    # Only what the person typed. A smoke run implies --continue-on-unready-prior (see _run_algo), so a smoke
    # command never needs the flag, and one the person did not type is not printed.
    if args.continue_on_unready_prior:
        parts.append('--continue-on-unready-prior')
    if args.allow_continuous_adapter:
        parts.append('--allow-continuous-adapter')
    parts += ['--run-id', run_id]
    return ' '.join(shlex.quote(part) for part in parts) + (' ' + tail if tail else '')


def _resume_lines(args, run_id: str, stored: dict | None, *, discovered: bool, dry_run: bool) -> list[str]:
    """What an invocation that resumes a run says first. Empty for a new run.

    A run the command picked itself says how to start a fresh one, and prints the exact command.
    """
    if stored is None:
        return []
    verb = 'would resume' if dry_run else 'resuming'
    text = f'{verb} run {run_id} started {stored.get("created")}'
    if not discovered:
        return [text]
    return [text + '; pass --new-run to start a fresh run instead', 'resume command: ' + _resume_command(args, run_id)]


# --- Stages -----------------------------------------------------------------------------------------

class ReportStep:
    """The last stage: re-check every locked record, then write the report.

    The locked records must not change while a run is in progress, so they are checked again just before the
    report, whose figures they would otherwise vouch for. A changed record stops the run before ``ReportStage``
    starts. The check lives in ``run`` only, because ``done`` must stay the report's own read-only test.
    """
    name = 'report'

    def __init__(self):
        self._report = ReportStage()

    def done(self, ctx: PipelineContext) -> bool:
        return self._report.done(ctx)

    def run(self, ctx: PipelineContext) -> None:
        present, absent = check_locked_records(ctx.cfg, preflight.LOCKED_RECORD_ROOT, stage=self.name)
        ctx.console.check(True, f'{len(present)} locked records still match their SHA-256')
        if absent:
            ctx.console.info(f'{len(absent)} locked records are not on this machine: ' + ', '.join(absent))
        self._report.run(ctx)


def build_pipeline_stages(ctx: PipelineContext, **preflight_seams) -> list:
    """Preflight, the training stages, the final stage and the report step, in ``stage_names`` order."""
    built = [PreflightStage(**preflight_seams), *build_training_stages(ctx), FinalStage(), ReportStep()]
    names = [stage.name for stage in built]
    if names != list(stage_names(ctx.cfg)):
        raise RuntimeError(f'the stage list {names} is not the config\'s stage names {list(stage_names(ctx.cfg))}')
    return built


class _Tracked:
    """A stage that remembers which one is running, so a refusal can name it."""

    def __init__(self, stage, state: dict):
        self._stage, self._state = stage, state
        self.name = stage.name

    def done(self, ctx):
        self._state['stage'] = self.name
        return self._stage.done(ctx)

    def run(self, ctx):
        self._state['stage'] = self.name
        self._stage.run(ctx)


# --- A console that prints and writes nothing ---------------------------------------------------------

class _View(Console):
    """``Console``'s formats on a stream with no log file: ``--dry-run`` and ``status`` write nothing.

    A progress block is always drawn once, where ``Console`` waits for ten more updates, because a status shows
    one look. It is never redrawn over an earlier block.
    """

    def __init__(self, stream):
        self.log_path = None
        self._stream = stream
        isatty = getattr(stream, 'isatty', None)
        self.is_tty = bool(isatty()) if callable(isatty) else False
        self._live = 0
        self._decades = {}

    def _log(self, lines):
        pass

    def progress(self, lines):
        self._decades = {line.seed: -1 for line in lines}
        super().progress(lines)
        self._live = 0


def _say(stream, text: str) -> None:
    stream.write(text + '\n')
    stream.flush()


def _shown(path: Path) -> str:
    try:
        return Path(path).relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


# --- --dry-run --------------------------------------------------------------------------------------

def _stage_rows(cfg: PipelineConfig, names: Sequence[str], inside: set, smoke: bool) -> list[list[str]]:
    rows = []
    for name in names:
        trains, budget = '-', '-'
        if stage_kind(name) in ('prior', 'pair', 'joint'):
            sized = _training_budget(cfg, name, smoke)
            trains = ', '.join(stage_learners(cfg, name))
            budget = f'{sized.updates} updates' + (f', {sized.warmup_updates} warm-up' if sized.warmup_updates else '')
        rows.append([name, 'yes' if name in inside else 'no', trains, budget])
    return rows


def _dry_run_configs(view: Console, cfg: PipelineConfig, *, algo: str, names: Sequence[str], inside: set,
                     run_id: str, run_root: Path, mode: str, smoke: bool, allow_adapter: bool) -> None:
    """Print each seed config the algorithm's training stages in range would write, through ``seed_config``."""
    for name in names:
        if name not in inside or stage_kind(name) not in ('prior', 'pair', 'joint'):
            continue
        learners = stage_learners(cfg, name)
        init_actors = None
        if stage_kind(name) != 'prior':
            init_actors = [{'path': f'dry-run/{name}/actor_agent{index}.pt', 'sha256': '0' * 64,
                            'obs_dim': NATIVE_OBS_DIM[agent]} for index, agent in enumerate(learners)]
        for seed in cfg.seeds:
            log_dir = run_root / algo / 'stages' / name / f'seed-{seed}' / 'harl'
            logger = seed_logger_args(cfg, stage=name, algo=algo, seed=seed, group=run_id, mode=mode, log_dir=log_dir)
            try:
                config = seed_config(cfg, algo=algo, stage=name, seed=seed, learners=learners, log_dir=log_dir,
                                     logger=logger, init_actors=init_actors, allow_continuous_adapter=allow_adapter,
                                     smoke=smoke)
            except ValueError as error:
                raise PipelineStop('dry-run', f'{algo} {name} seed {seed} has no valid config: {error}') from error
            view.banner(name, algo, f'seed {seed} config')
            view.info(json.dumps(config, indent=2, sort_keys=True, default=str))


def _dry_run(args, cfg, *, algos, names, run_id, run_root, stored, discovered, mode, out) -> int:
    view = _View(out)
    first = names.index(args.from_stage) if args.from_stage else 0
    last = names.index(args.until_stage) if args.until_stage else len(names) - 1
    inside = set(names[first:last + 1])
    view.banner('dry run', run_id, 'plan')
    for line in _resume_lines(args, run_id, stored, discovered=discovered, dry_run=True):
        view.info(line)
    view.info(f'run folder: {_shown(run_root)}' if stored else f'would create {_shown(run_root)}')
    view.info(f'smoke: {"yes" if args.smoke else "no"} · W&B mode {mode} · algorithms: {", ".join(algos)}')
    if args.priors_from:
        view.info(f'priors come from {args.priors_from}')
    view.info('nothing is written, trained or scored, and no trace is opened. Pair and joint configs show '
              'placeholder init_actors: the real ones are the earlier stages\' headlines')
    try:
        for algo in algos:
            view.banner('stage plan', algo, 'dry run')
            view.table(['stage', 'runs', 'trains', 'budget'], _stage_rows(cfg, names, inside, args.smoke))
        for algo in algos:
            _dry_run_configs(view, cfg, algo=algo, names=names, inside=inside, run_id=run_id, run_root=run_root,
                             mode=mode, smoke=args.smoke, allow_adapter=args.allow_continuous_adapter)
    except PipelineStop as error:
        _say(out, f'refused: {error}')
        return EXIT_REFUSED
    return EXIT_OK


# --- A real run ---------------------------------------------------------------------------------------

def _outcome_line(console: Console, text: str) -> None:
    """One plain line to the terminal and the run's log, with no ``ERROR:`` or indent, so the line reads as given."""
    console._emit([text])


def _run_algo(algo: str, *, args, cfg, mode, run_id, run_root, workers, trainer, scorer, seams, out,
              opening=()) -> int:
    """One algorithm's stages under the lock the caller holds. Returns the exit code.

    ``opening`` are the lines about resuming that this invocation prints once, under the first banner.
    """
    algo_dir = run_root / algo
    algo_dir.mkdir(parents=True, exist_ok=True)
    console = Console(algo_dir / 'pipeline.log', stream=out)
    try:
        manifest = Manifest.load_or_create(algo_dir / 'manifest.json')
    except ValueError as error:
        _outcome_line(console, f'refused: {algo}/manifest.json cannot be used: {error}')
        return EXIT_REFUSED
    tracker = PipelineTracker(mode, cfg.wandb.project, cfg.wandb.entity, run_id, algo_dir / 'tb', console)
    ctx = PipelineContext(
        run_root=run_root, algo_dir=algo_dir, cfg=cfg, algo=algo, console=console, tracker=tracker,
        manifest=manifest, smoke=args.smoke, workers=workers,
        # A smoke run implies --continue-on-unready-prior: it proves each stage's mechanics, and a barely trained
        # policy misses a prior's bar. The bar is still computed, and the override note is still written when a
        # prior goes forward below it.
        continue_on_unready_prior=args.continue_on_unready_prior or args.smoke,
        priors_from=Path(args.priors_from) if args.priors_from else None, trainer=trainer, scorer=scorer,
        allow_continuous_adapter=args.allow_continuous_adapter)
    console.banner('run', algo, run_id + (' · smoke' if args.smoke else ''))
    for line in opening:
        console.info(line)
    state = {'stage': None}
    tracked = [_Tracked(stage, state) for stage in build_pipeline_stages(ctx, **seams)]
    try:
        if args.from_stage not in (None, 'preflight'):
            tracked[0].run(ctx)               # a later start is still checked: preflight froze the inputs
        run_stages(ctx, tracked, from_stage=args.from_stage, until_stage=args.until_stage)
    except LineageError as error:
        if isinstance(error, LineageMissing):
            _outcome_line(console, f'refused: {state["stage"]} needs {error.stage}, which has no record')
        else:
            _outcome_line(console, f'refused: {state["stage"]}: {error}')
        console.info(f'after the cause is fixed, resume with: {_resume_command(args, run_id)}')
        return EXIT_REFUSED
    except PipelineStop as error:
        _outcome_line(console, f'stopped: {error}')
        console.info(f'after the cause is fixed, resume with: {_resume_command(args, run_id)}')
        return EXIT_REFUSED
    names = [stage.name for stage in tracked]
    console.info(f'{algo}: finished {args.from_stage or names[0]} to {args.until_stage or names[-1]}')
    return EXIT_OK


def _run(argv, *, trainer, scorer, workload_dir, results_root, seams, out, clock) -> int:
    args = _parse(_run_parser(), argv)
    if args.new_run and args.run_id is not None:
        raise UsageError('--new-run and --run-id cannot be used together: --run-id resumes the run it names, and '
                         '--new-run always starts a fresh one')
    algos = parse_algos(args.algo, allow_continuous_adapter=args.allow_continuous_adapter, dry_run=args.dry_run)
    if args.run_id is not None:
        _check_run_id(args.run_id)
    if args.workers is not None and args.workers < 1:
        raise UsageError(f'--workers must be at least 1, not {args.workers}')
    if args.priors_from is not None:
        if len(algos) > 1:
            raise UsageError('--priors-from names one algorithm\'s priors, so it takes one --algo')
        if not (Path(args.priors_from) / 'manifest.json').is_file():
            raise UsageError(f'--priors-from {args.priors_from} has no manifest.json. Name another run\'s '
                             '<run id>/<algo> folder')
    cfg, config_text, config_sha256 = _load_config(args.config)
    names = list(stage_names(cfg))
    _validate_bounds(names, args.from_stage, args.until_stage)
    first = names.index(args.from_stage) if args.from_stage else 0
    last = names.index(args.until_stage) if args.until_stage else len(names) - 1
    try:
        # Before the run is found, the dry run, the folder, the lock and run.json, so a refusal writes nothing.
        check_entropy_schedule_scope(cfg, names[first:last + 1])
    except ValueError as error:
        raise UsageError(str(error)) from None

    mode = resolve_wandb_mode(cfg, smoke=args.smoke, requested=args.wandb_mode)
    root = Path(results_root) if results_root is not None else results_root_for(cfg, args.smoke)
    discovered = False
    if args.run_id is not None:
        run_id = args.run_id
    else:
        found = None if args.new_run else _find_unfinished(root, config_sha256, args.smoke, algos)
        discovered = found is not None
        run_id = found[0] if found else run_id_for(config_sha256, clock())
    run_root = root / run_id
    try:
        stored = _check_run(run_root, run_id, config_sha256, args.smoke)
        if stored is not None and args.run_id is None and not discovered:
            raise PipelineStop('run', f'run id {run_id} is already in use, by a run that started in this same '
                                      'second. Try again in a moment, or name the run with --run-id')
    except PipelineStop as error:
        _say(out, f'refused: {error.reason}')
        return EXIT_REFUSED
    if args.dry_run:
        return _dry_run(args, cfg, algos=algos, names=names, run_id=run_id, run_root=run_root, stored=stored,
                        discovered=discovered, mode=mode, out=out)

    trainer = tuple(trainer) if trainer is not None else (sys.executable, str(ROOT / 'train_sustaindc.py'))
    scorer = scorer if scorer is not None else score_parallel
    workers = args.workers if args.workers is not None else cfg.workers
    traces = Path(workload_dir) if workload_dir is not None else final.WORKLOAD_DIR
    run_root.mkdir(parents=True, exist_ok=True)                      # the first write: the lock needs the folder
    try:
        lock = RunLock.acquire(run_root, break_stale=args.break_stale_lock)
    except RunLocked as error:
        hint = (f'. This command resumes the newest unfinished run, {run_id}. Pass --new-run to start a separate '
                'run instead') if discovered else ''
        _say(out, f'refused: {error}{hint}')
        return EXIT_REFUSED
    except StaleLock as error:
        holder = ('the lock file cannot be read' if error.pid is None
                  else f'pid {error.pid} on host {error.host} is not running')
        _say(out, f'refused: stale run lock in {run_id}, {holder}. Resume with: '
                  f'{_resume_command(args, run_id, tail="--break-stale-lock")}')
        return EXIT_REFUSED
    except RuntimeError as error:                      # the lock kept changing hands
        _say(out, f'refused: {error}')
        return EXIT_REFUSED
    status = EXIT_OK
    try:
        try:
            if _check_run(run_root, run_id, config_sha256, args.smoke) is None:       # again, now nobody else writes
                write_run_json(run_root, run_id=run_id, cfg=cfg, config_text=config_text,
                               config_sha256=config_sha256, smoke=args.smoke, workload_dir=traces, now=clock)
            opening = _resume_lines(args, run_id, stored, discovered=discovered, dry_run=False)
            for algo in algos:
                status = _run_algo(algo, args=args, cfg=cfg, mode=mode, run_id=run_id, run_root=run_root,
                                   workers=workers, trainer=trainer, scorer=scorer, out=out,
                                   seams=dict(seams, workload_dir=workload_dir, now=clock),
                                   opening=opening if algo == algos[0] else ())
                if status != EXIT_OK:
                    break
        except PipelineStop as error:
            _say(out, f'stopped: {error}')
            status = EXIT_REFUSED
        except KeyboardInterrupt:
            _say(out, f'interrupted: the seeds were stopped. Resume with: {_resume_command(args, run_id)}')
            status = EXIT_INTERRUPTED
    finally:
        try:
            lock.release()
        except RuntimeError as error:
            _say(out, f'error: {error}')
            status = status or EXIT_REFUSED
    return status


# --- status -----------------------------------------------------------------------------------------

def _registered(ctx: PipelineContext, path: Path) -> bool:
    return os.path.lexists(path) and ctx.manifest.sha256_of(stages._rel(ctx, path)) is not None


def _headline_text(record) -> str:
    """``s2 e4`` for the seed and event a record's headline names, from the record's own keys."""
    headline = record.get('headline')
    if headline:
        return f's{headline["seed"]} e{headline["event"]}'
    ref = record.get('headline_actor')
    if ref:
        return f's{ref["seed"]} e{ref["event"]}'
    return 'no headline'


def _stage_row(ctx: PipelineContext, name: str) -> tuple[str, str]:
    """``(state, detail)`` of one stage from its records. It never calls a stage's ``done``, which may write."""
    kind = stage_kind(name)
    if name == 'preflight':
        started = ctx.manifest.inputs('started')
        return ('recorded', f'started {started["time"]}') if started else ('not run', '')
    if name == 'baselines':
        return ('done', '') if _registered(ctx, stages._baselines_path(ctx)) else ('not run', '')
    if kind in ('prior', 'pair', 'joint'):
        try:
            record = stages.read_selection(ctx, name)
        except FileNotFoundError:
            return 'not run', ''
        if kind == 'prior':
            return 'done', f'headline {_headline_text(record)} · bar ' + ('met' if record.get('bar_met') else 'not met')
        if kind == 'pair':
            if record.get('carry') == 'headline':
                ref = next(iter(record['carried'].values()))
                return 'done', f'carried its headline s{ref["seed"]} e{ref["event"]}'
            return 'done', 'no eligible winner, the incoming pair carried'
        if record.get('outcome') == 'no eligible winner':
            return 'done', 'no eligible winner'
        return 'done', f'headline {_headline_text(record)}'
    if name == 'final':
        directory = ctx.algo_dir / 'stages' / 'final'
        filed = [path for path in sorted(directory.glob('verdicts-*.json')) if _registered(ctx, path)]
        if len(filed) >= len(final._sets(ctx)):
            return 'done', f'{len(filed)} verdict records'
        return ('started', 'the test months are being scored') if os.path.lexists(directory / final.LOCK_NAME) \
            else ('not run', '')
    return ('written', '') if os.path.lexists(ctx.algo_dir / report.REPORT_NAME) else ('not run', '')


def _pair_chain(ctx: PipelineContext, view: Console) -> None:
    """For every finished pair stage, the lines its own run printed: what it carried and the goes-forward line."""
    names = stage_names(ctx.cfg)
    lines = []
    for name in names:
        if stage_kind(name) != 'pair':
            continue
        try:
            record = stages.read_selection(ctx, name)
        except FileNotFoundError:
            continue
        learners = stage_learners(ctx.cfg, name)
        carried = {agent: ActorRef.from_json(data) for agent, data in record['carried'].items()}
        handed = CarryOutcome(record['carry'], carried)
        winner = None
        if handed.kind == 'headline':
            ref = carried[learners[0]]
            winner = types.SimpleNamespace(seed=ref.seed, event=ref.event)
        before = stages._headline_carries_before(ctx, name, learners)
        lines.append((name, handed.kind, winner, stages._goes_forward(learners, handed, winner, before)))
    if not lines:
        return
    view.banner('pair chain', ctx.algo, 'status')
    for name, kind, winner, text in lines:
        carried = f'carried its headline s{winner.seed} e{winner.event}' if winner else 'carried its incoming pair'
        view.info(f'{stages._display(name)} · {carried}')
        view.info(text)


def _seed_progress(ctx: PipelineContext, view: Console, now) -> None:
    """The live seeds of every training stage that has no selection record yet, read from their files."""
    for name in stage_names(ctx.cfg):
        if stage_kind(name) not in ('prior', 'pair', 'joint') or os.path.lexists(stages._selection_path(ctx, name)):
            continue
        directory = stages._stage_dir(ctx, name)
        seeds = sorted((path for path in directory.glob('seed-*') if _SEED_DIR.fullmatch(path.name)
                        and path.is_dir()), key=lambda path: int(path.name.split('-')[1]))
        if not seeds:
            continue
        budget = _training_budget(ctx.cfg, name, ctx.smoke)
        # The rules selection judges with: what ``seed_config`` writes for this stage in this kind of run, read from
        # the run's smoke flag and never from a file, so status touches nothing and a smoke run's clamped events
        # show as eligible, as selection takes them.
        rules = _validation_block(ctx.cfg, budget, ctx.smoke)
        view.banner(stages._display(name), ctx.algo, 'training')
        view.progress([read_seed_progress(path, total_updates=budget.updates, now=now(), rules=rules)
                       for path in seeds])


def _status_one(run_root: Path, cfg: PipelineConfig, algo: str, smoke: bool, view: Console, now) -> None:
    algo_dir = run_root / algo
    manifest_path = algo_dir / 'manifest.json'
    view.banner('stages', algo, 'status')
    if not manifest_path.is_file():
        view.info('no manifest yet, so nothing has run')
        return
    manifest = Manifest.load_or_create(manifest_path)               # the file exists, so nothing is created
    ctx = PipelineContext(run_root=run_root, algo_dir=algo_dir, cfg=cfg, algo=algo, console=view, tracker=None,
                          manifest=manifest, smoke=smoke, workers=1, continue_on_unready_prior=False,
                          priors_from=None, trainer=(), scorer=None)
    problems = manifest.verify_all(run_root)
    view.check(not problems, f'{len(problems)} registered records do not verify: ' + '; '.join(problems[:3])
               if problems else 'every registered record verifies')
    rows = []
    for name in stage_names(cfg):
        try:
            state, detail = _stage_row(ctx, name)
        except (PipelineStop, LineageError, OSError, ValueError, KeyError) as error:
            state, detail = 'problem', str(error)
        rows.append([name, state, detail])
    view.table(['stage', 'state', 'detail'], rows)
    try:
        _pair_chain(ctx, view)
    except (PipelineStop, LineageError, OSError, ValueError, KeyError) as error:
        view.info(f'the pair chain cannot be shown: {error}')
    _seed_progress(ctx, view, now)


def _status(argv, out, clock) -> int:
    args = _parse(_status_parser(), argv)
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise UsageError(f'--run-dir {run_dir} is not a folder')
    only = None
    if not (run_dir / 'run.json').is_file() and (run_dir.parent / 'run.json').is_file() \
            and (run_dir / 'manifest.json').is_file():
        only, run_dir = run_dir.name, run_dir.parent                # an algorithm's folder: show that one
    if not (run_dir / 'run.json').is_file():
        raise UsageError(f'--run-dir {run_dir} has no run.json. Name a run folder such as results/pipeline/<run id>')
    try:
        run = read_run_json(run_dir)
        cfg = parse_pipeline_config(yaml.safe_load(run['config_text']))
    except (PipelineStop, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        _say(out, f'stopped: {run_dir}/run.json holds no usable config: {error}')
        return EXIT_REFUSED
    smoke = run.get('smoke') is True
    view = _View(out)
    heldout = run['trace_sha256']['heldout']['sha256']
    view.banner('status', run_dir.name, 'smoke' if smoke else 'real')
    view.info(f'config SHA-256 {run["config_sha256"]} · seeds {", ".join(str(seed) for seed in cfg.seeds)}')
    unrecorded = ('not recorded, a smoke run never opens it' if smoke
                  else 'not recorded, this config never reaches the final stage')
    view.info('held-out trace SHA-256 ' + ('recorded' if heldout else unrecorded))
    holder = run_dir / 'run.lock'
    if holder.is_file():
        try:
            lock = json.loads(holder.read_text(encoding='utf-8'))
            view.info(f'locked by pid {lock["pid"]} on host {lock["host"]}')
        except (OSError, ValueError, KeyError):
            view.info('run.lock exists and cannot be read')
    algos = [only] if only else sorted(path.name for path in run_dir.iterdir()
                                       if path.is_dir() and path.name in ALGORITHM_GROUPS)
    for algo in algos:
        _status_one(run_dir, cfg, algo, smoke, view, clock)
    return EXIT_OK


# --- compare ----------------------------------------------------------------------------------------

def _compare(argv, out, results_root) -> int:
    args = _parse(_compare_parser(), argv)
    root = args.results_root or (Path(results_root) if results_root is not None else ROOT / 'results' / 'pipeline')
    try:
        text = compare(root, args.run_id)
    except PipelineStop as error:
        _say(out, f'stopped: {error}')
        return EXIT_REFUSED
    out.write(text)
    out.flush()
    return EXIT_OK


# --- Entry point ------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None, *, trainer=None, scorer=None, workload_dir=None, netrc_path=None,
         stream=None, now=None, results_root=None, git=None, cpu_count=None) -> int:
    """Run the command line and return its exit code. The keyword arguments are test seams.

    ``trainer`` is the argv before ``--load_config`` and ``scorer`` the scoring pool, as on ``PipelineContext``.
    ``workload_dir`` replaces the folder of traces for preflight, ``run.json`` and the final stage, ``netrc_path``
    the file ``wandb_logged_in`` reads, ``now`` the clock, ``results_root`` the run root of every command, and
    ``git`` and ``cpu_count`` the preflight's git runner and CPU count.
    """
    out = stream if stream is not None else sys.stdout
    clock = now or (lambda: datetime.now().astimezone())
    argv = list(sys.argv[1:] if argv is None else argv)
    seams = dict(netrc_path=netrc_path, git=git, cpu_count=cpu_count)
    try:
        if argv[:1] == ['status']:
            return _status(argv[1:], out, clock)
        if argv[:1] == ['compare']:
            return _compare(argv[1:], out, results_root)
        with contextlib.ExitStack() as stack:
            if workload_dir is not None:
                stack.enter_context(_patched_attr(final, 'WORKLOAD_DIR', Path(workload_dir)))
            return _run(argv, trainer=trainer, scorer=scorer, workload_dir=workload_dir, results_root=results_root,
                        seams=seams, out=out, clock=clock)
    except UsageError as error:
        _say(out, f'usage error: {error}')
        return EXIT_USAGE
    except _Exit as stop:                         # --help, from parse_args only
        return stop.code
    except KeyboardInterrupt:                     # a run handles its own interrupt, with the lock held
        _say(out, 'interrupted: nothing was started, so there is nothing to resume')
        return EXIT_INTERRUPTED


if __name__ == '__main__':
    sys.exit(main())
