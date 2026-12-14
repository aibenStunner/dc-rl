"""Weights & Biases and TensorBoard tracking for the thesis pipeline.

Three callers use this module.

* ``seed_logger_args`` builds the logger block a HARL seed run receives, the mapping
  ``pipeline.config.seed_config`` takes as its ``logger`` argument. The seed's own runner
  then mirrors every scalar it writes to TensorBoard to a W&B run named
  ``<stage>-<algo>-s<seed>``, grouped under the pipeline run id, with the stage as job type.
* ``PipelineTracker`` is the writer the orchestrator uses for its own runs, the baselines and
  the selection tables. TensorBoard always writes. W&B is imported only when the mode is not
  ``disabled``, and only inside ``start_run``, so a disabled run never loads it.
* ``log_baseline_run`` charts a baseline under the names the learners chart, so its constant
  lines overlay every learning curve.

W&B is a side channel. A failure at start, log, table or finish is caught, reported once per
run through the console, which also writes it to ``pipeline.log``, and the run goes on with
TensorBoard alone. The message is scrubbed of the value of any credential variable first.
A run's W&B side ends at its first failure, so one outage makes one report, not hundreds.

Runs are sequential: finish one before starting the next, because W&B keeps one active run
per process.

Credentials. Nothing here reads, stores or prints a credential value. ``wandb_logged_in``
only asks whether ``WANDB_API_KEY`` is set and whether ``~/.netrc`` names ``api.wandb.ai``.
The login is the user's own ``wandb login`` on the lab.
"""
from __future__ import annotations

import configparser
import importlib
import math
import os
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING

from harl.utils.tracking import _json_safe
from harl.utils.validation_scalars import reference_scalars

if TYPE_CHECKING:
    from pipeline.console import Console

WANDB_MODES = ('disabled', 'offline', 'online')
# The tag the on-policy logger writes the mean completed-episode training reward under
# (harl/common/base_logger.py, episode_log). A baseline that charts under it overlays the
# learners' training curves.
TRAIN_REWARD_KEY = 'train/average_step_rewards'
_VALIDATION_PREFIX = 'validation/'
# The hosts W&B logs in to when nothing configures one: api.wandb.ai for older clients, and
# api.forge.coreweave.com, the default of the wandb 0.31.0 the lab runs.
_DEFAULT_WANDB_HOSTS = ('api.wandb.ai', 'api.forge.coreweave.com')
# Environment variables whose values a message must not repeat, and the shortest value worth
# scrubbing: a one-character value would mangle the message it is cut from.
_SECRET_NAME_PARTS = ('API_KEY', 'TOKEN', 'SECRET', 'PASSWORD')
_MIN_SECRET_LENGTH = 8


def _check_mode(mode) -> None:
    if mode not in WANDB_MODES:
        raise ValueError(f'mode must be one of {list(WANDB_MODES)}, not {mode!r}')


def _check_text(label: str, value) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f'{label} must be a non-empty string, not {value!r}')


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _redact(text: str) -> str:
    """``text`` with the value of every credential-named environment variable replaced."""
    for name, value in os.environ.items():
        if len(value) >= _MIN_SECRET_LENGTH and any(part in name.upper() for part in _SECRET_NAME_PARTS):
            text = text.replace(value, '[redacted]')
    return text


# --- The logger block a seed run receives --------------------------------------------

def _reference_lines(lines) -> dict:
    """The reference lines as plain ``{arm: {month: bill in cents}}``, checked as the runner will read them."""
    if not isinstance(lines, Mapping):
        raise ValueError(f'reference_lines must be a mapping of arm to months, not {lines!r}')
    plain = {}
    for arm, months in lines.items():
        if not isinstance(months, Mapping):
            raise ValueError(f'reference arm {arm!r} must map each month to a bill in cents, not {months!r}')
        for month, bill_c in months.items():
            if not _is_finite(bill_c):
                raise ValueError(f'reference arm {arm!r} month {month!r} needs a finite bill, not {bill_c!r}')
        plain[str(arm)] = {str(month): float(bill_c) for month, bill_c in months.items()}
    reference_scalars(plain)   # refuses an arm with no month or a month named total, now, not mid-training
    return plain


def seed_logger_args(cfg, *, stage: str, algo: str, seed: int, group: str, mode: str, log_dir: Path,
                     reference_lines: Mapping | None = None) -> dict:
    """The ``algo_args['logger']`` block of one seed run, to pass as ``seed_config``'s ``logger``.

    The W&B run is named ``<stage>-<algo>-s<seed>``, belongs to ``group``, the pipeline run
    id, and has the stage as its job type, in the config's project and entity. ``mode`` is the
    caller's final choice, so a smoke run passes ``offline`` itself; ``enabled`` follows it.
    ``failure_policy`` is ``local_only``: a W&B failure never stops training. The block turns
    ``pipeline_scalars`` on, which charts every validation report, and carries
    ``reference_lines``, ``{arm: {month: bill in cents}}``, under the key the runner reads
    to chart them.

    The block holds names, paths and numbers only. It reads no environment variable.
    """
    _check_mode(mode)
    for label, value in (('stage', stage), ('algo', algo), ('group', group)):
        _check_text(label, value)
    if not _is_int(seed):
        raise ValueError(f'seed must be an integer, not {seed!r}')
    block = {
        'wandb': {
            'enabled': mode != 'disabled',
            'mode': mode,
            'project': cfg.wandb.project,
            'entity': cfg.wandb.entity,
            'group': group,
            'name': f'{stage}-{algo}-s{seed}',
            'job_type': stage,
            'failure_policy': 'local_only',
        },
        'log_dir': str(log_dir),
        'pipeline_scalars': True,
    }
    if reference_lines is not None:
        block['pipeline_reference_lines'] = _reference_lines(reference_lines)
    return block


# --- The login check -------------------------------------------------------------------

def _netrc_names(text: str, host: str) -> bool:
    """Whether a netrc's ``text`` has a ``machine`` entry for ``host``, comments skipped."""
    tokens = []
    for line in text.splitlines():
        if not line.lstrip().startswith('#'):
            tokens.extend(line.split())
    index = 0
    while index < len(tokens):
        if tokens[index] == 'machine' and index + 1 < len(tokens):
            if tokens[index + 1] == host:
                return True
            index += 2
        elif tokens[index] in ('login', 'password', 'account', 'port', 'macdef'):
            index += 2       # the next token is its value, which may read like a keyword
        else:
            index += 1
    return False


def wandb_hosts() -> tuple[str, ...]:
    """The W&B hosts a login may name: the configured one, or else the default hosts.

    The configured host is the one in ``WANDB_BASE_URL``, else the ``base_url`` of W&B's global
    settings file (``$WANDB_CONFIG_DIR/settings``, by default ``~/.config/wandb/settings``), else
    of the working directory's ``wandb/settings``, which is the order W&B reads them in. A file
    that is absent or unreadable counts as no setting. This never imports wandb.
    """
    url = os.environ.get('WANDB_BASE_URL', '').strip()
    if not url:
        config_dir = os.environ.get('WANDB_CONFIG_DIR', '').strip() or os.path.join(
            os.path.expanduser('~'), '.config', 'wandb')
        for settings in (Path(config_dir) / 'settings', Path('wandb') / 'settings'):
            parser = configparser.ConfigParser()
            try:
                parser.read(settings, encoding='utf-8')
            except (configparser.Error, OSError, UnicodeError):
                continue
            url = parser.get('default', 'base_url', fallback='').strip()
            if url:
                break
    host = urllib.parse.urlparse(url).hostname if url else None
    return (host,) if host else _DEFAULT_WANDB_HOSTS


def wandb_logged_in(*, netrc_path: Path | None = None) -> bool:
    """Whether a W&B login is on this machine: ``WANDB_API_KEY`` is set or the netrc names a W&B host.

    The hosts are ``wandb_hosts()``. The netrc is ``~/.netrc`` unless ``netrc_path`` says
    otherwise. This only inspects. It never prints, logs or returns a key, a login or a
    password, and a netrc it cannot read counts as no login. Whether the credential works is
    W&B's to say.
    """
    if os.environ.get('WANDB_API_KEY', '').strip():
        return True
    path = Path(netrc_path) if netrc_path is not None else Path(os.path.expanduser('~')) / '.netrc'
    try:
        text = path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return False
    return any(_netrc_names(text, host) for host in wandb_hosts())


# --- The orchestrator's own runs -------------------------------------------------------

@dataclass
class RunHandle:
    """One run's open writers. Pass it back to the tracker that made it; read nothing from it."""
    name: str
    job_type: str
    run_dir: Path
    writer: object
    wandb: object = None          # the wandb module, once W&B started
    wandb_run: object = None      # None when W&B is off or after its first failure
    last_step: int = 0            # where a table is logged, so W&B steps never run backwards
    skipped_reported: bool = False
    closed: bool = False


class PipelineTracker:
    """TensorBoard always, and W&B when ``mode`` is ``offline`` or ``online``.

    ``tb_dir`` holds one directory per run, named after the run. ``group`` is the pipeline
    run id every W&B run joins. ``console`` receives each report.
    """

    def __init__(self, mode: str, project: str, entity: str | None, group: str, tb_dir: Path,
                 console: 'Console'):
        _check_mode(mode)
        _check_text('project', project)
        _check_text('group', group)
        if entity is not None:
            _check_text('entity', entity)
        self.mode = mode
        self.project = project
        self.entity = entity
        self.group = group
        self.tb_dir = Path(tb_dir)
        self.console = console

    # -- reporting

    def _report(self, handle: RunHandle, action: str, exc: Exception) -> None:
        """Say that W&B failed at ``action``, with any credential scrubbed.

        A run's W&B side ends at its first failure, so a run reports at most once.
        """
        self.console.error(_redact(
            f'W&B {action} failed for run {handle.name}: {type(exc).__name__}: {exc}. '
            'TensorBoard output continues.'))

    def _wandb_failed(self, handle: RunHandle, action: str, exc: Exception) -> None:
        """End the run's W&B side, closing it if it is open, and report the failure."""
        run, handle.wandb_run = handle.wandb_run, None
        if run is not None:
            try:
                run.finish()          # best effort, so a half-open run does not stay active
            except Exception:         # noqa: BLE001 - the failure is already being reported
                pass
        self._report(handle, action, exc)

    def _send(self, handle: RunHandle, action: str, send) -> None:
        """``send(run)`` to the run's W&B side, if it has one, and turn any failure into a report."""
        if handle.wandb_run is None:
            return
        try:
            send(handle.wandb_run)
        except Exception as exc:      # noqa: BLE001 - W&B is a side channel and must not stop the run
            self._wandb_failed(handle, action, exc)

    @staticmethod
    def _open(handle: RunHandle) -> None:
        if handle.closed:
            raise ValueError(f'run {handle.name} is finished')

    # -- the run

    def start_run(self, name: str, job_type: str, config: Mapping) -> RunHandle:
        """Open the run's TensorBoard directory, and its W&B run unless the mode is ``disabled``."""
        _check_text('name', name)
        _check_text('job_type', job_type)
        if name in ('.', '..') or '/' in name or os.sep in name:
            raise ValueError(f'a run name is one directory name, not {name!r}')
        from tensorboardX import SummaryWriter

        run_dir = self.tb_dir / name
        handle = RunHandle(name=name, job_type=job_type, run_dir=run_dir, writer=SummaryWriter(str(run_dir)))
        if self.mode != 'disabled':
            try:
                wandb = importlib.import_module('wandb')
                run = wandb.init(project=self.project, entity=self.entity, group=self.group, name=name,
                                 job_type=job_type, dir=str(run_dir), mode=self.mode,
                                 config=_json_safe(dict(config)))
            except Exception as exc:  # noqa: BLE001 - the optional dependency and the SDK are boundaries
                self._report(handle, 'start', exc)
            else:
                handle.wandb, handle.wandb_run = wandb, run
        return handle

    def log_scalars(self, handle: RunHandle, step: int, scalars: Mapping[str, float]) -> None:
        """Write each finite scalar at ``step``. A value that is not a finite number is skipped and named, once."""
        self._open(handle)
        if not _is_int(step) or step < 0:
            raise ValueError(f'step must be a non-negative integer, not {step!r}')
        finite = {str(tag): float(value) for tag, value in scalars.items() if _is_finite(value)}
        skipped = [str(tag) for tag, value in scalars.items() if not _is_finite(value)]
        if skipped and not handle.skipped_reported:
            handle.skipped_reported = True
            self.console.info(f'run {handle.name} skipped scalars that are not finite numbers: '
                              f'{", ".join(skipped)}.')
        for tag, value in finite.items():
            handle.writer.add_scalar(tag, value, step)
        handle.writer.flush()
        handle.last_step = max(handle.last_step, step)
        if finite:
            self._send(handle, 'log', lambda run: run.log(finite, step=step))

    def log_table(self, handle: RunHandle, key: str, headers: Sequence[str], rows: Sequence[Sequence]) -> None:
        """Write a table under ``key``: Markdown text to TensorBoard, a ``wandb.Table`` to W&B."""
        self._open(handle)
        _check_text('key', key)
        headers = [str(header) for header in headers]
        rows = [list(row) for row in rows]
        if not headers or any(len(row) != len(headers) for row in rows):
            raise ValueError(f'a table needs headers and rows as wide as they are, {len(headers)} columns')
        handle.writer.add_text(key, _markdown_table(headers, rows), handle.last_step)
        handle.writer.flush()
        step = handle.last_step
        self._send(handle, 'table', lambda run: run.log(
            {key: handle.wandb.Table(columns=headers, data=rows)}, step=step))

    def finish(self, handle: RunHandle) -> None:
        """Close the run's writers. A second call does nothing."""
        if handle.closed:
            return
        handle.closed = True
        try:
            handle.writer.close()
        finally:
            run, handle.wandb_run = handle.wandb_run, None
            if run is not None:
                try:
                    run.finish()
                except Exception as exc:  # noqa: BLE001 - W&B is a side channel
                    self._report(handle, 'finish', exc)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    def cell(value) -> str:
        return str(value).replace('|', '\\|').replace('\n', ' ')

    lines = ['| ' + ' | '.join(cell(header) for header in headers) + ' |',
             '| ' + ' | '.join('---' for _ in headers) + ' |']
    lines.extend('| ' + ' | '.join(cell(value) for value in row) + ' |' for row in rows)
    return '\n'.join(lines)


# --- The baseline run ------------------------------------------------------------------

def log_baseline_run(tracker: PipelineTracker, *, name: str, scores: Mapping[str, float],
                     steps: Sequence[int], training_reward_zero: bool) -> None:
    """Chart a baseline as its own run, job type ``baseline``, under the learners' metric names.

    ``scores`` is the baseline's ``validation_scalars`` mapping, every name beginning
    ``validation/``. Each is written unchanged at every environment step in ``steps``, so the
    constant lines overlay the learners' curves, which carry the same names at the same steps.
    ``training_reward_zero`` also writes 0.0 under ``TRAIN_REWARD_KEY`` at each step, the
    training reward of a policy whose lockstep reward is exactly zero.
    """
    if not scores:
        raise ValueError('a baseline run needs at least one score')
    for tag in scores:
        if not isinstance(tag, str) or not tag.startswith(_VALIDATION_PREFIX):
            raise ValueError(f'a baseline score is named {_VALIDATION_PREFIX}..., as the learners name it, '
                             f'not {tag!r}')
    steps = list(steps)
    if (not steps or not all(_is_int(step) and step >= 0 for step in steps)
            or any(later <= earlier for earlier, later in zip(steps, steps[1:]))):
        raise ValueError(f'steps must be a non-empty, strictly increasing list of non-negative integers, '
                         f'not {steps!r}')
    handle = tracker.start_run(name, 'baseline', {'steps': steps, 'training_reward_zero': training_reward_zero})
    try:
        for step in steps:
            values = dict(scores)
            if training_reward_zero:
                values[TRAIN_REWARD_KEY] = 0.0
            tracker.log_scalars(handle, step, values)
    finally:
        tracker.finish(handle)
