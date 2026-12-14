"""What the pipeline prints to the terminal and writes to ``pipeline.log``.

Formats follow the terminal sketch in the design spec: stage banners, gate lines, a live
per-seed progress block, selection tables, plain info lines and error lines. Everything
printed also goes to the log, one line at a time, behind an ISO timestamp and without any
ANSI escape code. Nothing here launches or scores a run; the pipeline hands it text and
``SeedProgress`` records, and ``read_seed_progress`` builds one such record from a seed's
files so the ``status`` command can show a run it does not touch.

Money is computed in cents everywhere else. Dollars appear only here, in display strings,
as cents divided by 100. ``format_usd`` rounds half away from zero to the whole cent.

Progress cadence. On a terminal the block is drawn again in place at every look. When the
output is not a terminal, the block prints only when some seed has crossed a multiple of 10
updates since the last look. The log gets a block on that same schedule whether or not the
output is a terminal, so it holds one block per 10 updates and no redraws.

The seed directory ``read_seed_progress`` reads, ``seed-<N>/``:

* ``train.log``, the seed run's standard output, where HARL's on-policy runner prints one
  line per update (``harl/common/base_logger.py``). The runner must write it unbuffered, or
  the log trails the run by several updates. The off-policy runners (hasac, had3qn) print no
  such line; see "Off-policy seeds" below.
* ``launch.json``, written by ``pipeline.launcher.launch_seed``: only an off-policy seed's
  pace reads it, for ``started``.
* The HARL run directory, at any depth below, whose ``models/candidates/event-<N>/``
  folders each hold one ``validation.json``. Warm-up reports are not candidates and are
  ignored, and ``last/last.json`` is not read, because it is written before validation runs.

Which event the line shows. The seed's best eligible event so far, with its bill, which is
the winner ``pipeline.selection.within_run`` picks from the reports on disk. When no report
is eligible, the newest report, with the reason it is not. It is not the newest event in
general: the runner deletes the folder of every eligible event outside its top
``retain_top_k``, so the latest event is often gone, and an older event on disk would show
as if it were the latest. The runner keeps every ineligible report, and it never deletes the
best eligible event, so the winner over what is on disk is the winner over the whole run.

How a seed's pace is read. The update line has no timestamp, but it carries the steps taken
so far and ``FPS``, the runner's own ``int(steps / seconds since the run started)``. The
seconds since the start are therefore ``steps / FPS``, to within the truncation: the true
rate lies in ``[FPS, FPS + 1)``, so ``FPS + 0.5`` is used, which leaves an error of at most
``0.5 / FPS`` of the elapsed time. One update takes the elapsed time divided by the updates
done. That is an average over the whole run, validation passes included, so the lumps that a
validation pass adds to single updates do not swing it. The ETA is ``now`` plus the updates
still to do at that pace. It ignores how far into the next update the run is, which is at
most one update of pace.

Off-policy seeds. The off-policy runners (hasac and had3qn) print no per-update line and carry no FPS.
Under fixed-month validation the one progress line they print is ``Env <env> Task <task> Algo <algo> Exp
<name> fixed-month validation at step S / N``, with `` (warm-up record)`` after it for a warm-up
validation, printed once per validation, just before it runs (``harl/runners/off_policy_base_runner.py``).
S is the training loop's environment steps so far and N is ``train.num_env_steps``, so the updates done are
``S x total_updates // N``. A log with no on-policy update line is read this way, and a log with one is read
exactly as before. The line moves once per ``eval_interval``, 10 updates in the thesis budget, not once per
update. The pace is the seconds from ``launch.json``'s ``started`` to the log's last write over the updates
done, so like the on-policy pace it is an average over the whole run: it includes the random buffer fill, a
warm-started had3qn's record before its first update and every earlier validation, which pull it above the
steady training pace in the first events. With no readable ``launch.json``, or a start after the last write,
the updates still show and the pace and ETA do not. A last line without its newline is not read, because
the runner may be midway through writing it, and a number cut short would give a wrong update count. The
had3qn record before the first update, ``fixed-month validation of the warm-started Q-networks``, names no
step and counts as update 0.

Which eligibility is shown. The report's own strict eligibility, never the runner's
``eligible`` flag. ``within_run`` applies ``harl.utils.validation_scalars.strict_eligible``
under the rules the caller passes as ``rules``, which must be the rules selection uses: the
stage's seed config, ``algo_args.eval.fixed_month_validation``, which ``pipeline.config``
writes (``_validation_block``). A real run turns every gate in ``pipeline.config._FMV_GATES``
on and puts no cap on the battery refill, and a smoke run turns the five gates off, so the
same clamped event is ``not eligible: N clamp steps`` in a real run and ``eligible`` in
smoke, as selection takes it. A caller with no rules, which is the case for a test of this
module, gets the real run's, ``_RULES`` below. The runner's flag does not require the four
gate readings to be present, so a month that never reported one would pass there and fail
here, in both kinds of run, which is what selection does. The bill is the ``math.fsum`` over
the months of fmv's ``restoration_adjusted_bill_c``, the figure selection ranks on.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from harl.envs.sustaindc import fixed_month_validation as fmv
from pipeline.config import _FMV_GATES
from pipeline.launcher import LAUNCH_NAME, TRAIN_LOG_NAME
from pipeline.selection import load_validation_report, within_run

# The log ``pipeline.launcher.launch_seed`` writes; defined there once.
SEED_LOG_NAME = TRAIN_LOG_NAME

_BANNER_WIDTH = 69
_MIN_BANNER_RULE = 3
_WEEKDAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')

# ECMA-48: an OSC string up to its terminator, a CSI sequence, or a two-character escape.
_ANSI = re.compile(r'\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
_UPDATE_LINE = re.compile(
    r'^Env .+ updates (\d+)/\d+ episodes, total num timesteps (\d+)/\d+, FPS (\d+)\.\s*$')
# The off-policy runner's one progress line (harl/runners/off_policy_base_runner.py), printed once per
# fixed-month validation: S environment steps of the training loop so far, of N in all.
_VALIDATION_LINE = re.compile(
    r'^Env .+ fixed-month validation at step (\d+) / (\d+)(?: \(warm-up record\))?\s*$')
_SEED_DIR = re.compile(r'seed-(\d+)')
_EVENT_DIR = re.compile(r'event-(\d+)')

# The rules a real run writes into every seed config (``pipeline.config._validation_block``), which a caller
# that passes no rules to ``read_seed_progress`` gets. A smoke run's seed config has the five gates off.
_RULES = {**{gate: True for gate in _FMV_GATES}, 'max_terminal_soc_restore_grid_kwh': None}
# Each gate, in the order the validator checks them: the aggregate reading that fails it, and
# what one unit of that reading is.
_GATE_READINGS = (
    ('require_zero_queue_overflow', 'episode/service/queue_overflow_forced_steps', 'queue overflow step'),
    ('require_zero_overdue_steps', 'episode/service/overdue_steps', 'overdue step'),
    ('require_zero_thermal_clamp_steps', 'episode/thermal/clamp_steps', 'clamp step'),
    ('require_zero_capacity_exceeded_steps', 'episode/thermal/capacity_exceeded_steps', 'capacity step'),
    ('require_zero_terminal_backlog', fmv.TERMINAL_BACKLOG_KEY, 'backlog task'),
)


def _check_gates(gates: Sequence[str]) -> None:
    """Refuse a gate list that has a gate with no reading to name, or a reading with no gate."""
    named = {gate for gate, _, _ in _GATE_READINGS}
    if named != set(gates):
        raise RuntimeError(f'pipeline/console.py names a reading for each fixed-month gate; the '
                           f'gates differ by {sorted(named ^ set(gates))}')


_check_gates(_FMV_GATES)


@dataclass
class SeedProgress:
    """One seed's progress: updates done, pace, ETA and the validation event it shows.

    ``min_per_update`` and ``eta`` are ``None`` until the log holds an update line, and
    ``eta`` stays ``None`` once the seed has done every update.

    ``last_event`` and ``last_bill_c`` are the seed's best eligible event so far and its four
    month bill, or the newest report and its bill when none is eligible. They are not the
    latest event: the runner deletes eligible events outside its top ``retain_top_k``.
    ``eligible`` says whether that event is eligible, and ``reason`` names the failed gates
    when it is not. All four are ``None`` until a validation report exists, and ``reason`` is
    ``None`` whenever the event is eligible.
    """
    seed: int
    update: int
    total_updates: int
    min_per_update: float | None
    eta: datetime | None
    last_event: int | None
    last_bill_c: float | None
    eligible: bool | None
    reason: str | None


# --- Money ---------------------------------------------------------------------

def format_usd(cents: float, *, signed: bool = False) -> str:
    """Cents as dollars, ``73602399.0`` giving ``$736,023.99``.

    The amount is rounded to the whole cent, half away from zero, exactly on the float as
    given, so half a cent rounds to one cent whatever its parity and the largest float
    below half a cent stays zero. A negative amount carries ``-``. With ``signed`` a
    positive amount carries ``+``. An amount that rounds to zero carries no sign.
    """
    value = float(cents)
    if not math.isfinite(value):
        raise ValueError(f'not an amount of money: {cents!r}')
    whole = int(Decimal(abs(value)).to_integral_value(rounding=ROUND_HALF_UP))
    sign = '' if whole == 0 else '-' if value < 0 else '+' if signed else ''
    dollars, rest = divmod(whole, 100)
    return f'{sign}${dollars:,}.{rest:02d}'


# --- Layout --------------------------------------------------------------------

def _strip_ansi(text: str) -> str:
    return _ANSI.sub('', text)


def _text_lines(text: str, first: str, rest: str) -> list[str]:
    """``text`` split into lines, the first behind ``first`` and the others behind ``rest``."""
    lines = str(text).splitlines() or ['']
    return [(first if index == 0 else rest) + line for index, line in enumerate(lines)]


def _columns(rows: Sequence[Sequence[str]], width: int) -> list[str]:
    """Rows as indented lines with every column as wide as its widest cell.

    A row shorter than ``width`` keeps its last cell as free text, so that cell runs on
    across the remaining columns and does not widen its own. The last cell of every row is
    left unpadded, so no line ends in spaces.
    """
    widths = [0] * width
    for row in rows:
        if len(row) > width:
            raise ValueError(f'a row of {len(row)} cells does not fit {width} columns: {list(row)!r}')
        counted = len(row) - 1 if len(row) < width else len(row)
        for index in range(counted):
            widths[index] = max(widths[index], len(row[index]))
    lines = []
    for row in rows:
        cells = [cell.ljust(widths[index]) for index, cell in enumerate(row[:-1])] + [row[-1]]
        lines.append('  ' + '  '.join(cells))
    return lines


def _progress_cells(progress: SeedProgress) -> list[str]:
    digits = len(str(progress.total_updates))
    cells = [f's{progress.seed}', f'update {progress.update:>{digits}}/{progress.total_updates}']
    cells.append('-' if progress.min_per_update is None else f'{progress.min_per_update:.1f} min/update')
    if progress.eta is not None:
        cells.append(f'ETA {_WEEKDAYS[progress.eta.weekday()]} {progress.eta:%H:%M}')
    else:
        cells.append('ETA done' if progress.update >= progress.total_updates else 'ETA -')
    if progress.last_event is None:
        cells.append('no validation yet')
        return cells
    cells.append(f'e{progress.last_event} {format_usd(progress.last_bill_c)}')
    if progress.eligible:
        cells.append('eligible')
    elif progress.eligible is False:
        cells.append(f'not eligible: {progress.reason}' if progress.reason else 'not eligible')
    return cells


# --- The console ---------------------------------------------------------------

class Console:
    """Prints to ``stream`` and appends the same lines, timestamped and plain, to ``log_path``.

    ``is_tty`` says whether ``stream`` is a terminal; ``None`` asks the stream. Only a
    terminal gets its progress block redrawn in place and keeps the caller's own ANSI codes.
    """

    def __init__(self, log_path: Path, *, stream=sys.stdout, is_tty: bool | None = None):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = stream
        if is_tty is None:
            isatty = getattr(stream, 'isatty', None)
            is_tty = bool(isatty()) if callable(isatty) else False
        self.is_tty = is_tty
        self._live = 0        # lines of progress block still on screen directly above the cursor
        self._decades = {}    # seed -> updates // 10 at the last look

    def _write(self, text: str) -> None:
        try:
            self._stream.write(text)
        except UnicodeEncodeError:
            # A stream that cannot show the rules and ticks gets '?' instead of killing the
            # run. The log is always UTF-8 and keeps them.
            self._stream.write(text.encode('ascii', 'replace').decode('ascii'))

    def _show(self, lines: Sequence[str]) -> None:
        for line in lines:
            self._write((line if self.is_tty else _strip_ansi(line)) + '\n')
        self._stream.flush()

    def _log(self, lines: Sequence[str]) -> None:
        stamp = datetime.now().astimezone().isoformat(timespec='seconds')
        with self.log_path.open('a', encoding='utf-8') as handle:
            for line in lines:
                handle.write(f'{stamp} {_strip_ansi(line)}\n')

    def _emit(self, lines: Sequence[str]) -> None:
        self._live = 0
        self._show(lines)
        self._log(lines)

    def banner(self, stage: str, algo: str, phase: str) -> None:
        head = f'════ {stage} · {algo} · {phase} '
        self._emit([head + '═' * max(_MIN_BANNER_RULE, _BANNER_WIDTH - len(head))])

    def check(self, passed: bool, text: str) -> None:
        self._emit(_text_lines(text, f'  {"✓" if passed else "✗"} ', '    '))

    def info(self, text: str) -> None:
        self._emit(_text_lines(text, '  ', '  '))

    def error(self, text: str) -> None:
        self._emit(_text_lines(text, '  ERROR: ', '  '))

    def table(self, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        if not headers:
            raise ValueError('a table needs at least one column')
        self._emit(_columns([list(headers), *[list(row) for row in rows]], len(headers)))

    def _crossed(self, lines: Sequence[SeedProgress]) -> bool:
        """Whether any seed is in a later block of 10 updates than at the last look."""
        crossed = False
        for line in lines:
            decade = line.update // 10
            if decade > self._decades.get(line.seed, 0):
                crossed = True
            self._decades[line.seed] = decade
        return crossed

    def progress(self, lines: Sequence[SeedProgress]) -> None:
        if not lines:
            return
        cells = [_progress_cells(line) for line in lines]
        block = _columns(cells, max(len(row) for row in cells))
        crossed = self._crossed(lines)
        if self.is_tty:
            if self._live:
                self._write(f'\x1b[{self._live}A\r\x1b[J')
            self._show(block)
            self._live = len(block)
        elif crossed:
            self._show(block)
        if crossed:
            self._log(block)


# --- One seed's progress, from its files ----------------------------------------

def _last_update(log: Path) -> tuple[int, int, int] | None:
    """``(update, steps, fps)`` of the highest-numbered update line in ``log``, if it has one."""
    try:
        text = log.read_text(encoding='utf-8', errors='replace')
    except FileNotFoundError:
        return None
    found = None
    for line in text.splitlines():
        match = _UPDATE_LINE.match(line)
        if match:
            update, steps, fps = (int(group) for group in match.groups())
            if found is None or update >= found[0]:
                found = (update, steps, fps)
    return found


def _last_validation_line(log: Path) -> tuple[int, int] | None:
    """``(steps, num_env_steps)`` of the furthest off-policy validation line in ``log``, if it has one.

    Only a line that ends in a newline counts: the runner prints it in one write and the newline in
    another, and a reader that catches it between them, or a write cut short, must not read half a number.
    """
    try:
        text = log.read_text(encoding='utf-8', errors='replace')
    except FileNotFoundError:
        return None
    lines = text.splitlines()
    if text and not text.endswith(('\n', '\r')):
        lines = lines[:-1]
    found = None
    for line in lines:
        match = _VALIDATION_LINE.match(line)
        if match:
            steps, total = (int(group) for group in match.groups())
            if total > 0 and (found is None or steps >= found[0]):
                found = (steps, total)
    return found


def _seconds_since_launch(seed_dir: Path) -> float | None:
    """Seconds from the seed's ``started`` in ``launch.json`` to the last write of its log, or ``None``.

    ``None`` when either is missing or unreadable, or the log was last written no later than the start.
    """
    try:
        launch = json.loads((seed_dir / LAUNCH_NAME).read_text(encoding='utf-8'))
        started = datetime.fromisoformat(launch['started']).timestamp()
        written = (seed_dir / SEED_LOG_NAME).stat().st_mtime
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return written - started if written > started else None


def _candidate_reports(seed_dir: Path) -> list:
    """Every candidate report on disk that can be read, one per ``event-<N>`` folder.

    A report that cannot be read yet, one the runner is still writing, is left out for now.
    """
    reports = []
    for path in seed_dir.glob('**/models/candidates/event-*/validation.json'):
        if _EVENT_DIR.fullmatch(path.parent.name) is None:
            continue
        try:
            reports.append(load_validation_report(path))
        except (OSError, ValueError):
            continue
    return reports


def _count(value: float) -> str:
    return f'{int(value):,}' if float(value).is_integer() else f'{value:.1f}'


def _failure_reason(report, rules: Mapping) -> str:
    """The failed gates with their counts, or that a gate reading is missing.

    Only a gate that is on in ``rules`` can fail a report, so a gate that is off is never named: in smoke, where
    every gate is off, a report is ineligible only for a missing reading.
    """
    named = []
    for gate, key, noun in _GATE_READINGS:
        if not rules.get(gate):
            continue
        value = report.aggregate.get(key)
        if isinstance(value, (int, float)) and value > 0:
            named.append(f'{_count(value)} {noun}{"" if value == 1 else "s"}')
    return ', '.join(named) or 'gate reading missing'


def read_seed_progress(seed_dir: Path, *, total_updates: int, now: datetime,
                       rules: Mapping | None = None) -> SeedProgress:
    """Read one seed's pace from its log and its best event from its validation reports.

    ``seed_dir`` is named ``seed-<N>``. A seed that has not started, no folder or no log
    yet, has done 0 updates and has nothing else to show. ``total_updates`` is the budget
    the caller holds; the runner's own total in the log is not used, except that an
    off-policy seed's step count is read against its own ``num_env_steps`` (see the module
    docstring, "Off-policy seeds"). ``rules`` are the fixed-month validation rules selection
    judges with, the stage's seed config's; ``None`` means the real run's. The months are the
    ``cases`` those rules list. Rules without ``cases`` take the newest report's own months, which
    only this display does: selection always passes the configured set. A report on other months
    shows as not eligible, with the reason.

    ``last_event`` and ``last_bill_c`` are the best eligible event so far, the
    ``within_run`` winner over the reports on disk, or the newest report when none is
    eligible, with ``reason`` naming what failed. They are not the latest event, because the
    runner deletes the folder of an eligible event that falls outside its top
    ``retain_top_k``.
    """
    seed_dir = Path(seed_dir)
    named = _SEED_DIR.fullmatch(seed_dir.name)
    if named is None:
        raise ValueError(f'{seed_dir}: a seed folder is named seed-<N>')
    seed = int(named.group(1))
    update, min_per_update, eta = 0, None, None
    last = _last_update(seed_dir / SEED_LOG_NAME)
    if last is not None:
        update, steps, fps = last
        if update > 0 and fps > 0:
            seconds = steps / (fps + 0.5) / update
            min_per_update = seconds / 60
            if update < total_updates:
                eta = now + timedelta(seconds=(total_updates - update) * seconds)
    else:
        # No on-policy update line: an off-policy seed, which prints one line per validation instead.
        validated = _last_validation_line(seed_dir / SEED_LOG_NAME)
        if validated is not None:
            steps, total_steps = validated
            update = steps * total_updates // total_steps
            elapsed = _seconds_since_launch(seed_dir)
            if update > 0 and elapsed is not None:
                seconds = elapsed / update
                min_per_update = seconds / 60
                if update < total_updates:
                    eta = now + timedelta(seconds=(total_updates - update) * seconds)
    event = bill_c = eligible = reason = None
    rules = _RULES if rules is None else rules
    reports = _candidate_reports(seed_dir)
    if reports:
        newest = max(reports, key=lambda report: report.event)
        cases = rules.get('cases')
        months = ({str(name): day for name, day in cases} if cases
                  else {case.get('name'): case.get('init_day') for case in newest.cases})
        try:
            winner, problem = within_run(seed, reports, rules, months=months), None
        except ValueError as error:
            winner, problem = None, str(error)
        if winner is None:
            shown, eligible = newest, False
            reason = problem if problem is not None else _failure_reason(newest, rules)
        else:
            shown, eligible, reason = winner.result, True, None
        event = shown.event
        bill_c = math.fsum(fmv.restoration_adjusted_bill_c(case['summary']) for case in shown.cases)
    return SeedProgress(seed=seed, update=update, total_updates=total_updates,
                        min_per_update=min_per_update, eta=eta, last_event=event, last_bill_c=bill_c,
                        eligible=eligible, reason=reason)
