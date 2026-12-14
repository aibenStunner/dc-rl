"""Choosing each stage's winners from its validation reports, and the bars they must meet.

Ported from the locked A10 selections, ``a2_selection.py``, ``a10-c1-selection.py`` and
``a10-c2-selection.py`` under ``results/matched-evaluations/``:

* ``within_run``: A2's rule. Among the events that are strictly eligible (D4), the lowest
  restoration-adjusted bill, then the lowest maximum monthly grid peak, then the earlier
  event. The bill is the ``math.fsum`` of the months' ``restoration_adjusted_bill_c``.
  Every report must cover exactly the configured months, ``month_set_problem``, or it raises.
* ``check_export_matches_event``: the actors the runner exported equal the winning event's,
  byte for byte.
* ``prior_bar``: C1's prior-ready rule. Strictly eligible in every month, zero clamp steps,
  and a bill at most the learner's rule pairing plus a fraction of the all-noop sum.
* ``across_seeds``: A6's rule. Among run winners that pass, the lowest bill, then the lower
  peak, then the lower seed, then the earlier event.
* ``team_criteria``: C2's criteria a to c against a frozen comparator, used by the pair
  stages and the joint stage (D15).
* ``warmup_reproduces``: every warm-up report is within a tolerance of the comparator in
  every month.
* ``candidate_events`` and ``warmup_updates_validated``: which validations are candidates.
* ``replay_mismatches``: every key where a replayed summary differs from the original.

Money is in cents, sums use ``math.fsum``. Pure logic: nothing here launches or scores.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc.fixed_month_validation import ValidationResult
from harl.utils.validation_scalars import strict_eligible

# fmv's per-month clamp reading, the one C1 and C2 required to be zero.
CLAMP_KEY = 'episode/thermal/clamp_steps'
_DEMAND_KEY = 'episode/tariff/cost/demand_increment_c'
_PEAK_KEY = 'grid_peak_kw'


class ExportMismatch(Exception):
    """An exported actor is missing, extra, or differs from the winning event's file."""


@dataclass(frozen=True)
class RunWinner:
    """One run's winning validation event; ``bill_c`` and ``max_peak_kw`` span its months."""
    seed: int
    event: int
    bill_c: float
    max_peak_kw: float
    result: ValidationResult


@dataclass(frozen=True)
class BarOutcome:
    """The prior bar: ``met``, its ceiling in cents, and one reason per failed condition."""
    met: bool
    ceiling_c: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CriteriaOutcome:
    """Criteria a to c against a comparator; ``detail`` holds the per-month figures."""
    a: bool
    b: bool
    c: bool
    met: bool
    months_below: int
    detail: dict


def _finite(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _month_strict_eligible(case: Mapping, rules: Mapping) -> bool:
    """Strict eligibility of one month on its own, as the A10 scripts judged each month."""
    single = ValidationResult(event=0, cases=(case,), aggregate=fmv._aggregate_cases([case]))
    return strict_eligible(single, rules)


def _month_bill_c(case: Mapping) -> float:
    return float(fmv.restoration_adjusted_bill_c(case['summary']))


def load_validation_report(path: Path) -> ValidationResult:
    """A runner's ``validation.json`` as a ``ValidationResult``; its ``eligible`` flag is not kept."""
    path = Path(path)
    report = json.loads(path.read_text(encoding='utf-8'))
    missing = [key for key in ('event', 'cases', 'aggregate') if key not in report]
    if missing:
        raise ValueError(f'{path}: a validation report needs {missing}')
    event = report['event']
    if type(event) is not int:
        raise ValueError(f'{path}: event must be an integer, got {event!r}')
    if not isinstance(report['cases'], list) or not isinstance(report['aggregate'], dict):
        raise ValueError(f'{path}: cases must be a list and aggregate a mapping')
    return ValidationResult(event=event, cases=tuple(report['cases']), aggregate=report['aggregate'])


def month_set_problem(report: ValidationResult, months: Mapping[str, int]) -> str | None:
    """None when ``report`` covers exactly ``months``, label to init day, each month once; else what differs.

    A month missing, a month the configured set does not hold, a month reported twice and a month on another init
    day are each named. Nothing is judged on a report of other months, so every caller fails closed on one.
    """
    wanted = {str(name): day for name, day in months.items()}
    found = [(str(case.get('name')), case.get('init_day')) for case in report.cases]
    names = [name for name, _ in found]
    got = dict(found)
    problems = []
    missing = sorted(name for name in wanted if name not in got)
    if missing:
        problems.append(f'missing {missing}')
    extra = sorted(name for name in got if name not in wanted)
    if extra:
        problems.append(f'extra {extra}')
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        problems.append(f'{repeated} report more than once')
    moved = [name for name in sorted(wanted) if name in got and got[name] != wanted[name]]
    if moved:
        problems.append('init day differs for ' + ', '.join(f'{name}: {got[name]!r}, configured {wanted[name]!r}'
                                                            for name in moved))
    if not problems:
        return None
    return (f'event {report.event} covers months {sorted(set(names))}, not the configured {sorted(wanted)}: '
            + '; '.join(problems))


def within_run(seed: int, reports: Sequence[ValidationResult], rules: Mapping, *,
               months: Mapping[str, int]) -> RunWinner | None:
    """A2's rule over one run's candidate reports, or ``None`` when none is strictly eligible.

    ``months`` is the configured month set, label to init day. A report that does not cover exactly those months
    raises ``ValueError`` naming the seed, the event and both sets, so no winner is picked from it.
    """
    events = [report.event for report in reports]
    if len(set(events)) != len(events):
        raise ValueError(f'seed {seed}: each event may report once, got events {events}')
    for report in reports:
        problem = month_set_problem(report, months)
        if problem is not None:
            raise ValueError(f'seed {seed}: {problem}')
    scored = []
    for report in reports:
        if not strict_eligible(report, rules):
            continue
        bill_c = math.fsum(_month_bill_c(case) for case in report.cases)
        max_peak_kw = max(float(case['summary'][_PEAK_KEY]) for case in report.cases)
        scored.append(RunWinner(seed=seed, event=report.event, bill_c=bill_c, max_peak_kw=max_peak_kw,
                                result=report))
    if not scored:
        return None
    return min(scored, key=lambda winner: (winner.bill_c, winner.max_peak_kw, winner.event))


def check_export_matches_event(run_dir: Path, event: int) -> None:
    """Every ``models/actor_agent*.pt`` equals event ``event``'s own file, byte for byte.

    The event's actors are ``models/candidates/event-<event>/actor_agent*.pt``. An event
    without actors, an actor it saved that was not exported, an exported actor it did not
    save, and any differing byte raise ``ExportMismatch`` naming each file.
    """
    models = Path(run_dir) / 'models'
    event_dir = models / 'candidates' / f'event-{event}'
    saved = {path.name: path for path in event_dir.glob('actor_agent*.pt')}
    exported = {path.name: path for path in models.glob('actor_agent*.pt')}
    problems = []
    if not saved:
        problems.append(f'event {event} saved no actor_agent*.pt in {event_dir}')
    problems += [f'{name} of event {event} was not exported' for name in sorted(saved.keys() - exported.keys())]
    problems += [f'exported {name} is not one of event {event}\'s actors'
                 for name in sorted(exported.keys() - saved.keys())]
    problems += [f'exported {name} differs from event {event}\'s'
                 for name in sorted(saved.keys() & exported.keys())
                 if exported[name].read_bytes() != saved[name].read_bytes()]
    if problems:
        raise ExportMismatch(f'{run_dir}: ' + '; '.join(problems))


def prior_bar(winner: RunWinner, *, rule_pairing_c: float, all_noop_c: float, fraction: float,
              rules: Mapping, months: Mapping[str, int]) -> BarOutcome:
    """C1's prior-ready rule, ``a10-c1-selection.py:270-271``.

    Met when the winner's report covers exactly ``months``, the configured month set, every month is strictly
    eligible under ``rules``, the ``math.fsum`` of the months' ``episode/thermal/clamp_steps`` is 0 with no month
    missing it, and ``winner.bill_c`` is at most ``rule_pairing_c + fraction * all_noop_c``, the ceiling.
    """
    ceiling_c = rule_pairing_c + fraction * all_noop_c
    cases = winner.result.cases
    reasons = []
    problem = month_set_problem(winner.result, months)
    if problem is not None:
        reasons.append(problem)
    ineligible = [case['name'] for case in cases if not _month_strict_eligible(case, rules)]
    if not cases or ineligible:
        reasons.append(f'not strictly eligible in every month: {ineligible or "no month reported"}')
    unread = [case['name'] for case in cases if not _finite(case['summary'].get(CLAMP_KEY))]
    if unread:
        reasons.append(f'{CLAMP_KEY} is missing or not finite in {unread}')
    else:
        clamp_steps = math.fsum(case['summary'][CLAMP_KEY] for case in cases)
        if clamp_steps != 0:
            reasons.append(f'{clamp_steps:g} clamp steps over the months, not 0')
    if not winner.bill_c <= ceiling_c:
        reasons.append(f'bill {winner.bill_c} c is above the ceiling {ceiling_c} c')
    return BarOutcome(met=not reasons, ceiling_c=ceiling_c, reasons=tuple(reasons))


def across_seeds(winners: Sequence[RunWinner], passes: Callable[[RunWinner], bool]) -> RunWinner | None:
    """A6's rule: among the winners that pass, lowest bill, peak, seed, then event."""
    passing = [winner for winner in winners if passes(winner)]
    if not passing:
        return None
    return min(passing, key=lambda winner: (winner.bill_c, winner.max_peak_kw, winner.seed, winner.event))


def team_criteria(result: ValidationResult, *, comparator_month_c: Mapping[str, float],
                  comparator_demand_c: Mapping[str, float], rules: Mapping, min_months_below: int = 3,
                  demand_tolerance_c: float = 0.5) -> CriteriaOutcome:
    """Criteria a to c against a frozen comparator, as ``a10-c2-selection.py`` judges them.

    a. The ``math.fsum`` of the months' restoration-adjusted bills is below the comparator's,
       and at least ``min_months_below`` months are below the comparator's month.
    b. In every month the billed demand charge is at most the comparator's plus
       ``demand_tolerance_c``.
    c. Every month is strictly eligible under ``rules`` with zero clamp steps; a month
       without its clamp reading fails.

    Both comparators must name exactly the result's months. ``detail`` gives the sums and,
    per month, the bill, the comparator, whether it was below, both demand charges, strict
    eligibility and the clamp reading.
    """
    names = [case['name'] for case in result.cases]
    for label, comparator in (('comparator_month_c', comparator_month_c),
                              ('comparator_demand_c', comparator_demand_c)):
        if sorted(comparator) != sorted(names):
            raise ValueError(f'{label} names {sorted(comparator)}, the result has months {sorted(names)}')
    months = {}
    for case in result.cases:
        name, summary = case['name'], case['summary']
        bill_c, demand_c = _month_bill_c(case), float(summary[_DEMAND_KEY])
        clamp_steps = summary.get(CLAMP_KEY)
        months[name] = {
            'bill_c': bill_c,
            'comparator_c': comparator_month_c[name],
            'below': bill_c < comparator_month_c[name],
            'demand_c': demand_c,
            'comparator_demand_c': comparator_demand_c[name],
            'demand_not_above': demand_c <= comparator_demand_c[name] + demand_tolerance_c,
            'strict_eligible': _month_strict_eligible(case, rules),
            'clamp_steps': clamp_steps,
        }
    bill_c = math.fsum(month['bill_c'] for month in months.values())
    comparator_c = math.fsum(comparator_month_c[name] for name in names)
    months_below = sum(month['below'] for month in months.values())
    a = bool(names) and bill_c < comparator_c and months_below >= min_months_below
    b = bool(names) and all(month['demand_not_above'] for month in months.values())
    c = bool(names) and all(month['strict_eligible'] and _finite(month['clamp_steps']) and month['clamp_steps'] == 0
                            for month in months.values())
    detail = {'bill_c': bill_c, 'comparator_c': comparator_c, 'min_months_below': min_months_below,
              'demand_tolerance_c': demand_tolerance_c, 'months': months}
    return CriteriaOutcome(a=a, b=b, c=c, met=a and b and c, months_below=months_below, detail=detail)


def warmup_reproduces(reports: Sequence[ValidationResult], comparator_month_c: Mapping[str, float],
                      tolerance_c: float = 100.0) -> bool:
    """Every warm-up report holds the comparator's months, each within ``tolerance_c``.

    No report, a report whose months differ from the comparator's, or a month whose
    restoration-adjusted bill is further than ``tolerance_c`` from it, fails.
    """
    if not reports:
        return False
    for report in reports:
        names = [case['name'] for case in report.cases]
        if len(set(names)) != len(names) or sorted(names) != sorted(comparator_month_c):
            return False
        for case in report.cases:
            if not abs(_month_bill_c(case) - comparator_month_c[case['name']]) <= tolerance_c:
                return False
    return True


def _check_schedule(updates: int, eval_every: int, warmup_updates: int) -> None:
    for name, value, minimum in (('updates', updates, 1), ('eval_every', eval_every, 1),
                                 ('warmup_updates', warmup_updates, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer of at least {minimum}, got {value!r}')
    if warmup_updates >= updates:
        raise ValueError(f'warmup_updates {warmup_updates} leaves no update after it in {updates}')


def candidate_events(updates: int, eval_every: int, warmup_updates: int) -> list[int]:
    """The candidate validation events, 1 upward. Validations inside the warm-up are not counted."""
    _check_schedule(updates, eval_every, warmup_updates)
    return list(range(1, updates // eval_every - warmup_updates // eval_every + 1))


def warmup_updates_validated(updates: int, eval_every: int, warmup_updates: int) -> list[int]:
    """The updates whose validation falls inside the warm-up: records, never candidates."""
    _check_schedule(updates, eval_every, warmup_updates)
    return [eval_every * index for index in range(1, warmup_updates // eval_every + 1)]


def _same(original, replayed) -> bool:
    """Exact equality, recursing into mappings and sequences, so NaN never equals NaN."""
    if isinstance(original, Mapping) and isinstance(replayed, Mapping):
        return original.keys() == replayed.keys() and all(_same(original[key], replayed[key]) for key in original)
    if isinstance(original, (list, tuple)) and isinstance(replayed, (list, tuple)):
        return len(original) == len(replayed) and all(_same(a, b) for a, b in zip(original, replayed))
    return bool(original == replayed)


def replay_mismatches(original: Mapping, replayed: Mapping) -> list[str]:
    """One line per key that differs or is on one side only, naming it; empty when exact.

    Values compare with exact equality (``==``), so a one-ulp difference is reported and
    NaN equals nothing, NaN included. The records refuse non-finite numbers, so there is
    no non-finite marker to match.
    """
    lines = []
    for key in sorted(original.keys() | replayed.keys(), key=str):
        if key not in replayed:
            lines.append(f'{key}: only in the original ({original[key]!r})')
        elif key not in original:
            lines.append(f'{key}: only in the replay ({replayed[key]!r})')
        elif not _same(original[key], replayed[key]):
            lines.append(f'{key}: original {original[key]!r}, replay {replayed[key]!r}')
    return lines
