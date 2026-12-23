"""The report of one algorithm's run and the comparison across algorithms.

``build_report`` turns the verified records the stages wrote into one Markdown report for a supervisor: the
outcome first, then the scored sets, the stage figures, the pair chain, the gates, the overrides and the
disclosures. Most are fixed text. Two follow the run: the sentence on how the facility is cooled comes from the
cooling plant the run's environment config resolves to, and the off-policy step count, printed for an off-policy
algorithm only, comes from the run's own budget. ``write_report`` files it as ``<algo>/report.md`` and logs a
summary run. ``compare`` ranks the algorithms of one run id on the unseen workload trace.

Rules the module keeps:

- Read only. Building a report or a comparison writes, creates and prints nothing, and never runs or
  asks a stage. Only ``write_report`` writes, and only ``report.md`` and the summary run.
- Read only verified records. A record that is registered and changed, a smoke record in a real run and a
  real record in a smoke run raise ``PipelineStop`` naming the record. A record that is not there yet is
  shown as "not run yet", which is never an error.
- The unseen workload trace is never named, opened, read, hashed or listed here. The report gives the
  SHA-256 digest that ``run.json`` recorded, as the verdict file carries it.
- Money comes from cents through ``console.format_usd`` and nowhere else.
- The viewed months carry the label "previously viewed, not held out" once, in their heading. Below that
  heading the report never calls them held out.
- No dash and no parenthesis in prose or table cells. Record text that holds either is cleaned before it is shown.
- The pair chain reads the headline-carry rule from ``stages`` itself, so the report cannot hold a second
  definition of it.

Every bill is the modeled tariff bill plus the cost of refilling the battery to its starting charge. The
scorer's month bill is the one source for a frozen pair, a frozen trio and every other arm, and the gate's
own copy of a frozen figure is never mixed in.
"""
from __future__ import annotations

import datetime
import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from envs.sourced_cooling_plant import resolve_cooling_plant
from pipeline import config as pipeline_config
from pipeline import final, stages
from pipeline.config import (
    ALGORITHM_GROUPS,
    OFF_POLICY_GROUPS,
    PIPELINE_AGENTS,
    PipelineConfig,
    _algo_yaml,
    _training_budget,
    pair_stage_name,
    pipeline_env_args,
    smoke_off_policy_schedule,
    stage_kind,
    stage_learners,
    stage_names,
    workload_source_of,
)
from pipeline.console import format_usd
from pipeline.preflight import read_run_json
from pipeline.records import Manifest, RecordMismatch, SmokeRecord, _atomic_write, read_record
from pipeline.stages import PipelineContext, PipelineStop

REPORT_NAME = 'report.md'
SUMMARY_JOB = 'pipeline'

_STAGE = 'report'
_COMPARE = 'compare'
_HELDOUT, _VIEWED, _REHEARSAL = final._HELDOUT, final._VIEWED, final._REHEARSAL
_PRIOR_OF = stages._PRIOR_OF
_CHAIN_TRIO, _PRIORS_TRIO = final._CHAIN_TRIO, final._PRIORS_TRIO
_ALL_NOOP, _ALL_RULE = final._ALL_NOOP, final._ALL_RULE
_NOT_RUN = 'not run yet'
_NONE = 'none'
_WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight'}
_VIEWED_LABEL = 'previously viewed, not held out'
_HELDOUT_LABEL = 'unseen workload trace'
_REHEARSAL_LABEL = 'smoke rehearsal, not a test set'
_SMOKE_NOTE = 'A smoke run scores no test set.'
_RELAXED_TABLE_NOTE = ('A smoke run does not judge criteria a and b. The Below and Demand charge not above columns '
                       'are the readings they would have used, shown and not judged.')
_RELAXED_WINNERS_NOTE = ('This is a smoke run, so criteria a and b are not judged and criterion c asks only that '
                         'every month is strictly eligible. The best eligible winner of a pair or joint stage goes '
                         'forward whatever it bills, and the Overrides section says so.')

DISCLOSURES: tuple[str, ...] = (
    'The rules were calibrated in A10 beside the A8 battery, so they were chosen in a different pairing from '
    'the one the pipeline trains in.',
    'The learner floor is 5000 kW, where A9 step 2 and C2 used 5500 kW.',
    'The rule floor of 5000 kW, the 15 °C cooling rule and the learner floor were picked on the training trace. '
    'They stay fixed on the held-out trace, which is part of what the test measures.',
    'Peak-context headroom is computed under the setpoint hold, while the real cooling action can differ.',
    'The joint R runs all three reference actions, where C2 ran a frozen battery.',
    'Training months are drawn by the seeded wrapper.',
    'With one learner, happo and mappo both reduce to PPO. Under the shared settings of every generated config, '
    'their priors differ only in the yaml keys those settings leave alone.',
    'The hatrpo lr does not drive its policy step, which a conjugate gradient step and a line search size.',
    'The held-out trace tests unseen load only.',
    'The pair stages ran in the configured order, and partners change along the chain, so an agent trained '
    'beside a learning partner meets that partner as a rule or noop in the next stage. All three trained '
    'agents first meet in the joint stage.',
    'The pair stages are judged on the validation months only, and their effect on the test sets is read from '
    'the frozen chain trio against the frozen-priors trio.',
)

# Two more disclosures depend on the run, so ``disclosures_for`` builds them: how the facility is cooled, from the
# cooling plant the run's environment config resolves to, and the off-policy step count, from the run's own budget.
AIR_COOLED_DISCLOSURE = (
    'The facility is air-cooled: air-cooled chillers with a dry-cooler water economizer, from the sourced plant in '
    'envs/sourced_cooling_plant.py. It evaporates no water, so cooling water use is zero and the water metrics '
    'read 0 by design.')
WATER_COOLED_DISCLOSURE = (
    'The facility is water-cooled: water-cooled chillers with an open cooling tower and a tower water-side '
    'economizer, from the plant in envs/water_cooled_plant.py. Makeup water is reported as dc_water_usage and in '
    'the water metrics. Winter water use is overstated, because evaporation is all latent heat and no freeze '
    'protection is modelled. The limits of the plant are in sphinx/usage/water_cooled_plant.rst.')
LEGACY_COOLING_DISCLOSURE = (
    "The facility uses SustainDC's original cooling model, not the sourced plant. Its cooling water use reads 0 "
    "because the model's water estimate is an unsourced placeholder that nothing calls.")

# A job-source run adds one sentence on where its test jobs come from (job-level workload spec 9.10, decision 11).
# An observed trace's held-out portion is shorter than a year, so it loops onto the calendar; a generator's held-out
# portion is 365 days, mapped by second of the year, so it does not.
JOB_LOOPING_DISCLOSURE = (
    "Job portions loop onto the simulator's calendar. The test jobs are unseen, but the four test months replay "
    "most of one held-out portion at different phases, under different weather, carbon and tariffs, so they are "
    "not four independent job samples.")
JOB_GENERATOR_DISCLOSURE = (
    'The jobs come from the job-type generator, not an observed trace. The test jobs are new draws from the same '
    'generator spec as the training jobs. The 365-day held-out portion maps onto the calendar by second of the '
    'year, so each test month is scored on its own stretch of it, not on a replay at another phase.')
_JOB_DISCLOSURES = {'job_trace': JOB_LOOPING_DISCLOSURE, 'job_generator': JOB_GENERATOR_DISCLOSURE}


# --- Small helpers ---------------------------------------------------------------------------------

def _usd(cents: float, *, signed: bool = False) -> str:
    return format_usd(cents, signed=signed)


def _clean(text) -> str:
    """One line of record text with no dash, no parenthesis and no pipe, so it is safe in prose and in a cell."""
    text = re.sub(r'\s*[—–]\s*', ', ', str(text))
    text = text.replace('(', '').replace(')', '').replace('|', '/')
    return re.sub(r'\s+', ' ', text).strip()


def _join_and(items: Sequence) -> str:
    items = [str(item) for item in items]
    if len(items) <= 1:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _count_word(count: int) -> str:
    return _WORDS.get(count, str(count))


def _total_header(count: int) -> str:
    return f'{_count_word(count).capitalize()} month' + ('' if count == 1 else 's')


def _calendar_month(day: int) -> str:
    """The month a non-leap init day starts, ``0`` giving January."""
    return (datetime.date(2001, 1, 1) + datetime.timedelta(days=int(day))).strftime('%B')


def _ordered(months: Mapping) -> list[str]:
    """Month names in calendar order. ``months`` maps a name to its init day."""
    return [name for name, _ in sorted(months.items(), key=lambda item: item[1])]


def _gap_text(delta_c: float, reference: str) -> str:
    """``delta_c`` as "$40.00 less than the reference", or "the same as" when it rounds to nothing."""
    amount = _usd(abs(delta_c))
    if amount == _usd(0.0):
        return f'the same as {reference}'
    return f'{amount} {"less" if delta_c < 0 else "more"} than {reference}'


def _kw(value: float) -> str:
    return f'{value:,.0f} kW'


def _yes(flag) -> str:
    return 'yes' if flag else 'no'


def _paragraphs(items: Sequence[str]) -> list[str]:
    """``items`` as Markdown paragraphs: one blank line between them, so a renderer keeps them apart."""
    lines: list[str] = []
    for item in items:
        lines += [item, '']
    return lines[:-1]


def _table(headers: Sequence[str], rows: Sequence[Sequence]) -> list[str]:
    """A Markdown pipe table. Cells are cleaned, so a stray pipe or parenthesis cannot break the row."""
    lines = ['| ' + ' | '.join(_clean(header) for header in headers) + ' |',
             '| ' + ' | '.join('---' for _ in headers) + ' |']
    lines += ['| ' + ' | '.join(_clean(cell) for cell in row) + ' |' for row in rows]
    return lines


def _training_stages(cfg: PipelineConfig) -> list[str]:
    """Every stage that trains, in run order: the priors, the pair stages, then the joint stage."""
    return [name for name in stage_names(cfg) if stage_kind(name) in ('prior', 'pair', 'joint')]


def _set_names(ctx: PipelineContext) -> tuple[str, ...]:
    return (_REHEARSAL,) if ctx.smoke else (_HELDOUT, _VIEWED)


# --- Reading records ------------------------------------------------------------------------------

def _refuse_missing(ctx: PipelineContext, path: Path) -> None:
    """A registered record that is gone is an error. Absent and not registered stays "not run yet"."""
    rel = stages._rel(ctx, path)
    if not os.path.lexists(path) and ctx.manifest.sha256_of(rel) is not None:
        raise PipelineStop(_STAGE, f'record {rel} is registered but missing')


def _load(ctx: PipelineContext, path: Path) -> dict | None:
    """The record at ``path`` read against the manifest, or ``None`` when it is not there yet.

    A record that is registered and missing, registered and changed, or from the wrong kind of run raises
    ``PipelineStop`` naming it. One that is absent, or present and not registered, counts as not run yet.
    """
    _refuse_missing(ctx, path)
    return stages._verified_record(ctx, _STAGE, path)


def _baselines(ctx: PipelineContext) -> dict | None:
    """The shared baselines record and the month records it lists, read without registering anything.

    The record belongs to the run id, so another algorithm's manifest may not list it. It is read against
    this manifest when listed, and every month record it names must still have the SHA-256 it lists.
    """
    path = stages._baselines_path(ctx)
    if not os.path.lexists(path):
        return None
    rel = stages._rel(ctx, path)
    record = stages._read_verified(ctx, _STAGE, path, ctx.manifest.sha256_of(rel), f'record {rel}')
    stages._check_baseline_months(ctx, _STAGE, record)
    return record


def _check_frozen_figures(stage: str, record: Mapping | None, gate: Mapping | None) -> None:
    """The frozen pair's or frozen chain trio's scored figures, which the report prints, equal the transfer gate's,
    which the criteria judged, to the cent: against the gate record and against the comparator the record copied.

    A stage refuses to write a record where they differ, so only a record written without that check meets this.
    """
    kind = stage_kind(stage)
    if record is None or kind not in ('pair', 'joint'):
        return
    arm = 'frozen-pair' if kind == 'pair' else _CHAIN_TRIO
    scored = record['frozen'][arm]['validation']
    labels = list(record['months']['validation'])
    comparator = record['comparator']
    judged = {label: {'adjusted_bill_c': comparator['bill_c'].get(label), 'demand_c': comparator['demand_c'].get(label)}
              for label in labels}
    gaps = stages.frozen_figure_gaps(scored, judged, labels, keys=('adjusted_bill_c', 'demand_c'))
    if gate is not None:
        gaps = stages.frozen_figure_gaps(scored, gate['frozen_incoming'], labels) + gaps
    if gaps:
        raise PipelineStop(_STAGE, f'{stage}: the {arm} figures of the month scorer and of the transfer gate differ '
                                   'by a cent or more, so the report would print a figure other than the one the '
                                   'criteria judged: ' + '; '.join(dict.fromkeys(gaps)))


def _selection(ctx: PipelineContext, stage: str) -> dict | None:
    """The verified selection of ``stage``, a prior's from ``ctx.priors_from`` when that is set, else ``None``."""
    if not (stage_kind(stage) == 'prior' and ctx.priors_from is not None):
        _refuse_missing(ctx, stages._selection_path(ctx, stage))
    try:
        return stages.read_selection(ctx, stage)
    except FileNotFoundError:
        return None


def _gate(ctx: PipelineContext, stage: str) -> dict | None:
    if stage_kind(stage) == 'prior' and ctx.priors_from is not None:
        return None
    return _load(ctx, stages._gate_path(ctx, stage))


def _verdict(ctx: PipelineContext, name: str) -> dict | None:
    """The verdict of set ``name``, which must say it is that set's."""
    path = final._verdict_path(ctx, name)
    record = _load(ctx, path)
    if record is not None and record.get('set') != name:
        raise PipelineStop(_STAGE, f'record {stages._rel(ctx, path)} holds the {record.get("set")!r} verdict, '
                                   f'not the {name!r} one')
    return record


class _Facts:
    """Every record the report reads, each read once and verified. ``None`` marks a record not there yet."""

    def __init__(self, ctx: PipelineContext):
        self.ctx, self.cfg = ctx, ctx.cfg
        self.baselines = _baselines(ctx)
        self.stages = _training_stages(ctx.cfg)
        self.validation_months = len(stages._stage_months(ctx)[0])
        self.selections = {stage: _selection(ctx, stage) for stage in self.stages}
        self.gates = {stage: _gate(ctx, stage) for stage in self.stages}
        self.verdicts = {name: _verdict(ctx, name) for name in _set_names(ctx)}
        self.overrides = self._overrides()
        for stage in self.stages:
            _check_frozen_figures(stage, self.selections[stage], self.gates[stage])

    def _overrides(self) -> list[str]:
        """Every override any record carries, once each, in the order the stages ran."""
        records = [self.baselines] + [self.selections[stage] for stage in self.stages]
        records += [self.verdicts[name] for name in _set_names(self.ctx)]
        seen: list[str] = []
        for record in records:
            for text in (record or {}).get('overrides') or ():
                if text not in seen:
                    seen.append(text)
        return seen

    @property
    def pairs(self) -> list[str]:
        return [pair_stage_name(pair) for pair in self.cfg.pair_order]

    @property
    def priors(self) -> list[str]:
        return list(self.cfg.prior_order)


def _arm_total(arm: Mapping) -> float:
    return arm['adjusted_bill_c']


def _months_total(listing: Mapping, order: Sequence[str]) -> float:
    return math.fsum(listing[month]['adjusted_bill_c'] for month in order)


# --- Outcome --------------------------------------------------------------------------------------

def _best_validation_text(verdict: Mapping, months: int) -> str:
    """The best joint validation figure. ``months`` is how many validation months the run scores, one in smoke."""
    best = verdict['joint']['best_validation']
    if best is None:
        return 'No seed produced an eligible joint event.'
    return (f'Its best validation figures were seed {best["seed"]} event {best["event"]}, '
            f'{_count_word(months)} month{"" if months == 1 else "s"} {_usd(best["bill_c"])}, '
            f'largest peak {_kw(best["max_peak_kw"])}.')


def _no_joint_arm(facts: _Facts, verdict: Mapping) -> list[str]:
    return ['The joint stage found no eligible winner, so there is no joint arm. '
            + _best_validation_text(verdict, facts.validation_months)]


def _relaxed(criteria: Mapping) -> bool:
    """True for criteria a to c a smoke run relaxed, which their detail says; a record with no detail is not."""
    return bool((criteria.get('detail') or {}).get('relaxed'))


def _strict_text(criteria: Mapping) -> str:
    """What the real criteria a to c would have read for a smoke winner the relaxed criteria took."""
    strict = criteria['detail']['strict']
    failed = [name for name in 'abc' if not strict[name]]
    return 'it would meet them' if not failed else f'it would fail {_join_and(failed)}'


def _criteria_sentence(criteria: Mapping, months: int, subject: str = 'It') -> str:
    if _relaxed(criteria):
        if not criteria['met']:
            return (f'{subject} is not strictly eligible in every month, so it fails the relaxed smoke criteria '
                    'against the frozen chain trio.')
        return (f'{subject} is the best eligible winner under the relaxed smoke criteria against the frozen chain '
                f'trio, with {criteria["months_below"]} of {months} months below. Under the real criteria a to c, '
                f'{_strict_text(criteria)}.')
    if criteria['met']:
        return (f'{subject} meets criteria a to c against the frozen chain trio, with {criteria["months_below"]} of '
                f'{months} months below.')
    failed = [name for name in 'abc' if not criteria[name]]
    return f'{subject} does not meet criteria a to c against the frozen chain trio, failing {_join_and(failed)}.'


def _heldout_outcome(facts: _Facts, verdict: Mapping) -> list[str]:
    arms, months = verdict['arms'], len(verdict['months'])
    count = _count_word(months)
    noop, rule = _arm_total(arms[_ALL_NOOP]), _arm_total(arms[_ALL_RULE])
    lines = []
    if 'joint' in arms:
        joint, chain = _arm_total(arms['joint']), _arm_total(arms[_CHAIN_TRIO])
        headline = verdict['joint']['headline']
        lines.append(f'The joint headline, seed {headline["seed"]} event {headline["event"]}, bills {_usd(joint)} '
                     f'over the {count} test months on the {_HELDOUT_LABEL}. That is '
                     f'{_gap_text(joint - chain, "the frozen chain trio")}, {_gap_text(joint - noop, "all-noop")} '
                     f'and {_gap_text(joint - rule, "all-rule")}.')
        lines.append(_criteria_sentence(verdict['joint']['criteria'], months))
    else:
        lines += _no_joint_arm(facts, verdict)
    chain_arm = arms[_CHAIN_TRIO]
    if chain_arm['same_as']:
        lines.append('The frozen chain trio and the frozen-priors trio are the same three actors, scored once, so '
                     'every pair stage left the actors unchanged and the chain has no effect to read.')
    else:
        chain, priors = _arm_total(chain_arm), _arm_total(arms[_PRIORS_TRIO])
        lines.append(f'On the {_HELDOUT_LABEL}, the frozen chain trio bills {_usd(chain)} and the frozen-priors '
                     f'trio bills {_usd(priors)}, so the pair chain changed the bill by '
                     f'{_usd(chain - priors, signed=True)}.')
    bars = [f'the {prior} prior {"meets" if verdict["priors"][prior]["met"] else "does not meet"} its bar'
            for prior in facts.priors]
    lines.append(f'On the {_HELDOUT_LABEL}, {_join_and(bars)}.')
    return lines


def _viewed_outcome(verdict: Mapping | None) -> list[str]:
    if verdict is None or 'joint' not in verdict['arms']:
        return []
    arms = verdict['arms']
    joint, noop = _arm_total(arms['joint']), _arm_total(arms[_ALL_NOOP])
    return [f'On the previously viewed months the same joint headline bills {_usd(joint)}, '
            f'{_gap_text(joint - noop, "all-noop")}.']


def _outcome(facts: _Facts) -> list[str]:
    ctx = facts.ctx
    lines: list[str] = []
    if ctx.smoke:
        lines.append('This is a smoke run, a rehearsal of the machinery on the training trace. It scores no test '
                     f'set, so there is no result on the {_HELDOUT_LABEL}.')
    else:
        verdict = facts.verdicts[_HELDOUT]
        if verdict is None:
            ran = (['baselines'] if facts.baselines is not None else []) + [
                stage for stage in facts.stages if facts.selections[stage] is not None]
            waiting = [stage for stage in facts.stages if facts.selections[stage] is None]
            lines.append(f'The final stage has not run yet, so there is no result on the {_HELDOUT_LABEL}.')
            lines.append(f'Stages with a verified record: {_join_and(ran) or _NONE}.')
            lines.append(f'Not run yet: {_join_and(waiting + ["final"])}.')
        else:
            lines += _heldout_outcome(facts, verdict)
            lines += _viewed_outcome(facts.verdicts[_VIEWED])
    if facts.overrides:
        number = len(facts.overrides)
        lines.append(f'{_count_word(number).capitalize()} override{"" if number == 1 else "s"} '
                     f'{"was" if number == 1 else "were"} used. Read the Overrides section before relying on '
                     'these figures.')
    return ['## Outcome', ''] + _paragraphs(lines)


# --- The scored sets ------------------------------------------------------------------------------

def _arm_order(facts: _Facts, arms: Mapping) -> list[str]:
    """Shared arms, the priors, the trios, then the joint arm."""
    shared = [name for name in (_ALL_NOOP, _ALL_RULE) if name in arms]
    shared += sorted(name for name, arm in arms.items() if arm['kind'] == 'shared' and name not in shared)
    priors = [f'prior-{prior}' for prior in facts.priors if f'prior-{prior}' in arms]
    trios = [name for name in (_PRIORS_TRIO, _CHAIN_TRIO) if name in arms]
    return shared + priors + trios + (['joint'] if 'joint' in arms else [])


def _arm_label(verdict: Mapping, name: str) -> str:
    if name.startswith('prior-'):
        headline = verdict['priors'][name[len('prior-'):]]['headline']
        return f'{name} s{headline["seed"]} e{headline["event"]}'
    if name == 'joint':
        headline = verdict['joint']['headline']
        return f'joint s{headline["seed"]} e{headline["event"]}'
    return name


def _arms_table(facts: _Facts, verdict: Mapping) -> list[str]:
    arms, order = verdict['arms'], _ordered(verdict['months'])
    noop = _arm_total(arms[_ALL_NOOP])
    headers = (['Arm'] + [month.capitalize() for month in order]
               + [_total_header(len(order)), 'Versus all-noop', 'Largest peak', 'Eligible'])
    rows = []
    for name in _arm_order(facts, arms):
        arm = arms[name]
        rows.append([_arm_label(verdict, name)]
                    + [_usd(arm['months'][month]['adjusted_bill_c']) for month in order]
                    + [_usd(_arm_total(arm)), _usd(_arm_total(arm) - noop, signed=True), _kw(arm['max_peak_kw']),
                       _yes(arm['strict_eligible'])])
    return _table(headers, rows)


def _criteria_table(verdict: Mapping) -> list[str]:
    detail = verdict['joint']['criteria']['detail']['months']
    rows = [[month.capitalize(), _usd(detail[month]['bill_c']), _usd(detail[month]['comparator_c']),
             _yes(detail[month]['below']), _yes(detail[month]['demand_not_above'])]
            for month in _ordered(verdict['months'])]
    return _table(['Month', 'Joint', 'Frozen chain trio', 'Below', 'Demand charge not above'], rows)


def _bars_table(facts: _Facts, verdict: Mapping) -> list[str]:
    rows = []
    for prior in facts.priors:
        bar = verdict['priors'][prior]
        rows.append([prior, _usd(bar['bill_c']), f'{bar["rule_pairing_arm"]} {_usd(bar["rule_pairing_c"])}',
                     _usd(bar['ceiling_c']), 'met' if bar['met'] else 'not met'])
    return _table(['Prior', _total_header(len(verdict['months'])), 'Rule pairing', 'Ceiling', 'Bar'], rows)


def _crosscheck_line(verdict: Mapping) -> str:
    checks = [check for months in verdict['crosscheck'].values() for check in months.values()]
    worst = max(check['gap_c'] for check in checks)
    tolerance = max(check['tolerance_c'] for check in checks)
    return (f'The plain simulator path reproduced the shared arms on every month, largest gap {_usd(worst)}, '
            f'tolerance {_usd(tolerance)}.')


def _set_blocks(facts: _Facts, verdict: Mapping) -> list[str]:
    """The tables and notes every scored set carries: the arms, the joint criteria, the prior bars, the crosscheck."""
    lines = _arms_table(facts, verdict) + ['']
    lines.append('A negative figure under Versus all-noop is a saving against all-noop. The frozen-priors trio is the '
                 'three priors with no pair stage. The frozen chain trio is the three actors the pair chain ends on.')
    lines.append('')
    if verdict['joint']['criteria'] is None:
        lines += _no_joint_arm(facts, verdict) + ['']
    else:
        criteria = verdict['joint']['criteria']
        lines.append(_criteria_sentence(criteria, len(verdict['months']), 'The joint headline'))
        lines += [''] + _criteria_table(verdict) + ['']
        if _relaxed(criteria):
            lines += [_RELAXED_TABLE_NOTE, '']
    lines += _bars_table(facts, verdict) + ['', _crosscheck_line(verdict)]
    return lines


def _heldout_section(facts: _Facts) -> list[str]:
    lines = [f'## Held-out trace: {_HELDOUT_LABEL}', '']
    if facts.ctx.smoke:
        verdict = facts.verdicts[_REHEARSAL]
        lines += [_SMOKE_NOTE, '']
        if verdict is None:
            return lines + [f'The rehearsal has {_NOT_RUN}.']
        lines += [f'### {_REHEARSAL_LABEL.capitalize()}', '',
                  f'The figures below are the {_REHEARSAL_LABEL}. The final stage scored the smoke month on the '
                  'training trace to check its machinery.', ''] + _set_blocks(facts, verdict)
        return lines
    verdict = facts.verdicts[_HELDOUT]
    if verdict is None:
        return lines + [f'Not run yet. The final stage scores the surviving arms once on the {_HELDOUT_LABEL}.']
    lines += [f'Scored once on the {_HELDOUT_LABEL}. The SHA-256 of that trace, as the run recorded it, is '
              f'{verdict["trace_sha256"]}.', '']
    return lines + _set_blocks(facts, verdict)


def _viewed_section(facts: _Facts) -> list[str]:
    lines = [f'## Previously viewed months: {_VIEWED_LABEL}', '']
    if facts.ctx.smoke:
        return lines + [_SMOKE_NOTE, '', 'The smoke rehearsal is shown in the section above, under its own label.']
    verdict = facts.verdicts[_VIEWED]
    if verdict is None:
        return lines + ['Not run yet. The final stage scores the same months once on the training trace.']
    lines += ['The same months scored once on the training trace. Training drew months from that trace, so these '
              'figures are not a test. Set beside the unseen trace, they show how much of the result depends on '
              'load the learners saw.', '']
    return lines + _set_blocks(facts, verdict)


# --- Validation and selection months --------------------------------------------------------------

def _stage_listing(record: Mapping, which: str) -> Mapping | None:
    """The headline arm's months in ``which`` set from a stage's selection record, or ``None`` with no headline."""
    headline = record['headline']
    if headline is None:
        return None
    if which == 'validation':
        return record['seeds'][str(headline['seed'])]['winner']['months']
    return record['selection_readout']['months']


def _month_rows(facts: _Facts, which: str, arm_listing) -> list[list[str]]:
    """Rows for the stage figures of one set. ``arm_listing(label, source, listing)`` builds each row."""
    rows = []
    for stage in facts.stages:
        record = facts.selections[stage]
        kind = stage_kind(stage)
        if record is None:
            rows.append(arm_listing(stage, _NOT_RUN, None))
            continue
        if kind == 'pair':
            frozen = record['frozen']['frozen-pair'][which]
            rows.append(arm_listing(f'{stage} frozen incoming pair', 'scored frozen set', frozen))
        if kind == 'joint':
            for trio in (_CHAIN_TRIO, _PRIORS_TRIO):
                entry = record['frozen'][trio]
                if entry['same_as']:
                    continue
                rows.append(arm_listing(trio, 'scored frozen set', entry[which]))
        listing = _stage_listing(record, which)
        if listing is None:
            source = 'no eligible winner, carried its inputs' if kind == 'pair' else 'no eligible winner'
            rows.append(arm_listing(f'{stage} headline', source, None))
        else:
            headline = record['headline']
            rows.append(arm_listing(f'{stage} s{headline["seed"]} e{headline["event"]}', 'selection record', listing))
    return rows


def _months_section(facts: _Facts, which: str, title: str) -> list[str]:
    lines = [f'## {title}', '']
    baselines = facts.baselines
    if baselines is None:
        return lines + ['Not run yet. The baselines stage has not written its record.']
    months = baselines['months'][which]
    order = _ordered(months)
    noop = _months_total(baselines['arms'][_ALL_NOOP]['months'], order)
    total_header = _total_header(len(order))

    def build(name: str, source: str, listing: Mapping | None) -> list[str]:
        if listing is None:
            return [name, source] + [_NONE] * (len(order) + 2)
        total = _months_total(listing, order)
        return ([name, source] + [_usd(listing[month]['adjusted_bill_c']) for month in order]
                + [_usd(total), _usd(total - noop, signed=True)])

    rows = [build(arm, 'shared baselines record', baselines['arms'][arm]['months']) for arm in (_ALL_NOOP, _ALL_RULE)]
    rows += _month_rows(facts, which, build)
    notes = ['Each figure is the modeled tariff bill plus the cost of refilling the battery to its starting '
             'charge. Prior, pair and joint rows are the headline seed and event of that stage. Frozen rows are '
             "the scorer's adjusted month bill, from the scored frozen set, and never the transfer gate's copy."]
    if which == 'validation':
        names = [f'{month.capitalize() if i == 0 else month} is {_calendar_month(months[month])}'
                 for i, month in enumerate(order)]
        notes.append(_join_and(names) + '.')
    joint = facts.selections.get('joint')
    if joint is not None and joint['frozen'][_PRIORS_TRIO]['same_as']:
        notes.append('The frozen-priors trio is the same three actors as the frozen chain trio, so it is scored once.')
    lines += _paragraphs(notes) + ['']
    lines += _table(['Arm', 'Source'] + [month.capitalize() for month in order] + [total_header, 'Versus all-noop'],
                    rows)
    return lines


# --- Per-seed winners -----------------------------------------------------------------------------

def _bar_result(winner: Mapping, bar: Mapping) -> str:
    if bar['met']:
        return 'bar met'
    parts = []
    over = winner['bill_c'] > bar['ceiling_c']
    if over:
        parts.append(f'above the ceiling by {_usd(winner["bill_c"] - bar["ceiling_c"])}')
    if len(bar['reasons']) > (1 if over else 0):           # one reason per failed condition, whatever its wording
        parts.append('an eligibility or clamp check failed')
    return 'bar not met' + (f', {" and ".join(parts)}' if parts else '')


def _criteria_result(criteria: Mapping) -> str:
    if _relaxed(criteria):
        return 'smoke criteria relaxed, ' + ('eligible' if criteria['met'] else 'not eligible')
    if criteria['met']:
        return 'criteria met'
    return 'criteria not met, failed ' + _join_and([name for name in 'abc' if not criteria[name]])


def _seed_rows(facts: _Facts, stage: str, record: Mapping | None) -> list[list[str]]:
    if record is None:
        return [[stage, str(seed), _NOT_RUN, _NONE, _NONE, _NONE, 'no'] for seed in facts.cfg.seeds]
    kind, headline, rows = stage_kind(stage), record['headline'], []
    for seed in sorted(record['seeds'], key=int):
        entry = record['seeds'][seed]
        winner, chosen = entry['winner'], headline is not None and headline['seed'] == int(seed)
        if winner is None:
            rows.append([stage, seed, 'no eligible event', _NONE, _NONE, _NONE, _yes(chosen)])
            continue
        result = _bar_result(winner, entry['bar']) if kind == 'prior' else _criteria_result(entry['criteria'])
        rows.append([stage, seed, str(winner['event']), _usd(winner['bill_c']), _kw(winner['max_peak_kw']), result,
                     _yes(chosen)])
    return rows


def _winners_section(facts: _Facts) -> list[str]:
    lines = ['## Per-seed winners', '']
    span = f'{_count_word(facts.validation_months)} month'
    lines.append(f'A prior meets its bar when its {span} bill is at or below its ceiling, which is its rule '
                 'pairing plus a fraction of all-noop, and every month is strictly eligible with no clamp. '
                 f'Criteria a to c compare a pair or joint winner with the frozen comparator: a the {span} '
                 'bill is below it with enough months below, b the demand charge is never above it, and c every '
                 'month is strictly eligible with no clamp.')
    if facts.ctx.smoke:
        lines.append(_RELAXED_WINNERS_NOTE)
    lines.append('')
    rows = [row for stage in facts.stages for row in _seed_rows(facts, stage, facts.selections[stage])]
    lines += _table(['Stage', 'Seed', 'Event', _total_header(facts.validation_months), 'Largest peak', 'Result', 'Headline'], rows) + ['']
    for stage in facts.stages:
        record = facts.selections[stage]
        if record is None:
            continue
        checked = record['replay']['checked']
        lines.append(f'- {stage}: replay {"exact" if record["replay"]["exact"] else "not exact"} on {checked} seed '
                     f'winner{"" if checked == 1 else "s"}.')
    return lines


# --- Pair chain -----------------------------------------------------------------------------------

def _version_text(refs: Mapping, agents: Sequence[str], versions: Mapping) -> str:
    return ', '.join(f'{_PRIOR_OF[agent]} {stages._version(versions[agent])} from {refs[agent]["origin_stage"]} '
                     f'seed {refs[agent]["seed"]} event {refs[agent]["event"]}' for agent in agents)


def _carries_before(ctx: PipelineContext, stage: str, learners: Sequence[str]) -> dict[str, int]:
    """How many earlier pair stages handed on a headline for each agent, by the terminal's own rule."""
    try:
        return stages._headline_carries_before(ctx, stage, learners)
    except FileNotFoundError as error:
        raise PipelineStop(_STAGE, f'{stage} has a record but a stage before it has none: {error}') from error


def _pair_block(facts: _Facts, stage: str) -> list[str]:
    record = facts.selections[stage]
    lines = [f'### {stage}', '']
    if record is None:
        return lines + ['Not run yet.']
    notes = []
    learners = stage_learners(facts.cfg, stage)
    before = _carries_before(facts.ctx, stage, learners)
    headline = record['carry'] == 'headline'
    after = {agent: before[agent] + (1 if headline else 0) for agent in learners}
    notes.append(f'{stage} carried its {"headline" if headline else "inputs"}.')
    notes.append(f'Received: {_version_text(record["incoming"], learners, before)}.')
    notes.append(f'Left with: {_version_text(record["carried"], learners, after)}.')
    if headline:
        notes.append(f'Headline: seed {record["headline"]["seed"]} event {record["headline"]["event"]}.')
    elif facts.ctx.smoke:
        notes.append('No seed had a strictly eligible event, and a smoke run relaxes criteria a to c, so the '
                     'incoming pair went forward unchanged.')
    else:
        notes.append('No seed met criteria a to c against the frozen incoming pair, so the incoming pair went '
                     'forward unchanged.')
    return lines + _paragraphs(notes)


def _trios_block(facts: _Facts) -> list[str]:
    lines = ['### Frozen trios', '']
    joint = facts.selections['joint']
    if joint is None:
        return lines + ['Not run yet.']
    chain = _version_text(joint['frozen'][_CHAIN_TRIO]['actors'], PIPELINE_AGENTS,
                          _carries_before(facts.ctx, 'joint', PIPELINE_AGENTS))
    priors = _version_text(joint['frozen'][_PRIORS_TRIO]['actors'], PIPELINE_AGENTS, dict.fromkeys(PIPELINE_AGENTS, 0))
    if joint['same_actors']:
        return lines + [f'- Frozen chain trio, the same actors as the frozen-priors trio: {chain}.', '',
                        'The two trios are the same actors, so each is scored once.']
    return lines + [f'- Frozen chain trio: {chain}.', f'- Frozen-priors trio: {priors}.', '',
                    'The two trios differ.']


def _pair_section(facts: _Facts) -> list[str]:
    names = facts.pairs
    lines = ['## Pair chain', ''] + _paragraphs([
        f'Configured order: {", ".join(names)}.',
        'The pair stages are judged on the validation months only. Their effect on the test sets is read from '
        'the frozen chain trio against the frozen-priors trio, in the Outcome section.']) + ['']
    rows = []
    for order, stage in enumerate(names, 1):
        record = facts.selections[stage]
        if record is None:
            rows.append([str(order), stage, _NOT_RUN, _NOT_RUN])
        else:
            rows.append([str(order), stage, record['outcome'],
                         'its headline' if record['carry'] == 'headline' else 'its inputs'])
    lines += _table(['Order', 'Stage', 'Outcome', 'Carried'], rows) + ['']
    for stage in names:
        lines += _pair_block(facts, stage) + ['']
    return lines + _trios_block(facts)


# --- Gates, overrides, disclosures ----------------------------------------------------------------

def _gate_notes(stage: str, record: Mapping | None) -> str:
    if record is None:
        return _NONE
    notes = []
    if stage_kind(stage) == 'pair':
        if record['frozen']['frozen-pair']['strict_eligible']:
            notes.append('frozen incoming pair strictly eligible in every month')
        else:
            notes.append('frozen incoming pair not strictly eligible in every month, recorded and never gating')
    notes.append(f'replay {"exact" if record["replay"]["exact"] else "not exact"}')
    return ', '.join(notes)


def _gate_row(facts: _Facts, stage: str) -> list[str]:
    record, gate = facts.selections[stage], facts.gates[stage]
    prior = stage_kind(stage) == 'prior'
    kind = 'prior gate' if prior else 'transfer gate'
    reproduces = 'not applicable' if prior else (_NOT_RUN if record is None else _yes(record['warmup']['reproduces']))
    if gate is not None:
        passed = sum(1 for check in gate['checks'] if check['passed'])
        return [stage, kind, 'passed' if gate['passed'] else 'failed', f'{passed} of {len(gate["checks"])}',
                reproduces, _gate_notes(stage, record)]
    if record is not None and prior and facts.ctx.priors_from is not None:
        return [stage, kind, 'passed' if record['gate']['passed'] else 'failed', 'recorded in the source run',
                reproduces, _borrowed_note(record['priors_from'])]
    return [stage, kind, _NOT_RUN, _NOT_RUN, reproduces, _NONE]


def _borrowed_note(source: Mapping) -> str:
    """The Gates note of a prior taken with --priors-from: the source run, and whether its config and physics are
    this run's, from ``stages._foreign_provenance``. Disclosure only: the prior was taken either way."""
    config = "is the same as this run's" if source['config_sha256_equal'] else "differs from this run's"
    if source['physics_equal']:
        physics = "are the same as this run's"
    else:
        differ = list(source['physics_differ'])
        shown = ', '.join(differ[:5]) + (f' and {len(differ) - 5} more' if len(differ) > 5 else '')
        physics = (f"differ from this run's in {len(differ)} file{'' if len(differ) == 1 else 's'}: {shown}" if differ
                   else "could not be compared, because the source record holds no source digests")
    return (f'prior taken from run {source["run_id"]}, algorithm {source["algo"]}. Its config {config}. '
            f'Its physics source files {physics}')


def _gates_section(facts: _Facts) -> list[str]:
    rows = [_gate_row(facts, stage) for stage in facts.stages]
    return ['## Gates', ''] + _table(['Stage', 'Gate', 'Outcome', 'Checks passed', 'Warm-up reproduces', 'Notes'], rows)


def _overrides_section(facts: _Facts) -> list[str]:
    lines = ['## Overrides', '']
    if not facts.overrides:
        return lines + ['No overrides were used.']
    return lines + [f'- {_clean(text)}' for text in facts.overrides]


def resolve_run_cooling_plant(cfg, *, smoke: bool, stage: str = _STAGE) -> dict:
    """The cooling plant a run of ``cfg`` builds, resolved as the run resolves it.

    The environment arguments are the ones every gate and scorer of the run is built from, ``pipeline_env_args``
    over the run's own ``env_config``, and ``resolve_cooling_plant`` is the resolver the simulator applies to their
    ``cooling_plant`` block, defaults included. A config that cannot be read or resolved stops, under ``stage``:
    nothing guesses how the facility is cooled. ``train_pipeline.write_run_json`` records the result in
    ``run.json`` when a run is created.
    """
    try:
        args = pipeline_env_args(cfg, learners=list(stage_learners(cfg, 'joint')), workload_file=cfg.traces.train,
                                 smoke=smoke)
        return resolve_cooling_plant(args.get('cooling_plant'))
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise PipelineStop(stage, f'the cooling plant of {cfg.env_config} cannot be resolved, so the report cannot '
                                  f'say how the facility is cooled: {error}') from None


def _cooling_plant(ctx: PipelineContext) -> dict:
    """The cooling plant of the run: the block ``run.json`` recorded when the run was created.

    A ``run.json`` written before the block existed, or a run folder without one, falls back to resolving the run's
    ``env_config`` as it reads today. A recorded block the resolver refuses, or a ``run.json`` that cannot be read,
    stops the report.
    """
    if os.path.exists(ctx.run_root / 'run.json'):
        recorded = read_run_json(ctx.run_root)
        if 'cooling_plant' in recorded:
            try:
                return resolve_cooling_plant(recorded['cooling_plant'])
            except (TypeError, ValueError) as error:
                raise PipelineStop(_STAGE, f'the cooling plant run.json recorded cannot be resolved, so the report '
                                           f'cannot say how the facility is cooled: {error}') from None
    return resolve_run_cooling_plant(ctx.cfg, smoke=ctx.smoke)


def _plant_disclosure(ctx: PipelineContext) -> str:
    """The sentence for the run's plant: legacy model, sourced water-cooled tower, or sourced dry cooler."""
    plant = _cooling_plant(ctx)
    if plant['model'] == 'legacy':
        return LEGACY_COOLING_DISCLOSURE
    if plant['heat_rejection'] == 'cooling_tower':
        return WATER_COOLED_DISCLOSURE
    return AIR_COOLED_DISCLOSURE


def _off_policy_steps_disclosure(ctx: PipelineContext) -> str | None:
    """What the random fill adds to the steps of an off-policy seed, or None when the run is not off-policy.

    A seed consumes its budget's steps, ``updates x episode_length x n_rollout_threads``, plus the steps of the
    random fill: the yaml's ``train.warmup_steps`` in a real run, and the smoke schedule's in a smoke run
    (``smoke_off_policy_schedule``). Both come from the run's own budget and algorithm yaml, through the functions
    that build its seed configs.
    """
    if ALGORITHM_GROUPS.get(ctx.algo) not in OFF_POLICY_GROUPS:
        return None
    cfg, algo = ctx.cfg, ctx.algo
    stage_of = {'prior': f'prior-{cfg.prior_order[0]}', 'pair': pair_stage_name(cfg.pair_order[0]), 'joint': 'joint'}
    algo_args = _algo_yaml(algo)
    steps, fills = {}, set()
    try:
        for kind, stage in stage_of.items():
            budget = _training_budget(cfg, stage, ctx.smoke)
            steps[kind] = budget.updates * budget.episode_length * budget.n_rollout_threads
            fills.add(smoke_off_policy_schedule(budget, algo_args, algo=algo, stage=stage)['warmup_steps']
                      if ctx.smoke else algo_args['train']['warmup_steps'])
    except (OSError, KeyError, ValueError, yaml.YAMLError) as error:
        raise PipelineStop(_STAGE, f'the random fill of {algo} cannot be read from its yaml and the budget: '
                                   f'{error}') from None
    if len(fills) != 1:
        raise PipelineStop(_STAGE, f'the random fill of {algo} differs between stage kinds: {sorted(fills)}')
    (fill,) = fills
    if steps['pair'] == steps['joint']:
        groups = [('a prior stage', 'prior'), ('a pair or joint stage', 'pair')]
    else:
        groups = [('a prior stage', 'prior'), ('a pair stage', 'pair'), ('a joint stage', 'joint')]
    shares = [f'{100 * fill / steps[kind]:.1f}% more' for _, kind in groups]
    first = f'{shares[0]} environment steps than an on-policy seed in {groups[0][0]}'
    later = [f'{share} in {label}' for share, (label, _) in zip(shares[1:], groups[1:])]
    totals = _join_and([f'{steps[kind] + fill:,}' for _, kind in groups])
    return (f'An off-policy seed consumes {_join_and([first] + later)}, {totals} steps, because the off-policy '
            f'runners take {fill:,} extra random-fill steps.')


def _workload_source(ctx: PipelineContext) -> str:
    """``workload.source`` of the run's environment yaml, ``utilization`` when it sets none.

    The source digests pin that yaml, so it is the one the run trained on. A yaml that cannot be read stops the
    report: nothing guesses where the test jobs came from.
    """
    try:
        env = pipeline_config._load_yaml(pipeline_config.ROOT / ctx.cfg.env_config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise PipelineStop(_STAGE, f'the workload source of {ctx.cfg.env_config} cannot be read, so the report cannot '
                                   f'say where the test workload came from: {error}') from None
    return workload_source_of(env)


def disclosures_for(ctx: PipelineContext) -> list[str]:
    """Every disclosure of ``ctx``'s report, in order: the fixed ones, the plant sentence, the step count if any,
    and for a job workload source the sentence on where its test jobs come from."""
    items = list(DISCLOSURES) + [_plant_disclosure(ctx)]
    steps_item = _off_policy_steps_disclosure(ctx)
    items += [steps_item] if steps_item is not None else []
    job_item = _JOB_DISCLOSURES.get(_workload_source(ctx))
    return items + ([job_item] if job_item is not None else [])


def _disclosures_section(ctx: PipelineContext) -> list[str]:
    return ['## Disclosures', ''] + [f'- {item}' for item in disclosures_for(ctx)]


# --- The report -----------------------------------------------------------------------------------

def _render(facts: _Facts) -> str:
    ctx = facts.ctx
    sections = [
        [f'# Pipeline report for {ctx.algo}', '',
         f'Run {_clean(ctx.run_root.name)}, seeds {_join_and(facts.cfg.seeds)}.' + (' Smoke run.' if ctx.smoke else '')],
        _outcome(facts),
        _heldout_section(facts),
        _viewed_section(facts),
        _months_section(facts, 'validation', 'Validation months'),
        _months_section(facts, 'selection', 'Selection months'),
        _winners_section(facts),
        _pair_section(facts),
        _gates_section(facts),
        _overrides_section(facts),
        _disclosures_section(ctx),
    ]
    return '\n\n'.join('\n'.join(section) for section in sections) + '\n'


def build_report(ctx: PipelineContext) -> str:
    """The report of ``ctx``'s algorithm as Markdown. Read only, and the same records give the same bytes."""
    return _render(_Facts(ctx))


# --- Writing it, and the summary run ---------------------------------------------------------------

def _summary_rows(verdict: Mapping, facts: _Facts) -> list[list[str]]:
    arms = verdict['arms']
    noop = _arm_total(arms[_ALL_NOOP])
    return [[_arm_label(verdict, name), _usd(_arm_total(arms[name])), _usd(_arm_total(arms[name]) - noop, signed=True)]
            for name in _arm_order(facts, arms)]


def _summary_scalars(set_name: str, verdict: Mapping) -> dict[str, float]:
    scalars = {}
    for name, arm in verdict['arms'].items():
        scalars[f'report/{set_name}/{name}/total/adjusted_bill_usd'] = _arm_total(arm) / 100.0
        for month, entry in arm['months'].items():
            scalars[f'report/{set_name}/{name}/{month}/adjusted_bill_usd'] = entry['adjusted_bill_c'] / 100.0
    return scalars


def _log_summary(ctx: PipelineContext, facts: _Facts) -> None:
    """The pipeline level run: one table per scored set and the arms' bills as scalars, from the verdicts."""
    tracker = ctx.tracker
    handle = tracker.start_run(f'pipeline-{ctx.algo}', SUMMARY_JOB,
                               {'algo': ctx.algo, 'run_id': ctx.run_root.name, 'smoke': ctx.smoke})
    try:
        scalars = {}
        for set_name in _set_names(ctx):
            verdict = facts.verdicts[set_name]
            if verdict is None:
                continue
            scalars.update(_summary_scalars(set_name, verdict))
            tracker.log_table(handle, set_name, ['Arm', _total_header(len(verdict['months'])), 'Versus all-noop'],
                              _summary_rows(verdict, facts))
        if scalars:
            tracker.log_scalars(handle, 0, scalars)
    finally:
        tracker.finish(handle)


def write_report(ctx: PipelineContext) -> Path:
    """File the report as ``<algo>/report.md`` by atomic replace, log the summary run, and return the path."""
    facts = _Facts(ctx)
    path = ctx.algo_dir / REPORT_NAME
    _atomic_write(path, _render(facts).encode('utf-8'), 0o644)
    _log_summary(ctx, facts)
    return path


class ReportStage:
    """The last stage: write the report. It is done while the file equals what the records say."""
    name = _STAGE

    def done(self, ctx: PipelineContext) -> bool:
        """True when ``report.md`` exists and equals ``build_report``. It writes, creates and prints nothing."""
        path = ctx.algo_dir / REPORT_NAME
        if not os.path.lexists(path):
            return False
        return path.read_text(encoding='utf-8') == build_report(ctx)

    def run(self, ctx: PipelineContext) -> None:
        ctx.console.banner(_STAGE, ctx.algo, 'write')
        path = write_report(ctx)
        ctx.console.info(f'wrote {path.relative_to(ctx.run_root).as_posix()} and logged the summary run')


# --- Comparing algorithms --------------------------------------------------------------------------

def _stop(reason: str) -> PipelineStop:
    return PipelineStop(_COMPARE, reason)


def _check_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or run_id in ('', '.', '..') or '/' in run_id or os.sep in run_id:
        raise _stop(f'a run id is one folder name, not {run_id!r}')


def _is_smoke_run(run_root: Path, algo_dirs: Sequence[Path]) -> bool:
    """True when a record the run holds says it is smoke. The flag is all this reads."""
    candidates = [run_root / 'shared' / 'baselines' / 'record.json']
    for algo_dir in algo_dirs:
        candidates += sorted((algo_dir / 'stages').glob('*/selection.json'))[:1]
    for path in candidates:
        try:
            if read_record(path, allow_smoke=True)['smoke']:
                return True
        except (OSError, ValueError):
            continue
    return False


def _verified_verdicts(run_root: Path, algo_dir: Path) -> tuple[dict | None, str | None]:
    """``(verdicts by set, None)`` for a verified algorithm folder, or ``(None, reason)`` for one that is not."""
    manifest_path = algo_dir / 'manifest.json'
    if not manifest_path.is_file():
        return None, 'its manifest.json is missing, so nothing in the folder can be verified'
    try:
        manifest = Manifest.load_or_create(manifest_path)
    except ValueError:
        return None, 'its manifest.json does not parse'
    problems = manifest.verify_all(run_root)
    if problems:
        first = problems[0].split(':', 1)[0]
        state = ('is missing' if problems[0].endswith(': missing')
                 else 'cannot be read' if ': unreadable' in problems[0] else 'has changed')
        count = len(problems)
        return None, (f'{count} registered record{"" if count == 1 else "s"} do{"es" if count == 1 else ""} not '
                      f'verify, the first being {first}, which {state}')
    verdicts = {}
    for name in (_HELDOUT, _VIEWED):
        rel = (algo_dir / 'stages' / 'final' / f'verdicts-{name}.json').relative_to(run_root).as_posix()
        expected = manifest.sha256_of(rel)
        if expected is None or not (run_root / rel).is_file():
            return None, f'the final stage is missing, as {rel} is missing or not registered'
        try:
            verdicts[name] = read_record(run_root / rel, expected_sha256=expected, allow_smoke=False)
        except (RecordMismatch, SmokeRecord, ValueError, OSError):
            return None, f'{rel} does not verify'
    return verdicts, None


def _compare_row(rank: str, algo: str, verdict: Mapping) -> list[str]:
    arms = verdict['arms']
    noop = _arm_total(arms[_ALL_NOOP])
    if 'joint' in arms:
        joint = _arm_total(arms['joint'])
        headline = verdict['joint']['headline']
        joint_cells = [_usd(joint), _usd(joint - noop, signed=True), f'seed {headline["seed"]} event {headline["event"]}']
    else:
        joint_cells = [_NONE, _NONE, _NONE]
    return ([rank, algo] + joint_cells + [_usd(noop), _usd(_arm_total(arms[_ALL_RULE])),
                                          _usd(_arm_total(arms[_CHAIN_TRIO]))])


_COMPARE_HEADERS = ['Rank', 'Algorithm', 'Joint four months', 'Versus all-noop', 'Joint headline', 'All-noop',
                    'All-rule', 'Frozen chain trio']


def _rank_group(verdicts: Mapping[str, Mapping]) -> list[list[str]]:
    """Rows ranked by the joint headline's four month bill, lowest first, with the algorithms that have no joint last."""
    with_joint = sorted((name for name, verdict in verdicts.items() if 'joint' in verdict['arms']),
                        key=lambda name: (_arm_total(verdicts[name]['arms']['joint']), name))
    without = sorted(name for name, verdict in verdicts.items() if 'joint' not in verdict['arms'])
    rows = [_compare_row(str(rank), name, verdicts[name]) for rank, name in enumerate(with_joint, 1)]
    return rows + [_compare_row('no eligible joint', name, verdicts[name]) for name in without]


def compare(results_root: Path, run_id: str) -> str:
    """Rank the algorithms of one run id on the unseen workload trace. Read only.

    Each ``<results_root>/<run_id>/<algo>/`` folder is verified: its manifest, every record the manifest
    lists, and both final verdicts. Only verified algorithms are ranked, the discrete ones and the opt-in ones
    in separate tables, by the joint headline's four month adjusted bill, lowest first. An algorithm with
    no eligible joint comes last in its table. One that cannot be verified, or whose final stage is missing,
    is listed under Not ranked with the reason. ``PipelineStop`` when nothing can be ranked, and for a smoke run.
    """
    _check_run_id(run_id)
    run_root = Path(results_root) / run_id
    if not run_root.is_dir():
        raise _stop(f'run {run_id} has no folder under the results root')
    algo_dirs = sorted(path for path in run_root.iterdir() if path.is_dir() and path.name != 'shared')
    if not algo_dirs:
        raise _stop(f'run {run_id} holds no algorithm folder')
    if _is_smoke_run(run_root, algo_dirs):
        raise _stop(f'run {run_id} is a smoke run, which has no held-out set to rank on')

    ranked: dict[str, dict] = {}
    skipped: list[tuple[str, str]] = []
    for algo_dir in algo_dirs:
        algo = algo_dir.name
        if algo not in ALGORITHM_GROUPS:
            skipped.append((algo, 'it is not an algorithm the pipeline knows'))
            continue
        verdicts, reason = _verified_verdicts(run_root, algo_dir)
        if reason is not None:
            skipped.append((algo, reason))
        else:
            ranked[algo] = verdicts[_HELDOUT]
    if not ranked:
        raise _stop(f'run {run_id} has no algorithm that can be ranked: '
                    + '; '.join(f'{algo}, {_clean(reason)}' for algo, reason in skipped))
    digests = {verdict['trace_sha256'] for verdict in ranked.values()}
    if len(digests) > 1:
        raise _stop(f'run {run_id} scored its algorithms on different unseen traces, so they cannot be ranked together')

    lines = [f'# Cross-algorithm comparison for run {run_id}', '',
             f'Ranked by the joint headline four month bill on the {_HELDOUT_LABEL}, lowest first. Each bill is the '
             'modeled tariff bill plus the cost of refilling the battery. The shared arms and the frozen chain trio '
             'show what the joint headline beat.', '']
    discrete = sum(group != 'opt_in' for group in ALGORITHM_GROUPS.values())
    groups = (('Discrete algorithms', lambda group: group != 'opt_in',
               f'The {_count_word(discrete)} discrete algorithms are ranked together.'),
              ('Opt-in algorithms', lambda group: group == 'opt_in',
               'The opt-in algorithms act on continuous actions behind the three bin adapter. They are ranked '
               'among themselves and never against the discrete algorithms.'))
    for title, member, note in groups:
        lines += [f'## {title}', '', note, '']
        members = {algo: verdict for algo, verdict in ranked.items() if member(ALGORITHM_GROUPS[algo])}
        if members:
            lines += _table(_COMPARE_HEADERS, _rank_group(members)) + ['']
        else:
            lines += ['No algorithm of this group has a verified final stage in this run.', '']
    if skipped:
        lines += ['## Not ranked', ''] + [f'- {algo}: {_clean(reason)}.' for algo, reason in skipped] + ['']
    return '\n'.join(lines).rstrip('\n') + '\n'
