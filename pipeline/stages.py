"""The stages of the thesis pipeline: baselines, the three prior stages, the three pair stages and the joint stage.

A stage knows whether it is already done, judged from verified records, and how to run itself from
its gate to its selection record. ``run_stages`` walks a list of stages in order, and
``build_training_stages`` builds that list in ``stage_names`` order. Task 14 adds the final stage.

Records. Everything a stage writes is a write-once record, read only, registered in the algorithm's
manifest right after it is written. Manifest paths are relative to ``ctx.run_root``, so a record is
``<algo>/stages/<stage>/selection.json`` and a shared one is ``shared/baselines/record.json``.

* A stage is done when its ``selection.json`` exists, is registered, matches the registered SHA-256,
  is a smoke record only in a smoke run, and carries the same inputs as today: the config SHA-256,
  the algorithm and every source digest. A different input raises ``InputMismatch`` naming it. A
  pair or joint stage also needs the record's ``incoming`` actors to equal what the lineage folds to
  today, with every actor file intact. ``done`` also folds the record's overrides into
  ``ctx.overrides``, so a resumed run keeps writing them.
* A record that exists but is not registered comes from a crash between the write and the
  registration. ``done`` is false for it, and ``run`` moves it aside with ``move_aside`` and writes
  it again. A gate record is registered only once it has passed, so a failed gate is a diagnostic
  that the next attempt moves aside.
* ``config_sha256`` is the SHA-256 of the canonical JSON of the frozen ``PipelineConfig`` the
  context holds, not of the yaml bytes. ``source_digests`` is ``pipeline.config.source_digests`` over the
  context's config. A stage captures its inputs when it starts, and ``_write_record`` stops, writing nothing,
  when the source digests changed before the write.

Stage flow. A prior stage: gate, three seeds in parallel under ``seed_interrupt_guard``, clean
exits, ``within_run`` and the export check, ``prior_bar`` against the rule pairing from the
baselines, ``across_seeds``, a replay of every run winner one month per child, the headline's
selection-month readout, ``selection.json``. A pair stage folds the lineage for its two learners
and verifies their files, scores the frozen incoming pair beside the third agent's partner, builds
the seed configs from the two incoming actors, runs the transfer gate, trains with a critic
warm-up, checks the warm-up reports against the gate's frozen figures, judges criteria a to c,
replays every run winner, and hands on the headline's two actors when it meets the criteria or the
incoming pair unchanged when nothing does. The joint stage first folds the lineage, scores the
frozen chain trio, and the frozen priors trio unless ``same_actors`` finds it equal, then runs as a
pair stage does with all three agents and no carry.

Why the frozen set is scored before the gate. A seed config carries its reference lines, and the
gate pins each config's SHA-256, so the lines must exist before the gate runs. The frozen
incoming set is therefore scored through ``ctx.scorer`` first. The criteria comparators still come
from the gate record, as the plan says; the two figures come from the same wrapper, and
``check_frozen_figures`` stops the stage after the gate, before any seed trains, when a month's bill,
adjusted bill or demand charge differs between them by a cent or more. The report checks the same.

Lineage errors. A pair stage lets ``LineageMissing`` through unchanged, so ``--from-stage`` past a
pair stage that never ran refuses with the missing stage's name. Every other lineage error, and
every one in the joint stage, becomes a ``PipelineStop`` naming the stage that stopped.

Months. A real run uses the config's four validation and four selection months. A smoke run uses
``cfg.smoke.months`` and the first selection month, so the selection readout is still exercised.

Criteria a to c in smoke. A smoke policy is barely trained, so it bills more than the frozen set it started
from, and the criteria could never hold; the pair and joint headline paths would then never run on the lab.
``judge_team_criteria`` and ``effective_team_terms`` are the one place that decides what criteria a to c are
in a run, and every reader goes through them: this module, the final stage's verdicts and the report. A real
run gets the config's criteria, byte for byte. A smoke run gets relaxed ones, so the best strictly eligible
winner goes forward, and ``SMOKE_CRITERIA_NOTE`` goes into every record's overrides.

Seams a test may replace, all on this module: ``run_prior_gate``, ``run_transfer_gate``,
``source_digests``, ``log_baseline_run`` and ``POLL_S``.

The real gates start a spawn pool, so whatever calls ``run_stages`` must do it under
``if __name__ == '__main__'``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from gymnasium import spaces

from harl.algorithms.actors import ALGO_REGISTRY
from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc.fixed_month_validation import ValidationResult, month_steps
from harl.envs.sustaindc.partner_rules import NOOP_ACTIONS
from harl.envs.sustaindc.pipeline_env import PIPELINE_AGENTS
from harl.utils.action_adapters import three_bin_space
from harl.utils.validation_scalars import validation_scalars
from pipeline.config import (
    AGENT_OF_PRIOR,
    ALGORITHM_GROUPS,
    OFF_POLICY_GROUPS,
    PRIORS,
    ROOT,
    PipelineConfig,
    check_entropy_schedule_scope,
    entropy_schedule_record,
    expected_last_event,
    pair_stage_name,
    action_adapter_of,
    pipeline_env_args,
    seed_config,
    physics_digests,
    source_digests,
    stage_kind,
    stage_learners,
    stage_names,
)
from pipeline.console import Console, format_usd, read_seed_progress
from pipeline.gates import NATIVE_OBS_DIM, _gate_months, run_prior_gate, run_transfer_gate
from pipeline.launcher import (
    SeedOnOtherHost,
    SeedStillRunning,
    clean_exit,
    harl_run_dir,
    launch_config_sha256,
    launch_seed,
    prepare_seed_dir,
    score_parallel,
    seed_interrupt_guard,
    terminate_seeds,
    wait_for_seeds,
)
from pipeline.lineage import (
    ActorRef,
    CarryOutcome,
    LineageError,
    LineageMissing,
    carry,
    headline_refs,
    incoming_actors,
    same_actors,
    verify_actor_files,
)
from pipeline.records import (
    Manifest,
    RecordMismatch,
    SmokeRecord,
    move_aside,
    read_record,
    sha256_file,
    write_record,
)
from pipeline.selection import (
    CLAMP_KEY,
    CriteriaOutcome,
    ExportMismatch,
    RunWinner,
    across_seeds,
    check_export_matches_event,
    load_validation_report,
    prior_bar,
    replay_mismatches,
    team_criteria,
    warmup_reproduces,
    warmup_updates_validated,
    within_run,
)
from pipeline.tracking import PipelineTracker, log_baseline_run, seed_logger_args

# Seconds between looks at the running seeds. Tests shorten it.
POLL_S = 30.0

_BILL_KEY = 'episode/tariff/cost/total_c'
_DEMAND_KEY = 'episode/tariff/cost/demand_increment_c'
_PEAK_KEY = 'grid_peak_kw'
_SHARED = 'shared'
_BASELINES = 'baselines'
_ALL_NOOP, _ALL_RULE = 'all-noop', 'all-rule'
_CHAIN_TRIO, _PRIORS_TRIO = 'frozen-chain-trio', 'frozen-priors-trio'
_FROZEN_PAIR = 'frozen-pair'
_PRIOR_OF = {agent: prior for prior, agent in AGENT_OF_PRIOR.items()}
_MODES = ('noop', 'rule')
_OVERRIDE_UNREADY = 'continue-on-unready-prior'
_ASIDE_NOTE = 'was written but never registered, so it was moved aside and is written again'


# --- Errors -------------------------------------------------------------------------

class PipelineStop(RuntimeError):
    """The pipeline stops, with a named reason. The message names the stage, the seed or month, and why."""

    def __init__(self, stage: str, reason: str, *, seed: int | None = None, month: str | None = None):
        where = stage
        if seed is not None:
            where += f' seed {seed}'
        if month is not None:
            where += f' month {month}'
        super().__init__(f'{where}: {reason}')
        self.stage, self.reason, self.seed, self.month = stage, reason, seed, month


class InputMismatch(PipelineStop):
    """A record's input differs from today's. ``input`` names it: ``source_digests``, ``config_sha256``,
    ``algo`` or ``incoming``."""

    def __init__(self, stage: str, name: str, reason: str):
        super().__init__(stage, f'input {name} differs from the one its record was written with: {reason}')
        self.input = name


class PriorFamilyMismatch(PipelineStop):
    """``--priors-from`` names a prior whose actor class is not this algorithm's."""


# --- Context and protocol ---------------------------------------------------------------

@dataclass
class PipelineContext:
    """What every stage reads. ``manifest`` is the one ``Manifest`` of this algorithm's run, held for the whole run.

    ``priors_from`` is another algorithm's run directory, ``<run-id>/<algo>``, whose prior
    selections this run reuses. ``scorer`` takes ``(requests, outs, workers=...)`` as
    ``pipeline.launcher.score_parallel`` does. The tracker's mode and group are the W&B mode
    and the pipeline run id the stages hand to every seed. ``allow_continuous_adapter`` is the
    command line's ``--allow-continuous-adapter``, handed to every ``seed_config`` the stages
    build, so an ``opt_in`` algorithm runs only when the person asked for the adapter.
    """
    run_root: Path
    algo_dir: Path
    cfg: PipelineConfig
    algo: str
    console: Console
    tracker: PipelineTracker
    manifest: Manifest
    smoke: bool
    workers: int
    continue_on_unready_prior: bool
    priors_from: Path | None
    trainer: Sequence[str]
    scorer: Callable = score_parallel
    overrides: list[str] = field(default_factory=list)
    allow_continuous_adapter: bool = False


class Stage(Protocol):
    name: str

    def done(self, ctx: PipelineContext) -> bool: ...

    def run(self, ctx: PipelineContext) -> None: ...


def run_stages(ctx: PipelineContext, stages: Sequence[Stage], *, from_stage: str | None,
               until_stage: str | None) -> None:
    """Run each stage from ``from_stage`` to ``until_stage``, both included, skipping the ones that are done."""
    names = [stage.name for stage in stages]
    for label, wanted in (('--from-stage', from_stage), ('--until-stage', until_stage)):
        if wanted is not None and wanted not in names:
            raise PipelineStop('run', f'{label} names {wanted!r}, which is not one of the stages {names}')
    first = names.index(from_stage) if from_stage is not None else 0
    last = names.index(until_stage) if until_stage is not None else len(names) - 1
    if first > last:
        raise PipelineStop('run', f'--from-stage {from_stage} comes after --until-stage {until_stage}')
    cfg = getattr(ctx, 'cfg', None)          # train_pipeline._validate_bounds passes a context without one
    if getattr(cfg, 'entropy_schedules', None):
        try:
            check_entropy_schedule_scope(cfg, names[first:last + 1])
        except ValueError as error:
            raise PipelineStop('run', str(error)) from None
    for stage in stages[first:last + 1]:
        if stage.done(ctx):
            ctx.console.info(f'{stage.name}: done, skipped')
        else:
            stage.run(ctx)


# --- Records and inputs --------------------------------------------------------------------

def _display(stage: str) -> str:
    """``prior-cooling`` shown as ``prior/cooling``, as the terminal sketch has it."""
    return stage.replace('-', '/', 1) if stage.startswith(('prior-', 'pair-')) else stage


def _stage_dir(ctx: PipelineContext, stage: str) -> Path:
    return ctx.algo_dir / 'stages' / stage


def _selection_path(ctx: PipelineContext, stage: str) -> Path:
    return _stage_dir(ctx, stage) / 'selection.json'


def _rel(ctx: PipelineContext, path: Path) -> str:
    """``path`` as the manifest names it: relative to the run root."""
    return Path(path).relative_to(ctx.run_root).as_posix()


def _normalized(value):
    return json.loads(json.dumps(value, sort_keys=True))


def _config_sha256(cfg: PipelineConfig) -> str:
    def plain(item):
        if isinstance(item, Mapping):
            return dict(item)
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            return dataclasses.asdict(item)
        raise TypeError(f'{type(item).__name__} is not JSON')
    fields = dataclasses.asdict(cfg)
    if not fields.get('entropy_schedules'):
        # Absent from a config without the optional key, so its digest is the one it had before the key existed.
        fields.pop('entropy_schedules', None)
    text = json.dumps(fields, sort_keys=True, default=plain)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _inputs(ctx: PipelineContext, *, shared: bool = False) -> dict:
    inputs = {'config_sha256': _config_sha256(ctx.cfg), 'source_digests': source_digests(ROOT, ctx.cfg)}
    if not shared:
        inputs['algo'] = ctx.algo
    return inputs


def _check_inputs(stage: str, record: Mapping, ctx: PipelineContext, *, shared: bool = False) -> None:
    """``InputMismatch`` naming the first input that differs from today's."""
    recorded, today = record.get('inputs'), _normalized(_inputs(ctx, shared=shared))
    if not isinstance(recorded, Mapping):
        raise PipelineStop(stage, 'its record has no inputs to compare')
    for name in ('config_sha256', 'algo'):
        if name in today and recorded.get(name) != today[name]:
            raise InputMismatch(stage, name, f'the record has {recorded.get(name)!r}, today it is {today[name]!r}')
    old, new = recorded.get('source_digests') or {}, today['source_digests']
    changed = sorted(path for path in set(old) | set(new) if old.get(path) != new.get(path))
    if changed:
        named = ', '.join(changed[:5]) + (f' and {len(changed) - 5} more' if len(changed) > 5 else '')
        raise InputMismatch(stage, 'source_digests', f'{len(changed)} source files changed since the record: {named}')


def _check_smoke(ctx: PipelineContext, stage: str, record: Mapping, where: str) -> None:
    """A smoke record belongs to a smoke run and a real one to a real run."""
    if record['smoke'] is not ctx.smoke:
        raise PipelineStop(stage, f'{where} has smoke {record["smoke"]} in a run with smoke {ctx.smoke}')


def _read_verified(ctx: PipelineContext, stage: str, path: Path, expected: str | None, where: str) -> dict:
    """The record at ``path`` read against ``expected``, with its smoke flag checked against the run's.

    ``expected`` ``None`` reads it with no SHA-256 to match. A record that does not verify, a smoke
    record in a real run and a real record in a smoke run raise ``PipelineStop`` naming ``where``.
    """
    try:
        record = read_record(path, expected_sha256=expected, allow_smoke=ctx.smoke)
    except (RecordMismatch, SmokeRecord, ValueError, OSError) as error:
        raise PipelineStop(stage, f'{where} does not verify: {error}') from error
    _check_smoke(ctx, stage, record, where)
    return record


def _verified_record(ctx: PipelineContext, stage: str, path: Path) -> dict | None:
    """The record at ``path`` when it exists and is registered; ``None`` when absent or unregistered.

    A registered record whose bytes changed, a smoke record in a real run and a real record in a
    smoke run raise ``PipelineStop``: nothing is trusted that does not verify.
    """
    if not os.path.lexists(path):
        return None
    expected = ctx.manifest.sha256_of(_rel(ctx, path))
    if expected is None:
        return None
    return _read_verified(ctx, stage, path, expected, f'record {_rel(ctx, path)}')


def _register(ctx: PipelineContext, paths: Sequence[Path]) -> None:
    for path in paths:
        ctx.manifest.register(_rel(ctx, path), sha256_file(path))
    ctx.manifest.save()


def _set_aside_unregistered(ctx: PipelineContext, stage: str, path: Path) -> None:
    """Move aside a record that exists but is not registered: a crash between its write and its registration."""
    if os.path.lexists(path) and ctx.manifest.sha256_of(_rel(ctx, path)) is None:
        moved = move_aside(path)
        ctx.console.info(f'{stage}: {_rel(ctx, path)} {_ASIDE_NOTE}, as {moved.name}')


def _check_unchanged(ctx: PipelineContext, stage: str, payload: Mapping) -> None:
    """Stop when the sources differ from the digests the payload's inputs captured when its stage started.

    A record carries the inputs of the stage's start. A file edited while the stage ran would make the record claim
    inputs it did not run on, so it stops here, naming the files, and nothing is written.
    """
    inputs = payload.get('inputs')
    started = inputs.get('source_digests') if isinstance(inputs, Mapping) else None
    if not isinstance(started, Mapping):
        return
    today = _normalized(source_digests(ROOT, ctx.cfg))
    changed = sorted(path for path in set(started) | set(today) if started.get(path) != today.get(path))
    if changed:
        named = ', '.join(changed[:5]) + (f' and {len(changed) - 5} more' if len(changed) > 5 else '')
        raise PipelineStop(stage, f'{len(changed)} source files changed while the stage ran, so no record was '
                                  f'written: {named}. Restore them and run the same command again, or start a new '
                                  'run with --new-run')


def _write_record(ctx: PipelineContext, stage: str, path: Path, payload: Mapping) -> dict:
    """Write one record once, register it and return it as read back.

    The source digests the payload's inputs captured when the stage started must still be today's, or it stops and
    writes nothing (``_check_unchanged``).
    """
    _check_unchanged(ctx, stage, payload)
    _set_aside_unregistered(ctx, stage, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = write_record(path, payload, smoke=ctx.smoke)
    ctx.manifest.register(_rel(ctx, path), digest)
    ctx.manifest.save()
    return read_record(path, expected_sha256=digest, allow_smoke=ctx.smoke)


def _carry_overrides(ctx: PipelineContext, record: Mapping) -> None:
    for text in record.get('overrides') or ():
        if text not in ctx.overrides:
            ctx.overrides.append(text)


def _payload(ctx: PipelineContext, kind: str, stage: str, inputs: Mapping | None = None) -> dict:
    """A selection record's common fields. ``inputs`` are the ones the stage captured when it started."""
    payload = {'kind': kind, 'stage': stage, 'algo': ctx.algo, 'overrides': list(ctx.overrides),
               'inputs': dict(inputs) if inputs is not None else _normalized(_inputs(ctx)),
               'actor_class': _actor_class(ctx)}
    record = entropy_schedule_record(ctx.cfg, algo=ctx.algo, stage=stage)
    if record is not None:
        payload['entropy_schedules'] = record
    return payload


# --- Months, algorithm and figures ----------------------------------------------------------

def _stage_months(ctx: PipelineContext) -> tuple[dict, dict]:
    """``(validation, selection)`` as ``{label: init_day}``. Smoke keeps its months and the first selection month."""
    validation, selection = _gate_months(ctx.cfg)
    if ctx.smoke:
        validation = {label: day for label, day in validation.items() if day in ctx.cfg.smoke.months}
        selection = dict(list(selection.items())[:1])
    return validation, selection


def _scoring_seed_config(ctx: PipelineContext) -> dict:
    """A seed config of the first prior, for the pieces of it that no stage-specific field changes."""
    stage = f'prior-{ctx.cfg.prior_order[0]}'
    return seed_config(ctx.cfg, algo=ctx.algo, stage=stage, seed=ctx.cfg.seeds[0],
                       learners=stage_learners(ctx.cfg, stage), log_dir=ctx.algo_dir / 'configs' / 'scoring',
                       allow_continuous_adapter=ctx.allow_continuous_adapter, smoke=ctx.smoke)


def _actor_class(ctx: PipelineContext) -> str:
    """The class of the actor network this algorithm builds, which decides whether a prior can warm-start it.

    An ``opt_in`` algorithm builds on the adapter's action space, the one it trains on.
    """
    algo_args = _scoring_seed_config(ctx)['algo_args']
    act_space = three_bin_space() if action_adapter_of(ctx.algo) else spaces.Discrete(3)
    agent = ALGO_REGISTRY[ctx.algo]({**algo_args['model'], **algo_args['algo']},
                                    spaces.Box(-np.inf, np.inf, (NATIVE_OBS_DIM['agent_ls'],), np.float32),
                                    act_space, torch.device('cpu'))
    return type(agent.actor).__name__


def _figures(summary: Mapping) -> dict:
    return {'bill_c': float(summary[_BILL_KEY]), 'adjusted_bill_c': float(fmv.restoration_adjusted_bill_c(summary)),
            'demand_c': float(summary[_DEMAND_KEY]), 'grid_peak_kw': float(summary[_PEAK_KEY]),
            'clamp_steps': summary.get(CLAMP_KEY)}


def _validation_result(months: Mapping[str, int], summaries: Mapping[str, Mapping]) -> ValidationResult:
    cases = [{'name': label, 'init_day': day, 'steps': month_steps(day), 'summary': dict(summaries[label])}
             for label, day in months.items()]
    return ValidationResult(event=0, cases=tuple(cases), aggregate=fmv._aggregate_cases(cases))


# --- Scoring ---------------------------------------------------------------------------------

@dataclass
class _Score:
    key: object
    request: dict
    out: Path


def _request(ctx: PipelineContext, *, env_args, algo_args, actors, label: str, name: str, day: int,
             event: int = 0) -> dict:
    return {'env_args': env_args, 'algo': ctx.algo, 'algo_args': algo_args, 'actors': actors,
            'case': [name, day], 'seed': ctx.cfg.scenario_seed, 'event': event, 'label': label,
            'smoke': ctx.smoke}


def _score(ctx: PipelineContext, stage: str, jobs: Sequence[_Score]) -> dict:
    """Score every job in one call, register each out and return ``{key: score record}``."""
    if not jobs:
        return {}
    for job in jobs:
        job.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        ctx.scorer([job.request for job in jobs], [job.out for job in jobs], workers=ctx.workers)
    except (RuntimeError, ValueError) as error:
        raise PipelineStop(stage, f'scoring failed: {error}') from error
    records = {}
    for job in jobs:
        try:
            record = read_record(job.out, allow_smoke=ctx.smoke)
        except (OSError, ValueError, SmokeRecord) as error:
            raise PipelineStop(stage, f'scoring {job.request["label"]} left no readable record: {error}') from error
        _check_smoke(ctx, stage, record, _rel(ctx, job.out))
        records[job.key] = record
    _register(ctx, [job.out for job in jobs])
    return records


def _month_listing(ctx: PipelineContext, job: _Score, record: Mapping, day: int) -> dict:
    return {'init_day': day, 'file': _rel(ctx, job.out), 'sha256': sha256_file(job.out), **_figures(record['summary']),
            'strict_eligible': bool(record['strict_eligible'])}


def _score_set(ctx: PipelineContext, stage: str, *, arm: str, env_args, algo_args, actors, out_dir: Path,
               validation: Mapping, selection: Mapping, prefix: str = '') -> list[_Score]:
    jobs = []
    for months in (validation, selection):
        for label, day in months.items():
            jobs.append(_Score(
                key=(arm, label), out=out_dir / f'{arm}-{day}.json',
                request=_request(ctx, env_args=env_args, algo_args=algo_args, actors=actors,
                                 label=f'{prefix}{arm} {label}', name=label, day=day)))
    return jobs


def _set_listing(ctx: PipelineContext, arm: str, jobs: Sequence[_Score], records: Mapping, validation: Mapping,
                 selection: Mapping) -> dict:
    """One scored set's per-month figures and the two sums, from the scores of ``jobs``."""
    by_key = {job.key: job for job in jobs}
    out = {}
    for name, months in (('validation', validation), ('selection', selection)):
        listing = {label: _month_listing(ctx, by_key[(arm, label)], records[(arm, label)], day)
                   for label, day in months.items()}
        out[name] = listing
        out[f'{name}_adjusted_bill_c'] = math.fsum(item['adjusted_bill_c'] for item in listing.values())
    return out


# --- Baselines ----------------------------------------------------------------------------------

def _arm_name(modes: Sequence[str]) -> str:
    if all(mode == 'noop' for mode in modes):
        return _ALL_NOOP
    if all(mode == 'rule' for mode in modes):
        return _ALL_RULE
    return 'mix-' + '-'.join(modes)


def _modes(cfg: PipelineConfig, *, reference: Sequence[str] = (), rule: Sequence[str] = ()) -> tuple[str, ...]:
    """The mode of each agent in simulator order.

    Reference learners are at noop, rule learners at their rule, and the rest as configured.
    """
    return tuple('noop' if prior in reference else 'rule' if prior in rule else cfg.partners[prior] for prior in PRIORS)


def _arms(cfg: PipelineConfig) -> tuple[dict, dict]:
    """The distinct action maps to score, ``{arm: modes}``, and the pairing of each stage with its arms."""
    arms = {}

    def add(modes):
        arms.setdefault(_arm_name(modes), modes)
        return _arm_name(modes)

    pairings = {_ALL_NOOP: add(('noop',) * 3), _ALL_RULE: add(('rule',) * 3)}
    for prior in cfg.prior_order:
        pairings[f'prior-{prior}'] = {'reference': add(_modes(cfg, reference=(prior,))),
                                      'rule': add(_modes(cfg, rule=(prior,)))}
    for pair in cfg.pair_order:
        pairings[pair_stage_name(pair)] = {'reference': add(_modes(cfg, reference=pair))}
    return arms, pairings


def _validation_steps(cfg: PipelineConfig, smoke: bool) -> list[int]:
    """Every environment step at which a validation event of any stage kind happens."""
    if smoke:
        tiny = cfg.smoke
        runs = [(updates, tiny.eval_every_updates, tiny.episode_length, tiny.n_rollout_threads)
                for updates in (tiny.updates, tiny.pair_updates, tiny.joint_updates)]
    else:
        runs = [(b.updates, b.eval_every_updates, b.episode_length, b.n_rollout_threads)
                for b in (cfg.budget.prior, cfg.budget.pair, cfg.budget.joint)]
    steps = set()
    for updates, every, length, threads in runs:
        steps.update(k * every * length * threads for k in range(1, updates // every + 1))
    return sorted(steps)


def _baselines_path(ctx: PipelineContext) -> Path:
    return ctx.run_root / _SHARED / _BASELINES / 'record.json'


def _check_baseline_months(ctx: PipelineContext, stage: str, baselines: Mapping) -> None:
    """Every month record the ``baselines`` record lists must have the SHA-256 it lists, else ``PipelineStop``.

    Reads the month files only. The baselines stage and the report both call it, so the check is one piece of code.
    """
    problems = []
    for arm, entry in baselines['arms'].items():
        for label, month in entry['months'].items():
            try:
                actual = sha256_file(ctx.run_root / month['file'])
            except OSError:
                problems.append(f'{month["file"]}: missing')
                continue
            if actual != month['sha256']:
                problems.append(f'{month["file"]}: sha256 is {actual}, the record lists {month["sha256"]}')
    if problems:
        raise PipelineStop(stage, 'month records no longer match the baselines record: ' + '; '.join(problems))


def _read_baselines(ctx: PipelineContext, stage: str = _BASELINES) -> dict | None:
    """The shared baselines record, verified, or ``None`` when no algorithm has written it.

    The record belongs to the run id, not to one algorithm, so another algorithm's manifest does not
    list it. It is accepted when it parses, its inputs equal today's and every month record it lists
    has the SHA-256 it lists, and is then registered here. This is the one place a record that exists
    but is not registered is accepted: moving it aside would take it from the algorithm that wrote it.
    """
    path = _baselines_path(ctx)
    if not os.path.lexists(path):
        return None
    expected = ctx.manifest.sha256_of(_rel(ctx, path))
    record = _read_verified(ctx, stage, path, expected, f'record {_rel(ctx, path)}')
    _check_inputs(stage, record, ctx, shared=True)
    _check_baseline_months(ctx, stage, record)
    if expected is None:
        ctx.manifest.register(_rel(ctx, path), sha256_file(path))
        ctx.manifest.save()
    return record


class BaselinesStage:
    """Score every arm the stages compare against, once per run id, and chart the noop and rule baselines."""
    name = _BASELINES

    def done(self, ctx: PipelineContext) -> bool:
        record = _read_baselines(ctx)
        if record is None:
            return False
        _carry_overrides(ctx, record)
        return True

    def run(self, ctx: PipelineContext) -> None:
        cfg, out_dir = ctx.cfg, ctx.run_root / _SHARED / _BASELINES
        started = _normalized(_inputs(ctx, shared=True))         # the record carries the inputs it started with
        ctx.console.banner(self.name, ctx.algo, 'score')
        validation, selection = _stage_months(ctx)
        arms, pairings = _arms(cfg)
        algo_args = _scoring_seed_config(ctx)['algo_args']
        rules = algo_args['eval']['fixed_month_validation']
        jobs_by_arm = {}
        for arm, modes in arms.items():
            env_args = pipeline_env_args(cfg, learners=[], partners=dict(zip(PIPELINE_AGENTS, modes)),
                                         workload_file=cfg.traces.train, smoke=ctx.smoke)
            jobs_by_arm[arm] = _score_set(ctx, self.name, arm=arm, env_args=env_args, algo_args=algo_args,
                                          actors=[], out_dir=out_dir, validation=validation, selection=selection,
                                          prefix='baseline ')
        jobs = [job for arm_jobs in jobs_by_arm.values() for job in arm_jobs]
        ctx.console.info(f'scoring {len(arms)} arms on {len(validation)} validation and {len(selection)} '
                         f'selection months, {len(jobs)} months in all')
        records = _score(ctx, self.name, jobs)

        listing = {}
        for arm, modes in arms.items():
            sets = _set_listing(ctx, arm, jobs_by_arm[arm], records, validation, selection)
            listing[arm] = {'modes': dict(zip(PIPELINE_AGENTS, modes)),
                            'months': {**sets['validation'], **sets['selection']},
                            'validation_adjusted_bill_c': sets['validation_adjusted_bill_c'],
                            'selection_adjusted_bill_c': sets['selection_adjusted_bill_c']}
        steps = _validation_steps(cfg, ctx.smoke)
        for run_name, arm, zero in (('baseline-noop', _ALL_NOOP, True), ('baseline-rule', _ALL_RULE, False)):
            scores = validation_scalars(_validation_result(
                validation, {label: records[(arm, label)]['summary'] for label in validation}), rules)
            log_baseline_run(ctx.tracker, name=run_name, scores=scores, steps=steps, training_reward_zero=zero)
        payload = {
            'kind': 'baselines', 'stage': self.name, 'algo': ctx.algo, 'overrides': list(ctx.overrides),
            'inputs': started,
            'months': {'validation': dict(validation), 'selection': dict(selection)},
            'partners': dict(cfg.partners), 'reference_actions': dict(NOOP_ACTIONS),
            'arms': listing, 'pairings': pairings, 'chart_steps': steps,
        }
        _write_record(ctx, self.name, _baselines_path(ctx), payload)
        for arm, entry in listing.items():
            ctx.console.info(f'{arm}: {format_usd(entry["validation_adjusted_bill_c"])} on the validation months')


# --- Seed configs, gate and training, shared by the prior stages and the joint stage ------------

@dataclass
class _SeedConfig:
    seed: int
    path: Path
    config: dict
    data: bytes
    sha256: str


def _reference_lines(baselines: Mapping, validation: Mapping, wanted: Mapping[str, str]) -> dict:
    """``{line name: {month: bill in cents}}`` for the baseline arms named in ``wanted``."""
    return {line: {label: baselines['arms'][arm]['months'][label]['bill_c'] for label in validation}
            for line, arm in wanted.items()}


def _build_configs(ctx: PipelineContext, stage: str, *, init_actors, reference_lines) -> dict[int, _SeedConfig]:
    cfg, learners = ctx.cfg, stage_learners(ctx.cfg, stage)
    record = entropy_schedule_record(cfg, algo=ctx.algo, stage=stage)
    if record is not None and record['note'] is not None:
        ctx.console.info(record['note'])
    configs = {}
    for seed in cfg.seeds:
        log_dir = _stage_dir(ctx, stage) / f'seed-{seed}' / 'harl'
        logger = seed_logger_args(cfg, stage=stage, algo=ctx.algo, seed=seed, group=ctx.tracker.group,
                                  mode=ctx.tracker.mode, log_dir=log_dir, reference_lines=reference_lines)
        config = seed_config(cfg, algo=ctx.algo, stage=stage, seed=seed, learners=learners, log_dir=log_dir,
                             logger=logger, init_actors=init_actors,
                             allow_continuous_adapter=ctx.allow_continuous_adapter, smoke=ctx.smoke)
        data = (json.dumps(config, indent=2, sort_keys=True) + '\n').encode('utf-8')
        configs[seed] = _SeedConfig(seed, ctx.algo_dir / 'configs' / f'{stage}-seed-{seed}.json', config, data,
                                    hashlib.sha256(data).hexdigest())
    return configs


def _place_configs(ctx: PipelineContext, stage: str, configs: Mapping[int, _SeedConfig], gate: Mapping | None) -> None:
    """Write each seed config once, read only. A different file is moved aside, unless the gate pinned it."""
    for item in configs.values():
        if os.path.lexists(item.path):
            if item.path.read_bytes() == item.data:
                continue
            if gate is not None:
                raise PipelineStop(stage, f'{item.path.name} differs from the config its gate pinned', seed=item.seed)
            move_aside(item.path)
        item.path.parent.mkdir(parents=True, exist_ok=True)
        item.path.write_bytes(item.data)
        os.chmod(item.path, 0o444)


def _gate_path(ctx: PipelineContext, stage: str) -> Path:
    """``gate.json`` for a prior, ``transfer-gate.json`` for a pair stage or the joint stage."""
    return _stage_dir(ctx, stage) / ('gate.json' if stage_kind(stage) == 'prior' else 'transfer-gate.json')


def _gate_entry(ctx: PipelineContext, stage: str, gate: Mapping) -> dict:
    """The selection record's ``gate`` entry: the gate record's path, its SHA-256 and whether it passed."""
    path = _gate_path(ctx, stage)
    return {'path': _rel(ctx, path), 'sha256': sha256_file(path), 'passed': gate['passed']}


def _seed_config_entries(ctx: PipelineContext, configs: Mapping[int, _SeedConfig]) -> dict:
    """The selection record's ``seed_configs`` entry: each seed config's path and SHA-256."""
    return {str(seed): {'path': _rel(ctx, item.path), 'sha256': item.sha256} for seed, item in configs.items()}


def _run_gate(ctx: PipelineContext, stage: str, configs: Mapping[int, _SeedConfig], incoming) -> dict:
    """The stage's gate record, run once, registered only when it passed, and the stop when it did not."""
    kind = stage_kind(stage)
    path = _gate_path(ctx, stage)
    ctx.console.banner(_display(stage), ctx.algo, 'gate')
    gate = _verified_record(ctx, stage, path)
    _place_configs(ctx, stage, configs, gate)
    if gate is None:
        _set_aside_unregistered(ctx, stage, path)
        paths = {seed: item.path for seed, item in configs.items()}
        try:
            if kind == 'prior':
                gate = run_prior_gate(ctx.cfg, prior=stage[len('prior-'):], seed_configs=paths,
                                      workers=ctx.workers, out=path, smoke=ctx.smoke)
            else:
                gate = run_transfer_gate(ctx.cfg, stage=stage, incoming=incoming, seed_configs=paths,
                                         workers=ctx.workers, out=path, smoke=ctx.smoke, root=ROOT)
        except PipelineStop:
            raise
        except (ValueError, RuntimeError, OSError) as error:
            raise PipelineStop(stage, f'the gate could not run: {error}') from error
    for check in gate['checks']:
        ctx.console.check(bool(check['passed']), f'{check["name"]}: {check["detail"]}')
    if not gate['passed']:
        failed = '; '.join(f'{check["name"]}: {check["detail"]}' for check in gate['checks'] if not check['passed'])
        raise PipelineStop(stage, f'gate failed, nothing was trained. {failed}')
    pinned = {str(seed): item.sha256 for seed, item in configs.items()}
    if gate.get('seed_config_sha256') != pinned:       # before the registration: a bad gate is moved aside next time
        raise PipelineStop(stage, f'the gate pinned seed configs {gate.get("seed_config_sha256")}, '
                                  f'but they are {pinned}')
    if ctx.manifest.sha256_of(_rel(ctx, path)) is None:
        _register(ctx, [path])
    ctx.console.check(True, f'{len(configs)} seed configs pinned')
    return gate


def _total_updates(config: Mapping) -> int:
    """The number of updates a seed config trains for: its environment steps over one rollout's steps."""
    train = config['algo_args']['train']
    return train['num_env_steps'] // (train['episode_length'] * train['n_rollout_threads'])


def _train(ctx: PipelineContext, stage: str, configs: Mapping[int, _SeedConfig]) -> dict[int, Path]:
    """Run the seeds that have not finished, in parallel, and return each seed's HARL run directory.

    A seed folder that exited cleanly is kept only when its ``launch.json`` names the ``config_sha256`` of the seed
    config pinned today. One with another config, or with none, is moved aside whole and trained again.
    """
    cfg = ctx.cfg
    last = expected_last_event(cfg, stage=stage, smoke=ctx.smoke, algo=ctx.algo)
    updates = _total_updates(configs[cfg.seeds[0]].config)
    seed_dirs = {seed: _stage_dir(ctx, stage) / f'seed-{seed}' for seed in cfg.seeds}
    todo = []
    for seed, seed_dir in seed_dirs.items():
        try:
            prepare_seed_dir(seed_dir)
        except (SeedStillRunning, SeedOnOtherHost) as error:
            raise PipelineStop(stage, str(error), seed=seed) from error
        if os.path.lexists(seed_dir):
            clean, why = clean_exit(seed_dir, exit_code=0, expected_last_event=last)
            if clean and launch_config_sha256(seed_dir) == configs[seed].sha256:
                continue
            if clean:                          # finished, but on a seed config other than the one pinned today
                why = 'launched with another seed config than the one pinned today'
            ctx.console.info(f'seed {seed}: {why}, moved aside')
            move_aside(seed_dir)               # launch_seed refuses a non-empty directory
        todo.append(seed)

    ctx.console.banner(_display(stage), ctx.algo, 'train')
    codes, procs = {}, []

    def show():
        now = datetime.now()
        # The eligibility shown is selection's: each seed config's own rules, relaxed in smoke.
        ctx.console.progress([
            read_seed_progress(seed_dir, total_updates=updates, now=now,
                               rules=configs[seed].config['algo_args']['eval']['fixed_month_validation'])
            for seed, seed_dir in seed_dirs.items()])

    if todo:
        try:
            with seed_interrupt_guard(procs):
                for seed in todo:
                    try:
                        proc = launch_seed(seed, configs[seed].path, seed_dirs[seed], trainer=ctx.trainer, cwd=ROOT)
                    except (ValueError, OSError) as error:
                        raise PipelineStop(stage, f'the seed could not be launched: {error}', seed=seed) from error
                    procs.append(proc)
                codes = wait_for_seeds(procs, on_poll=show, poll_s=POLL_S)
        except BaseException:
            terminate_seeds(procs)             # never leave a seed writing behind a failed orchestrator
            raise
    failures = []
    for seed in todo:
        clean, why = clean_exit(seed_dirs[seed], exit_code=codes[seed], expected_last_event=last)
        if not clean:
            failures.append((seed, why))
    if failures:
        raise PipelineStop(stage, 'did not exit cleanly: ' + '; '.join(f'seed {seed}: {why}' for seed, why in failures),
                           seed=failures[0][0])
    try:
        return {seed: harl_run_dir(seed_dir) for seed, seed_dir in seed_dirs.items()}
    except RuntimeError as error:
        raise PipelineStop(stage, str(error)) from error


def _reports(stage: str, seed: int, run: Path, kind: str) -> list[ValidationResult]:
    """Every validation report under ``models/<kind>/event-*``, in event order. An unreadable one stops the stage."""
    reports = []
    for path in (Path(run) / 'models' / kind).glob('event-*/validation.json'):
        try:
            reports.append(load_validation_report(path))
        except (ValueError, TypeError, OSError) as error:
            raise PipelineStop(stage, f'the validation report {path} cannot be read: {error}', seed=seed) from error
    return sorted(reports, key=lambda report: report.event)


def _winners(ctx: PipelineContext, stage: str, runs: Mapping[int, Path], rules: Mapping) -> dict[int, RunWinner]:
    """Each run's ``within_run`` winner over its candidate reports, on the stage's configured validation months.

    A report that does not cover exactly those months, or an event that reports twice, stops, naming the seed.
    """
    note_relaxed_gates(ctx)         # the rules are the seed config's, which have the five gates off in smoke
    months = _stage_months(ctx)[0]
    winners = {}
    for seed, run in runs.items():
        try:
            winner = within_run(seed, _reports(stage, seed, run, 'candidates'), rules, months=months)
        except ValueError as error:
            raise PipelineStop(stage, f'a candidate report cannot be judged: {error}', seed=seed) from None
        if winner is None:
            continue
        try:
            check_export_matches_event(run, winner.event)
        except ExportMismatch as error:
            raise PipelineStop(stage, str(error), seed=seed) from error
        winners[seed] = winner
    return winners


def _refs(stage: str, learners, run: Path, winner: RunWinner) -> dict[str, ActorRef]:
    """The winner's actors as lineage refs, in learner order. A missing actor file or a run outside the root stops."""
    try:
        return headline_refs(Path(os.path.realpath(run)), winner.event, learners=learners,
                             native_obs_dim=NATIVE_OBS_DIM, origin_stage=stage, seed=winner.seed,
                             root=Path(os.path.realpath(ROOT)))
    except (ValueError, OSError) as error:
        raise PipelineStop(stage, f'the actors of event {winner.event} cannot be named: {error}',
                           seed=winner.seed) from error


def _replay_and_readout(ctx: PipelineContext, stage: str, configs: Mapping[int, _SeedConfig],
                        runs: Mapping[int, Path], winners: Mapping[int, RunWinner], headline: RunWinner | None,
                        selection: Mapping) -> tuple[dict, dict | None, dict]:
    """Rescore every run winner from its saved actors, one month per child, and the headline on the selection months.

    Returns ``(replay results by seed, readout or None, refs by seed)``. A replay that differs from the
    run's own report in any summary figure raises ``PipelineStop`` naming the seed, month and key.
    """
    learners = stage_learners(ctx.cfg, stage)
    refs = {seed: _refs(stage, learners, runs[seed], winner) for seed, winner in winners.items()}
    out_dir = _stage_dir(ctx, stage)
    jobs = []
    for seed, winner in winners.items():
        config = configs[seed].config
        actors = [refs[seed][agent].init_entry() for agent in learners]
        for case in winner.result.cases:
            name = f's{seed}-e{winner.event}-{case["name"]}'
            jobs.append(_Score(
                key=('replay', seed, case['name']), out=out_dir / 'replay' / f'{name}.json',
                request=_request(ctx, env_args=config['env_args'], algo_args=config['algo_args'], actors=actors,
                                 label=f'replay {stage} s{seed} e{winner.event} {case["name"]}', name=case['name'],
                                 day=case['init_day'], event=winner.event)))
    if headline is not None:
        config = configs[headline.seed].config
        actors = [refs[headline.seed][agent].init_entry() for agent in learners]
        for label, day in selection.items():
            jobs.append(_Score(
                key=('readout', label), out=out_dir / 'readout' / f's{headline.seed}-e{headline.event}-{label}.json',
                request=_request(ctx, env_args=config['env_args'], algo_args=config['algo_args'], actors=actors,
                                 label=f'readout {stage} s{headline.seed} e{headline.event} {label}', name=label,
                                 day=day, event=headline.event)))
    records = _score(ctx, stage, jobs)
    replays = {}
    for seed, winner in winners.items():
        months = {}
        for case in winner.result.cases:
            job = next(job for job in jobs if job.key == ('replay', seed, case['name']))
            lines = replay_mismatches(case['summary'], records[job.key]['summary'])
            if lines:
                raise PipelineStop(stage, f'the replay of event {winner.event} differs from the run\'s own report: '
                                          + '; '.join(lines[:5]), seed=seed, month=case['name'])
            months[case['name']] = {'file': _rel(ctx, job.out), 'sha256': sha256_file(job.out), 'mismatches': []}
        replays[seed] = {'exact': True, 'months': months}
    readout = None
    if headline is not None:
        listing = {}
        for job in jobs:
            if job.key[0] == 'readout':
                listing[job.key[1]] = _month_listing(ctx, job, records[job.key], selection[job.key[1]])
        readout = {'seed': headline.seed, 'event': headline.event, 'months': listing,
                   'bill_c': math.fsum(item['bill_c'] for item in listing.values()),
                   'adjusted_bill_c': math.fsum(item['adjusted_bill_c'] for item in listing.values())}
    return replays, readout, refs


def _winner_entry(winner: RunWinner | None, refs: Mapping | None) -> dict | None:
    if winner is None:
        return None
    months = {case['name']: _figures(case['summary']) for case in winner.result.cases}
    return {'event': winner.event, 'bill_c': winner.bill_c, 'max_peak_kw': winner.max_peak_kw, 'months': months,
            'actors': {agent: ref.to_json() for agent, ref in (refs or {}).items()}}


def _seed_entries(stage: str, runs, winners, refs, replays, extra: Mapping[int, Mapping], key: str) -> dict:
    entries = {}
    for seed, run in runs.items():
        winner = winners.get(seed)
        entries[str(seed)] = {
            'harl_run': Path(os.path.realpath(run)).relative_to(os.path.realpath(ROOT)).as_posix(),
            'events_on_disk': [report.event for report in _reports(stage, seed, run, 'candidates')],
            'winner': _winner_entry(winner, refs.get(seed)),
            key: extra[seed] if seed in extra else None,
            'replay': replays.get(seed),
        }
    return entries


def _headline_entry(winner: RunWinner | None) -> dict | None:
    if winner is None:
        return None
    return {'seed': winner.seed, 'event': winner.event, 'bill_c': winner.bill_c, 'max_peak_kw': winner.max_peak_kw}


# --- Prior stages ---------------------------------------------------------------------------------

def _foreign_selection(ctx: PipelineContext, stage: str) -> dict:
    """The verified prior selection of another run, ``ctx.priors_from``, when its actor class is this algorithm's."""
    other = Path(ctx.priors_from)
    manifest_path = other / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'{manifest_path}: the run named by --priors-from has no manifest')
    manifest = Manifest.load_or_create(manifest_path)               # the file exists, so nothing is created
    rel = f'{other.name}/stages/{stage}/selection.json'
    path = other.parent / rel
    expected = manifest.sha256_of(rel)
    if expected is None or not path.is_file():
        raise FileNotFoundError(f'{path}: the run named by --priors-from has no registered selection for {stage}')
    record = _read_verified(ctx, stage, path, expected, f'--priors-from record {path}')
    theirs, ours = record.get('actor_class'), _actor_class(ctx)
    if theirs != ours:
        raise PriorFamilyMismatch(stage, f'--priors-from {other} holds a {theirs} actor, and {ctx.algo} trains '
                                         f'a {ours}. An actor of one family cannot warm-start another')
    record['priors_from'] = _foreign_provenance(ctx, record, other)
    return record


def _foreign_provenance(ctx: PipelineContext, record: Mapping, other: Path) -> dict:
    """How the run a --priors-from record comes from compares with this run. Disclosure only, never a refusal.

    ``run_id`` and ``algo`` name the source run. ``config_sha256_equal`` says whether the record's config SHA-256 is
    this run's. ``physics_equal`` says whether the record's physics source digests, ``physics_digests``, are this
    run's, and ``physics_differ`` lists the paths that differ or that one side lacks. This run's digests are the
    ones the manifest froze, or today's before preflight froze any. A record with no inputs reads as differing.
    The source run's record is verified and never changes, so the comparison is made again on every read, the
    same each time, and the report prints it.
    """
    inputs = record.get('inputs') if isinstance(record.get('inputs'), Mapping) else {}
    theirs = inputs.get('source_digests')
    ours = ctx.manifest.inputs('source_digests') or source_digests(ROOT, ctx.cfg)
    ours_physics = physics_digests(ours, ctx.cfg)
    if isinstance(theirs, Mapping):
        theirs_physics = physics_digests(theirs, ctx.cfg)
        differ = sorted(path for path in ours_physics.keys() | theirs_physics.keys()
                        if ours_physics.get(path) != theirs_physics.get(path))
    else:
        differ = sorted(ours_physics)
    return {'run_id': other.parent.name, 'algo': other.name,
            'config_sha256_equal': inputs.get('config_sha256') == _config_sha256(ctx.cfg),
            'physics_equal': isinstance(theirs, Mapping) and not differ, 'physics_differ': differ}


def read_selection(ctx: PipelineContext, stage: str) -> dict:
    """The verified selection record of a prior or pair stage; ``FileNotFoundError`` when it does not exist yet.

    A prior's record comes from ``ctx.priors_from`` when that is set. An unregistered record counts as
    missing. This is the reader the lineage folds.
    """
    if stage_kind(stage) == 'prior' and ctx.priors_from is not None:
        return _foreign_selection(ctx, stage)
    record = _verified_record(ctx, stage, _selection_path(ctx, stage))
    if record is None:
        raise FileNotFoundError(f'{_selection_path(ctx, stage)} is missing or not registered')
    return record


def _unready_text(winners: Mapping[int, RunWinner], bars: Mapping, seeds: Sequence[int]) -> str:
    if not winners:
        return 'no seed has an eligible event, so there is no prior to take forward.'
    lines = []
    for seed in seeds:
        if seed in winners:
            lines.append(f'seed {seed} event {winners[seed].event}: {"; ".join(bars[seed].reasons)}')
        else:
            lines.append(f'seed {seed}: no eligible event')
    return 'no run winner meets the prior bar. ' + ' | '.join(lines)


class PriorStage:
    """Train one agent beside the configured partners and pick its headline against its rule pairing."""

    def __init__(self, prior: str):
        if prior not in PRIORS:
            raise ValueError(f'prior must be one of {list(PRIORS)}, not {prior!r}')
        self.prior, self.name = prior, f'prior-{prior}'

    def done(self, ctx: PipelineContext) -> bool:
        if ctx.priors_from is not None:
            try:
                record = _foreign_selection(ctx, self.name)
            except FileNotFoundError as error:
                raise PipelineStop(self.name, str(error)) from error
            _carry_overrides(ctx, record)
            return True
        record = _verified_record(ctx, self.name, _selection_path(ctx, self.name))
        if record is None:
            return False
        _check_inputs(self.name, record, ctx)
        _carry_overrides(ctx, record)
        return True

    def run(self, ctx: PipelineContext) -> None:
        cfg, stage = ctx.cfg, self.name
        learners = stage_learners(cfg, stage)
        baselines = _read_baselines(ctx, stage)
        if baselines is None:
            raise PipelineStop(stage, 'the baselines record is missing, so the bar has nothing to compare with. '
                                      'Run the baselines stage first')
        started = _normalized(_inputs(ctx))                       # the record carries the inputs it started with
        validation, selection = _stage_months(ctx)
        pairing = baselines['pairings'][stage]
        lines = _reference_lines(baselines, validation, {_ALL_NOOP: _ALL_NOOP, _ALL_RULE: _ALL_RULE,
                                                        'reference-pairing': pairing['reference']})
        configs = _build_configs(ctx, stage, init_actors=None, reference_lines=lines)
        gate = _run_gate(ctx, stage, configs, None)
        runs = _train(ctx, stage, configs)

        rules = configs[cfg.seeds[0]].config['algo_args']['eval']['fixed_month_validation']
        winners = _winners(ctx, stage, runs, rules)
        rule_c = baselines['arms'][pairing['rule']]['validation_adjusted_bill_c']
        noop_c = baselines['arms'][_ALL_NOOP]['validation_adjusted_bill_c']
        bars = {seed: prior_bar(winner, rule_pairing_c=rule_c, all_noop_c=noop_c,
                                fraction=cfg.criteria.prior_bar_noop_fraction, rules=rules, months=validation)
                for seed, winner in winners.items()}
        headline = across_seeds(list(winners.values()), lambda winner: bars[winner.seed].met)
        self._table(ctx, validation, winners, bars, rule_c)
        outcome = 'headline'
        if headline is None:
            text = _unready_text(winners, bars, cfg.seeds)
            if not winners or not ctx.continue_on_unready_prior:
                hint = ' Pass --continue-on-unready-prior to take the best winner forward anyway' if winners else ''
                raise PipelineStop(stage, text + hint)
            headline = across_seeds(list(winners.values()), lambda winner: True)
            note = (f'{_OVERRIDE_UNREADY}: {stage} took seed {headline.seed} event {headline.event} '
                    'forward below its bar')
            if note not in ctx.overrides:
                ctx.overrides.append(note)
            ctx.console.info(note)
            outcome = 'headline below the bar'

        replays, readout, refs = _replay_and_readout(ctx, stage, configs, runs, winners, headline, selection)
        extra = {seed: {'met': bar.met, 'ceiling_c': bar.ceiling_c, 'reasons': list(bar.reasons)}
                 for seed, bar in bars.items()}
        payload = _payload(ctx, 'prior-selection', stage, started)
        payload.update({
            'prior': self.prior, 'agent': learners[0], 'outcome': outcome, 'bar_met': bars[headline.seed].met,
            'months': {'validation': dict(validation), 'selection': dict(selection)},
            'gate': _gate_entry(ctx, stage, gate),
            'seed_configs': _seed_config_entries(ctx, configs),
            'bar': {'rule_pairing_arm': pairing['rule'], 'reference_pairing_arm': pairing['reference'],
                    'rule_pairing_c': rule_c, 'all_noop_c': noop_c,
                    'fraction': cfg.criteria.prior_bar_noop_fraction, 'ceiling_c': bars[headline.seed].ceiling_c},
            'seeds': _seed_entries(stage, runs, winners, refs, replays, extra, 'bar'),
            'headline': _headline_entry(headline),
            'headline_actor': refs[headline.seed][learners[0]].to_json(),
            'replay': {'exact': True, 'checked': len(winners)},
            'selection_readout': readout,
        })
        _write_record(ctx, stage, _selection_path(ctx, stage), payload)
        met = 'met' if bars[headline.seed].met else 'not met'
        ctx.console.info(f'headline s{headline.seed} e{headline.event} · bar {met} · '
                         f'replay exact {len(winners)}/{len(winners)}')

    def _table(self, ctx, validation, winners, bars, rule_c) -> None:
        ctx.console.banner(_display(self.name), ctx.algo, 'selection')
        rows = []
        for seed in ctx.cfg.seeds:
            winner = winners.get(seed)
            if winner is None:
                rows.append([str(seed), '-', 'no eligible event'])
            else:
                rows.append([str(seed), str(winner.event), format_usd(winner.bill_c),
                             format_usd(winner.bill_c - rule_c, signed=True), f'{winner.max_peak_kw:,.0f} kW',
                             'met' if bars[seed].met else 'not met'])
        ctx.console.table(['seed', 'event', f'{len(validation)}-month bill', 'vs rule', 'max peak', 'bar'], rows)


# --- Pair stages and the joint stage: the part they share ----------------------------------------------

def _incoming(ctx: PipelineContext, stage: str, learners: Sequence[str] | None = None, *,
              keep_missing: bool = False) -> dict[str, ActorRef]:
    """The refs ``learners`` start ``stage`` from, folded from the selection records before it.

    ``learners`` defaults to the stage's own; the joint stage asks for all three agents at the first
    pair stage to get the frozen priors trio. A lineage error stops ``stage``. With ``keep_missing`` a
    missing record stays the ``LineageMissing`` that names the stage whose record is missing, which is
    how a pair stage refuses ``--from-stage`` past a stage that never ran.
    """
    learners = list(learners) if learners is not None else stage_learners(ctx.cfg, stage)
    try:
        return incoming_actors(lambda name: read_selection(ctx, name), stage_names(ctx.cfg), stage, learners)
    except (LineageError, ValueError) as error:
        if keep_missing and isinstance(error, LineageMissing):
            raise
        raise PipelineStop(stage, str(error)) from error


def _ref_json(refs: Mapping[str, ActorRef]) -> dict:
    return {agent: ref.to_json() for agent, ref in refs.items()}


def _check_incoming(stage: str, record: Mapping, incoming: Mapping[str, ActorRef], what: str) -> None:
    """``InputMismatch`` naming ``incoming`` unless the record started from today's fold and every file verifies."""
    if _normalized(_ref_json(incoming)) != record.get('incoming'):
        raise InputMismatch(stage, 'incoming', f'{what} the record started from is not the one the selection '
                                               'records fold to today')
    problems = verify_actor_files(incoming, ROOT)
    if problems:
        raise InputMismatch(stage, 'incoming', '; '.join(problems))


def _months_below_needed(cfg: PipelineConfig, months: int) -> int:
    """How many months a pair or joint headline must beat its frozen comparator in: the config's, never more than
    the months scored.

    The cap matters in a smoke run, whose validation has fewer months than the config asks for.
    """
    return min(cfg.criteria.team_min_months_below, months)


# --- Criteria a to c: the one place that decides what they are in this run --------------------------------

# Written to ``overrides`` by every smoke stage that judges criteria a to c, so every later record and the
# report's Overrides section say the criteria were relaxed.
SMOKE_CRITERIA_NOTE = 'smoke: criteria a to c relaxed, the best eligible winner goes forward'


def effective_team_terms(cfg: PipelineConfig, smoke: bool, months: int) -> dict:
    """The terms criteria a to c judge a pair or joint headline by in this run, as the records name them.

    A real run: the config's, with ``min_months_below`` never more than the ``months`` scored. A smoke run:
    vacuous, so the month count is 0 and the demand limit is ``None``, which is no limit, and ``relaxed`` is
    True. The config is never changed and never read for smoke values, so a real config is validated as it was.
    """
    if smoke:
        return {'min_months_below': 0, 'demand_tolerance_c': None, 'relaxed': True}
    return {'min_months_below': _months_below_needed(cfg, months),
            'demand_tolerance_c': cfg.criteria.team_demand_tolerance_c}


def judge_team_criteria(cfg: PipelineConfig, smoke: bool, result: ValidationResult, *,
                        comparator_month_c: Mapping[str, float], comparator_demand_c: Mapping[str, float],
                        rules: Mapping) -> CriteriaOutcome:
    """Criteria a to c of ``result`` against its frozen comparator, for this run: every reader goes through here.

    A real run is exactly ``selection.team_criteria`` with the config's terms. A smoke run asks for less, so the
    best eligible winner of a pair or joint stage goes forward even though a barely trained policy bills more
    than the frozen set, raises the demand charge and clamps: ``a`` and ``b`` hold whenever the result has
    months, and ``c`` asks only that every month is strictly eligible under ``rules``, which in smoke are the
    relaxed gates. Strict eligibility is not relaxed, so a month with a missing gate reading still fails ``c``.

    The relaxed outcome keeps the per-month figures, and its ``detail`` marks ``relaxed``, holds the effective
    terms, and holds under ``strict`` what the real criteria would have read, so nothing is hidden.
    """
    strict = team_criteria(result, comparator_month_c=comparator_month_c, comparator_demand_c=comparator_demand_c,
                           rules=rules, min_months_below=_months_below_needed(cfg, len(comparator_month_c)),
                           demand_tolerance_c=cfg.criteria.team_demand_tolerance_c)
    if not smoke:
        return strict
    months = strict.detail['months']
    held = bool(months)
    c = held and all(month['strict_eligible'] for month in months.values())
    detail = {**strict.detail, **effective_team_terms(cfg, True, len(months)),
              'strict': {'a': strict.a, 'b': strict.b, 'c': strict.c, 'met': strict.met,
                         'min_months_below': strict.detail['min_months_below'],
                         'demand_tolerance_c': strict.detail['demand_tolerance_c']}}
    return CriteriaOutcome(a=held, b=held, c=c, met=held and c, months_below=strict.months_below, detail=detail)


def strict_reading(outcome: CriteriaOutcome) -> dict:
    """What the real criteria a to c read: the outcome itself in a real run, its recorded ``strict`` in smoke."""
    if outcome.detail.get('relaxed'):
        return {name: outcome.detail['strict'][name] for name in ('a', 'b', 'c', 'met')}
    return {'a': outcome.a, 'b': outcome.b, 'c': outcome.c, 'met': outcome.met}


def note_relaxed_criteria(ctx: PipelineContext) -> None:
    """In a smoke run, add ``SMOKE_CRITERIA_NOTE`` to the overrides once and say it. A real run adds nothing."""
    if ctx.smoke and SMOKE_CRITERIA_NOTE not in ctx.overrides:
        ctx.overrides.append(SMOKE_CRITERIA_NOTE)
        ctx.console.info(SMOKE_CRITERIA_NOTE)


# Written to ``overrides`` by every smoke stage that picks winners, and by the final verdicts, so the records and the
# report's Overrides section say that a candidate with clamp steps, overdue steps and the rest is eligible in smoke.
SMOKE_GATES_NOTE = 'smoke: the five hard validation gates are off, any candidate with its readings present is eligible'


def note_relaxed_gates(ctx: PipelineContext) -> None:
    """In a smoke run, add ``SMOKE_GATES_NOTE`` to the overrides once and say it. A real run adds nothing."""
    if ctx.smoke and SMOKE_GATES_NOTE not in ctx.overrides:
        ctx.overrides.append(SMOKE_GATES_NOTE)
        ctx.console.info(SMOKE_GATES_NOTE)


def _warmup_stop(stage: str, seed: int, reports: Sequence[ValidationResult], comparator_month_c: Mapping[str, float],
                 tolerance_c: float) -> PipelineStop:
    """The stop for warm-up reports that do not reproduce the frozen incoming set, naming the first month off."""
    for report in reports:
        for case in report.cases:
            bill_c = float(fmv.restoration_adjusted_bill_c(case['summary']))
            gap = abs(bill_c - comparator_month_c.get(case['name'], math.nan))
            if not gap <= tolerance_c:                  # a month the comparator lacks is NaN, and fails too
                return PipelineStop(stage, f'the warm-up report of event {report.event} does not reproduce the frozen '
                                           f'incoming actors: it is {gap} c from the gate\'s bill, and the tolerance '
                                           f'is {tolerance_c} c', seed=seed, month=case['name'])
    return PipelineStop(stage, 'the warm-up reports do not hold the comparator\'s months', seed=seed)


def _warmup_updates_validated(stage: str, algo: str, train: Mapping, updates: int) -> list[int]:
    """The updates whose validation reports are warm-up records, never candidates.

    The on-policy runners count ``eval_interval`` in updates. The off-policy runners (``OFF_POLICY_GROUPS``,
    ``port`` and ``opt_in``) count it in environment steps of their training loop, so it is turned back into
    updates with the seed config's own ``episode_length x n_rollout_threads``; hasac's and the continuous
    algorithms' records then fall where on-policy's do. had3qn has no warm-up (D7): a warm-started run
    validates once before its first update, at update 0, and that report is its one record.
    """
    if ALGORITHM_GROUPS.get(algo) not in OFF_POLICY_GROUPS:
        return warmup_updates_validated(updates, train['eval_interval'], train['actor_warmup_updates'])
    steps_per_update = train['episode_length'] * train['n_rollout_threads']
    if train['eval_interval'] % steps_per_update:
        raise PipelineStop(stage, f'eval_interval {train["eval_interval"]} environment steps is not a whole number '
                                  f'of updates of {steps_per_update} steps')
    validated = warmup_updates_validated(updates, train['eval_interval'] // steps_per_update,
                                         train['actor_warmup_updates'])
    return [0] if algo == 'had3qn' else validated


def _warmup_check(ctx: PipelineContext, stage: str, runs: Mapping[int, Path], configs: Mapping[int, _SeedConfig],
                  comparator_month_c: Mapping[str, float]) -> dict:
    """Every seed's warm-up reports must reproduce the frozen comparator within the tolerance, in every month."""
    train = configs[ctx.cfg.seeds[0]].config['algo_args']['train']
    updates = _total_updates(configs[ctx.cfg.seeds[0]].config)
    validated = _warmup_updates_validated(stage, ctx.algo, train, updates)
    expected = list(range(1, len(validated) + 1))
    tolerance_c = ctx.cfg.criteria.reconciliation_tolerance_c
    seeds = {}
    for seed, run in runs.items():
        reports = _reports(stage, seed, run, 'warmup')
        events = [report.event for report in reports]
        if not expected or events != expected:
            raise PipelineStop(stage, f'the warm-up reports are for events {events}, the schedule validates updates '
                                      f'{validated} and expects events {expected}', seed=seed)
        if not warmup_reproduces(reports, comparator_month_c, tolerance_c=tolerance_c):
            raise _warmup_stop(stage, seed, reports, comparator_month_c, tolerance_c)
        seeds[str(seed)] = {'events': events, 'reproduces': True}
    return {'seeds': seeds, 'reproduces': True, 'tolerance_c': tolerance_c, 'updates_validated': validated}


# The figures a frozen set has both from the month scorer and from its transfer gate, which must agree to the cent.
FROZEN_FIGURES = ('bill_c', 'adjusted_bill_c', 'demand_c')


def frozen_figure_gaps(scored: Mapping, gate_frozen: Mapping, labels, keys=FROZEN_FIGURES) -> list[str]:
    """Every validation month where the scorer's and the transfer gate's figures of one frozen set differ by a cent.

    ``scored`` and ``gate_frozen`` map a month label to its figures: the scorer's validation listing and the gate's
    ``frozen_incoming``, or the figures a record copied from it. ``keys`` are the figures compared. Two figures less
    than one cent apart are the same figure. A month or a figure one side lacks, or that is not a finite number, is
    named too.
    """
    gaps = []
    for label in labels:
        ours, theirs = scored.get(label), gate_frozen.get(label)
        if not isinstance(ours, Mapping) or not isinstance(theirs, Mapping):
            gaps.append(f'{label}: the {"scorer" if not isinstance(ours, Mapping) else "transfer gate"} has no figures')
            continue
        for key in keys:
            a, b = ours.get(key), theirs.get(key)
            numbers = all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (a, b))
            if not numbers or abs(a - b) >= 1.0:
                gaps.append(f'{label} {key}: the scorer has {a!r} c, the transfer gate {b!r} c')
    return gaps


def check_frozen_figures(stage: str, arm: str, scored: Mapping, gate_frozen: Mapping, labels) -> None:
    """Stop when the frozen set ``arm``'s scored figures and its transfer gate's differ by a cent or more.

    The criteria judge the gate's copy and the report prints the scorer's, so the two must be one figure.
    """
    gaps = frozen_figure_gaps(scored, gate_frozen, labels)
    if gaps:
        raise PipelineStop(stage, f'the {arm} figures of the month scorer and of the transfer gate differ by a cent or '
                                  'more, so the comparator is not one figure: ' + '; '.join(gaps))


def _comparators(gate: Mapping, validation: Mapping) -> tuple[dict, dict]:
    """The frozen incoming set's adjusted bill and demand charge per validation month, from its transfer gate."""
    frozen = gate['frozen_incoming']
    return ({label: frozen[label]['adjusted_bill_c'] for label in validation},
            {label: frozen[label]['demand_c'] for label in validation})


@dataclass
class _TeamOutcome:
    """What a pair stage or the joint stage judged after training."""
    warmup: dict
    winners: dict[int, RunWinner]
    criteria: dict[int, CriteriaOutcome]
    terms: dict
    headline: RunWinner | None


def _judge_team(ctx: PipelineContext, stage: str, runs: Mapping[int, Path], configs: Mapping[int, _SeedConfig],
                validation: Mapping, comparator_bill: Mapping[str, float],
                comparator_demand: Mapping[str, float]) -> _TeamOutcome:
    """The warm-up check, each run's winner, criteria a to c against the frozen comparator, and the headline.

    The rules are the seed config's own fixed-month validation rules. A failed warm-up check stops. The criteria
    are ``judge_team_criteria``'s: the config's in a real run, relaxed in smoke, where the override note says so.
    """
    cfg = ctx.cfg
    warmup = _warmup_check(ctx, stage, runs, configs, comparator_bill)
    rules = configs[cfg.seeds[0]].config['algo_args']['eval']['fixed_month_validation']
    winners = _winners(ctx, stage, runs, rules)
    note_relaxed_criteria(ctx)
    criteria = {seed: judge_team_criteria(cfg, ctx.smoke, winner.result, comparator_month_c=comparator_bill,
                                          comparator_demand_c=comparator_demand, rules=rules)
                for seed, winner in winners.items()}
    headline = across_seeds(list(winners.values()), lambda winner: criteria[winner.seed].met)
    return _TeamOutcome(warmup=warmup, winners=winners, criteria=criteria,
                        terms=effective_team_terms(cfg, ctx.smoke, len(validation)), headline=headline)


def _criteria_entries(team: _TeamOutcome) -> dict:
    return {seed: {'a': c.a, 'b': c.b, 'c': c.c, 'met': c.met, 'months_below': c.months_below, 'detail': c.detail}
            for seed, c in team.criteria.items()}


def _comparator_entry(ctx: PipelineContext, team: _TeamOutcome, comparator_bill: Mapping,
                      comparator_demand: Mapping) -> dict:
    return {'source': 'transfer-gate', 'bill_c': comparator_bill, 'demand_c': comparator_demand, **team.terms}


def _criteria_word(outcome: CriteriaOutcome) -> str:
    """The table's verdict word: ``met`` or ``not met``, and ``relaxed`` for a smoke winner the relaxed ones take."""
    if outcome.detail.get('relaxed'):
        return 'relaxed' if outcome.met else 'not met'
    return 'met' if outcome.met else 'not met'


def _criteria_phrase(ctx: PipelineContext) -> str:
    return 'criteria relaxed for smoke' if ctx.smoke else 'criteria met'


def _no_winner_text(ctx: PipelineContext, versus: str) -> str:
    if ctx.smoke:
        return 'no eligible winner: no seed has a strictly eligible event, and criteria a to c are relaxed in smoke'
    return f'no eligible winner: no seed meets criteria a to c against {versus}'


def _criteria_table(ctx: PipelineContext, stage: str, validation: Mapping, team: _TeamOutcome,
                    comparator_bill: Mapping[str, float], versus: str) -> None:
    """The selection banner and the table of the terminal sketch: each seed's winner against the frozen comparator."""
    ctx.console.banner(_display(stage), ctx.algo, 'selection')
    frozen_c = math.fsum(comparator_bill.values())
    rows = []
    for seed in ctx.cfg.seeds:
        winner = team.winners.get(seed)
        if winner is None:
            rows.append([str(seed), '-', 'no eligible event'])
            continue
        outcome = team.criteria[seed]
        rows.append([str(seed), str(winner.event), format_usd(winner.bill_c),
                     format_usd(winner.bill_c - frozen_c, signed=True), f'{outcome.months_below}/{len(validation)}',
                     'ok' if strict_reading(outcome)['b'] else 'above', _criteria_word(outcome)])
    ctx.console.table(['seed', 'event', f'{len(validation)}-month bill', versus, 'months below', 'demand',
                       'criteria'], rows)


# --- Pair stages -----------------------------------------------------------------------------------------

def _headline_carries_before(ctx: PipelineContext, stage: str, learners: Sequence[str]) -> dict[str, int]:
    """How many pair stages before ``stage`` handed on a headline for each learner. 0: it is still its prior."""
    names = stage_names(ctx.cfg)
    counts = dict.fromkeys(learners, 0)
    for name in names[:names.index(stage)]:
        if stage_kind(name) != 'pair':
            continue
        record = read_selection(ctx, name)
        if record['carry'] == 'headline':
            for agent in record['carried']:
                if agent in counts:
                    counts[agent] += 1
    return counts


def _version(carries: int) -> str:
    """``prior`` for an actor no pair stage has replaced yet, then ``v1``, ``v2``, as the spec's stage table has it."""
    return 'prior' if carries == 0 else f'v{carries}'


def _goes_forward(learners: Sequence[str], handed: CarryOutcome, headline: RunWinner | None,
                  before: Mapping[str, int]) -> str:
    """The terminal sketch's ``goes forward:`` line: which actors the stage hands on, and from where."""
    if handed.kind == 'headline':
        held = ' and '.join(f'{_PRIOR_OF[agent]} {_version(before[agent] + 1)}' for agent in learners)
        return f'goes forward: {held}, both from s{headline.seed} e{headline.event}'
    held = ' and '.join(f'{_PRIOR_OF[agent]} {_version(before[agent])}' for agent in learners)
    sources = ', '.join(f'{_PRIOR_OF[agent]} from {_display(handed.actors[agent].origin_stage)} '
                        f's{handed.actors[agent].seed} e{handed.actors[agent].event}' for agent in learners)
    return f'goes forward: {held}, the incoming pair unchanged ({sources})'


class PairStage:
    """Train two agents together beside the third agent's partner, from the actors the lineage hands them.

    The headline's two actors go forward when it meets criteria a to c against the frozen incoming pair.
    Otherwise the incoming pair goes forward unchanged and the chain continues. A replay mismatch or a
    failed warm-up check stops the pipeline; an ineligible frozen incoming pair is recorded and never gates.
    In a smoke run the criteria are relaxed (``judge_team_criteria``), so the best strictly eligible winner
    goes forward whatever it bills, and the record's overrides say so.
    """

    def __init__(self, pair: Sequence[str]):
        self.name = pair_stage_name(pair)
        self.pair = tuple(pair)

    def done(self, ctx: PipelineContext) -> bool:
        record = _verified_record(ctx, self.name, _selection_path(ctx, self.name))
        if record is None:
            return False
        _check_inputs(self.name, record, ctx)
        _check_incoming(self.name, record, _incoming(ctx, self.name, keep_missing=True), 'the frozen incoming pair')
        _carry_overrides(ctx, record)
        return True

    def run(self, ctx: PipelineContext) -> None:
        cfg, stage = ctx.cfg, self.name
        started = _normalized(_inputs(ctx))                       # the record carries the inputs it started with
        learners = stage_learners(cfg, stage)
        incoming = _incoming(ctx, stage, keep_missing=True)
        problems = verify_actor_files(incoming, ROOT)
        if problems:
            raise PipelineStop(stage, 'incoming actor files do not match the records that named them: '
                                      + '; '.join(problems))
        baselines = _read_baselines(ctx, stage)
        if baselines is None:
            raise PipelineStop(stage, 'the baselines record is missing. Run the baselines stage first')
        third = next(agent for agent in PIPELINE_AGENTS if agent not in learners)
        validation, selection = _stage_months(ctx)
        init_actors = [incoming[agent].init_entry() for agent in learners]

        # The frozen incoming pair is scored first: its validation bills are a reference line, which the seed
        # configs carry and the gate pins. Its selection months are the pair's own secondary readout.
        env_args = pipeline_env_args(cfg, learners=learners, workload_file=cfg.traces.train, smoke=ctx.smoke)
        jobs = _score_set(ctx, stage, arm=_FROZEN_PAIR, env_args=env_args,
                          algo_args=_scoring_seed_config(ctx)['algo_args'], actors=init_actors,
                          out_dir=_stage_dir(ctx, stage) / 'frozen', validation=validation, selection=selection)
        scored = _set_listing(ctx, _FROZEN_PAIR, jobs, _score(ctx, stage, jobs), validation, selection)
        lines = _reference_lines(baselines, validation, {_ALL_NOOP: _ALL_NOOP, _ALL_RULE: _ALL_RULE,
                                                        'reference-pairing': baselines['pairings'][stage]['reference']})
        lines[_FROZEN_PAIR] = {label: scored['validation'][label]['bill_c'] for label in validation}
        configs = _build_configs(ctx, stage, init_actors=init_actors, reference_lines=lines)
        gate = _run_gate(ctx, stage, configs, incoming)
        check_frozen_figures(stage, _FROZEN_PAIR, scored['validation'], gate['frozen_incoming'], validation)
        comparator_bill, comparator_demand = _comparators(gate, validation)
        gate_months = {label: gate['frozen_incoming'][label] for label in validation}
        ineligible = [label for label, month in gate_months.items() if month['strict_eligible'] is not True]
        if ineligible:
            ctx.console.info(f'the frozen incoming pair is not strictly eligible in {", ".join(ineligible)}: '
                             'recorded, never gating')
        runs = _train(ctx, stage, configs)

        team = _judge_team(ctx, stage, runs, configs, validation, comparator_bill, comparator_demand)
        _criteria_table(ctx, stage, validation, team, comparator_bill, 'vs frozen pair')
        replays, readout, refs = _replay_and_readout(ctx, stage, configs, runs, team.winners, team.headline,
                                                     selection)
        headline = team.headline
        handed = carry(incoming, headline=refs[headline.seed] if headline is not None else None,
                       met=headline is not None)

        payload = _payload(ctx, 'pair-selection', stage, started)
        payload.update({
            'learners': list(learners),
            'third_agent': {'agent': third, 'prior': _PRIOR_OF[third], 'mode': cfg.partners[_PRIOR_OF[third]]},
            'outcome': 'headline' if headline is not None else 'no eligible winner',
            'carry': handed.kind,
            'incoming': _ref_json(incoming),
            'carried': _ref_json(handed.actors),
            'months': {'validation': dict(validation), 'selection': dict(selection)},
            'gate': _gate_entry(ctx, stage, gate),
            'seed_configs': _seed_config_entries(ctx, configs),
            'frozen': {_FROZEN_PAIR: {'actors': _ref_json(incoming), 'gate': gate_months,
                                      'strict_eligible': not ineligible, **scored}},
            'comparator': _comparator_entry(ctx, team, comparator_bill, comparator_demand),
            'warmup': team.warmup,
            'run_winners': {str(seed): {'event': winner.event, 'bill_c': winner.bill_c,
                                        'months_below': team.criteria[seed].months_below,
                                        'a': team.criteria[seed].a, 'b': team.criteria[seed].b,
                                        'c': team.criteria[seed].c, 'met': team.criteria[seed].met}
                            for seed, winner in team.winners.items()},
            'seeds': _seed_entries(stage, runs, team.winners, refs, replays, _criteria_entries(team), 'criteria'),
            'headline': _headline_entry(headline),
            'replay': {'exact': True, 'checked': len(team.winners)},
            'selection_readout': readout,
        })
        _write_record(ctx, stage, _selection_path(ctx, stage), payload)
        if headline is None:
            ctx.console.info(_no_winner_text(ctx, 'the frozen incoming pair'))
        else:
            ctx.console.info(f'headline s{headline.seed} e{headline.event} · {_criteria_phrase(ctx)} · replay exact '
                             f'{len(team.winners)}/{len(team.winners)}')
        ctx.console.info(_goes_forward(learners, handed, headline, _headline_carries_before(ctx, stage, learners)))


# --- Joint stage -----------------------------------------------------------------------------------------

class JointStage:
    """Train the three agents together, starting from the actors the pair chain ends on."""
    name = 'joint'

    def done(self, ctx: PipelineContext) -> bool:
        record = _verified_record(ctx, self.name, _selection_path(ctx, self.name))
        if record is None:
            return False
        _check_inputs(self.name, record, ctx)
        _check_incoming(self.name, record, _incoming(ctx, self.name), 'the frozen chain trio')
        _carry_overrides(ctx, record)
        return True

    def run(self, ctx: PipelineContext) -> None:
        cfg, stage = ctx.cfg, self.name
        learners = stage_learners(cfg, stage)
        baselines = _read_baselines(ctx, stage)
        if baselines is None:
            raise PipelineStop(stage, 'the baselines record is missing. Run the baselines stage first')
        started = _normalized(_inputs(ctx))                       # the record carries the inputs it started with
        chain = _incoming(ctx, stage)
        priors = _incoming(ctx, pair_stage_name(cfg.pair_order[0]), learners)
        problems = verify_actor_files(chain, ROOT) + verify_actor_files(priors, ROOT)
        if problems:
            raise PipelineStop(stage, 'incoming actor files do not match their records: ' + '; '.join(problems))
        validation, selection = _stage_months(ctx)
        same = same_actors(priors, chain)

        # The frozen sets are scored first: their bills are reference lines, which the seed configs carry.
        algo_args = _scoring_seed_config(ctx)['algo_args']
        env_args = pipeline_env_args(cfg, learners=learners, workload_file=cfg.traces.train, smoke=ctx.smoke)
        sets = {_CHAIN_TRIO: chain} if same else {_CHAIN_TRIO: chain, _PRIORS_TRIO: priors}
        jobs_by_set = {arm: _score_set(ctx, stage, arm=arm, env_args=env_args, algo_args=algo_args,
                                       actors=[refs[agent].init_entry() for agent in learners],
                                       out_dir=_stage_dir(ctx, stage) / 'frozen', validation=validation,
                                       selection=selection)
                       for arm, refs in sets.items()}
        records = _score(ctx, stage, [job for jobs in jobs_by_set.values() for job in jobs])
        frozen = {}
        for arm, refs in sets.items():
            frozen[arm] = {'actors': {agent: ref.to_json() for agent, ref in refs.items()}, 'same_as': None,
                           **_set_listing(ctx, arm, jobs_by_set[arm], records, validation, selection)}
        if same:
            frozen[_PRIORS_TRIO] = {'same_as': _CHAIN_TRIO,
                                    'actors': {agent: ref.to_json() for agent, ref in priors.items()}}

        lines = _reference_lines(baselines, validation, {_ALL_NOOP: _ALL_NOOP, _ALL_RULE: _ALL_RULE})
        lines[_CHAIN_TRIO] = {label: frozen[_CHAIN_TRIO]['validation'][label]['bill_c'] for label in validation}
        configs = _build_configs(ctx, stage, init_actors=[chain[agent].init_entry() for agent in learners],
                                 reference_lines=lines)
        gate = _run_gate(ctx, stage, configs, chain)
        check_frozen_figures(stage, _CHAIN_TRIO, frozen[_CHAIN_TRIO]['validation'], gate['frozen_incoming'], validation)
        comparator_bill, comparator_demand = _comparators(gate, validation)
        runs = _train(ctx, stage, configs)

        team = _judge_team(ctx, stage, runs, configs, validation, comparator_bill, comparator_demand)
        _criteria_table(ctx, stage, validation, team, comparator_bill, 'vs frozen')
        headline = team.headline
        replays, readout, refs = _replay_and_readout(ctx, stage, configs, runs, team.winners, headline, selection)

        payload = _payload(ctx, 'joint-selection', stage, started)
        payload.update({
            'outcome': 'headline' if headline is not None else 'no eligible winner',
            'months': {'validation': dict(validation), 'selection': dict(selection)},
            'incoming': _ref_json(chain),
            'same_actors': same, 'frozen': frozen,
            'gate': _gate_entry(ctx, stage, gate),
            'seed_configs': _seed_config_entries(ctx, configs),
            'comparator': _comparator_entry(ctx, team, comparator_bill, comparator_demand),
            'warmup': team.warmup,
            'seeds': _seed_entries(stage, runs, team.winners, refs, replays, _criteria_entries(team), 'criteria'),
            'headline': _headline_entry(headline),
            'headline_actors': _ref_json(refs[headline.seed]) if headline is not None else None,
            'replay': {'exact': True, 'checked': len(team.winners)},
            'selection_readout': readout,
        })
        _write_record(ctx, stage, _selection_path(ctx, stage), payload)
        if headline is None:
            ctx.console.info(_no_winner_text(ctx, 'the frozen chain trio'))
        else:
            ctx.console.info(f'headline s{headline.seed} e{headline.event} · {_criteria_phrase(ctx)} · replay exact '
                             f'{len(team.winners)}/{len(team.winners)}')


# --- The training chain ----------------------------------------------------------------------------------

def build_training_stages(ctx: PipelineContext) -> list[Stage]:
    """Baselines, a prior stage per ``prior_order``, a pair stage per ``pair_order``, then the joint stage.

    The list follows ``stage_names``. Task 16 adds preflight, the final stage and the report around it.
    """
    pairs = {pair_stage_name(pair): pair for pair in ctx.cfg.pair_order}
    built: list[Stage] = []
    for name in stage_names(ctx.cfg):
        kind = stage_kind(name)
        if name == _BASELINES:
            built.append(BaselinesStage())
        elif kind == 'prior':
            built.append(PriorStage(name[len('prior-'):]))
        elif kind == 'pair':
            built.append(PairStage(pairs[name]))
        elif kind == 'joint':
            built.append(JointStage())
    return built
