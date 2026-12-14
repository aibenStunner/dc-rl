"""The final stage of the thesis pipeline: the surviving arms, scored once on the test months.

It scores each arm on March, June, September and December at scenario seed 102, first on the
held-out trace (set ``heldout``) and then on the training trace over the same months (set
``viewed``). It crosschecks the two rule arms through the plain simulator and writes one verdict
file per set. It is the only stage that may name the held-out trace, and it names it only
through ``cfg.traces.heldout``. The test months are spent once it has scored them, so it
refuses rather than rescore.

Arms, in scoring order: ``all-noop`` and ``all-rule``, which belong to the run id and live under
``<run-id>/shared/final/``; one more shared arm for each rule pairing that is neither of those (below);
each prior's headline beside its configured partners, ``prior-<name>``; the frozen-priors trio; the
frozen chain trio; and the joint headline, only when the joint stage found an eligible winner. When
the two trios are the same actors the chain trio is scored once, with ``same_as: frozen-priors-trio``.
A pair headline is never an arm. The frozen-priors trio is scored so the report can show what the pair
chain added, and no criterion reads it (D13).

Rule pairings. A prior's bar compares its headline with that prior's learner at its rule beside the
other two agents as configured (``stages._arms``). With rule partners that is ``all-rule``. With a noop
partner it is a mixed arm, and each distinct mode triple becomes one more shared arm, named as the
baselines stage names it: ``mix-<workload>-<cooling>-<battery>`` with each mode ``noop`` or ``rule``,
for example ``mix-noop-rule-rule``. Priors whose pairings have the same triple share one arm. Such an
arm has no actors, is scored once per run id under ``<run-id>/shared/final/`` like all-noop and
all-rule, and is crosschecked through the plain simulator like them. The shipped config, whose
partners are all rules, has none, so its arm list is the one above without them.

Records. Everything is a write-once record, read only, registered in the algorithm's manifest.
Scored months are ``<arm>-<set>-<month>.json``, each with its request beside it as
``score/<arm>-<set>-<month>.request.json``, the layout ``score_parallel`` writes. Crosschecks are
``shared/final/crosscheck-<arm>-<set>-<month>.json``. Verdicts are
``<algo>/stages/final/verdicts-<set>.json``. File names parse the set with ``split('-')[-2]``. A
registered record is never rewritten. A verdict file that exists but was never registered, which is
what a crash between its write and the manifest save leaves, is set aside by ``stages._write_record``
and written again from the same verified records.

Locks. The shared arms are written by whichever algorithm of a run id gets there first, and they are
safe because the run directory lock, ``run.lock`` (``records.RunLock``), serialises every algorithm of
a run id: it is held by the command line for the whole invocation, so two algorithms never score or
crosscheck the shared arms at once. This module takes no second lock for them. ``final.lock`` below
only separates the first run of one algorithm from a resume of it. Task 16 must hold the run lock for
the whole invocation, because this stage relies on it.

Order of a run, each step refusing with ``PipelineStop`` before the next:

1. Every record in the manifest verifies. A record that does not, a smoke record in a real run and a
   real record in a smoke run all stop the stage, before anything is created.
2. The arms and requests are built. A real run first hashes the held-out trace once and compares it
   with the SHA-256 ``run.json`` recorded, so a different trace stops the stage before any request
   exists. Every actor file is checked against the record that named it.
3. ``stages/final/final.lock`` is created with ``O_EXCL`` and never removed. An existing lock means
   the stage is resuming.
4. Every out that already exists is checked against its request. One that was not scored from this
   request stops the stage, naming it, and nothing is scored: a written record is never scored
   again, and a person must set it aside by hand. The ones that pass are registered if they are not
   yet, and never rewritten.
5. The held-out set is scored in one call, then the viewed set, and only the outs that do not exist
   are handed to the scorer.
6. The rule arms are crosschecked, both sets, held-out first, within
   ``criteria.reconciliation_tolerance_c``. Every month is written, then the first gap stops the
   stage, naming the arm, set and month. A written crosscheck is never rerun, a failed one included.
7. One verdict file per set is written.

A crash after step 3 leaves the lock, and whichever outs the scorer finished: they exist but are not
registered. The resume registers them, scores the rest and goes on. A crash before the first out
leaves only the lock, and the resume scores everything, because nobody has seen a figure.

Held-out path and SHA-256. The path is ``WORKLOAD_DIR / cfg.traces.heldout`` and the SHA-256 is
``run.json["trace_sha256"]["heldout"]["sha256"]``, whose ``file`` must be the configured name. This
module reads the trace once per ``run``, to hash it, and never otherwise. The scoring and
crosscheck children open it as their environment does. ``done`` and the verdicts never touch it.

Smoke. A smoke run rehearses on the smoke months of the training trace, January at init day 0, as
the set ``rehearsal``. It never names or opens the held-out trace, reads no ``run.json``, writes no
test-month figure, and marks every record smoke. Its joint stage takes the best eligible winner forward
under relaxed criteria a to c, so the joint arm is scored and judged under the same relaxed criteria.

``done`` is read only. It writes no file, creates no directory, saves no manifest and prints
nothing. It is true when the lock exists and every expected out, request, crosscheck and verdict
file exists, is registered and verifies.

Seams a test may replace, all on this module: ``WORKLOAD_DIR``, ``_run_jobs``, ``plain_rule_month``,
``SustainDC`` and ``EnvConfig``. Whatever calls ``run`` must do it under ``if __name__ == '__main__'``,
because the crosscheck starts a spawn pool.
"""
from __future__ import annotations

import json
import math
import os
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from harl.envs.sustaindc.fixed_month_validation import month_steps
from harl.envs.sustaindc.partner_rules import NOOP_ACTIONS, battery_greedy_action, cooling_tracking_action
from harl.envs.sustaindc.pipeline_env import PIPELINE_AGENTS, validate_pipeline_block
from pipeline import stages
from pipeline.config import AGENT_OF_PRIOR, ROOT, PipelineConfig, pair_stage_name, pipeline_env_args
from pipeline.console import format_usd
from pipeline.gates import (
    _CALENDAR_NAMES,
    _STEPS_PER_HOUR,
    _TEAM,
    SCENARIO_SEED,
    _Failed,
    _Job,
    _options,
    _plain_args,
    _quiet,
    _run_jobs,
)
from pipeline.launcher import SCORE_DIR_NAME, _check_scored, _same_request, _ScoreJob
from pipeline.lineage import ActorRef, same_actors, verify_actor_files
from pipeline.records import read_record, sha256_file
from pipeline.selection import RunWinner, prior_bar
from pipeline.stages import PipelineContext, PipelineStop
from sustaindc_env import EnvConfig, SustainDC

# Where the traces live. The held-out file is this directory's ``cfg.traces.heldout``.
WORKLOAD_DIR = ROOT / 'data' / 'Workload'
LOCK_NAME = 'final.lock'

_STAGE = 'final'
_ALL_NOOP, _ALL_RULE = stages._ALL_NOOP, stages._ALL_RULE
_CHAIN_TRIO, _PRIORS_TRIO = stages._CHAIN_TRIO, stages._PRIORS_TRIO
_JOINT = 'joint'
_SHARED_ARMS = (_ALL_NOOP, _ALL_RULE)
_HELDOUT, _VIEWED, _REHEARSAL = 'heldout', 'viewed', 'rehearsal'
_BILL_KEY = stages._BILL_KEY
_SHOWN_PROBLEMS = 5


# --- Arms and requests ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    """One scored arm. ``kind`` is ``shared`` for all-noop, all-rule and the mixed rule pairings, then ``prior``,
    ``trio`` or ``joint``.

    ``learners`` are in simulator order and ``actors`` holds one ``ActorRef`` per learner. ``partners``
    maps every agent to ``noop`` or ``rule`` for a shared arm, and is ``None`` for the others, whose
    non-learners take the configured partners. ``same_as`` names the frozen-priors trio when this
    chain trio is the same set of actors.
    """
    name: str
    kind: str
    learners: tuple
    partners: Mapping | None
    actors: Mapping
    same_as: str | None = None


@dataclass(frozen=True)
class _Item:
    """One arm, set and month: the out it is scored into and the request record beside it."""
    arm: Arm
    set: str
    trace: str
    month: str
    day: int
    out: Path

    @property
    def request_path(self) -> Path:
        return self.out.parent / SCORE_DIR_NAME / f'{self.out.stem}.request.json'

    @property
    def label(self) -> str:
        return f'final {self.arm.name} {self.set} {self.month}'

    @property
    def key(self) -> str:
        return f'{self.arm.name}-{self.set}-{self.month}'


def _final_dir(ctx: PipelineContext) -> Path:
    return ctx.algo_dir / 'stages' / _STAGE


def _shared_dir(ctx: PipelineContext) -> Path:
    return ctx.run_root / stages._SHARED / _STAGE


def _rel(ctx: PipelineContext, path: Path) -> str:
    return stages._rel(ctx, path)


def _problem_text(problems: Sequence[str]) -> str:
    shown = '; '.join(problems[:_SHOWN_PROBLEMS])
    more = len(problems) - _SHOWN_PROBLEMS
    return shown + (f' and {more} more' if more > 0 else '')


def _rule_pairing_arms(cfg: PipelineConfig) -> list[Arm]:
    """One shared arm for each distinct rule pairing that is neither all-noop nor all-rule, in prior order.

    A prior's rule pairing is its learner at its rule beside the other two agents as configured, as the
    baselines stage builds it (``stages._arms``). With rule partners that is all-rule. With a noop partner
    it is a mixed arm named ``mix-<workload>-<cooling>-<battery>``, for example ``mix-noop-rule-rule``,
    and priors whose pairings have the same mode triple share the one arm. Its partners are scored the
    way all-noop and all-rule are: no learners, every agent at its mode, for every algorithm alike.
    """
    modes_of, pairings = stages._arms(cfg)
    arms, seen = [], set()
    for prior in cfg.prior_order:
        name = pairings[f'prior-{prior}']['rule']
        modes = tuple(modes_of[name])
        if name in _SHARED_ARMS or modes in seen:
            continue
        seen.add(modes)
        arms.append(Arm(name, 'shared', (), dict(zip(PIPELINE_AGENTS, modes)), {}))
    return arms


def _joint_record(ctx: PipelineContext, chain: Mapping[str, ActorRef]) -> dict:
    """The verified joint selection record, started from the chain trio it names."""
    try:
        record = stages.read_selection(ctx, _JOINT)
    except FileNotFoundError as error:
        raise PipelineStop(_STAGE, f'the joint selection record is missing, so there is no chain trio to judge '
                                   f'the joint stage against: {error}') from error
    stages._check_inputs(_STAGE, record, ctx)
    stages._check_incoming(_STAGE, record, chain, 'the frozen chain trio')
    stages._carry_overrides(ctx, record)
    return record


def _joint_actors(record: Mapping) -> dict[str, ActorRef]:
    raw = record.get('headline_actors')
    if not isinstance(raw, Mapping) or set(raw) != set(PIPELINE_AGENTS):
        raise PipelineStop(_STAGE, f'the joint record has outcome {record.get("outcome")!r} but its '
                                   f'headline_actors are {raw!r}, not one actor for each of {list(PIPELINE_AGENTS)}')
    try:
        return {agent: ActorRef.from_json(raw[agent]) for agent in PIPELINE_AGENTS}
    except ValueError as error:
        raise PipelineStop(_STAGE, f'the joint record\'s headline_actors are malformed: {error}') from error


def final_arms(ctx: PipelineContext) -> list[Arm]:
    """The arms the final stage scores, in scoring order. It reads and verifies the earlier records, and prints nothing.

    all-noop and all-rule, then a shared arm for each other rule pairing (none with the shipped rule
    partners), then each prior's headline in its pairing, the frozen-priors trio, the frozen chain trio
    and the joint headline. The prior headlines are each prior's ``headline_actor``,
    folded by ``incoming_actors`` before the first pair stage, which is also the frozen-priors trio.
    The chain trio is the fold after every pair stage. Equal trios under ``same_actors`` give one arm,
    ``frozen-chain-trio``, with ``same_as`` naming the other. The joint headline is an arm only when
    the joint record's outcome is ``headline``. A pair headline is never an arm.
    """
    cfg = ctx.cfg
    priors = stages._incoming(ctx, pair_stage_name(cfg.pair_order[0]), PIPELINE_AGENTS)
    chain = stages._incoming(ctx, _STAGE, PIPELINE_AGENTS)
    joint = _joint_record(ctx, chain)

    arms = [Arm(_ALL_NOOP, 'shared', (), dict.fromkeys(PIPELINE_AGENTS, 'noop'), {}),
            Arm(_ALL_RULE, 'shared', (), dict.fromkeys(PIPELINE_AGENTS, 'rule'), {}),
            *_rule_pairing_arms(cfg)]
    for prior in cfg.prior_order:
        agent = AGENT_OF_PRIOR[prior]
        arms.append(Arm(f'prior-{prior}', 'prior', (agent,), None, {agent: priors[agent]}))
    same = same_actors(priors, chain)
    if not same:
        arms.append(Arm(_PRIORS_TRIO, 'trio', PIPELINE_AGENTS, None, priors))
    arms.append(Arm(_CHAIN_TRIO, 'trio', PIPELINE_AGENTS, None, chain, same_as=_PRIORS_TRIO if same else None))
    if joint['outcome'] == 'headline':
        arms.append(Arm(_JOINT, 'joint', PIPELINE_AGENTS, None, _joint_actors(joint)))
    return arms


def _sets(ctx: PipelineContext) -> dict[str, tuple[str, dict]]:
    """``{set: (trace file, {month: init day})}``, held-out first.

    A smoke run has the one set ``rehearsal``, on the training trace and the smoke months, which the
    config requires to be validation months. It never reads ``cfg.traces.heldout`` or a test month.
    """
    cfg = ctx.cfg
    if ctx.smoke:
        rehearsal, _ = stages._stage_months(ctx)
        return {_REHEARSAL: (cfg.traces.train, dict(rehearsal))}
    test = {_CALENDAR_NAMES[day]: day for day in cfg.months.test}
    return {_HELDOUT: (cfg.traces.heldout, test), _VIEWED: (cfg.traces.train, dict(test))}


def _items(ctx: PipelineContext, arms: Sequence[Arm]) -> list[_Item]:
    """Every arm, set and month, the held-out set first, each set in arm order, each arm in month order."""
    items = []
    for set_name, (trace, months) in _sets(ctx).items():
        for arm in arms:
            out_dir = _shared_dir(ctx) if arm.kind == 'shared' else _final_dir(ctx)
            for month, day in months.items():
                items.append(_Item(arm, set_name, trace, month, day, out_dir / f'{arm.name}-{set_name}-{month}.json'))
    return items


def _env_args(ctx: PipelineContext, arm: Arm, trace: str) -> dict:
    if arm.kind == 'shared':
        return pipeline_env_args(ctx.cfg, learners=[], partners=dict(arm.partners), workload_file=trace,
                                 smoke=ctx.smoke)
    return pipeline_env_args(ctx.cfg, learners=list(arm.learners), workload_file=trace, smoke=ctx.smoke)


def _recorded_heldout_sha256(ctx: PipelineContext) -> str:
    """The SHA-256 ``run.json`` recorded for the held-out trace, whose file name must be the configured one."""
    path = ctx.run_root / 'run.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise PipelineStop(_STAGE, f'run.json cannot be read, so the held-out trace has no recorded SHA-256 to '
                                   f'check: {error}') from error
    traces = data.get('trace_sha256') if isinstance(data, Mapping) else None
    entry = traces.get(_HELDOUT) if isinstance(traces, Mapping) else None
    if not isinstance(entry, Mapping):
        raise PipelineStop(_STAGE, 'run.json records no SHA-256 for the held-out trace')
    digest = entry.get('sha256')
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest):
        raise PipelineStop(_STAGE, f'run.json holds {digest!r} as the held-out trace SHA-256, not 64 hex digits')
    if entry.get('file') != ctx.cfg.traces.heldout:
        raise PipelineStop(_STAGE, f'run.json recorded the held-out SHA-256 for {entry.get("file")!r}, and the config '
                                   f'names {ctx.cfg.traces.heldout!r}')
    return digest


def _verify_heldout(ctx: PipelineContext) -> str:
    """Hash the held-out trace and compare it with ``run.json``. The one read of it by this module."""
    recorded = _recorded_heldout_sha256(ctx)
    path = WORKLOAD_DIR / ctx.cfg.traces.heldout
    try:
        actual = sha256_file(path)
    except OSError as error:
        raise PipelineStop(_STAGE, f'the held-out trace cannot be read to check its SHA-256: {error}') from error
    if actual != recorded:
        raise PipelineStop(_STAGE, f'the held-out trace has SHA-256 {actual}, and run.json recorded {recorded}. '
                                   'It is not the trace the run was frozen with, so nothing was scored')
    return actual


def _requests(ctx: PipelineContext, arms: Sequence[Arm]) -> list[tuple[_Item, dict]]:
    """``(item, request)`` for every arm, set and month. A real run verifies the held-out trace first, once."""
    if not ctx.smoke:
        _verify_heldout(ctx)
    algo_args = stages._scoring_seed_config(ctx)['algo_args']
    env_args, pairs = {}, []
    for item in _items(ctx, arms):
        key = (item.arm.name, item.trace)
        if key not in env_args:
            env_args[key] = _env_args(ctx, item.arm, item.trace)
        request = stages._request(ctx, env_args=env_args[key], algo_args=algo_args,
                                  actors=[item.arm.actors[agent].init_entry() for agent in item.arm.learners],
                                  label=item.label, name=item.month, day=item.day)
        pairs.append((item, request))
    return pairs


def final_requests(ctx: PipelineContext, arms: Sequence[Arm]) -> list[tuple[dict, Path]]:
    """``(request, out)`` for every arm, set and month: the held-out set first, then the viewed set.

    Outs are named ``<arm>-<set>-<month>.json``. A held-out request names ``cfg.traces.heldout`` and a
    viewed one the training trace. In a real run the held-out trace's SHA-256 is verified against
    ``run.json`` before any request is built, and a difference raises ``PipelineStop``. A smoke run
    has the one set ``rehearsal`` and reads no held-out file.
    """
    return [(request, item.out) for item, request in _requests(ctx, arms)]


# --- Reading records ----------------------------------------------------------------------------

def _read_registered(ctx: PipelineContext, path: Path) -> dict:
    """The record at ``path``, which must be registered and match its SHA-256."""
    rel = _rel(ctx, path)
    expected = ctx.manifest.sha256_of(rel)
    if expected is None:
        raise PipelineStop(_STAGE, f'record {rel} is not registered in the manifest')
    return stages._read_verified(ctx, _STAGE, path, expected, f'record {rel}')


def _unregistered(ctx: PipelineContext, paths: Sequence[Path]) -> list[Path]:
    return [path for path in paths if ctx.manifest.sha256_of(_rel(ctx, path)) is None]


def _register_new(ctx: PipelineContext, paths: Sequence[Path]) -> None:
    """Register the paths the manifest does not list yet. It saves only when there is one."""
    new = _unregistered(ctx, paths)
    if new:
        stages._register(ctx, new)


def _check_written(ctx: PipelineContext, item: _Item, request: dict) -> None:
    """An out that exists and is not registered must have been scored from this request, or the stage stops.

    That is an out the scorer finished before a crash, or one another algorithm scored. It is never
    scored again: a mismatch raises ``PipelineStop`` and a person sets the out aside by hand. A shared
    arm has no actors and the same score for every algorithm, so its stored request is compared without
    the ``algo`` and ``algo_args`` it was written with.
    """
    try:
        if item.arm.kind == 'shared' and os.path.lexists(item.request_path):
            stored = read_record(item.request_path, allow_smoke=True)
            request = {**request, 'algo': stored.get('algo'), 'algo_args': stored.get('algo_args')}
        job = _ScoreJob(request=request, out=item.out, request_path=item.request_path,
                        log_path=item.request_path.with_name(f'{item.out.stem}.log'))
        _check_scored(job, _same_request(job))
    except (OSError, ValueError, TypeError) as error:
        raise PipelineStop(_STAGE, f'{_rel(ctx, item.out)} is written but was not scored from the request this '
                                   f'stage builds, and a written record is never scored again. Set it aside by '
                                   f'hand to score it: {error}') from error


# --- Crosscheck ---------------------------------------------------------------------------------

def plain_rule_month(env_args: dict, init_day: int) -> dict:
    """One whole month of a rule or noop arm through a plain ``SustainDC``, with no wrapper.

    Each agent follows its partner mode, read at the moments the wrapper reads them: the running peak
    and the state of charge before ``begin_step``, and the facility load and PV after it. Workload
    is the simulator's own peak-cap rule called with the interval's cooling action, cooling tracks
    ``cooling_rule_setpoint_c`` from the current setpoint, and battery is the greedy rule. Returns
    ``steps``, ``bill_c`` and ``off_noop_steps``, the intervals each agent applied an action other than
    its noop. Nothing here builds ``PipelineLockstepEnv``. Two pieces are shared with the wrapper path:
    ``partner_rules``, and ``validate_pipeline_block`` from ``harl/envs/sustaindc/pipeline_env.py``, which
    checks the ``pipeline_lockstep`` block of ``env_args`` (agents, reward mode, learners, partners and the
    cooling rule setpoint) and returns it. It builds no environment.
    """
    block = validate_pipeline_block(env_args)
    if block.learners:
        raise ValueError(f'the plain path drives rule and noop arms, not learners: {list(block.learners)}')
    rule = {agent: block.partners[agent] == 'rule' for agent in PIPELINE_AGENTS}
    bills, off = [], dict.fromkeys(PIPELINE_AGENTS, 0)
    with _quiet():
        env = SustainDC(EnvConfig(_plain_args(env_args)))
        env.reset(seed=SCENARIO_SEED, options=_options(init_day))
        for _ in range(month_steps(init_day)):
            peak_kw = float(env.price_m.state.running_peak_kw)
            soc = float(env.bat_env.get_battery_soc())
            dc = (cooling_tracking_action(float(env.dc_env.raw_curr_stpt), block.cooling_rule_setpoint_c)
                  if rule['agent_dc'] else NOOP_ACTIONS['agent_dc'])
            ls = (int(env.ls_env.peak_cap_action(env._workload_peak_context(dc)))
                  if rule['agent_ls'] else NOOP_ACTIONS['agent_ls'])
            env.begin_step({'agent_ls': ls, 'agent_dc': dc})
            bat = (battery_greedy_action(running_peak_kw=peak_kw, soc=soc,
                                         load_kw=float(env.dc_info['dc_total_power_kW']),
                                         pv_kw=float(env.pv_m.get_current_ac_kwh()) * _STEPS_PER_HOUR)
                   if rule['agent_bat'] else NOOP_ACTIONS['agent_bat'])
            actions = {'agent_ls': ls, 'agent_dc': dc, 'agent_bat': bat}
            _, _, terminated, truncated, info = env.step(actions)
            bills.append(float(info[_TEAM]['total_price_cost_this_step_c']))
            for agent, action in actions.items():
                off[agent] += int(action != NOOP_ACTIONS[agent])
            if terminated[_TEAM] or truncated[_TEAM]:
                break
    return {'steps': len(bills), 'bill_c': math.fsum(bills), 'off_noop_steps': off}


def _crosscheck_path(ctx: PipelineContext, item: _Item) -> Path:
    return _shared_dir(ctx) / f'crosscheck-{item.arm.name}-{item.set}-{item.month}.json'


def _load_crosscheck(ctx: PipelineContext, item: _Item) -> dict | None:
    """A written crosscheck, or ``None``. It must parse, carry today's inputs and name the out as it is.

    The record is shared by every algorithm of the run id, so another algorithm's manifest may not
    list it yet. It is registered here, as the shared baselines record is.
    """
    path = _crosscheck_path(ctx, item)
    if not os.path.lexists(path):
        return None
    rel = _rel(ctx, path)
    expected = ctx.manifest.sha256_of(rel)
    record = stages._read_verified(ctx, _STAGE, path, expected, f'record {rel}')
    stages._check_inputs(_STAGE, record, ctx, shared=True)
    if record['score']['sha256'] != sha256_file(item.out):
        raise PipelineStop(_STAGE, f'{rel} was written against another version of {_rel(ctx, item.out)}')
    if expected is None:
        stages._register(ctx, [path])
    return record


def _gap_text(item: _Item, record: Mapping) -> str:
    plain = record['plain']
    if plain['steps'] != record['expected_steps']:
        return (f'the plain simulator path ran {plain["steps"]} intervals of {item.arm.name} on the {item.set} set '
                f'in {item.month}, and the month has {record["expected_steps"]}')
    return (f'the plain simulator path bills {plain["bill_c"]} c for {item.arm.name} on the {item.set} set in '
            f'{item.month}, the scored record {record["score"]["bill_c"]} c, {record["gap_c"]} c apart and over '
            f'the {record["tolerance_c"]} c tolerance')


def _crosscheck(ctx: PipelineContext, arms: Sequence[Arm], *, verified: bool, inputs: Mapping | None = None) -> dict:
    """Crosscheck every shared arm month. ``verified`` says the held-out trace's SHA-256 was already checked."""
    cfg = ctx.cfg
    if cfg.scenario_seed != SCENARIO_SEED:
        raise PipelineStop(_STAGE, f'the plain path scores at scenario seed {SCENARIO_SEED}; the config has '
                                   f'{cfg.scenario_seed}')
    tolerance_c = cfg.criteria.reconciliation_tolerance_c
    items = [item for item in _items(ctx, arms) if item.arm.kind == 'shared']
    records, todo, env_args = {}, [], {}
    for item in items:
        records[item.key] = _load_crosscheck(ctx, item)
        if records[item.key] is None:
            key = (item.arm.name, item.trace)
            if key not in env_args:
                env_args[key] = _env_args(ctx, item.arm, item.trace)
            todo.append(item)
    if todo:
        if not verified and not ctx.smoke and any(item.set == _HELDOUT for item in todo):
            _verify_heldout(ctx)
        ctx.console.info(f'crosscheck: running {len(todo)} months of the rule arms through the plain simulator')
        jobs = [_Job(key=item.key, fn=plain_rule_month,
                     kwargs={'env_args': env_args[(item.arm.name, item.trace)], 'init_day': item.day})
                for item in todo]
        results = _run_jobs(jobs, ctx.workers)
        failed = []
        for item in todo:
            result = results.get(item.key)
            if result is None or isinstance(result, _Failed):
                failed.append((item, 'no result' if result is None else result.error))
                continue
            score = _read_registered(ctx, item.out)
            bill_c = float(score['summary'][_BILL_KEY])
            gap_c = abs(float(result['bill_c']) - bill_c)
            expected_steps = month_steps(item.day)
            payload = {
                'kind': 'final-crosscheck', 'stage': _STAGE, 'algo': ctx.algo, 'overrides': list(ctx.overrides),
                'inputs': (_shared_inputs(inputs) if inputs is not None
                           else stages._normalized(stages._inputs(ctx, shared=True))),
                'arm': item.arm.name, 'set': item.set, 'case': [item.month, item.day],
                'tolerance_c': tolerance_c, 'gap_c': gap_c, 'expected_steps': expected_steps,
                'passed': bool(gap_c <= tolerance_c and result['steps'] == expected_steps),
                'plain': dict(result),
                'score': {'file': _rel(ctx, item.out), 'sha256': sha256_file(item.out), 'bill_c': bill_c},
            }
            records[item.key] = stages._write_record(ctx, _STAGE, _crosscheck_path(ctx, item), payload)
        if failed:
            item, error = failed[0]
            raise PipelineStop(_STAGE, f'the plain simulator path failed on {item.arm.name} in the {item.set} set: '
                                       f'{error}. {len(failed)} of {len(todo)} months failed, and the others are '
                                       'written', month=item.month)
    checks = {}
    for item in items:
        checks.setdefault(item.set, {}).setdefault(item.arm.name, {})[item.month] = records[item.key]
    for item in items:
        record = records[item.key]
        if not record['passed']:
            raise PipelineStop(_STAGE, _gap_text(item, record), month=item.month)
    return checks


def _shared_inputs(inputs: Mapping) -> dict:
    """The run-id inputs of a shared record, from the algorithm inputs the stage captured: without ``algo``."""
    return {name: value for name, value in inputs.items() if name != 'algo'}


def crosscheck_rule_arms(ctx: PipelineContext) -> dict:
    """Rescore all-noop and all-rule through the plain simulator and require each month within the tolerance.

    Returns ``{set: {arm: {month: record}}}``, held-out first. A record is written for every month
    before a gap stops the stage, so a rerun reads them and never reruns the plain path. A month more
    than ``criteria.reconciliation_tolerance_c`` from its scored bill raises ``PipelineStop`` naming the
    arm, set and month. Both arms must already be scored and registered.
    """
    return _crosscheck(ctx, final_arms(ctx), verified=False)


# --- Verdicts -----------------------------------------------------------------------------------

def _rules(ctx: PipelineContext) -> Mapping:
    """The fixed-month validation rules every stage judged eligibility with."""
    return stages._scoring_seed_config(ctx)['algo_args']['eval']['fixed_month_validation']


def _verdict_path(ctx: PipelineContext, set_name: str) -> Path:
    return _final_dir(ctx) / f'verdicts-{set_name}.json'


def _existing_verdict(ctx: PipelineContext, path: Path) -> dict | None:
    """A registered verdict, verified, or ``None`` when there is none to keep."""
    if not os.path.lexists(path) or ctx.manifest.sha256_of(_rel(ctx, path)) is None:
        return None
    record = _read_registered(ctx, path)
    stages._check_inputs(_STAGE, record, ctx)
    stages._carry_overrides(ctx, record)
    return record


def _arm_entry(arm: Arm, listing: Mapping) -> dict:
    months = list(listing.values())
    return {
        'kind': arm.kind, 'same_as': arm.same_as,
        'actors': {agent: ref.to_json() for agent, ref in arm.actors.items()},
        'months': dict(listing),
        'bill_c': math.fsum(month['bill_c'] for month in months),
        'adjusted_bill_c': math.fsum(month['adjusted_bill_c'] for month in months),
        'demand_c': math.fsum(month['demand_c'] for month in months),
        'max_peak_kw': max(month['grid_peak_kw'] for month in months),
        'strict_eligible': all(month['strict_eligible'] for month in months),
    }


def _best_validation(joint: Mapping) -> dict | None:
    """The joint stage's lowest-billing run winner on the validation months, whether or not it met a to c."""
    best = None
    for seed, entry in (joint.get('seeds') or {}).items():
        winner = entry.get('winner')
        if winner is None:
            continue
        key = (winner['bill_c'], winner['max_peak_kw'], int(seed), winner['event'])
        if best is None or key < best[0]:
            best = (key, {'seed': int(seed), 'event': winner['event'], 'bill_c': winner['bill_c'],
                          'max_peak_kw': winner['max_peak_kw']})
    return None if best is None else best[1]


def _prior_verdicts(ctx: PipelineContext, arms: Sequence[Arm], months: Mapping, listings: Mapping,
                    summaries: Mapping, rules: Mapping) -> dict:
    """Each prior's bar on this set: its own rule pairing's four-month sum and the all-noop sum of the same set."""
    cfg = ctx.cfg
    _, pairings = stages._arms(cfg)
    sums = {name: math.fsum(month['adjusted_bill_c'] for month in listing.values())
            for name, listing in listings.items()}
    verdicts = {}
    for arm in arms:
        if arm.kind != 'prior':
            continue
        (ref,) = arm.actors.values()
        listing = listings[arm.name]
        rule_arm = pairings[arm.name]['rule']
        winner = RunWinner(seed=ref.seed, event=ref.event, bill_c=sums[arm.name],
                           max_peak_kw=max(month['grid_peak_kw'] for month in listing.values()),
                           result=stages._validation_result(months, summaries[arm.name]))
        bar = prior_bar(winner, rule_pairing_c=sums[rule_arm], all_noop_c=sums[_ALL_NOOP],
                        fraction=cfg.criteria.prior_bar_noop_fraction, rules=rules, months=months)
        verdicts[arm.name[len('prior-'):]] = {
            'arm': arm.name, 'headline': {'seed': ref.seed, 'event': ref.event}, 'headline_actor': ref.to_json(),
            'rule_pairing_arm': rule_arm, 'rule_pairing_c': sums[rule_arm], 'all_noop_c': sums[_ALL_NOOP],
            'fraction': cfg.criteria.prior_bar_noop_fraction, 'ceiling_c': bar.ceiling_c, 'bill_c': winner.bill_c,
            'met': bar.met, 'reasons': list(bar.reasons),
        }
    return verdicts


def _joint_verdict(ctx: PipelineContext, joint: Mapping, arms: Sequence[Arm], months: Mapping, listings: Mapping,
                   summaries: Mapping, rules: Mapping) -> dict:
    """Criteria a to c for the joint headline on this set, against the frozen chain trio's months on the same set.

    The criteria are ``stages.judge_team_criteria``'s, the config's in a real run and relaxed in smoke, where
    the verdict's comparator terms and the criteria's detail say so.
    """
    cfg = ctx.cfg
    chain = listings[_CHAIN_TRIO]
    comparator_bill = {label: month['adjusted_bill_c'] for label, month in chain.items()}
    comparator_demand = {label: month['demand_c'] for label, month in chain.items()}
    verdict = {
        'outcome': joint['outcome'], 'arm': None, 'headline': None, 'criteria': None,
        'best_validation': _best_validation(joint),
        'comparator': {'arm': _CHAIN_TRIO, 'bill_c': comparator_bill, 'demand_c': comparator_demand,
                       **stages.effective_team_terms(cfg, ctx.smoke, len(months))},
    }
    if any(arm.name == _JOINT for arm in arms):
        outcome = stages.judge_team_criteria(cfg, ctx.smoke, stages._validation_result(months, summaries[_JOINT]),
                                             comparator_month_c=comparator_bill,
                                             comparator_demand_c=comparator_demand, rules=rules)
        headline = joint['headline']
        verdict.update(arm=_JOINT, headline={'seed': headline['seed'], 'event': headline['event']},
                       criteria={'a': outcome.a, 'b': outcome.b, 'c': outcome.c, 'met': outcome.met,
                                 'months_below': outcome.months_below, 'detail': outcome.detail})
    return verdict


def final_verdicts(ctx: PipelineContext, set_name: str, *, inputs: Mapping | None = None) -> dict:
    """The selection criteria judged on one set, written once to ``stages/final/verdicts-<set>.json``.

    The joint headline's criteria a to c use the frozen chain trio's per-month bill and demand on this
    set as comparators, never the frozen-priors trio's. Each prior's bar is its headline's four months
    on this set against the four-month sum of its rule pairing on this set plus the config's fraction
    of the all-noop four-month sum on the same set. Both go through ``stages.judge_team_criteria`` and
    ``prior_bar`` with the fixed-month validation rules. In a smoke run the joint criteria are relaxed, as
    the joint stage's were, and the verdict's overrides say so. A joint stage with no eligible winner has no
    arm and no criteria, and the verdict carries its best validation figures. Every arm's months and the rule
    arms' crosschecks are read from verified records, and the crosschecks must have passed. A registered
    verdict is read, verified and returned, and never rewritten. A verdict file that exists but was never
    registered, which is what a crash between its write and the manifest save leaves, is set aside by
    ``stages._write_record`` and written again from the same verified records.
    """
    sets = _sets(ctx)
    if set_name not in sets:
        raise ValueError(f'set must be one of {list(sets)}, not {set_name!r}')
    arms = final_arms(ctx)
    path = _verdict_path(ctx, set_name)
    existing = _existing_verdict(ctx, path)
    if existing is not None:
        return existing
    trace, months = sets[set_name]
    items = [item for item in _items(ctx, arms) if item.set == set_name]
    listings, summaries = {}, {}
    for item in items:
        record = _read_registered(ctx, item.out)
        listing = listings.setdefault(item.arm.name, {})
        listing[item.month] = stages._month_listing(ctx, stages._Score(item.month, {}, item.out), record, item.day)
        summaries.setdefault(item.arm.name, {})[item.month] = record['summary']
    crosscheck = {}
    for item in items:
        if item.arm.kind != 'shared':
            continue
        record = _load_crosscheck(ctx, item)
        if record is None or not record['passed']:
            raise PipelineStop(_STAGE, f'the crosscheck of {item.arm.name} on the {set_name} set in {item.month} '
                                       'has not passed, so there is no verdict', month=item.month)
        crosscheck.setdefault(item.arm.name, {})[item.month] = {
            'gap_c': record['gap_c'], 'tolerance_c': record['tolerance_c'], 'passed': record['passed'],
            'file': _rel(ctx, _crosscheck_path(ctx, item)), 'sha256': sha256_file(_crosscheck_path(ctx, item))}
    rules = _rules(ctx)
    joint = stages.read_selection(ctx, _JOINT)
    stages.note_relaxed_gates(ctx)
    stages.note_relaxed_criteria(ctx)
    payload = {
        'kind': 'final-verdicts', 'stage': _STAGE, 'algo': ctx.algo, 'overrides': list(ctx.overrides),
        'inputs': dict(inputs) if inputs is not None else stages._normalized(stages._inputs(ctx)),
        'set': set_name, 'trace': trace, 'headline_set': set_name == _HELDOUT, 'months': dict(months),
        'arms': {arm.name: _arm_entry(arm, listings[arm.name]) for arm in arms},
        'priors': _prior_verdicts(ctx, arms, months, listings, summaries, rules),
        'joint': _joint_verdict(ctx, joint, arms, months, listings, summaries, rules),
        'crosscheck': crosscheck,
    }
    if set_name == _HELDOUT:
        payload['trace_sha256'] = _recorded_heldout_sha256(ctx)
    return stages._write_record(ctx, _STAGE, path, payload)


# --- The stage ---------------------------------------------------------------------------------

def _take_lock(ctx: PipelineContext) -> bool:
    """Create ``final.lock`` with ``O_EXCL``. True when this call made it, False when it already existed.

    Nothing removes the lock. If this process dies after creating it and before writing its body, the
    empty lock still counts, and the resume treats it as any other.
    """
    directory = _final_dir(ctx)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(directory / LOCK_NAME, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    except FileExistsError:
        return False
    body = json.dumps({'pid': os.getpid(), 'host': socket.gethostname(), 'algo': ctx.algo, 'smoke': ctx.smoke,
                       'started': datetime.now().astimezone().isoformat(timespec='seconds')},
                      sort_keys=True, indent=2) + '\n'
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    return True


def _expected_records(ctx: PipelineContext, arms: Sequence[Arm]) -> list[Path]:
    """Every file a finished stage holds, outs and requests first, then crosschecks, then verdicts."""
    items = _items(ctx, arms)
    paths = [path for item in items for path in (item.out, item.request_path)]
    paths += [_crosscheck_path(ctx, item) for item in items if item.arm.kind == 'shared']
    paths += [_verdict_path(ctx, set_name) for set_name in _sets(ctx)]
    return paths


class FinalStage:
    """Score the surviving arms once on the test months, crosscheck the rule arms and write the verdicts."""
    name = _STAGE

    def done(self, ctx: PipelineContext) -> bool:
        """True when the lock and every expected record exist, are registered and verify. It writes nothing.

        It creates no file or directory, saves no manifest and prints nothing. It reads the earlier
        selection records and the stage's own records, and never the held-out trace. A record that is
        registered and changed, or a smoke record in a real run, raises ``PipelineStop``. One that is
        missing or unregistered makes it false, so ``run`` resumes.
        """
        if not os.path.lexists(_final_dir(ctx) / LOCK_NAME):
            return False
        paths = _expected_records(ctx, final_arms(ctx))
        if not all(os.path.lexists(path) and ctx.manifest.sha256_of(_rel(ctx, path)) is not None for path in paths):
            return False
        verdicts = {_verdict_path(ctx, set_name) for set_name in _sets(ctx)}
        for path in paths:
            record = _read_registered(ctx, path)
            if path in verdicts:
                stages._check_inputs(_STAGE, record, ctx)
                stages._carry_overrides(ctx, record)
        return True

    def run(self, ctx: PipelineContext) -> None:
        """Score, crosscheck and judge the surviving arms, or resume doing so. See the module docstring for the order.

        The shared arms under ``<run-id>/shared/final/`` are safe because the run directory lock,
        ``run.lock`` (``records.RunLock``), serialises every algorithm of a run id, so two algorithms never
        score them at once. ``final.lock`` is not that lock: it only separates the first run of this
        algorithm from a resume of it. Task 16 must hold the run lock for the whole invocation.
        """
        problems = ctx.manifest.verify_all(ctx.run_root)
        if problems:
            raise PipelineStop(_STAGE, f'{len(problems)} registered records do not verify, so nothing was '
                                       f'scored: {_problem_text(problems)}')
        started = stages._normalized(stages._inputs(ctx))        # every record carries the inputs it started with
        arms = final_arms(ctx)
        if not any(arm.name == _JOINT for arm in arms):
            ctx.console.info('joint: no eligible winner, so the joint arm is left out. The verdicts give the best '
                             'validation figures instead')
        mixed = [arm.name for arm in arms if arm.kind == 'shared' and arm.name not in _SHARED_ARMS]
        if mixed:
            ctx.console.info(f'rule pairings: {", ".join(mixed)} are scored as shared arms, once per run id, '
                             'because a partner is a noop')
        pairs = _requests(ctx, arms)
        problems = [problem for arm in arms for problem in verify_actor_files(arm.actors, ROOT)]
        if problems:
            raise PipelineStop(_STAGE, 'actor files do not match the records that named them, so nothing was '
                                       f'scored: {_problem_text(problems)}')

        resumed = not _take_lock(ctx)
        ctx.console.banner(_STAGE, ctx.algo, 'score')
        written = [(item, request) for item, request in pairs if os.path.lexists(item.out)]
        missing = [(item, request) for item, request in pairs if not os.path.lexists(item.out)]
        if resumed:
            ctx.console.info(f'resuming: {_rel(ctx, _final_dir(ctx) / LOCK_NAME)} exists and {len(written)} of '
                             f'{len(pairs)} months are written. They are kept, and only the other {len(missing)} '
                             'are scored')
        # A registered out was checked when it was registered, and verify_all has just proved its bytes. One
        # that is not registered is the scorer's work before a crash, or another algorithm's.
        for item, request in written:
            if ctx.manifest.sha256_of(_rel(ctx, item.out)) is None:
                _check_written(ctx, item, request)
        _register_new(ctx, [path for item, _ in written for path in (item.out, item.request_path)
                            if os.path.lexists(path)])

        for set_name in _sets(ctx):
            todo = [(item, request) for item, request in missing if item.set == set_name]
            if not todo:
                continue
            ctx.console.info(f'{set_name}: scoring {len(todo)} months')
            jobs = [stages._Score(key=(item.arm.name, item.month), request=request, out=item.out)
                    for item, request in todo]
            stages._score(ctx, _STAGE, jobs)
            requests = [item.request_path for item, _ in todo]
            absent = [_rel(ctx, path) for path in requests if not os.path.lexists(path)]
            if absent:
                raise PipelineStop(_STAGE, f'scoring left no request record: {_problem_text(absent)}')
            _register_new(ctx, requests)

        ctx.console.banner(_STAGE, ctx.algo, 'crosscheck')
        checks = _crosscheck(ctx, arms, verified=True, inputs=started)
        for set_name, by_arm in checks.items():
            worst = max(record['gap_c'] for months in by_arm.values() for record in months.values())
            ctx.console.check(True, f'{set_name}: the plain simulator path equals the rule arms, largest gap '
                                    f'{format_usd(worst)}')

        ctx.console.banner(_STAGE, ctx.algo, 'verdicts')
        for set_name in _sets(ctx):
            verdict = final_verdicts(ctx, set_name, inputs=started)
            joint = verdict['joint']
            if joint['criteria'] is not None:
                below = joint['criteria']['months_below']
                kind = 'relaxed for smoke' if joint['criteria']['detail'].get('relaxed') else 'a to c'
                ctx.console.check(joint['criteria']['met'], f'{set_name}: joint criteria {kind} against the frozen '
                                                            f'chain trio, {below} months below')
            for prior, bar in verdict['priors'].items():
                ctx.console.check(bar['met'], f'{set_name}: {prior} bar {"met" if bar["met"] else "not met"}')
