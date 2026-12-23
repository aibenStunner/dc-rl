"""The gates before each training stage of the thesis pipeline.

Before a prior stage the orchestrator calls ``run_prior_gate``. Before each pair stage and
the joint stage it calls ``run_transfer_gate`` on the frozen incoming actors. A gate runs
its month checks, writes one record with ``write_record`` and returns that record as read
back. The record names every check it ran, with ``name``, ``passed``, ``detail`` and
``values``, the months it ran and the SHA-256 of every seed config. ``passed`` is true only
when every check passed, so a stage trains only on a record that says so.

The month checks, each run on one fixed month of the pipeline wrapper:

* ``reference_zero_month``: every learner at its reference action, workload 1, cooling 1 or
  battery 2, earns exactly 0.0 at every interval.
* ``reconcile_month``: the learners act at random, and M's bill through the wrapper equals
  a plain ``SustainDC`` built from the same environment arguments without the pipeline
  block and driven by the actions M applied. When the battery is a rule partner, the plain
  path reads the running peak and the state of charge before ``begin_step`` and the load
  and PV after it, and each must equal what the wrapper's rule read.
* ``workload_rule_fidelity_month``: the wrapper's workload rule partner against the
  simulator's own ``workload.rule: peak_cap`` path, as Task 3's test builds it.
* ``cooling_trajectory_month``: the cooling rule partner's setpoints against
  ``expected_cooling_trajectory``.
* ``month_length_check`` and ``seeded_months_check``: drawn training months run their
  calendar length, and the month draw follows the seed.

The transfer gate is ported from ``results/matched-evaluations/a10-c2-transfer-gate.py``.
Each validation month plays the frozen incoming actors through the wrapper with the
fixed-month validator, built at the padded width as the runners build them, and audits each
one against a native-width twin of the same weights. Each actor is what
``build_validation_actor`` builds for the stage's algorithm, with the zero state
``validation_state_shape`` gives: an on-policy agent acts through its own ``act``, and hasac,
had3qn and the four continuous algorithms through the off-policy runner's deterministic
adapters, so the frozen figures come from the rule a run's warm-up record uses. The plain path is driven by the
actions the wrapper applied, as in ``reconcile_month``. The record holds the frozen set's
bill, demand charge and strict eligibility for each validation month. Eligibility is
recorded and never gates, per D14.

Rules every gate keeps:

* Months come only from the config's validation and selection months, scored at scenario
  seed 102, so no gate runs a test month. The month-length check runs drawn months, so its
  seed is the first, from the lowest training seed up, whose draws are all validation or
  selection months; the wrapper's own draw finds it.
* Every environment is ``pipeline_env_args`` with the training trace, so no gate names or
  opens the held-out trace. The gates play it without the action adapter: a continuous
  algorithm's frozen actors act in its bins (``ThreeBinActor``). Its seed configs must carry
  ``pipeline_lockstep.action_adapter`` and every other algorithm's must not
  (``_seed_config_env_args``), so each seed config still builds the gate's environment.
* Months run in a ``ProcessPoolExecutor`` with the ``spawn`` context, one job per month.
  Workers return raw results; the parent builds every ``Check`` and scores eligibility. A
  job that raises fails its check with the error, so nothing fails open.
* In smoke, each fixed-month check stops at ``cfg.smoke.episode_length`` intervals. The
  frozen months of the transfer gate always run whole, because the validator scores whole
  months and they are the comparator later stages read. Month length always runs whole
  months.

Money is computed in cents. Non-finite numbers are recorded as null, and every check that
meets one has already failed.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import dataclasses
import gc
import hashlib
import io
import json
import math
import multiprocessing
import os
import tempfile
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc.fixed_month_validation import month_steps
from harl.envs.sustaindc.partner_rules import NOOP_ACTIONS, expected_cooling_trajectory
from harl.envs.sustaindc.pipeline_env import (
    PIPELINE_AGENTS,
    PipelineLockstepEnv,
    make_pipeline_env,
    validate_pipeline_block,
)
from harl.utils.pretrained_actors import (
    DeterministicPolicyActor,
    QNetActor,
    ThreeBinActor,
    build_validation_actor,
    validation_state_shape,
)
from harl.utils.validation_scalars import strict_eligible
from pipeline.config import (
    PRIORS,
    ROOT,
    VALIDATION_NAMES,
    action_adapter_of,
    pipeline_env_args,
    stage_kind,
    stage_learners,
    trained_portion,
)
from pipeline.lineage import ActorRef, verify_actor_files
from pipeline.records import read_record, write_record
from sustaindc_env import EnvConfig, SustainDC
from utils.managers.pricing.models.hydro_quebec import _MONTH_START_DAYS

# The scenario seed every A-series stage scored its months at; gates score at it too.
SCENARIO_SEED = 102
# D2: each agent's native observation width under the pipeline physics.
NATIVE_OBS_DIM = {'agent_ls': 43, 'agent_dc': 29, 'agent_bat': 32}
ACTION_SIZE = 3
# The critic sees the three native observations, then R's normalized peak and SOC.
_CRITIC_EXTRA = 2
# The action each learner takes for reference zero, read at call time.
REFERENCE_ACTIONS = NOOP_ACTIONS
# The workload rule partner must bill as the simulator's own rule within half a cent.
FIDELITY_TOLERANCE_C = 0.5
MONTH_LENGTH_DRAWS = 3
# harl/utils/envs_tools.py make_train_env seeds thread ``rank`` with seed + rank * 1000.
THREAD_SEED_STRIDE = 1000
_SEEDED_PROBE_SEED = 1
_SEEDED_DRAWS = 24
_SEED_SEARCH = 10_000
_STEPS_PER_HOUR = 4
# trio_lockstep pays every agent one team reward and SustainDC gives each the same info.
_TEAM = 'agent_ls'
_BILL_KEY = 'episode/tariff/cost/total_c'
_DEMAND_KEY = 'episode/tariff/cost/demand_increment_c'
_ACTION_COLUMNS = {'agent_ls': 'action/ls', 'agent_dc': 'action/dc', 'agent_bat': 'action/bat'}
_CALENDAR_NAMES = dict(zip(_MONTH_START_DAYS, (
    'january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september',
    'october', 'november', 'december')))
_PRIOR_GATE = 'prior-gate'
_TRANSFER_GATE = 'transfer-gate'


@dataclass
class Check:
    """One named gate check: whether it passed, why, and the figures behind it."""
    name: str
    passed: bool
    detail: str
    values: dict


# --- Jobs and the pool -----------------------------------------------------------

@dataclass(frozen=True)
class _Job:
    """One worker job: ``fn(**kwargs)`` in a fresh spawn worker, filed under ``key``."""
    key: str
    fn: Callable
    kwargs: dict


@dataclass(frozen=True)
class _Failed:
    """A job that raised; ``error`` is the exception's type and message."""
    error: str


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _call(fn, kwargs):
    """Worker entry point: one job, one CPU thread, the simulators' console output dropped."""
    torch.set_num_threads(1)
    try:
        with _quiet():
            return fn(**kwargs)
    finally:
        gc.collect()


def _run_jobs(jobs, workers):
    """Every job in a spawn pool of ``workers`` processes; ``{key: result or _Failed}``."""
    results = {}
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = {pool.submit(_call, job.fn, job.kwargs): job.key for job in jobs}
        for future in as_completed(futures):
            key = futures[future]
            try:
                results[key] = future.result()
            except Exception as error:      # noqa: BLE001 - recorded as a failed check
                results[key] = _Failed(f'{type(error).__name__}: {error}')
    return results


# --- Running the wrapper ---------------------------------------------------------

def _fixed_month_args(env_args):
    """A copy of ``env_args`` whose episodes are calendar months, as the validator runs them."""
    return dict(copy.deepcopy(dict(env_args)), episode_start_policy='calendar_month')


def _options(init_day):
    return {'init_day': int(init_day), 'init_hour': 0}


def _steps_to_run(init_day, max_steps):
    steps = month_steps(init_day)
    if max_steps is None:
        return steps
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError(f'max_steps must be a positive integer or None, not {max_steps!r}')
    return min(steps, max_steps)


def _interval(env, actions):
    """One wrapper interval with the learners' actions in learner order."""
    flat = np.asarray(actions, dtype=np.int64).reshape(-1, 1)
    if 'agent_bat' in env.agents:        # the battery is always the last learner
        env.begin_step(flat[:-1])
    return env.step(flat)


def _reference_policy(env, step):
    return [REFERENCE_ACTIONS[name] for name in env.agents]


def _random_policy(policy_seed):
    rng = np.random.default_rng(policy_seed)
    return lambda env, step: [int(rng.integers(space.n)) for space in env.action_space]


def _run_fixed_month(env_args, init_day, max_steps, policy, visit):
    """Run one fixed month of the wrapper; ``visit(rewards, info)`` sees each interval.

    Returns the number of intervals run, which is short of the cap only when the month ends
    early.
    """
    steps = _steps_to_run(init_day, max_steps)
    ran = 0
    with _quiet():
        env = make_pipeline_env(_fixed_month_args(env_args))
        try:
            env.reset(seed=SCENARIO_SEED, options=_options(init_day))
            for step in range(steps):
                _, _, rewards, dones, infos, _ = _interval(env, policy(env, step))
                ran += 1
                visit(rewards, infos[0])
                if all(dones):
                    break
        finally:
            env.close()
    return ran


def _plain_args(env_args):
    """The same simulator without the pipeline block: what M is, minus the wrapper."""
    return {key: value for key, value in _fixed_month_args(env_args).items() if key != 'pipeline_lockstep'}


def _drive_plain(env_args, init_day, applied, expected_inputs=None):
    """A plain ``SustainDC`` driven through ``begin_step`` and ``step`` by recorded actions.

    ``applied`` holds the three actions M applied at each interval. When
    ``expected_inputs`` is given, the battery rule's inputs are read here as the wrapper
    reads them for M, the running peak and SOC before ``begin_step`` and the load and PV
    after it, and each interval's must equal the recorded ones.
    """
    bills, compared, mismatches = [], 0, 0
    with _quiet():
        env = SustainDC(EnvConfig(_plain_args(env_args)))
        env.reset(seed=SCENARIO_SEED, options=_options(init_day))
        for step, actions in enumerate(applied):
            peak_kw = float(env.price_m.state.running_peak_kw)
            soc = float(env.bat_env.get_battery_soc())
            env.begin_step({'agent_ls': int(actions['agent_ls']), 'agent_dc': int(actions['agent_dc'])})
            if expected_inputs is not None:
                observed = {'running_peak_kw': peak_kw, 'soc': soc,
                            'load_kw': float(env.dc_info['dc_total_power_kW']),
                            'pv_kw': float(env.pv_m.get_current_ac_kwh()) * _STEPS_PER_HOUR}
                compared += 1
                mismatches += int(observed != expected_inputs[step])
            _, _, _, _, info = env.step({name: int(actions[name]) for name in PIPELINE_AGENTS})
            bills.append(float(info[_TEAM]['total_price_cost_this_step_c']))
    return {'steps': len(bills), 'bill_c': math.fsum(bills), 'inputs_compared': compared,
            'input_mismatches': mismatches}


# --- Month checks ------------------------------------------------------------------

def reference_zero_month(env_args: dict, init_day: int, *, max_steps: int | None = None) -> dict:
    """Every learner at its reference action for one month; count intervals with a nonzero reward.

    Returns ``steps``, ``nonzero_steps`` and ``max_abs_reward``, which is infinite when a
    reward is not finite.
    """
    tally = {'nonzero': 0, 'max_abs': 0.0}

    def visit(rewards, info):
        values = [float(reward) for reward in np.ravel(rewards)]
        tally['nonzero'] += int(any(value != 0.0 for value in values))
        for value in values:
            tally['max_abs'] = max(tally['max_abs'], abs(value)) if math.isfinite(value) else math.inf

    steps = _run_fixed_month(env_args, init_day, max_steps, _reference_policy, visit)
    return {'steps': steps, 'nonzero_steps': tally['nonzero'], 'max_abs_reward': tally['max_abs']}


def reconcile_month(env_args: dict, init_day: int, *, policy_seed: int, max_steps: int | None = None) -> dict:
    """M's bill through the wrapper against the plain path driven by M's actions.

    Learners act uniformly at random from ``np.random.default_rng(policy_seed)``. Returns
    ``wrapper_bill_c``, ``plain_bill_c``, ``gap_c`` and ``battery_input_mismatches``, plus
    ``steps``, ``plain_steps``, ``battery_inputs_compared``, ``off_reference_steps`` and
    ``policy_seed``. A mismatch is an interval whose battery rule inputs differ, or one
    where the wrapper reports rule inputs although the battery is no rule partner.
    """
    rule_battery = validate_pipeline_block(env_args).partners.get('agent_bat') == 'rule'
    applied, inputs, bills = [], [], []
    tally = {'off_reference': 0}

    def visit(rewards, info):
        actions = dict(info['pipeline_actions'])
        applied.append(actions)
        inputs.append(info.get('pipeline_battery_inputs'))
        bills.append(float(info['total_price_cost_this_step_c']))

    policy = _random_policy(policy_seed)

    def counted(env, step):
        actions = policy(env, step)
        tally['off_reference'] += int(any(action != NOOP_ACTIONS[name] for name, action in zip(env.agents, actions)))
        return actions

    steps = _run_fixed_month(env_args, init_day, max_steps, counted, visit)
    plain = _drive_plain(env_args, init_day, applied, inputs if rule_battery else None)
    unexpected = 0 if rule_battery else sum(1 for item in inputs if item is not None)
    wrapper_bill_c = math.fsum(bills)
    return {'steps': steps, 'plain_steps': plain['steps'], 'wrapper_bill_c': wrapper_bill_c,
            'plain_bill_c': plain['bill_c'], 'gap_c': abs(wrapper_bill_c - plain['bill_c']),
            'battery_input_mismatches': plain['input_mismatches'] + unexpected,
            'battery_inputs_compared': plain['inputs_compared'], 'off_reference_steps': tally['off_reference'],
            'policy_seed': policy_seed}


def _in_simulator_rule_args(env_args):
    """The simulator's own peak-cap rule path, as Task 3's test builds it.

    The workload agent leaves the agent list, the simulator runs ``workload.rule:
    peak_cap``, which refuses peak-context observations beside a listed cooling agent, and
    the reward is ``cooling_lockstep``, the one mode that list allows. Neither changes a
    bill.
    """
    args = _plain_args(env_args)
    args['agents'] = ['agent_dc', 'agent_bat']
    args['workload'] = dict(args['workload'], rule='peak_cap', observe_peak_context=False,
                            peak_context_with_learned_cooling=False)
    args['reward'] = dict(args['reward'], mode='cooling_lockstep')
    return args


def workload_rule_fidelity_month(env_args: dict, init_day: int, *, policy_seed: int,
                                 max_steps: int | None = None) -> dict:
    """The wrapper's workload rule partner against the in-simulator rule path.

    The learners act at random; the rule path is driven by the cooling and battery actions
    M applied. Returns ``gap_c`` between the two monthly bills, ``mismatched_steps``, the
    intervals whose shifted workload differs, ``workload_actions``, the rule's action
    counts, and ``steps``, ``rule_steps``, ``wrapper_bill_c``, ``rule_bill_c`` and
    ``policy_seed``.
    """
    if validate_pipeline_block(env_args).partners.get('agent_ls') != 'rule':
        raise ValueError('the workload rule fidelity check needs the workload as a rule partner')
    applied, bills, shifted = [], [], []

    def visit(rewards, info):
        applied.append(dict(info['pipeline_actions']))
        bills.append(float(info['total_price_cost_this_step_c']))
        shifted.append(info['ls_shifted_workload'])

    steps = _run_fixed_month(env_args, init_day, max_steps, _random_policy(policy_seed), visit)
    rule_bills, mismatched = [], 0
    with _quiet():
        env = SustainDC(EnvConfig(_in_simulator_rule_args(env_args)))
        env.reset(seed=SCENARIO_SEED, options=_options(init_day))
        for step, actions in enumerate(applied):
            cooling, battery = int(actions['agent_dc']), int(actions['agent_bat'])
            env.begin_step({'agent_dc': cooling})
            _, _, _, _, info = env.step({'agent_dc': cooling, 'agent_bat': battery})
            rule_bills.append(float(info['agent_dc']['total_price_cost_this_step_c']))
            mismatched += int(info['agent_dc']['ls_shifted_workload'] != shifted[step])
    wrapper_bill_c, rule_bill_c = math.fsum(bills), math.fsum(rule_bills)
    counts = {str(action): sum(1 for actions in applied if actions['agent_ls'] == action) for action in range(3)}
    return {'steps': steps, 'rule_steps': len(rule_bills), 'wrapper_bill_c': wrapper_bill_c,
            'rule_bill_c': rule_bill_c, 'gap_c': abs(wrapper_bill_c - rule_bill_c), 'mismatched_steps': mismatched,
            'workload_actions': counts, 'policy_seed': policy_seed}


def cooling_trajectory_month(env_args: dict, init_day: int, *, max_steps: int | None = None) -> dict:
    """The cooling rule partner's setpoints against ``expected_cooling_trajectory``.

    The learners hold their reference actions. Returns ``steps``, ``target_c``,
    ``mismatched_steps`` and ``first_mismatch_step``, None when every setpoint matches.
    """
    block = validate_pipeline_block(env_args)
    if block.partners.get('agent_dc') != 'rule':
        raise ValueError('the cooling trajectory check needs cooling as a rule partner')
    setpoints = []
    steps = _run_fixed_month(env_args, init_day, max_steps, _reference_policy,
                             lambda rewards, info: setpoints.append(float(info['dc_crac_setpoint'])))
    expected = expected_cooling_trajectory(block.cooling_rule_setpoint_c, steps)
    wrong = [step for step, (actual, wanted) in enumerate(zip(setpoints, expected)) if actual != wanted]
    return {'steps': steps, 'target_c': block.cooling_rule_setpoint_c, 'mismatched_steps': len(wrong),
            'first_mismatch_step': wrong[0] if wrong else None}


def _month_length_draw(env_args: dict, seed: int, index: int) -> dict:
    """Draw ``index`` of the month-length check, in a wrapper of its own.

    The wrapper is seeded as ``month_length_check`` seeds it. Each earlier draw is a reset
    without options that is not run; only a reset draws a month, so this advances the draw
    exactly as running those months would. This draw's month then runs to its end. Returns
    ``{index, init_day, steps, expected_steps}``, where ``steps`` stops one past the
    calendar length when the month does not end.
    """
    if type(index) is not int or index < 0:
        raise ValueError(f'index must be a non-negative integer, not {index!r}')
    with _quiet():
        env = make_pipeline_env(copy.deepcopy(dict(env_args)))
        try:
            env.seed(seed)
            for _ in range(index):
                env.reset()
            env.reset()
            day = int(env.model_env.t_m.day)
            expected = month_steps(day)
            steps = 0
            while steps <= expected:
                done = _interval(env, _reference_policy(env, steps))[3]
                steps += 1
                if all(done):
                    break
        finally:
            env.close()
    return {'index': index, 'init_day': day, 'steps': steps, 'expected_steps': expected}


def month_length_check(env_args: dict, seed: int, draws: int = 3) -> dict:
    """Draw ``draws`` training months after ``seed(seed)`` and run each to its end.

    The environment arguments are used as given, as training uses them, and each reset
    takes no options, so the wrapper draws the month. Returns ``seed`` and ``months``, one
    ``{index, init_day, steps, expected_steps}`` per draw, where ``steps`` stops one past
    the calendar length when the month does not end. Each draw is ``_month_length_draw``,
    which the prior gate submits as one pool job per draw.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError(f'draws must be a positive integer, not {draws!r}')
    return {'seed': seed, 'months': [_month_length_draw(env_args, seed, index) for index in range(draws)]}


def seeded_months_check(env_args: dict) -> dict:
    """Two wrappers: the same seed draws the same months, and two threads draw different ones.

    The draws come from each wrapper's own month generator without a reset, so no drawn
    month is run. Thread seeds follow ``make_train_env``: seed + rank * 1000.
    """
    block = validate_pipeline_block(env_args)
    with _quiet():
        first = make_pipeline_env(copy.deepcopy(dict(env_args)))
        second = make_pipeline_env(copy.deepcopy(dict(env_args)))

    def draws(env, seed):
        env.seed(seed)
        return [int(env._draw_init_day()) for _ in range(_SEEDED_DRAWS)]

    seed = _SEEDED_PROBE_SEED
    thread_seeds = [seed, seed + THREAD_SEED_STRIDE]
    return {'seeded_months': block.seeded_months, 'seed': seed, 'thread_seeds': thread_seeds,
            'same_seed': [draws(first, seed), draws(second, seed)],
            'threads': [draws(first, thread_seeds[0]), draws(second, thread_seeds[1])]}


def _env_spaces(env_args, init_day):
    """The wrapper's spaces, and the shapes a reset on ``init_day`` returns."""
    with _quiet():
        env = make_pipeline_env(copy.deepcopy(dict(env_args)))
        observations, share, _ = env.reset(seed=SCENARIO_SEED, options=_options(init_day))
    return {'learners': list(env.agents),
            'observation': [int(space.shape[0]) for space in env.observation_space],
            'share_observation': [int(space.shape[0]) for space in env.share_observation_space],
            'action': [int(space.n) for space in env.action_space],
            'native': {name: int(env.model_env.observation_space[index].shape[0])
                       for index, name in enumerate(PIPELINE_AGENTS)},
            'reset_observation': [int(np.asarray(obs).shape[0]) for obs in observations],
            'reset_share_observation': [int(size) for size in np.asarray(share).shape]}


def _probe_draws(seed, count):
    """The first ``count`` months a wrapper seeded with ``seed`` draws, from its own draw code.

    A bare instance holds only the month generator, so no simulator is built.
    """
    probe = object.__new__(PipelineLockstepEnv)
    PipelineLockstepEnv.seed(probe, seed)
    return [int(PipelineLockstepEnv._draw_init_day(probe)) for _ in range(count)]


# --- Twin check ----------------------------------------------------------------------

def build_twin(entry: dict, *, index: int, algo: str, algo_args: dict, obs_space, act_space):
    """``(padded, native)``: the validation actor the runners build at ``obs_space`` and a twin at its native width.

    Each is ``build_validation_actor``'s: the on-policy agent itself, or hasac's or had3qn's
    deterministic adapter.
    """
    device = torch.device('cpu')
    common = dict(index=index, algo=algo, algo_args=algo_args, act_space=act_space, device=device)
    padded = build_validation_actor(entry, obs_space=obs_space, **common)
    native = build_validation_actor(entry, obs_space=spaces.Box(-np.inf, np.inf, (entry['obs_dim'],), np.float32),
                                    **common)
    return padded, native


def actor_logits(agent, observations, *, model: Mapping) -> torch.Tensor:
    """What a built actor, slice included, takes the argmax of on a batch of observations.

    An on-policy agent's action logits; hasac's policy logits; had3qn's Q-values, the scores
    ``QNetActor`` acts on; a continuous policy's noise-free action, the value ``ThreeBinActor``
    takes the bin of.
    """
    obs = np.asarray(observations, dtype=np.float32)
    if isinstance(agent, ThreeBinActor):
        with torch.no_grad():
            return agent.agent.get_actions(obs, False)
    if isinstance(agent, DeterministicPolicyActor):
        with torch.no_grad():
            return agent.agent.actor.get_logits(obs)
    if isinstance(agent, QNetActor):
        with torch.no_grad():
            return agent.qnet(torch.as_tensor(obs))
    count = obs.shape[0]
    rnn_states = np.zeros((count, model['recurrent_n'], model['hidden_sizes'][-1]), dtype=np.float32)
    masks = np.ones((count, 1), dtype=np.float32)
    actions = np.zeros((count, 1), dtype=np.float32)
    with torch.no_grad():
        _, _, distribution = agent.actor.evaluate_actions(obs, rnn_states, actions, masks)
    return distribution.logits


def twin_logits(padded, native, observations, *, native_dim: int, model: Mapping):
    """The padded actor's logits on ``observations`` and the twin's on their native slice."""
    obs = np.asarray(observations, dtype=np.float32)
    return (actor_logits(padded, obs, model=model),
            actor_logits(native, np.ascontiguousarray(obs[..., :native_dim]), model=model))


class _Recorder:
    """The padded actor the validator plays, keeping every observation it is given."""

    def __init__(self, agent, padded, native, native_dim):
        self.agent, self.padded, self.native, self.native_dim = agent, padded, native, native_dim
        self.calls = 0
        self.observations = []

    def act(self, obs, rnn_states, masks, available_actions=None, deterministic=True):
        self.calls += 1
        self.observations.append(np.array(obs, dtype=np.float32, copy=True).reshape(-1))
        return self.padded.act(obs, rnn_states, masks, available_actions, deterministic)


def _trace_actions(path):
    """The three actions of every interval of a validator trace."""
    with Path(path).open(newline='', encoding='utf-8') as handle:
        return [{name: int(row[column]) for name, column in _ACTION_COLUMNS.items()} for row in csv.DictReader(handle)]


def _frozen_month(env_args, name, init_day, *, learners, entries, algo, algo_args):
    """The frozen incoming actors on one whole validation month: the validator, the plain path, the twins.

    The actors and their zero state are the ones the stage's runners validate with
    (``build_twin``, ``validation_state_shape``).
    """
    model = algo_args['model']
    recurrent_n, rnn_hidden_size = validation_state_shape(algo, algo_args)
    width = max(NATIVE_OBS_DIM[agent] for agent in learners)
    obs_space = spaces.Box(-np.inf, np.inf, (width,), np.float32)
    act_space = spaces.Discrete(ACTION_SIZE)
    recorders = []
    for index, (agent, entry) in enumerate(zip(learners, entries)):
        padded, native = build_twin(entry, index=index, algo=algo, algo_args=algo_args, obs_space=obs_space,
                                    act_space=act_space)
        recorders.append(_Recorder(agent, padded, native, entry['obs_dim']))
    with tempfile.TemporaryDirectory() as trace_dir:
        outcome = fmv.validate_fixed_months(
            env_args=env_args, actors=recorders, recurrent_n=recurrent_n,
            rnn_hidden_size=rnn_hidden_size, seed=SCENARIO_SEED, event=0, output_dir=Path(trace_dir),
            cases=(fmv.ValidationCase(name, init_day),))
        applied = _trace_actions(Path(trace_dir) / f'event-0-{name}.csv')
    (month,) = outcome.cases
    plain = _drive_plain(env_args, init_day, applied)
    twins = []
    for recorder in recorders:
        equal = False
        if recorder.observations:
            padded_logits, native_logits = twin_logits(recorder.padded, recorder.native,
                                                       np.stack(recorder.observations),
                                                       native_dim=recorder.native_dim, model=model)
            equal = bool(torch.equal(padded_logits, native_logits))
        twins.append({'agent': recorder.agent, 'calls': recorder.calls, 'observations': len(recorder.observations),
                      'native_width': recorder.native_dim, 'padded_width': width,
                      'sliced': recorder.native_dim < width, 'logits_equal': equal})
    return {'month': month, 'plain_bill_c': plain['bill_c'], 'plain_steps': plain['steps'], 'twins': twins}


# --- Inputs ----------------------------------------------------------------------------

def _check_call(cfg, workers, smoke, out):
    if type(workers) is not int or workers < 1:
        raise ValueError(f'workers must be a positive integer, not {workers!r}')
    if not isinstance(smoke, bool):
        raise ValueError(f'smoke must be true or false, not {smoke!r}')
    if cfg.scenario_seed != SCENARIO_SEED:
        raise ValueError(f'the gates score at scenario seed {SCENARIO_SEED}; the config has {cfg.scenario_seed}')
    out = Path(out)
    if os.path.lexists(out):
        raise FileExistsError(f'the gate record already exists and is never overwritten: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _gate_months(cfg):
    """``(validation, selection)``, each ``{label: init_day}``; validation keeps fmv's case names."""
    validation = {name: day for day, name in zip(cfg.months.validation, VALIDATION_NAMES)}
    selection = {_CALENDAR_NAMES[day]: day for day in cfg.months.selection}
    if set(cfg.months.test) & (set(validation.values()) | set(selection.values())):
        raise ValueError('a gate month is also a test month')
    return validation, selection


def _require(condition, seed, path, what):
    if not condition:
        raise ValueError(f'the seed {seed} config {path} has no {what}')


def _read_seed_configs(cfg, seed_configs):
    """``{seed: {path, sha256, config}}``, hashing the bytes that are parsed."""
    if not isinstance(seed_configs, Mapping):
        raise ValueError(f'seed_configs must map each seed to its config file, not {type(seed_configs).__name__}')
    if sorted(seed_configs) != sorted(cfg.seeds):
        raise ValueError(f'seed_configs must name the config seeds {sorted(cfg.seeds)}, not {sorted(seed_configs)}')
    out = {}
    for seed in sorted(seed_configs):
        path = Path(seed_configs[seed])
        data = path.read_bytes()
        try:
            config = json.loads(data)
        except ValueError as error:
            raise ValueError(f'the seed {seed} config {path} is not JSON: {error}') from None
        _require(isinstance(config, dict), seed, path, 'mapping at its top')
        _require(isinstance(config.get('main_args'), dict) and isinstance(config['main_args'].get('algo'), str),
                 seed, path, 'main_args.algo')
        algo_args = config.get('algo_args')
        _require(isinstance(algo_args, dict), seed, path, 'algo_args')
        for key in ('model', 'seed', 'train', 'eval'):
            _require(isinstance(algo_args.get(key), dict), seed, path, f'algo_args.{key}')
        _require(isinstance(algo_args['eval'].get('fixed_month_validation'), dict), seed, path,
                 'algo_args.eval.fixed_month_validation')
        _require(isinstance(config.get('env_args'), dict), seed, path, 'env_args')
        out[seed] = {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(), 'config': config}
    return out


def _normalized(value):
    return json.loads(json.dumps(value, sort_keys=True))


def _seed_config_env_args(cfg, learners, smoke, configs):
    """The environment arguments this stage's seed configs must hold, for the algorithm they name.

    The gate's own environment, plus ``pipeline_lockstep.action_adapter`` for a continuous
    algorithm (``action_adapter_of``), which trains behind the adapter while the gate plays its
    frozen actors' bins.
    """
    algo = configs[min(configs)]['config']['main_args']['algo']
    return pipeline_env_args(cfg, learners=learners, workload_file=cfg.traces.train, smoke=smoke,
                             action_adapter=action_adapter_of(algo))


def _without_seed_and_logger(config):
    stripped = copy.deepcopy(config)
    stripped['algo_args']['seed']['seed'] = None
    stripped['algo_args'].pop('logger', None)
    return stripped


# --- Checks ------------------------------------------------------------------------------

def _per_month(name, results, prefix, months, judge, passed_detail):
    """One check over ``months``: ``judge(day, result)`` lists what failed for one month."""
    values, failures = {}, []
    for label, day in months.items():
        result = results.get(f'{prefix}/{label}')
        if result is None or isinstance(result, _Failed):
            error = 'no result' if result is None else result.error
            values[label] = {'init_day': day, 'error': error}
            failures.append(f'{label} did not run: {error}')
            continue
        values[label] = {'init_day': day, **result}
        failures += [f'{label}: {problem}' for problem in judge(day, result)]
    detail = passed_detail if not failures else '; '.join(failures)
    return Check(name, not failures, detail, {'months': values})


def _steps_problem(result, expected, key='steps'):
    return [] if result[key] == expected else [f'{key} {result[key]}, expected {expected}']


def _reference_zero_check(results, months, max_steps):
    def judge(day, result):
        problems = _steps_problem(result, _steps_to_run(day, max_steps))
        if result['nonzero_steps'] != 0:
            problems.append(f'{result["nonzero_steps"]} intervals earned a nonzero reward, '
                            f'largest {result["max_abs_reward"]}')
        return problems

    return _per_month('reference_zero', results, 'reference_zero', months, judge,
                      f'every learner at its reference action earned exactly 0.0 at every interval of '
                      f'{len(months)} months')


def _reconciliation_check(results, months, max_steps, tolerance_c, rule_battery):
    def judge(day, result):
        expected = _steps_to_run(day, max_steps)
        problems = _steps_problem(result, expected) + _steps_problem(result, expected, 'plain_steps')
        if not result['gap_c'] <= tolerance_c:
            problems.append(f'the wrapper bills {result["wrapper_bill_c"]} c and the plain path '
                            f'{result["plain_bill_c"]} c, {result["gap_c"]} c apart')
        if result['battery_input_mismatches'] != 0:
            problems.append(f'{result["battery_input_mismatches"]} intervals of battery rule inputs differ')
        if rule_battery and result['battery_inputs_compared'] != result['steps']:
            problems.append(f'battery rule inputs compared at {result["battery_inputs_compared"]} of '
                            f'{result["steps"]} intervals')
        return problems

    return _per_month('reconciliation', results, 'reconciliation', months, judge,
                      f'the wrapper bill equals the plain path within {tolerance_c} c in every month'
                      + (', and the battery rule read the same inputs' if rule_battery else ''))


def _fidelity_check(results, months, max_steps):
    def judge(day, result):
        expected = _steps_to_run(day, max_steps)
        problems = _steps_problem(result, expected) + _steps_problem(result, expected, 'rule_steps')
        if not result['gap_c'] <= FIDELITY_TOLERANCE_C:
            problems.append(f'the wrapper rule bills {result["gap_c"]} c away from the simulator rule')
        if result['mismatched_steps'] != 0:
            problems.append(f'{result["mismatched_steps"]} intervals shift a different workload')
        return problems

    return _per_month('workload_rule_fidelity', results, 'workload_rule_fidelity', months, judge,
                      f'the workload rule partner equals the simulator peak-cap rule within '
                      f'{FIDELITY_TOLERANCE_C} c and shifts the same workload at every interval')


def _cooling_check(results, months, max_steps):
    def judge(day, result):
        problems = _steps_problem(result, _steps_to_run(day, max_steps))
        if result['mismatched_steps'] != 0:
            problems.append(f'{result["mismatched_steps"]} setpoints differ from the expected trajectory, '
                            f'first at interval {result["first_mismatch_step"]}')
        return problems

    return _per_month('cooling_trajectory', results, 'cooling_trajectory', months, judge,
                      'the cooling rule partner follows the expected setpoint trajectory in every month')


def _month_length_check(results, seed, probed, allowed_days):
    """One check from the per-draw jobs, filed as ``month_length/<index>``, one per probed day."""
    months, problems = [], []
    for index in range(len(probed)):
        result = results.get(f'month_length/{index}')
        if result is None or isinstance(result, _Failed):
            error = 'no result' if result is None else result.error
            months.append({'index': index, 'error': error})
            problems.append(f'draw {index} did not run: {error}')
            continue
        months.append(result)
        if result['index'] != index:
            problems.append(f'the job for draw {index} ran draw {result["index"]}')
    ran = [(index, entry) for index, entry in enumerate(months) if 'error' not in entry]
    drawn = [entry['init_day'] for _, entry in ran]
    wanted = [probed[index] for index, _ in ran]
    if drawn != wanted:
        problems.append(f'the wrapper drew {drawn}, its month generator gives {wanted}')
    outside = sorted(set(drawn) - allowed_days)
    if outside:
        problems.append(f'drawn months {outside} are not validation or selection months')
    for _, entry in ran:
        if not entry['steps'] == entry['expected_steps'] == month_steps(entry['init_day']):
            problems.append(f'the month starting day {entry["init_day"]} ran {entry["steps"]} intervals, '
                            f'its calendar length is {month_steps(entry["init_day"])}')
    detail = (f'{len(drawn)} drawn training months each ran their calendar length' if not problems
              else '; '.join(problems))
    return Check('month_length', not problems, detail, {'seed': seed, 'months': months, 'probed_days': probed})


def _seeded_months_check(results):
    result = results.get('seeded_months')
    if result is None or isinstance(result, _Failed):
        error = 'no result' if result is None else result.error
        return Check('seeded_months', False, f'did not run: {error}', {})
    every = [day for pair in (result['same_seed'], result['threads']) for draws in pair for day in draws]
    problems = []
    if result['seeded_months'] is not True:
        problems.append('pipeline_lockstep.seeded_months is not true')
    if result['same_seed'][0] != result['same_seed'][1]:
        problems.append('two wrappers with the same seed drew different months')
    if result['threads'][0] == result['threads'][1]:
        problems.append('two threads drew the same months')
    if not set(every) <= set(_MONTH_START_DAYS) or len(set(every)) < 2:
        problems.append('the draws are not varied month starts')
    detail = ('two wrappers with one seed draw the same months, and two threads draw different ones'
              if not problems else '; '.join(problems))
    return Check('seeded_months', not problems, detail, result)


def _expected_spaces(learners):
    count = len(learners)
    width = max(NATIVE_OBS_DIM[agent] for agent in learners)
    critic = sum(NATIVE_OBS_DIM.values()) + _CRITIC_EXTRA + count
    return {'learners': list(learners), 'observation': [width] * count, 'share_observation': [critic] * count,
            'action': [ACTION_SIZE] * count, 'native': dict(NATIVE_OBS_DIM), 'reset_observation': [width] * count,
            'reset_share_observation': [count, critic]}


def _shapes_check(results, learners, env_args, configs):
    expected = _expected_spaces(learners)
    result = results.get('shapes')
    same = {str(seed): _normalized(item['config']['env_args']) == _normalized(env_args)
            for seed, item in configs.items()}
    values = {'expected': expected, 'seed_config_env_args_equal': same}
    problems = []
    if result is None or isinstance(result, _Failed):
        problems.append(f'did not run: {"no result" if result is None else result.error}')
    else:
        values['environment'] = result
        wrong = [key for key in expected if result.get(key) != expected[key]]
        if wrong:
            problems.append(f'the environment differs from D2 in {wrong}')
    differing = [seed for seed, equal in same.items() if not equal]
    if differing:
        problems.append(f'the seed configs of seeds {differing} build another environment, so their shapes '
                        'were not checked')
    detail = ('actor, critic and action shapes are the D2 shapes, and every seed config builds this environment'
              if not problems else '; '.join(problems))
    return Check('shapes', not problems, detail, values)


def _seed_configs_check(cfg, env_args, configs, init_actors):
    """Each seed config trains this stage: its seed, this environment, the training trace, these actors."""
    canonical = _normalized(env_args)
    values, failures, first = {}, [], None
    for seed, item in sorted(configs.items()):
        config = item['config']
        problems = []
        if config['algo_args']['seed'].get('seed') != seed:
            problems.append(f'it carries seed {config["algo_args"]["seed"].get("seed")!r}')
        if _normalized(config['env_args']) != canonical:
            problems.append('its env args differ from the gate environment')
        if trained_portion(config['env_args']) != cfg.traces.train:
            problems.append(f'it trains on {trained_portion(config["env_args"])!r}, not the training trace')
        starting = config['algo_args']['train'].get('init_actors')
        if init_actors is None and starting is not None:
            problems.append('a prior starts from random weights, but it sets init_actors')
        if init_actors is not None and starting != init_actors:
            problems.append('its init_actors are not the incoming actors')
        stripped = _without_seed_and_logger(config)
        if first is None:
            first = stripped
        elif stripped != first:
            problems.append('it differs from the first seed config in more than the seed and the logger')
        values[str(seed)] = {'path': item['path'], 'sha256': item['sha256'], 'problems': problems}
        failures += [f'seed {seed}: {problem}' for problem in problems]
    detail = (f'{len(configs)} seed configs train this stage on this environment and differ only in the seed '
              'and the logger' if not failures else '; '.join(failures))
    return Check('seed_configs', not failures, detail, values)


def _month_eligible(month, rules):
    """fmv's strict eligibility of one validator month, scored in the parent."""
    single = fmv.ValidationResult(event=0, cases=(month,), aggregate=fmv._aggregate_cases([month]))
    return strict_eligible(single, rules)


def _frozen_checks(results, months, tolerance_c, rules):
    """``(reconciliation, twin_logits, frozen figures)`` from the frozen-month jobs."""
    reconciliation, twins, frozen = {}, {}, {}
    reconcile_failures, twin_failures = [], []
    for label, day in months.items():
        result = results.get(f'frozen/{label}')
        if result is None or isinstance(result, _Failed):
            error = 'no result' if result is None else result.error
            reconciliation[label] = twins[label] = {'init_day': day, 'error': error}
            reconcile_failures.append(f'{label} did not run: {error}')
            twin_failures.append(f'{label} did not run: {error}')
            frozen[label] = None
            continue
        month, expected = result['month'], month_steps(day)
        summary = month['summary']
        wrapper_bill_c = float(summary[_BILL_KEY])
        gap_c = abs(wrapper_bill_c - result['plain_bill_c'])
        reconciliation[label] = {'init_day': day, 'steps': month['steps'], 'plain_steps': result['plain_steps'],
                                 'wrapper_bill_c': wrapper_bill_c, 'plain_bill_c': result['plain_bill_c'],
                                 'gap_c': gap_c}
        if not month['steps'] == result['plain_steps'] == expected:
            reconcile_failures.append(f'{label}: the paths ran {month["steps"]} and {result["plain_steps"]} '
                                      f'intervals, expected {expected}')
        if not gap_c <= tolerance_c:
            reconcile_failures.append(f'{label}: the wrapper bills {wrapper_bill_c} c and the plain path '
                                      f'{result["plain_bill_c"]} c, {gap_c} c apart')
        twins[label] = result['twins']
        for twin in result['twins']:
            if not twin['calls'] == twin['observations'] == expected:
                twin_failures.append(f'{label}: {twin["agent"]} was called {twin["calls"]} times in {expected} '
                                     'intervals')
            if twin['logits_equal'] is not True:
                twin_failures.append(f'{label}: {twin["agent"]} at width {twin["padded_width"]} differs from its '
                                     f'native {twin["native_width"]}-wide twin')
        frozen[label] = {'init_day': day, 'steps': month['steps'], 'bill_c': wrapper_bill_c,
                         'demand_c': float(summary[_DEMAND_KEY]),
                         'adjusted_bill_c': float(fmv.restoration_adjusted_bill_c(summary)),
                         'grid_peak_kw': float(summary['grid_peak_kw']),
                         'strict_eligible': bool(_month_eligible(month, rules))}
    checks = (
        Check('reconciliation', not reconcile_failures,
              '; '.join(reconcile_failures) or f'the frozen incoming set through the wrapper equals the plain path '
                                                f'within {tolerance_c} c in every validation month',
              {'months': reconciliation}),
        Check('twin_logits', not twin_failures,
              '; '.join(twin_failures) or 'every actor was called at every interval, and each padded actor gives '
                                          'bit-identical logits to its native twin on its recorded observations',
              twins),
    )
    return checks, frozen


# --- Records -----------------------------------------------------------------------------

def _jsonable(value):
    """Plain JSON values: string keys, lists, Python numbers, and null for a non-finite number."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write(out, record, smoke):
    digest = write_record(out, _jsonable(record), smoke=smoke)
    return read_record(out, expected_sha256=digest, allow_smoke=smoke)


def _base_record(kind, cfg, stage, learners, env_args, validation, selection, configs, max_steps, checks):
    return {
        'kind': kind,
        'stage': stage,
        'learners': list(learners),
        'partners': dict(validate_pipeline_block(env_args).partners),
        'scenario_seed': SCENARIO_SEED,
        'workload_file': trained_portion(env_args),
        'max_steps': max_steps,
        'months_run': {'validation': dict(validation), 'selection': dict(selection)},
        'seed_config_sha256': {str(seed): item['sha256'] for seed, item in sorted(configs.items())},
        'tolerances': {'reconciliation_c': cfg.criteria.reconciliation_tolerance_c,
                       'workload_fidelity_c': FIDELITY_TOLERANCE_C},
        'env_args': env_args,
        'checks': [dataclasses.asdict(check) for check in checks],
        'passed': bool(checks) and all(check.passed for check in checks),
    }


def _reference_zero_jobs(env_args, months, max_steps):
    return [_Job(f'reference_zero/{label}', reference_zero_month,
                 {'env_args': env_args, 'init_day': day, 'max_steps': max_steps}) for label, day in months.items()]


def _month_length_seed(cfg, allowed_days, draws):
    """The first seed from the lowest training seed up whose first ``draws`` months are gate months."""
    start = min(cfg.seeds)
    for seed in range(start, start + _SEED_SEARCH):
        days = _probe_draws(seed, draws)
        if set(days) <= allowed_days:
            return seed, days
    raise RuntimeError(f'no seed from {start} draws {draws} gate months; the month-length check cannot run')


# --- Gates -------------------------------------------------------------------------------

def run_prior_gate(cfg, *, prior: str, seed_configs: Mapping[int, Path], workers: int, out: Path, smoke: bool,
                   root: Path = ROOT) -> dict:
    """The gate before ``prior-<prior>``; writes the record at ``out`` and returns it.

    Reference zero runs in the eight validation and selection months. Reconciliation, and
    the workload fidelity and cooling trajectory checks when that agent is a rule partner,
    run in the four validation months. Month length, seeded months, the shapes against
    each seed config and the seed configs themselves complete the record. ``root`` is the
    dc-rl root; a prior gate reads no actor file, so it is accepted for symmetry only.
    """
    if prior not in PRIORS:
        raise ValueError(f'prior must be one of {list(PRIORS)}, not {prior!r}')
    out = _check_call(cfg, workers, smoke, out)
    stage = f'prior-{prior}'
    learners = stage_learners(cfg, stage)
    env_args = pipeline_env_args(cfg, learners=learners, workload_file=cfg.traces.train, smoke=smoke)
    block = validate_pipeline_block(env_args)
    configs = _read_seed_configs(cfg, seed_configs)
    validation, selection = _gate_months(cfg)
    allowed = {**validation, **selection}
    max_steps = cfg.smoke.episode_length if smoke else None
    tolerance_c = cfg.criteria.reconciliation_tolerance_c
    length_seed, probed = _month_length_seed(cfg, set(allowed.values()), MONTH_LENGTH_DRAWS)
    workload_rule = block.partners.get('agent_ls') == 'rule'
    cooling_rule = block.partners.get('agent_dc') == 'rule'

    # The whole months go first, one job per draw, so the pool is never left waiting on one
    # at the end.
    jobs = [_Job(f'month_length/{index}', _month_length_draw,
                 {'env_args': env_args, 'seed': length_seed, 'index': index})
            for index in range(len(probed))]
    for label, day in validation.items():
        jobs.append(_Job(f'reconciliation/{label}', reconcile_month,
                         {'env_args': env_args, 'init_day': day, 'policy_seed': day, 'max_steps': max_steps}))
        if workload_rule:
            jobs.append(_Job(f'workload_rule_fidelity/{label}', workload_rule_fidelity_month,
                             {'env_args': env_args, 'init_day': day, 'policy_seed': day, 'max_steps': max_steps}))
        if cooling_rule:
            jobs.append(_Job(f'cooling_trajectory/{label}', cooling_trajectory_month,
                             {'env_args': env_args, 'init_day': day, 'max_steps': max_steps}))
    jobs += _reference_zero_jobs(env_args, allowed, max_steps)
    jobs.append(_Job('seeded_months', seeded_months_check, {'env_args': env_args}))
    jobs.append(_Job('shapes', _env_spaces, {'env_args': env_args, 'init_day': next(iter(validation.values()))}))
    results = _run_jobs(jobs, workers)

    checks = [_reference_zero_check(results, allowed, max_steps),
              _reconciliation_check(results, validation, max_steps, tolerance_c,
                                    block.partners.get('agent_bat') == 'rule')]
    if workload_rule:
        checks.append(_fidelity_check(results, validation, max_steps))
    if cooling_rule:
        checks.append(_cooling_check(results, validation, max_steps))
    config_env_args = _seed_config_env_args(cfg, learners, smoke, configs)
    checks += [_month_length_check(results, length_seed, probed, set(allowed.values())),
               _seeded_months_check(results),
               _shapes_check(results, learners, config_env_args, configs),
               _seed_configs_check(cfg, config_env_args, configs, None)]
    record = _base_record(_PRIOR_GATE, cfg, stage, learners, env_args, validation, selection, configs, max_steps,
                          checks)
    return _write(out, record, smoke)


def run_transfer_gate(cfg, *, stage: str, incoming: Mapping[str, ActorRef], seed_configs: Mapping[int, Path],
                      workers: int, out: Path, smoke: bool, root: Path = ROOT) -> dict:
    """The gate before a pair stage or the joint stage, on the frozen incoming actors.

    ``incoming`` maps each learner of ``stage`` to the ``ActorRef`` the lineage hands it,
    with paths relative to ``root``. Each file must have the SHA-256 its producing stage
    named and each width must be its agent's native one; otherwise nothing is simulated
    and the other checks read not run. Then the frozen set must reconcile with the plain
    path within the config's tolerance and match its native twins bit for bit in each
    validation month, and reference zero must hold in the eight validation and selection
    months. The record holds each validation month's frozen bill, demand charge and strict
    eligibility, which never gates.
    """
    if stage_kind(stage) not in ('pair', 'joint'):
        raise ValueError(f'a transfer gate runs before a pair stage or the joint stage, not {stage!r}')
    learners = stage_learners(cfg, stage)
    if not isinstance(incoming, Mapping) or set(incoming) != set(learners):
        names = sorted(incoming) if isinstance(incoming, Mapping) else incoming
        raise ValueError(f'incoming must hold an actor for each learner of {stage}, {list(learners)}, not {names}')
    out = _check_call(cfg, workers, smoke, out)
    refs = {agent: incoming[agent] for agent in learners}
    env_args = pipeline_env_args(cfg, learners=learners, workload_file=cfg.traces.train, smoke=smoke)
    configs = _read_seed_configs(cfg, seed_configs)
    validation, selection = _gate_months(cfg)
    allowed = {**validation, **selection}
    max_steps = cfg.smoke.episode_length if smoke else None
    tolerance_c = cfg.criteria.reconciliation_tolerance_c
    root = Path(os.path.abspath(root))

    problems = verify_actor_files(refs, root)
    files = Check('actor_files', not problems,
                  '; '.join(problems) or 'every incoming file has the SHA-256 its producing stage named',
                  {'problems': problems})
    wrong = {agent: {'obs_dim': ref.obs_dim, 'native': NATIVE_OBS_DIM[agent]}
             for agent, ref in refs.items() if ref.obs_dim != NATIVE_OBS_DIM[agent]}
    widths = Check('native_widths', not wrong,
                   '; '.join(f'{agent} from {refs[agent].origin_stage} is {item["obs_dim"]} wide, its native width '
                             f'is {item["native"]}' for agent, item in wrong.items())
                   or 'every incoming actor is its agent\'s native width',
                   {agent: ref.obs_dim for agent, ref in refs.items()})
    config_env_args = _seed_config_env_args(cfg, learners, smoke, configs)
    seeds_check = _seed_configs_check(cfg, config_env_args, configs, [ref.init_entry() for ref in refs.values()])
    first = configs[min(configs)]['config']
    algo, algo_args = first['main_args']['algo'], first['algo_args']

    if files.passed and widths.passed:
        entries = [{'path': str(root / ref.path), 'sha256': ref.sha256, 'obs_dim': ref.obs_dim}
                   for ref in refs.values()]
        jobs = [_Job(f'frozen/{label}', _frozen_month,
                     {'env_args': env_args, 'name': label, 'init_day': day, 'learners': list(learners),
                      'entries': entries, 'algo': algo, 'algo_args': algo_args})
                for label, day in validation.items()]
        jobs += _reference_zero_jobs(env_args, allowed, max_steps)
        jobs.append(_Job('shapes', _env_spaces, {'env_args': env_args, 'init_day': next(iter(validation.values()))}))
        results = _run_jobs(jobs, workers)
        (reconciliation, twins), frozen = _frozen_checks(
            results, validation, tolerance_c, algo_args['eval']['fixed_month_validation'])
        simulated = [reconciliation, twins, _reference_zero_check(results, allowed, max_steps),
                     _shapes_check(results, learners, config_env_args, configs)]
    else:
        reason = 'not run: an incoming actor failed actor_files or native_widths, so nothing was simulated'
        simulated = [Check(name, False, reason, {})
                     for name in ('reconciliation', 'twin_logits', 'reference_zero', 'shapes')]
        frozen = {label: None for label in validation}
    checks = [files, widths, *simulated, seeds_check]
    record = _base_record(_TRANSFER_GATE, cfg, stage, learners, env_args, validation, selection, configs, max_steps,
                          checks)
    record.update({'algo': algo, 'incoming': {agent: ref.to_json() for agent, ref in refs.items()},
                   'frozen_incoming': frozen})
    return _write(out, record, smoke)
