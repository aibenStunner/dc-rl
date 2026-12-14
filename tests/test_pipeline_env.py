"""Pipeline lockstep environment ``harl.envs.sustaindc.pipeline_env``.

Two simulators run in lockstep from the same configuration and start:

- M, where the learners act and every other agent follows its partner mode;
- R, the reference, where each learner takes its reference action, workload 1,
  cooling 1 or battery 2, and each partner runs exactly as in M.

All three agents are always in the simulator's agent list, and the reward is
the unchanged ``trio_lockstep`` team reward of M minus that of R, paid to every
learner. These tests pin:

- that every learner set earns exactly zero at its reference actions;
- the D2 actor and critic widths, the critic contents and the padding;
- that the workload rule partner equals the in-simulator ``peak_cap`` rule in
  M and in R, and that two plain simulators rebuild the reward;
- that M and R apply the same partner actions at the reference, and that away
  from it each simulator's battery rule reads its own state;
- the seeded month draw and the reset options that override it;
- the begin_step contract and the random-state discipline;
- the step info and the zero-learner scoring mode;
- every refusal of ``validate_pipeline_block``.

Each configuration is built once per module and reused: one SustainDC build
takes about 13 s on the Mac, so the module takes several minutes.
"""
import contextlib
import copy
import dataclasses
import io
import math
import pickle
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml

from tests._harness import run_module_tests
from sustaindc_env import EnvConfig, SustainDC
from harl.envs.sustaindc.lockstep import _rng_state
from harl.envs.sustaindc.partner_rules import (
    NOOP_ACTIONS, battery_greedy_action, expected_cooling_trajectory)
from harl.envs.sustaindc.pipeline_env import (
    PIPELINE_AGENTS, PipelineBlock, make_pipeline_env, validate_pipeline_block)
from utils.managers.pricing.models.hydro_quebec import _MONTH_START_DAYS

_ROOT = Path(__file__).resolve().parent.parent
_SEED = 102
_JANUARY = {'init_day': 0, 'init_hour': 0}
# Every month starts at a 5000 kW running peak, the floor. On November 1 the
# facility load crosses it within the first day, so the workload and battery
# rules both act; on January 1 neither does.
_NOVEMBER = {'init_day': 304, 'init_hour': 0}
# Partner sets beyond the default all-rule ones, so each agent's rule and noop
# both run somewhere in this module.
_ZERO_PARTNERS = {'agent_ls': 'noop', 'agent_dc': 'rule', 'agent_bat': 'rule'}
_NOOP_PARTNERS = {'agent_dc': 'noop', 'agent_bat': 'noop'}
_STEPS = 96                      # one day of 15-minute intervals
_FLOOR_KW = 5000.0
_SETPOINT_C = 15.0
_STEPS_PER_HOUR = 4
_NATIVE = {'agent_ls': 43, 'agent_dc': 29, 'agent_bat': 32}
_CRITIC_BASE = 43 + 29 + 32 + 2  # three native observations, R's peak and SOC

_ENVS = {}


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _base_args():
    """The A10 trio physics and reward block, with the pipeline workload block."""
    with open(_ROOT / 'harl/configs/envs_cfgs/sustaindc_a10_c2.yaml') as handle:
        args = yaml.safe_load(handle)
    del args['lockstep']
    args['workload'] = dict(args['workload'], rule='agent', observe_peak_context=True,
                            peak_context_with_learned_cooling=True, peak_floor_kw=_FLOOR_KW)
    return args


def _args(learners, partners=None):
    args = _base_args()
    if partners is None:
        partners = {name: 'rule' for name in PIPELINE_AGENTS if name not in learners}
    args['pipeline_lockstep'] = {
        'learners': list(learners),
        'partners': dict(partners),
        'cooling_rule_setpoint_c': _SETPOINT_C,
        'seeded_months': True,
    }
    return args


def _env(learners, partners=None):
    """The wrapper for one configuration, built once per module."""
    key = (tuple(learners), None if partners is None else tuple(sorted(partners.items())))
    if key not in _ENVS:
        with _quiet():
            _ENVS[key] = make_pipeline_env(_args(learners, partners))
    return _ENVS[key]


def _reference_result(env):
    """One interval with every learner at its reference action; the step result."""
    reference = [NOOP_ACTIONS[name] for name in env.agents]
    with _quiet():
        if 'agent_bat' in env.agents:
            env.begin_step(np.array(reference[:-1], dtype=np.int64).reshape(-1, 1))
        return env.step(np.array(reference, dtype=np.int64).reshape(-1, 1))


def _step_reference(env):
    """One interval with every learner at its reference action; return the rewards."""
    return _reference_result(env)[2]


def _workload_script(step):
    # Defer through the night, drain in the afternoon, else run as scheduled.
    interval = step % 96
    if interval < 32:
        return 0
    return 2 if 48 <= interval < 72 else 1


def _cooling_script(step):
    # Lower, hold and raise the setpoint in turn, past both bounds.
    return (0, 1, 2)[(step // 6) % 3]


def _battery_script(step):
    # Discharge, charge and idle in turn.
    return (1, 0, 2)[(step // 8) % 3]


@contextlib.contextmanager
def _spy_steps(env):
    """Record the action dict and the result of every M and R simulator step."""
    seen = {'model': [], 'reference': []}
    for which, sim in (('model', env.model_env), ('reference', env.reference_env)):
        real = sim.step

        def spy(actions, real=real, which=which):
            result = real(actions)
            seen[which].append((dict(actions), result))
            return result

        sim.step = spy
    try:
        yield seen
    finally:
        for sim in (env.model_env, env.reference_env):
            del sim.step


def _state_key(state):
    """A comparable form of ``lockstep._rng_state()``."""
    python_state, numpy_state, torch_state = state
    return (python_state, numpy_state[0], numpy_state[1].tobytes(), tuple(numpy_state[2:]),
            torch_state.numpy().tobytes())


def _check_observations(env, obs, share_obs):
    """Actor inputs are M's native observations padded; the critic follows D2."""
    model, reference = env.model_env, env.reference_env
    natives = {name: np.asarray(state, dtype=np.float32) for name, state in
               (('agent_ls', model.ls_state), ('agent_dc', model.dc_state),
                ('agent_bat', model.bat_state))}
    assert {name: native.size for name, native in natives.items()} == _NATIVE
    width = max((natives[name].size for name in env.agents), default=0)
    assert len(obs) == env.n_agents
    for name, padded in zip(env.agents, obs):
        native = natives[name]
        assert padded.dtype == np.float32 and padded.shape == (width,), (name, padded.shape)
        assert padded[:native.size].tobytes() == native.tobytes(), name
        assert not padded[native.size:].any(), name
    shared = np.concatenate([natives[name] for name in PIPELINE_AGENTS] + [np.array(
        [reference.price_m.get_decision_normalized_peak(), reference.bat_env.get_battery_soc()],
        dtype=np.float32)])
    assert isinstance(share_obs, np.ndarray) and share_obs.dtype == np.float32
    assert share_obs.shape == (env.n_agents, _CRITIC_BASE + env.n_agents), share_obs.shape
    identity = np.eye(env.n_agents, dtype=np.float32)
    for row in range(env.n_agents):
        assert share_obs[row].tobytes() == np.concatenate((shared, identity[row])).tobytes(), row
    return ((reference.price_m.get_decision_normalized_peak(), reference.bat_env.get_battery_soc())
            != (model.price_m.get_decision_normalized_peak(), model.bat_env.get_battery_soc()))


def _trio_step_info_keys():
    """Every key ``LockstepTrioEnv._step_info`` writes, read from the method itself."""
    from harl.envs.sustaindc.lockstep import LockstepTrioEnv

    stub = LockstepTrioEnv.__new__(LockstepTrioEnv)
    reference = {'total_price_cost_this_step_c': 0.0, 'lockstep_cost_c': 0.0,
                 'lockstep_clamp_steps': 0.0, 'lockstep_capacity_steps': 0.0}
    _, info = stub._step_info({'agent_ls': {}}, {'agent_ls': reference}, {'agent_ls': 0.0},
                              {'agent_ls': 0.0}, 2, 2, False, True)
    return set(info)


def _drawn_days(env, seed, count=24):
    """The start days of ``count`` training resets after ``seed(seed)``."""
    env.seed(seed)
    assert env._seed == seed
    assert env._month_rng.bit_generator.state == np.random.default_rng(seed).bit_generator.state
    days = []
    for _ in range(count):
        with _quiet():
            env.reset()
        clocks = [(sim.t_m.day, sim.t_m.hour) for sim in (env.model_env, env.reference_env)]
        assert clocks[0] == clocks[1] and clocks[0][1] == 0, clocks
        days.append(int(clocks[0][0]))
    return days


# --- Reference zero ----------------------------------------------------------

def test_reference_actions_give_exactly_zero_reward():
    for learners in (['agent_ls'], ['agent_dc'], ['agent_bat'], ['agent_ls', 'agent_bat'], ['agent_ls', 'agent_dc'],
                     ['agent_dc', 'agent_bat'], list(PIPELINE_AGENTS)):
        env = _env(learners)                      # default partners: rule
        env.reset(options={'init_day': 0, 'init_hour': 0})
        for _ in range(96):
            assert all(float(r) == 0.0 for r in np.ravel(_step_reference(env)))


# --- Widths, critic and padding ----------------------------------------------

def test_widths():
    assert _env(['agent_dc']).observation_space[0].shape == (29,)
    assert _env(['agent_bat']).observation_space[0].shape == (32,)
    assert _env(['agent_ls']).observation_space[0].shape == (43,)
    assert _env(['agent_dc']).share_observation_space[0].shape == (107,)
    joint = _env(list(PIPELINE_AGENTS))
    assert [space.shape for space in joint.observation_space] == [(43,), (43,), (43,)]
    assert joint.share_observation_space[0].shape == (109,)
    for pair, width in ((['agent_ls', 'agent_bat'], 43), (['agent_ls', 'agent_dc'], 43), (['agent_dc', 'agent_bat'], 32)):
        env = _env(pair)
        assert [space.shape for space in env.observation_space] == [(width,), (width,)]
        assert env.share_observation_space[0].shape == (108,)

    # Contents after a reset: M's native observations, padded to the widest
    # learner; the critic as D2 lays it out, one row per learner.
    for env in (_env(['agent_dc']), joint, _env(['agent_dc', 'agent_bat'])):
        assert [space.n for space in env.action_space] == [3] * env.n_agents
        assert [space.shape for space in env.share_observation_space] == \
            [(_CRITIC_BASE + env.n_agents,)] * env.n_agents
        with _quiet():
            obs, share_obs, avail = env.reset(seed=_SEED, options=_JANUARY)
        _check_observations(env, obs, share_obs)
        assert np.asarray(avail).tolist() == [[1, 1, 1]] * env.n_agents


# --- Workload rule partner ---------------------------------------------------

def test_workload_rule_partner_matches_in_simulator_rule():
    env = _env(['agent_dc', 'agent_bat'])
    assert dict(env.block.partners) == {'agent_ls': 'rule'}
    plain_args = {key: value for key, value in _args(['agent_dc', 'agent_bat']).items()
                  if key != 'pipeline_lockstep'}
    plain_args['agents'] = ['agent_dc', 'agent_bat']
    plain_args['workload'] = dict(plain_args['workload'], rule='peak_cap',
                                  observe_peak_context=False,
                                  peak_context_with_learned_cooling=False)
    plain_args['reward'] = dict(plain_args['reward'], mode='cooling_lockstep')
    # One plain simulator mirrors M, driven by the scripts; the other mirrors R,
    # at the cooling hold and the idle battery. Both run the in-simulator rule.
    with _quiet():
        plain_m = SustainDC(EnvConfig(copy.deepcopy(plain_args)))
        plain_r = SustainDC(EnvConfig(copy.deepcopy(plain_args)))
        env.reset(seed=_SEED, options=_NOVEMBER)
        plain_m.reset(seed=_SEED, options=_NOVEMBER)
        plain_r.reset(seed=_SEED, options=_NOVEMBER)

    # Each simulator's peak context is built three times an interval: by the
    # wrapper's rule call, by the simulator's own workload step, then under the
    # hold for the next observation. D1: the wrapper's call uses the interval's
    # cooling action, the same one the simulator's own call uses.
    contexts = {'model': [], 'reference': []}
    for which, sim in (('model', env.model_env), ('reference', env.reference_env)):
        def spy(dc_action, real=sim._workload_peak_context, which=which):
            contexts[which].append(int(dc_action))
            return real(dc_action)

        sim._workload_peak_context = spy

    bills = {'wrapper_m': 0.0, 'plain_m': 0.0, 'wrapper_r': 0.0, 'plain_r': 0.0}
    rule_actions, reference_rule_actions = [], []
    try:
        with _spy_steps(env) as seen:
            for step in range(_STEPS):
                dc, bat = _cooling_script(step), _battery_script(step)
                with _quiet():
                    env.begin_step(np.array([[dc]]))
                    _, _, rewards, _, infos, _ = env.step(np.array([[dc], [bat]]))
                    plain_m.begin_step({'agent_dc': dc})
                    _, rew_m, _, _, info_m = plain_m.step({'agent_dc': dc, 'agent_bat': bat})
                    plain_r.begin_step({'agent_dc': 1})
                    _, rew_r, _, _, info_r = plain_r.step({'agent_dc': 1, 'agent_bat': 2})
                assert contexts['model'][3 * step:] == [dc, dc, 1], (step, contexts['model'][3 * step:])
                assert contexts['reference'][3 * step:] == [1, 1, 1], step
                info, info_m, info_r = infos[0], info_m['agent_dc'], info_r['agent_dc']
                assert info['pipeline_actions'] == {'agent_ls': info['pipeline_actions']['agent_ls'],
                                                    'agent_dc': dc, 'agent_bat': bat}
                # M is the in-simulator rule path under the scripts.
                assert env.model_env.ls_info['ls_shifted_workload'] == \
                    plain_m.ls_info['ls_shifted_workload'], step
                assert info['ls_shifted_workload'] == info_m['ls_shifted_workload'], step
                # R runs the rule from its own state, at the reference actions.
                assert env.reference_env.ls_info['ls_shifted_workload'] == \
                    plain_r.ls_info['ls_shifted_workload'], step
                bills['wrapper_m'] += info['total_price_cost_this_step_c']
                bills['plain_m'] += info_m['total_price_cost_this_step_c']
                bills['wrapper_r'] += info['lockstep_reference_bill_c']
                bills['plain_r'] += info_r['total_price_cost_this_step_c']
                assert bills['wrapper_m'] == bills['plain_m'], (step, bills)
                assert bills['wrapper_r'] == bills['plain_r'], (step, bills)
                # trio_lockstep's team reward is cooling_lockstep's cooling reward, so
                # the two plain simulators rebuild the wrapper's reward independently.
                assert rewards == [[float(rew_m['agent_dc'] - rew_r['agent_dc'])]] * 2, (step, rewards)
                rule_actions.append(info['pipeline_actions']['agent_ls'])
                reference_rule_actions.append(seen['reference'][-1][0]['agent_ls'])
    finally:
        for sim in (env.model_env, env.reference_env):
            del sim._workload_peak_context
    assert set(contexts['model'][::3]) == {0, 1, 2}, 'the scripts must use every cooling action'
    # Non-vacuity: the rule deferred and drained, the bill is real, the scripts
    # moved M away from R, and the two rules then chose differently.
    assert 0 in rule_actions and 2 in rule_actions, rule_actions
    assert bills['wrapper_m'] > 0.0 and bills['wrapper_m'] != bills['wrapper_r'], bills
    assert rule_actions != reference_rule_actions


# --- M and R partners at the reference ---------------------------------------

def test_m_and_r_apply_identical_partner_actions_at_reference():
    configurations = (
        (['agent_bat'], None),               # workload and cooling rules
        (['agent_ls'], _NOOP_PARTNERS),      # cooling and battery noops
        ([], _ZERO_PARTNERS),                # workload noop, cooling and battery rules
    )
    for learners, partners in configurations:
        env = _env(learners, partners)
        with _quiet():
            env.reset(seed=_SEED, options=_NOVEMBER)
        applied = []
        with _spy_steps(env) as seen:
            for step in range(_STEPS):
                infos = _reference_result(env)[4]
                model_actions, _ = seen['model'][-1]
                reference_actions, _ = seen['reference'][-1]
                assert model_actions == reference_actions, (learners, step)
                # pipeline_actions reports exactly what M applied.
                assert all(info['pipeline_actions'] == model_actions for info in infos), step
                applied.append(model_actions)
        assert len(applied) == _STEPS
        assert all(type(value) is int for actions in applied for value in actions.values())
        for name in learners:
            assert {actions[name] for actions in applied} == {NOOP_ACTIONS[name]}, name
        modes = env.block.partners
        for name, mode in modes.items():
            values = [actions[name] for actions in applied]
            if mode == 'noop':
                assert set(values) == {NOOP_ACTIONS[name]}, (name, values[:8])
            elif name == 'agent_dc':
                # The cooling rule walks 18 -> 15 C, one degree per interval, then holds.
                assert values[:4] == [0, 0, 0, 1] and set(values[3:]) == {1}, values[:8]
            else:
                # The workload rule defers, drains and runs as scheduled; the battery
                # rule charges, discharges and idles.
                assert set(values) == {0, 1, 2}, (name, 'the rule partner must act', set(values))

    # Away from the reference, each simulator's battery rule reads its own peak
    # and charge before begin_step, and its own load and PV after it.
    env = _env(['agent_ls', 'agent_dc'])
    assert dict(env.block.partners) == {'agent_bat': 'rule'}
    with _quiet():
        env.reset(seed=_SEED, options=_NOVEMBER)
    apart = 0
    with _spy_steps(env) as seen:
        for step in range(_STEPS):
            before = {which: (sim.price_m.state.running_peak_kw, sim.bat_env.get_battery_soc())
                      for which, sim in (('model', env.model_env), ('reference', env.reference_env))}
            ls, dc = _workload_script(step), _cooling_script(step)
            with _quiet():
                infos = env.step(np.array([[ls], [dc]]))[4]
            chosen = {}
            for which in ('model', 'reference'):
                actions, (_, _, _, _, sim_info) = seen[which][-1]
                peak, soc = before[which]
                sim_info = sim_info['agent_ls']
                inputs = {'running_peak_kw': peak, 'soc': soc,
                          'load_kw': sim_info['dc_total_power_kW'],
                          'pv_kw': sim_info['pv_ac_kwh'] * _STEPS_PER_HOUR}
                assert actions['agent_bat'] == battery_greedy_action(**inputs), (which, step)
                chosen[which] = actions['agent_bat']
                if which == 'model':
                    assert infos[0]['pipeline_battery_inputs'] == inputs, step
            assert seen['reference'][-1][0]['agent_ls'] == NOOP_ACTIONS['agent_ls']
            assert seen['reference'][-1][0]['agent_dc'] == NOOP_ACTIONS['agent_dc']
            apart += chosen['model'] != chosen['reference']
    assert apart > 0, 'the scripts must lead the two battery rules to choose differently'


# --- Seeded months -----------------------------------------------------------

def test_seeded_month_draw_reproducible():
    first = _drawn_days(_env(['agent_dc']), 7)
    second = _drawn_days(_env(['agent_bat']), 7)
    assert first == second, (first, second)
    assert set(first) <= set(_MONTH_START_DAYS), first
    assert len(set(first)) > 1, first
    assert _drawn_days(_env(['agent_dc']), 1007) != first


def test_reset_options_override_the_draw():
    env = _env(['agent_dc'])
    assert env.block.seeded_months is True
    first_draw = _drawn_days(_env(['agent_bat']), 7, count=1)[0]
    env.seed(7)
    with _quiet():
        env.reset(options={'init_day': 90, 'init_hour': 0})
    for sim in (env.model_env, env.reference_env):
        assert (sim.t_m.day, sim.t_m.hour) == (90, 0)
        assert sim.t_m.simulated_total_timesteps == 30 * 96     # April
    # A reset with options takes nothing from the draw.
    with _quiet():
        env.reset()
    assert env.model_env.t_m.day == first_draw, (env.model_env.t_m.day, first_draw)


# --- Protocol ----------------------------------------------------------------

def test_begin_step_contract():
    env = _env(['agent_ls', 'agent_bat'])
    with _quiet():
        env.reset(seed=_SEED, options=_JANUARY)
    _expect(ValueError, 'begin_step expects 1 actions, got 2', env.begin_step, np.array([[0], [1]]))
    with _quiet():
        bat_obs = env.begin_step(np.array([[0]]))
    assert bat_obs.shape == (43,) and bat_obs.dtype == np.float32
    assert not bat_obs[_NATIVE['agent_bat']:].any()
    _expect(RuntimeError, 'begin_step already called for this interval', env.begin_step,
            np.array([[0]]))
    _expect(ValueError, 'workload action differs from begin_step: 2 != 0', env.step,
            np.array([[2], [2]]))
    _expect(ValueError, 'step expects 2 actions, got 1', env.step, np.array([[0]]))
    # The refused calls left the interval completable.
    def clocks():
        return [(sim.t_m.day, sim.t_m.hour, sim.t_m.current_timestep)
                for sim in (env.model_env, env.reference_env)]

    before = clocks()
    with _quiet():
        result = env.step(np.array([[0], [2]]))
    assert result[3] == [False, False]
    assert [clock[2] for clock in clocks()] == [before[0][2] + 1] * 2, (before, clocks())

    # With the battery learning, step without begin_step is refused, as in
    # LockstepJointEnv: the battery must decide on this interval's load. The
    # refusal runs nothing, so both simulators stay where they were.
    before = clocks()
    _expect(RuntimeError, 'begin_step must precede step', env.step, np.array([[0], [2]]))
    assert clocks() == before, (before, clocks())
    assert env.model_env._pending_ls_dc_actions is None
    assert env.reference_env._pending_ls_dc_actions is None
    with _quiet():
        env.begin_step(np.array([[0]]))
        result = env.step(np.array([[0], [2]]))
    assert result[3] == [False, False]

    # A battery that does not learn has no early decision to serve.
    _expect(RuntimeError, 'begin_step is only for a learning battery', _env(['agent_dc']).begin_step,
            np.zeros((0, 1)))

    # Without a learning battery, step alone runs the begin_step path: each
    # simulator gets begin_step with this interval's workload and cooling
    # actions, then step with the same two, once per interval, exactly the
    # explicit call sequence.
    other = _env(['agent_ls', 'agent_dc'])
    calls = {'model': [], 'reference': []}
    for which, sim in (('model', other.model_env), ('reference', other.reference_env)):
        for method in ('begin_step', 'step'):
            def call_spy(actions, real=getattr(sim, method), which=which, method=method):
                calls[which].append((method, dict(actions)))
                return real(actions)

            setattr(sim, method, call_spy)
    try:
        with _quiet():
            other.reset(seed=_SEED, options=_NOVEMBER)
        moved = False
        for step in range(_STEPS):
            ls, dc = _workload_script(step), _cooling_script(step)
            with _quiet():
                rewards = other.step(np.array([[ls], [dc]]))[2]
            for which, early in (('model', {'agent_ls': ls, 'agent_dc': dc}),
                                 ('reference', {'agent_ls': 1, 'agent_dc': 1})):
                (first, begun), (second, stepped) = calls[which][2 * step:]
                assert (first, second) == ('begin_step', 'step'), (which, step)
                assert begun == early, (which, step, begun)
                assert {key: stepped[key] for key in early} == early, (which, step, stepped)
            moved |= rewards[0][0] != 0.0
        assert moved, 'the scripted learners must move the reward'
    finally:
        for sim in (other.model_env, other.reference_env):
            for method in ('begin_step', 'step'):
                delattr(sim, method)

    # Random state: R's begin_step and step start from the state M's started
    # from, and the process continues from M's. The simulators draw nothing
    # while stepping, so the spies draw inside M's calls, as one that did would.
    entries, exits = {'model': [], 'reference': []}, []
    for which, sim in (('model', env.model_env), ('reference', env.reference_env)):
        for method in ('begin_step', 'step'):
            def spy(actions, real=getattr(sim, method), which=which, method=method):
                entries[which].append((method, _state_key(_rng_state())))
                result = real(actions)
                if which == 'model':
                    random.random(), np.random.random(), torch.rand(1)
                    exits.append(_state_key(_rng_state()))
                return result

            setattr(sim, method, spy)
    try:
        with _quiet():
            env.reset(seed=_SEED, options=_NOVEMBER)
        for step in range(8):
            ls, bat = _workload_script(step), _battery_script(step)
            with _quiet():
                env.begin_step(np.array([[ls]]))
            assert _state_key(_rng_state()) == exits[-1], step
            random.random(), np.random.random(), torch.rand(3)    # a sampling policy's draws
            with _quiet():
                env.step(np.array([[ls], [bat]]))
            assert _state_key(_rng_state()) == exits[-1], step
        assert len(entries['model']) == 16 and entries['model'] == entries['reference']
    finally:
        for sim in (env.model_env, env.reference_env):
            for method in ('begin_step', 'step'):
                delattr(sim, method)


# --- Info --------------------------------------------------------------------

def test_info_keys():
    trio_keys = _trio_step_info_keys()
    assert len(trio_keys) == 10 and 'lockstep_reference_capacity_steps' in trio_keys, trio_keys
    env = _env(list(PIPELINE_AGENTS))
    with _quiet():
        env.reset(seed=_SEED, options=_JANUARY)
    nonzero = differs = False
    with _spy_steps(env) as seen:
        for step in range(_STEPS):
            ls, dc, bat = _workload_script(step), _cooling_script(step), _battery_script(step)
            with _quiet():
                env.begin_step(np.array([[ls], [dc]]))
                obs, share_obs, rewards, dones, infos, _ = env.step(np.array([[ls], [dc], [bat]]))
            model_actions, (_, rew_m, _, _, info_m) = seen['model'][-1]
            reference_actions, (_, rew_r, _, _, info_r) = seen['reference'][-1]
            assert model_actions == {'agent_ls': ls, 'agent_dc': dc, 'agent_bat': bat}
            assert reference_actions == dict(NOOP_ACTIONS)
            assert len(infos) == 3 and len({id(info) for info in infos}) == 3
            assert len({id(info['pipeline_actions']) for info in infos}) == 3
            expected = float(rew_m['agent_ls'] - rew_r['agent_ls'])
            assert rewards == [[expected]] * 3 and dones == [False] * 3, (step, rewards)
            for info in infos:
                assert trio_keys <= set(info), trio_keys - set(info)
                # Everything M's simulator reported, unchanged.
                for key, value in info_m['agent_ls'].items():
                    assert info[key] is value, key
                actions = info['pipeline_actions']
                assert list(actions) == list(PIPELINE_AGENTS)
                assert all(type(value) is int for value in actions.values()), actions
                assert actions == model_actions
                assert 'pipeline_battery_inputs' not in info
                assert info['lockstep_reward'] == expected
                assert info['lockstep_reward'] == info['agent_ls_reward'] - info['lockstep_reference_reward']
                assert info['lockstep_battery_action'] == bat
                assert info['lockstep_reference_battery_action'] == NOOP_ACTIONS['agent_bat']
                assert info['lockstep_reference_reward'] == float(rew_r['agent_ls'])
                assert info['lockstep_reference_bill_c'] == info_r['agent_ls']['total_price_cost_this_step_c']
                assert info['lockstep_reference_cost_c'] == info_r['agent_ls']['lockstep_cost_c']
                assert info['lockstep_reference_clamp_steps'] == info_r['agent_ls']['lockstep_clamp_steps']
                assert info['lockstep_reference_capacity_steps'] == \
                    info_r['agent_ls']['lockstep_capacity_steps']
                assert info['_harl_terminated'] is False and info['_harl_truncated'] is False
            differs |= _check_observations(env, obs, share_obs)
            nonzero |= expected != 0.0
    assert nonzero, 'the scripted learners must move the reward'
    assert differs, "R's peak or SOC must differ from M's under the scripts"


# --- Zero learners -----------------------------------------------------------

def test_zero_learner_mode():
    env = _env([], _ZERO_PARTNERS)
    assert env.n_agents == 0 and env.agents == []
    assert env.observation_space == [] and env.action_space == [] and env.share_observation_space == []
    with _quiet():
        obs, share_obs, avail = env.reset(seed=_SEED, options=_NOVEMBER)
    assert obs == [] and share_obs.shape == (0, _CRITIC_BASE) and avail == []
    setpoints, battery_actions = [], []
    for step in range(96):
        model = env.model_env
        peak, soc = model.price_m.state.running_peak_kw, model.bat_env.get_battery_soc()
        with _quiet():
            obs, share_obs, rewards, dones, infos, avail = env.step(np.zeros((0,)))
        assert obs == [] and share_obs.shape == (0, _CRITIC_BASE) and avail == []
        # One scoring slot: M's info, with M and R identical, so the reward is zero.
        assert rewards == [[0.0]] and dones == [False] and len(infos) == 1, (step, rewards, dones)
        info = infos[0]
        inputs = info['pipeline_battery_inputs']
        assert inputs == {'running_peak_kw': peak, 'soc': soc,
                          'load_kw': info['dc_total_power_kW'],
                          'pv_kw': info['pv_ac_kwh'] * _STEPS_PER_HOUR}, (step, inputs)
        assert all(type(value) is float for value in inputs.values()), inputs
        assert info['pipeline_actions']['agent_bat'] == battery_greedy_action(**inputs)
        assert info['lockstep_battery_action'] == info['pipeline_actions']['agent_bat']
        assert info['lockstep_reference_battery_action'] == info['pipeline_actions']['agent_bat']
        assert info['pipeline_actions']['agent_ls'] == NOOP_ACTIONS['agent_ls']
        setpoints.append(float(info['dc_crac_setpoint']))
        battery_actions.append(info['pipeline_actions']['agent_bat'])
    assert setpoints == expected_cooling_trajectory(_SETPOINT_C, 96), setpoints[:6]
    assert set(battery_actions) == {0, 1, 2}, 'the battery rule must charge, discharge and idle'


# --- Refusals ----------------------------------------------------------------

def test_bad_blocks_refused():
    block = validate_pipeline_block(_args(['agent_dc']))
    assert block == PipelineBlock(learners=('agent_dc',),
                                  partners={'agent_ls': 'rule', 'agent_bat': 'rule'},
                                  cooling_rule_setpoint_c=15.0, seeded_months=True), block
    assert type(block.cooling_rule_setpoint_c) is float
    # Records can deep-copy, pickle and serialize the block, and it never aliases
    # the caller's partners mapping.
    assert dataclasses.asdict(block) == {
        'learners': ('agent_dc',), 'partners': {'agent_ls': 'rule', 'agent_bat': 'rule'},
        'cooling_rule_setpoint_c': 15.0, 'seeded_months': True}
    assert pickle.loads(pickle.dumps(block)) == block == copy.deepcopy(block)
    source = _args(['agent_dc'])
    assert validate_pipeline_block(source).partners is not source['pipeline_lockstep']['partners']
    zero = validate_pipeline_block(_args([]))
    assert zero.learners == () and list(zero.partners) == list(PIPELINE_AGENTS)
    joint = validate_pipeline_block(_args(list(PIPELINE_AGENTS)))
    assert joint.learners == PIPELINE_AGENTS and dict(joint.partners) == {}

    def edited(**block_changes):
        """The learners ['agent_dc'] block with each given key set verbatim."""
        args = _args(['agent_dc'])
        args['pipeline_lockstep'].update(block_changes)
        return args

    def removed(key):
        args = _args(['agent_dc'])
        del args['pipeline_lockstep'][key]
        return args

    rules = {'agent_ls': 'rule', 'agent_bat': 'rule'}
    cases = [
        ('unknown agent', edited(learners=['agent_xx'])),
        ('unknown agent', edited(partners=dict(rules, agent_xx='rule'))),
        ('simulator order', edited(learners=['agent_bat', 'agent_ls'], partners={'agent_dc': 'rule'})),
        ('lists agent_dc twice', edited(learners=['agent_dc', 'agent_dc'])),
        ('agent_dc is both a learner and a partner', edited(partners=dict(rules, agent_dc='rule'))),
        ('agent_bat is neither a learner nor a partner', edited(partners={'agent_ls': 'rule'})),
        ("must be 'rule' or 'noop'", edited(partners=dict(rules, agent_ls='greedy'))),
        ('outside [15.0, 21.6]', edited(cooling_rule_setpoint_c=14.9)),
        ('outside [15.0, 21.6]', edited(cooling_rule_setpoint_c=21.7)),
        ('outside [15.0, 21.6]', edited(cooling_rule_setpoint_c=math.nan)),
        ('cooling_rule_setpoint_c must be a number', edited(cooling_rule_setpoint_c=True)),
        ('cooling_rule_setpoint_c must be a number', edited(cooling_rule_setpoint_c='15')),
        ('seeded_months must be true or false', edited(seeded_months=1)),
        ('learners must be a list', edited(learners='agent_dc')),
        ('partners must be a mapping', edited(partners=None)),
        ('pipeline_lockstep.extra is unknown', edited(extra=1)),
        ('pipeline_lockstep.seeded_months is required', removed('seeded_months')),
        ('pipeline_lockstep.partners is required', removed('partners')),
    ]
    wrong_agents = _args(['agent_dc'])
    wrong_agents['agents'] = ['agent_dc', 'agent_bat']
    cases.append(("agents must be ['agent_ls', 'agent_dc', 'agent_bat']", wrong_agents))
    wrong_reward = _args(['agent_dc'])
    wrong_reward['reward'] = dict(wrong_reward['reward'], mode='cooling_lockstep')
    cases.append(("reward.mode 'trio_lockstep'", wrong_reward))
    both = _args(['agent_dc'])
    both['lockstep'] = {'learn_cooling': True}
    cases.append(('also holds a lockstep block', both))
    missing = _args(['agent_dc'])
    del missing['pipeline_lockstep']
    cases.append(('a pipeline_lockstep block is required', missing))
    for fragment, args in cases:
        _expect(ValueError, fragment, validate_pipeline_block, args)
    # The constructor refuses before it builds a simulator.
    _expect(ValueError, 'simulator order', make_pipeline_env,
            edited(learners=['agent_bat', 'agent_ls'], partners={'agent_dc': 'rule'}))
    _expect(ValueError, 'also holds a lockstep block', make_pipeline_env, both)


# --- Edges the first tests left open (Task 18 mutation checks) ------------------------------

def test_both_simulators_draw_the_same_month_when_the_wrapper_does_not_seed_months():
    # Without seeded_months a reset with no options lets each simulator draw its own start from the
    # process's random state, so R draws the same month only if it starts from the state M started from.
    args = _args(['agent_dc'])
    args['pipeline_lockstep']['seeded_months'] = False
    with _quiet():
        env = make_pipeline_env(args)
    for seed in range(1, 9):
        with _quiet():
            env.reset(seed=seed)
        model, reference = env.model_env.t_m, env.reference_env.t_m
        assert (model.day, model.hour) == (reference.day, reference.hour), (seed, model.day, reference.day)


def test_simulators_that_start_or_end_apart_are_refused():
    from harl.envs.sustaindc import pipeline_env as module
    env = _env(['agent_dc'])
    real_reset = module._reset_one

    def skewed(sim, seed, options):
        if sim is env.reference_env:
            options = {**options, 'init_day': 90}
        return real_reset(sim, seed, options)

    module._reset_one = skewed
    try:
        _expect(RuntimeError, 'started apart', env.reset, seed=7, options=_JANUARY)
    finally:
        module._reset_one = real_reset
    with _quiet():
        env.reset(seed=7, options=_JANUARY)

    # A reference simulator that reports the episode over while the model's goes on.
    real_step = env.reference_env.step

    def ended(actions):
        obs, rewards, terminated, truncated, info = real_step(actions)
        return obs, rewards, {**terminated, 'agent_ls': True}, truncated, info

    env.reference_env.step = ended
    try:
        _expect(RuntimeError, 'ended apart', _step_reference, env)
    finally:
        del env.reference_env.step
    with _quiet():
        env.reset(seed=7, options=_JANUARY)
    assert _step_reference(env) == [[0.0]]               # the control: the same step runs when they agree


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
