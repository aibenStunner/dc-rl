"""Lockstep cooling environment ``harl.envs.sustaindc.lockstep``.

The cooling agent trains beside the in-environment peak-cap workload rule and
a frozen battery actor. Each step runs two simulators from the same
configuration and start:

- M, where the cooling agent's action is applied;
- R, the reference, where cooling always holds the setpoint.

The frozen actor dispatches the battery in both, from each simulator's own
current-timing battery observation. The reward is M's cooling_lockstep reward
minus R's, so the hold earns exactly zero.

These tests pin:

- the switch ``lockstep.learn_cooling`` and its refusals;
- that the hold earns zero at every step;
- that R only ever sees the hold, and the reward equals an independent
  two-simulator reconstruction;
- that R reproduces the workload rule and the frozen battery run alone;
- the critic contents, the runner interface and the runner factories;
- ``lockstep.physics_added``, which lets the training configuration add named
  physics keys that the frozen run's configuration does not have;
- the fixed-month validator on the cooling environment.
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from tests._harness import run_module_tests
from tests.test_lockstep_env import (
    _OPTIONS, _SEED, _STEPS, _ScriptedWorkload, _act, _calendar_fixture, _expect, _fixture,
    _m_args, _plain, _quiet, _rewrite_config, _selection, _trace, _validate)
from sustaindc_env import EnvConfig, SustainDC

_HOLD = 1
_OBS_LEN = 29
_CRITIC_LEN = 32
_WORKLOAD = {'mode': 'peak_limit', 'rule': 'peak_cap', 'peak_floor_kw': 5500.0}
# The sourced physics stack, by key path, as the A10 baseline sets it.
_PHYSICS = {
    'carbon': {'clock': 'utc_hour_beginning', 'utc_offset_hours': -5.0},
    'cooling_plant': {'model': 'sourced', 'server_airflow': 'ashrae_2011_upper',
                      'sizing_hvac': 'plant'},
    'electrical': {'model': 'sourced', 'ups': 'double_conversion', 'capacity_factor': 1.0},
    'pricing.options.optimization_cap_basis': 'billing_overrun',
    'weather.clock': 'hour_ending',
}


def _c_args(block, frozen, **lockstep_extra):
    args = copy.deepcopy(frozen)
    lockstep = dict(copy.deepcopy(block), learn_cooling=True)
    lockstep.update(lockstep_extra)
    args.update(agents=['agent_dc', 'agent_bat'], reward={'mode': 'cooling_lockstep'},
                workload=copy.deepcopy(_WORKLOAD), lockstep=lockstep)
    return args


def _rule_alone_args(frozen):
    """The frozen battery beside the workload rule, in one plain simulator."""
    args = copy.deepcopy(frozen)
    args['workload'] = copy.deepcopy(_WORKLOAD)
    return args


def _with_physics(args, keys=tuple(_PHYSICS)):
    args = copy.deepcopy(args)
    for path in keys:
        node = args
        parts = path.split('.')
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = copy.deepcopy(_PHYSICS[path])
    return args


def _make(args):
    from harl.envs.sustaindc.lockstep import make_lockstep_env
    with _quiet():
        return make_lockstep_env(copy.deepcopy(args))


def _cooling(step):
    # Each day: lower for two hours from midnight, raise for three hours from
    # 10:00, else hold. Both runs of one direction clamp at the band's ends.
    interval = step % 96
    if interval < 8:
        return 0
    return 2 if 40 <= interval < 52 else _HOLD


def _step(env, action):
    with _quiet():
        return env.step(np.array([[action]]))


def _run(env, policy, steps=_STEPS):
    with _quiet():
        first = env.reset(seed=_SEED, options=_OPTIONS)
    return first, [_step(env, policy(step)) for step in range(steps)]


def _bills(rows):
    return [row[4][0]['total_price_cost_this_step_c'] for row in rows]


# --- Switch and refusals -----------------------------------------------------

def test_learn_cooling_selects_the_cooling_env_and_refusals_name_the_fix():
    from harl.envs.sustaindc.lockstep import (
        LockstepCoolingEnv, LockstepJointEnv, LockstepWorkloadEnv, learns_cooling)

    _, frozen, block, _ = _fixture()
    env = _make(_c_args(block, frozen))
    assert type(env) is LockstepCoolingEnv
    env.close()

    assert learns_cooling(None) is False and learns_cooling(dict(block)) is False
    assert learns_cooling(dict(block, learn_cooling=True)) is True
    assert learns_cooling(dict(block, learn_cooling=False)) is False
    _expect(ValueError, 'lockstep.learn_cooling must be true or false', learns_cooling,
            dict(block, learn_cooling=1))
    # Both switches select the trio environment, which needs all three agents.
    _expect(ValueError, "lockstep agents must be ['agent_ls', 'agent_dc', 'agent_bat']",
            _make, _c_args(block, frozen, learn_battery=True))

    def direct(cls, args):
        with _quiet():
            cls(copy.deepcopy(args))

    _expect(ValueError, 'lockstep.learn_cooling is True: build the environment with '
            'make_lockstep_env', direct, LockstepWorkloadEnv, _c_args(block, frozen))
    _expect(ValueError, 'lockstep.learn_cooling is True: build the environment with '
            'make_lockstep_env', direct, LockstepJointEnv,
            _c_args(block, frozen, learn_battery=True))
    _expect(ValueError, 'lockstep.learn_cooling is False: build the environment with '
            'make_lockstep_env', direct, LockstepCoolingEnv,
            _c_args(block, frozen, learn_cooling=False))

    # EnvConfig refuses the lockstep reward modes with other agents first, so
    # the wrapper's own checks are reached through the legacy reward.
    other_reward = _c_args(block, frozen)
    other_reward['reward'] = {'mode': 'legacy'}
    _expect(ValueError, "lockstep requires reward.mode 'cooling_lockstep'", _make, other_reward)
    battery_only = _c_args(block, frozen)
    battery_only.update(agents=['agent_bat'], reward={'mode': 'legacy'})
    _expect(ValueError, "lockstep agents must be ['agent_dc', 'agent_bat']", _make, battery_only)
    # EnvConfig's peak-cap check refuses agent_ls first, and its current-timing
    # check refuses a list without agent_bat last.
    battery_alone = _c_args(block, frozen)
    battery_alone['agents'] = ['agent_bat']
    _expect(ValueError, "cooling_lockstep requires agents == ['agent_dc', 'agent_bat']", _make,
            battery_alone)
    workload_agents = _c_args(block, frozen)
    workload_agents['agents'] = ['agent_ls', 'agent_bat']
    _expect(ValueError, "workload.rule 'peak_cap' replaces the workload agent", _make,
            workload_agents)
    no_rule = _c_args(block, frozen)
    no_rule['workload'] = dict(no_rule['workload'], rule='agent')
    _expect(ValueError, "cooling_lockstep requires workload.rule 'peak_cap'", _make, no_rule)
    mismatched = _c_args(block, frozen)
    mismatched['battery'] = dict(mismatched['battery'], initial_soc=0.4)
    _expect(ValueError, 'differ from the frozen battery configuration: battery', _make,
            mismatched)


# --- Reward ------------------------------------------------------------------

def test_hold_earns_exactly_zero_every_step_and_truncates_only_at_the_end():
    _, frozen, block, _ = _fixture()
    env = _make(_c_args(block, frozen))
    _, rows = _run(env, lambda step: _HOLD)
    for step, (_, _, rewards, dones, infos, _) in enumerate(rows):
        assert rewards == [[0.0]], (step, rewards)
        assert dones == [step == _STEPS - 1], (step, dones)
        assert infos[0]['lockstep_reward'] == 0.0
    assert infos[0]['_harl_truncated'] is True
    assert infos[0]['_harl_terminated'] is False
    env.close()


def test_reference_sees_only_the_hold_and_reward_matches_two_simulators():
    _, frozen, block, actor = _fixture()
    args = _c_args(block, frozen)
    env = _make(args)
    seen = []
    reference = env.reference_env
    real_begin, real_step = reference.begin_step, reference.step

    def spy_begin(actions):
        seen.append(dict(actions))
        return real_begin(actions)

    def spy_step(actions):
        seen.append({'agent_dc': actions['agent_dc']})
        return real_step(actions)

    reference.begin_step, reference.step = spy_begin, spy_step
    _, rows = _run(env, _cooling)
    assert len(seen) == 2 * _STEPS
    assert all(actions == {'agent_dc': _HOLD} for actions in seen), seen[:4]

    # Independent reconstruction: two plain simulators driven by the same actor.
    sims = []
    for _ in range(2):
        with _quiet():
            sim = SustainDC(EnvConfig(_plain(args)))
            sim.reset(seed=_SEED, options=_OPTIONS)
        sims.append(sim)
    expected, actions, reference_steps, model_clamps = [], [], [], 0.0
    for step in range(_STEPS):
        step_rewards, step_actions, step_infos = [], [], []
        for sim, dc_action in zip(sims, (_cooling(step), _HOLD)):
            with _quiet():
                bat_action = _act(actor, sim.begin_step({'agent_dc': dc_action}))
                _, rew, _, _, info = sim.step({'agent_dc': dc_action, 'agent_bat': bat_action})
            step_rewards.append(rew['agent_dc'])
            step_actions.append(bat_action)
            step_infos.append(info['agent_dc'])
        expected.append(step_rewards[0] - step_rewards[1])
        actions.append(tuple(step_actions))
        reference_steps.append((step_infos[1]['dc_constraint_violation'],
                                step_infos[1]['dc_cooling_capacity_exceeded']))
        model_clamps += step_infos[0]['dc_constraint_violation']
    got = [row[2][0][0] for row in rows]
    assert got == expected
    assert [(row[4][0]['lockstep_battery_action'],
             row[4][0]['lockstep_reference_battery_action']) for row in rows] == actions
    assert [(row[4][0]['lockstep_reference_clamp_steps'],
             row[4][0]['lockstep_reference_capacity_steps']) for row in rows] == reference_steps
    assert sum(row[4][0]['lockstep_clamp_steps'] for row in rows) == model_clamps > 0
    assert any(value != 0.0 for value in got)
    env.close()


def test_step_info_reports_the_reference_clamp_and_capacity_counts_apart():
    # Under the hold R never clamps, and the test window has no capacity
    # shortfall, so the episode above sees both counts at zero. Here the two
    # differ, so each info key must read its own count.
    from harl.envs.sustaindc.lockstep import LockstepCoolingEnv

    env = LockstepCoolingEnv.__new__(LockstepCoolingEnv)

    def info(clamp, capacity, bill):
        return {'agent_dc': {'lockstep_clamp_steps': clamp, 'lockstep_capacity_steps': capacity,
                             'total_price_cost_this_step_c': bill, 'lockstep_cost_c': bill}}

    reward, out = env._step_info(info(1.0, 0.0, 7.0), info(0.0, 1.0, 5.0),
                                 {'agent_dc': -2.0}, {'agent_dc': -3.0}, 0, 2, False, True)
    assert reward == 1.0
    assert (out['lockstep_clamp_steps'], out['lockstep_capacity_steps']) == (1.0, 0.0)
    assert (out['lockstep_reference_clamp_steps'], out['lockstep_reference_capacity_steps']) == (0.0, 1.0)
    assert (out['lockstep_reference_bill_c'], out['lockstep_reference_reward']) == (5.0, -3.0)
    assert (out['lockstep_battery_action'], out['lockstep_reference_battery_action']) == (0, 2)


def test_reference_reproduces_the_rule_and_frozen_battery_alone():
    _, frozen, block, actor = _fixture()
    from harl.envs.sustaindc.harlsustaindc_env import HARLSustainDCEnv

    env = _make(_c_args(block, frozen))
    _, rows = _run(env, _cooling)
    with _quiet():
        alone = HARLSustainDCEnv(_rule_alone_args(frozen))
        alone.reset(seed=_SEED, options=_OPTIONS)
    bills, actions = [], []
    for _ in range(_STEPS):
        with _quiet():
            action = _act(actor, alone.begin_step(np.zeros((0,))))
            _, _, _, _, infos, _ = alone.step(np.array([[action]]))
        actions.append(action)
        bills.append(infos[0]['total_price_cost_this_step_c'])
    assert [row[4][0]['lockstep_reference_bill_c'] for row in rows] == bills
    assert [row[4][0]['lockstep_reference_battery_action'] for row in rows] == actions
    assert len(set(actions)) > 1, 'the stand-in actor must move the battery'
    alone.close()
    env.close()


# --- Critic and runner interface ---------------------------------------------

def _critic_check(env, obs, s_obs):
    reference, model = env.reference_env, env.model_env
    assert isinstance(s_obs, np.ndarray) and s_obs.dtype == np.float32
    assert s_obs.shape == (1, _CRITIC_LEN), s_obs.shape
    assert s_obs[0, :_OBS_LEN].tobytes() == obs[0].tobytes()
    assert s_obs[0, _OBS_LEN] == np.float32(reference.price_m.get_decision_normalized_peak())
    assert s_obs[0, _OBS_LEN + 1] == np.float32(reference.bat_env.get_battery_soc())
    assert s_obs[0, _OBS_LEN + 2] == np.float32(1.0)
    return ((reference.price_m.get_decision_normalized_peak(), reference.bat_env.get_battery_soc())
            != (model.price_m.get_decision_normalized_peak(), model.bat_env.get_battery_soc()))


def test_critic_adds_reference_peak_soc_and_identity():
    _, frozen, block, _ = _fixture()
    env = _make(_c_args(block, frozen))
    with _quiet():
        obs, s_obs, _ = env.reset(seed=_SEED, options=_OPTIONS)
    assert not _critic_check(env, obs, s_obs)
    differs = False
    for step in range(_STEPS):
        obs, s_obs, _, _, _, _ = _step(env, _cooling(step))
        differs |= _critic_check(env, obs, s_obs)
    assert differs, 'R state must differ from M state somewhere under a moving policy'
    env.close()


def test_runner_interface_has_one_cooling_agent():
    from harl.envs.sustaindc.sequential import sequential_battery_index

    _, frozen, block, _ = _fixture()
    args = _c_args(block, frozen)
    env = _make(args)
    assert env.n_agents == 1 and env.discrete is True and env.agents == ['agent_dc']
    assert env.observation_space[0].shape == (_OBS_LEN,)
    assert env.share_observation_space[0].shape == (_CRITIC_LEN,)
    assert env.action_space[0].n == 3
    with _quiet():
        obs, s_obs, avail = env.reset(seed=_SEED, options=_OPTIONS)
        plain = SustainDC(EnvConfig(_plain(args)))
        plain_obs = plain.reset(seed=_SEED, options=_OPTIONS)
    assert len(obs) == 1 and obs[0].shape == (_OBS_LEN,) and obs[0].dtype == np.float32
    assert obs[0].tobytes() == np.asarray(plain_obs['agent_dc'], dtype=np.float32).tobytes()
    assert s_obs.shape == (1, _CRITIC_LEN)
    assert avail == [[1, 1, 1]] and env.get_avail_actions() == [[1, 1, 1]]
    obs, s_obs, rewards, dones, infos, avail = _step(env, _HOLD)
    assert len(obs) == 1 and s_obs.shape == (1, _CRITIC_LEN)
    assert rewards == [[0.0]] and dones == [False] and len(infos) == 1
    assert avail == [[1, 1, 1]]
    assert env.env_args['lockstep'] == args['lockstep']
    assert sequential_battery_index(args) is None
    env.close()


def test_factories_and_two_workers_build_the_cooling_env():
    from harl.envs.sustaindc.lockstep import LockstepCoolingEnv
    from harl.utils.envs_tools import make_eval_env, make_render_env, make_train_env

    _, frozen, block, _ = _fixture()
    args = _c_args(block, frozen)
    with _quiet():
        train = make_train_env('sustaindc', 3, 1, copy.deepcopy(args))
        evaluation = make_eval_env('sustaindc', 3, 1, copy.deepcopy(args))
    try:
        assert isinstance(train.envs[0], LockstepCoolingEnv) and train.envs[0]._seed == 3
        assert isinstance(evaluation.envs[0], LockstepCoolingEnv)
        assert evaluation.envs[0]._seed == 150000
        assert train.n_agents == 1
    finally:
        for vec in (train, evaluation):
            vec.close()
    _expect(NotImplementedError, 'lockstep', make_render_env, 'sustaindc', 3,
            copy.deepcopy(args))

    with _quiet():
        vec = make_train_env('sustaindc', 3, 2, copy.deepcopy(args))
    try:
        obs, s_obs, avail = vec.reset()
        assert obs.shape == (2, 1, _OBS_LEN) and s_obs.shape == (2, 1, _CRITIC_LEN)
        assert avail.shape == (2, 1, 3)
        obs, s_obs, rewards, dones, infos, avail = vec.step(np.full((2, 1, 1), _HOLD))
        assert obs.shape == (2, 1, _OBS_LEN) and s_obs.shape == (2, 1, _CRITIC_LEN)
        assert rewards.shape == (2, 1, 1) and np.all(rewards == 0.0)
        assert dones.shape == (2, 1) and not dones.any()
        assert all(info[0]['lockstep_reward'] == 0.0 for info in infos)
    finally:
        vec.close()


# --- physics_added -----------------------------------------------------------

def test_physics_added_lets_training_add_only_the_listed_physics_keys():
    _, frozen, block, actor = _fixture()
    physics = _with_physics(_c_args(block, frozen))
    _expect(ValueError, 'env_args differ from the frozen battery configuration: carbon', _make,
            physics)

    listed = copy.deepcopy(physics)
    listed['lockstep']['physics_added'] = list(_PHYSICS)
    env = _make(listed)
    _, rows = _run(env, _cooling)
    env.close()
    # M is a plain simulator under the same physics, the frozen actor deciding.
    with _quiet():
        sim = SustainDC(EnvConfig(_plain(listed)))
        sim.reset(seed=_SEED, options=_OPTIONS)
    bills = []
    for step in range(_STEPS):
        dc_action = _cooling(step)
        with _quiet():
            bat_action = _act(actor, sim.begin_step({'agent_dc': dc_action}))
            _, _, _, _, info = sim.step({'agent_dc': dc_action, 'agent_bat': bat_action})
        bills.append(info['agent_dc']['total_price_cost_this_step_c'])
    assert _bills(rows) == bills
    legacy = _make(_c_args(block, frozen))
    _, legacy_rows = _run(legacy, _cooling)
    legacy.close()
    assert _bills(legacy_rows) != bills, 'the physics keys must reach the simulators'

    # Only the listed keys may differ, and only by being added.
    rte = copy.deepcopy(listed)
    rte['battery'] = dict(rte['battery'], round_trip_efficiency=0.86)
    _expect(ValueError, 'differ from the frozen battery configuration: battery', _make, rte)
    weather = copy.deepcopy(listed)
    weather['weather']['randomize'] = True
    _expect(ValueError, 'differ from the frozen battery configuration: weather', _make, weather)
    pricing = copy.deepcopy(listed)
    pricing['pricing']['options']['tariff'] = 'rate_l'
    _expect(ValueError, 'differ from the frozen battery configuration: pricing', _make, pricing)
    partial = copy.deepcopy(listed)
    partial['lockstep']['physics_added'] = [key for key in _PHYSICS if key != 'electrical']
    _expect(ValueError, 'differ from the frozen battery configuration: electrical', _make,
            partial)


def test_physics_added_refuses_malformed_lists():
    _, frozen, block, _ = _fixture()
    physics = _with_physics(_c_args(block, frozen))

    def listing(value):
        args = copy.deepcopy(physics)
        args['lockstep']['physics_added'] = value
        return args

    for bad in ('carbon', None, ['carbon', 3], {'carbon': True}):
        _expect(ValueError, 'lockstep.physics_added must be a list of key paths', _make,
                listing(bad))
    _expect(ValueError, "lockstep.physics_added: 'battery.round_trip_efficiency' is not a "
            "physics key", _make, listing(['battery.round_trip_efficiency']))
    _expect(ValueError, "lockstep.physics_added lists 'carbon' twice", _make,
            listing(['carbon', 'cooling_plant', 'carbon']))
    _expect(ValueError, "lockstep.physics_added: 'carbon' is not in env_args", _make,
            _c_args(block, frozen, physics_added=['carbon']))
    _expect(ValueError, "lockstep.physics_added: 'weather.clock' is not in env_args", _make,
            _c_args(block, frozen, physics_added=['weather.clock']))
    no_options = _c_args(block, frozen, physics_added=['pricing.options.optimization_cap_basis'])
    no_options['pricing'] = {k: v for k, v in no_options['pricing'].items() if k != 'options'}
    _expect(ValueError, "lockstep.physics_added: 'pricing.options.optimization_cap_basis' is "
            "not in env_args", _make, no_options)


def test_physics_added_refuses_keys_the_frozen_run_already_had():
    directory, frozen, block, _ = _fixture()

    def add_clock(config):
        config['env_args']['weather'] = dict(config['env_args']['weather'], clock='hour_ending')

    clocked = _rewrite_config(directory, block, 'clocked', add_clock)
    args = _c_args(clocked, frozen, physics_added=['weather.clock'])
    args['weather'] = dict(args['weather'], clock='hour_ending')
    _expect(ValueError, "lockstep.physics_added: 'weather.clock' is already in the frozen "
            "configuration", _make, args)


def test_the_workload_env_takes_the_same_physics_list():
    from harl.envs.sustaindc.lockstep import LockstepWorkloadEnv

    _, frozen, block, _ = _fixture()
    workload = _with_physics(_m_args(block, frozen))
    workload['lockstep']['physics_added'] = ['carbon']
    _expect(ValueError, 'env_args differ from the frozen battery configuration: cooling_plant',
            _make, workload)
    workload['lockstep']['physics_added'] = list(_PHYSICS)
    env = _make(workload)
    assert type(env) is LockstepWorkloadEnv
    assert env.model_env.cooling_plant['model'] == 'sourced'
    assert env.reference_env.cooling_plant['model'] == 'sourced'
    env.close()


# --- Fixed-month validator ---------------------------------------------------

def test_validator_scores_the_hold_as_the_rule_and_frozen_battery_alone():
    directory, frozen, block, actor = _calendar_fixture()
    lockstep_dir, alone_dir = Path(directory) / 'c-hold', Path(directory) / 'c-alone'
    hold = _ScriptedWorkload(lambda step: _HOLD)
    lockstep = _validate(_c_args(block, frozen), [hold], lockstep_dir)
    alone = _validate(_rule_alone_args(frozen), [actor], alone_dir)

    assert hold.step == 28 * 96
    assert _selection(lockstep) == _selection(alone)
    # Each month's gate keys are copied from these, with a 0.0 default: both
    # must exist in every month's summary.
    for case in lockstep.cases:
        for key in ('episode/thermal/crac_clamp_steps',
                    'episode/thermal/cooling_capacity_exceeded_steps'):
            assert key in case['summary'], key
    rows, alone_rows = _trace(lockstep_dir), _trace(alone_dir)
    assert len(rows) == len(alone_rows) == 28 * 96
    assert [row['action/dc'] for row in rows] == [str(_HOLD)] * len(rows)
    assert [row['action/bat'] for row in rows] == [row['action/bat'] for row in alone_rows]
    assert len({row['action/bat'] for row in rows}) > 1, 'the stand-in actor must move the battery'


def _direct_month(args, actor, policy):
    """M run directly: plain SustainDC, the frozen battery deciding from current timing."""
    with _quiet():
        env = SustainDC(EnvConfig(_plain(args)))
        env.reset(seed=_SEED, options=_OPTIONS)
    trace = []
    for step in range(28 * 96):
        dc_action = policy(step)
        with _quiet():
            bat_action = _act(actor, env.begin_step({'agent_dc': dc_action}))
            _, _, _, trunc, info = env.step({'agent_dc': dc_action, 'agent_bat': bat_action})
        info = info['agent_dc']
        trace.append((dc_action, bat_action, info['bat_grid_import_kwh'],
                      info['total_price_cost_this_step_c'], info['dc_constraint_violation']))
    assert trunc['agent_dc'], 'February must end on its last interval'
    return trace


def test_validator_scores_a_moving_cooling_agent_as_its_own_simulator():
    directory, frozen, block, actor = _calendar_fixture()
    lockstep_dir = Path(directory) / 'c-moving'
    args = _c_args(block, frozen)
    lockstep = _validate(args, [_ScriptedWorkload(_cooling)], lockstep_dir)
    direct = _direct_month(args, actor, _cooling)

    rows = _trace(lockstep_dir)
    assert [(int(row['action/dc']), int(row['action/bat']),
             float(row['battery/bat_grid_import_kwh']),
             float(row['tariff/total_price_cost_this_step_c'])) for row in rows] == [
        row[:4] for row in direct]
    clamps = sum(row[4] for row in direct)
    assert clamps > 0
    assert lockstep.aggregate['episode/thermal/clamp_steps'] == clamps
    assert lockstep.aggregate['grid_peak_kw'] == max(row[2] * 4.0 for row in direct)
    assert len({row[0] for row in direct}) == 3
    assert len({row[1] for row in direct}) > 1, 'the stand-in actor must move the battery'


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
