"""Trio lockstep environment ``harl.envs.sustaindc.lockstep.LockstepTrioEnv``.

The workload, cooling and battery agents all learn. Each step runs two
simulators from the same configuration and start:

- M, where the three learners' actions are applied;
- R, the reference, where the workload always takes the noop, cooling always
  holds the setpoint, and the frozen battery actor dispatches from R's own
  current-timing observation.

All three learners earn one reward: M's trio_lockstep reward minus R's. The
critic sees M's workload observation, M's native cooling and battery
observations, R's normalized running peak and charge, then a three-agent
identity.

``lockstep.learn_battery: true`` with ``lockstep.learn_cooling: true`` selects
this environment. These tests pin:

- the switch, the refusals and the runner's sequential battery index;
- the interface the runners expect from three agents with different native spaces;
- the critic contents and the observation padding;
- that R only ever sees the noop and the hold, and the reward equals an
  independent two-simulator reconstruction;
- that the noop and the hold with the frozen battery's own choices earn zero;
- the begin_step/step protocol, seeding and worker processes;
- ``lockstep.physics_added`` on the trio;
- the fixed-month validator on the trio environment.
"""
import copy
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from tests._harness import run_module_tests
from sustaindc_env import EnvConfig, SustainDC
from tests.test_lockstep_env import (
    _NOOP, _OBS_LEN, _OPTIONS, _SEED, _STEPS, _WORKLOAD, _ScriptedWorkload, _act,
    _calendar_fixture, _expect, _fixture, _policy, _quiet, _selection, _trace, _validate)
from tests.test_lockstep_joint_env import (
    _BAT_NATIVE, _SlicedBattery, _battery_plan, _seed_all, _state_key)
from tests.test_lockstep_cooling_env import _PHYSICS, _cooling, _with_physics

_HOLD = 1
_TRIO = ['agent_ls', 'agent_dc', 'agent_bat']
_DC_NATIVE = 29                  # the cooling agent's own observation width
_TRIO_CRITIC = 109               # ls 43 + cooling 29 + battery 32 + R peak and charge 2 + identity 3


def _trio_args(block, frozen, **lockstep_extra):
    args = copy.deepcopy(frozen)
    lockstep = dict(copy.deepcopy(block), learn_battery=True, learn_cooling=True)
    lockstep.update(lockstep_extra)
    args.update(agents=list(_TRIO), reward={'mode': 'trio_lockstep'},
                workload=dict(copy.deepcopy(_WORKLOAD), peak_context_with_learned_cooling=True),
                lockstep=lockstep)
    return args


def _plain_args(args):
    return {key: value for key, value in copy.deepcopy(args).items() if key != 'lockstep'}


def _make(args):
    from harl.envs.sustaindc.lockstep import make_lockstep_env
    with _quiet():
        return make_lockstep_env(copy.deepcopy(args))


def _plain_sim(args):
    with _quiet():
        sim = SustainDC(EnvConfig(_plain_args(args)))
        sim.reset(seed=_SEED, options=_OPTIONS)
    return sim


def _reset(env):
    with _quiet():
        return env.reset(seed=_SEED, options=_OPTIONS)


def _trio_step(env, ls_action, dc_action, bat_action):
    with _quiet():
        bat_obs = env.begin_step(np.array([[ls_action], [dc_action]]))
        result = env.step(np.array([[ls_action], [dc_action], [bat_action]]))
    return bat_obs, result


def _padded(native):
    padded = np.zeros(_OBS_LEN, dtype=np.float32)
    native = np.asarray(native, dtype=np.float32)
    padded[:native.size] = native
    return padded


# --- Switch and refusals -----------------------------------------------------

def test_both_switches_select_the_trio_env_and_the_battery_decides_third():
    from harl.envs.sustaindc.lockstep import LockstepTrioEnv
    from harl.envs.sustaindc.sequential import sequential_battery_index

    _, frozen, block, _ = _fixture()
    args = _trio_args(block, frozen)
    env = _make(args)
    assert type(env) is LockstepTrioEnv and env.n_agents == 3
    env.close()
    assert sequential_battery_index(args) == 2


def test_trio_refusals_name_the_fix():
    from harl.envs.sustaindc.lockstep import LockstepTrioEnv

    _, frozen, block, _ = _fixture()

    def direct(args):
        with _quiet():
            LockstepTrioEnv(copy.deepcopy(args))

    _expect(ValueError, 'lockstep.learn_cooling is False: build the environment with '
            'make_lockstep_env', direct, _trio_args(block, frozen, learn_cooling=False))
    _expect(ValueError, 'lockstep.learn_battery is False: build the environment with '
            'make_lockstep_env', direct, _trio_args(block, frozen, learn_battery=False))
    two = _trio_args(block, frozen)
    two.update(agents=['agent_dc', 'agent_bat'], reward={'mode': 'cooling_lockstep'},
               workload={'mode': 'peak_limit', 'rule': 'peak_cap', 'peak_floor_kw': 5500.0})
    _expect(ValueError, "lockstep agents must be ['agent_ls', 'agent_dc', 'agent_bat']",
            _make, two)
    mismatched = _trio_args(block, frozen)
    mismatched['battery'] = dict(mismatched['battery'], initial_soc=0.4)
    _expect(ValueError, 'differ from the frozen battery configuration: battery', _make,
            mismatched)
    _expect(ValueError, 'config_sha256 mismatch', _make,
            _trio_args(dict(block, config_sha256='0' * 64), frozen))


# --- Interface ---------------------------------------------------------------

def test_trio_interface_has_three_agents_with_padded_observations():
    _, frozen, block, _ = _fixture()
    args = _trio_args(block, frozen)
    env = _make(args)
    assert env.n_agents == 3 and env.discrete
    assert env.agents == _TRIO
    assert [space.shape for space in env.observation_space] == [(_OBS_LEN,)] * 3
    assert [space.shape for space in env.share_observation_space] == [(_TRIO_CRITIC,)] * 3
    assert [space.n for space in env.action_space] == [3, 3, 3]

    obs, s_obs, avail = _reset(env)
    plain = _plain_sim(args)
    with _quiet():
        expected = plain.reset(seed=_SEED, options=_OPTIONS)
    assert np.asarray(expected['agent_dc']).shape == (_DC_NATIVE,)
    assert np.asarray(expected['agent_bat']).shape == (_BAT_NATIVE,)
    assert len(obs) == 3 and all(o.shape == (_OBS_LEN,) and o.dtype == np.float32 for o in obs)
    assert obs[0].tobytes() == np.asarray(expected['agent_ls'], dtype=np.float32).tobytes()
    assert obs[1].tobytes() == _padded(expected['agent_dc']).tobytes()
    assert obs[2].tobytes() == _padded(expected['agent_bat']).tobytes()
    assert isinstance(s_obs, np.ndarray) and s_obs.dtype == np.float32
    assert s_obs.shape == (3, _TRIO_CRITIC)
    assert np.asarray(avail).tolist() == [[1, 1, 1]] * 3

    bat_obs, (obs, s_obs, rewards, dones, infos, avail) = _trio_step(env, _NOOP, _HOLD, _NOOP)
    assert bat_obs.shape == (_OBS_LEN,) and bat_obs.dtype == np.float32
    assert len(obs) == 3 and s_obs.shape == (3, _TRIO_CRITIC)
    assert len(rewards) == 3 and all(len(row) == 1 for row in rewards)
    assert dones == [False] * 3 and len(infos) == 3
    assert np.asarray(avail).tolist() == [[1, 1, 1]] * 3
    env.close()


def test_infos_are_distinct_and_carry_the_battery_action_and_reference_thermal_counts():
    _, frozen, block, _ = _fixture()
    env = _make(_trio_args(block, frozen))
    _reset(env)
    reference_moved = False
    for step in range(48):
        bat = _battery_plan(step)
        _, (_, _, rewards, _, infos, _) = _trio_step(env, _policy(step), _cooling(step), bat)
        assert len({id(info) for info in infos}) == 3
        assert [info['lockstep_battery_action'] for info in infos] == [bat] * 3
        assert [info['lockstep_reward'] for info in infos] == [rewards[0][0]] * 3
        for key in ('lockstep_reference_clamp_steps', 'lockstep_reference_capacity_steps'):
            assert infos[0][key] == 0.0, (step, key, infos[0][key])
        reference_moved |= infos[0]['lockstep_reference_battery_action'] != bat
    assert reference_moved, 'the frozen reference must choose differently from the plan'
    env.close()


# --- Critic and padding ------------------------------------------------------

def _trio_critic_check(env, obs, s_obs):
    reference, model = env.reference_env, env.model_env
    assert isinstance(s_obs, np.ndarray) and s_obs.dtype == np.float32
    assert s_obs.shape == (3, _TRIO_CRITIC), s_obs.shape
    assert not obs[1][_DC_NATIVE:].any() and not obs[2][_BAT_NATIVE:].any()
    shared = np.concatenate((obs[0], obs[1][:_DC_NATIVE], obs[2][:_BAT_NATIVE], np.array(
        [reference.price_m.get_decision_normalized_peak(),
         reference.bat_env.get_battery_soc()], dtype=np.float32)))
    identities = np.eye(3, dtype=np.float32)
    for row in range(3):
        assert s_obs[row].tobytes() == np.concatenate((shared, identities[row])).tobytes(), row
    return ((reference.price_m.get_decision_normalized_peak(), reference.bat_env.get_battery_soc())
            != (model.price_m.get_decision_normalized_peak(), model.bat_env.get_battery_soc()))


def test_critic_adds_native_cooling_and_battery_reference_peak_soc_and_identity():
    _, frozen, block, _ = _fixture()
    env = _make(_trio_args(block, frozen))
    assert env.model_env is not env.reference_env
    obs, s_obs, _ = _reset(env)
    assert not _trio_critic_check(env, obs, s_obs)
    differs = False
    for step in range(_STEPS):
        _, (obs, s_obs, _, _, _, _) = _trio_step(env, _policy(step), _cooling(step),
                                                 _battery_plan(step))
        differs |= _trio_critic_check(env, obs, s_obs)
    assert differs, 'R state must differ from M state somewhere under a learner policy'
    env.close()


# --- Reward and observations -------------------------------------------------

def test_reward_and_observations_match_two_independent_simulators():
    _, frozen, block, actor = _fixture()
    args = _trio_args(block, frozen)
    env = _make(args)
    _reset(env)
    model, reference = _plain_sim(args), _plain_sim(args)
    rewards_seen, moved, clamped = [], False, 0.0
    for step in range(_STEPS):
        ls, dc, bat = _policy(step), _cooling(step), _battery_plan(step)
        bat_obs, (obs, _, rewards, _, infos, _) = _trio_step(env, ls, dc, bat)
        with _quiet():
            native = model.begin_step({'agent_ls': ls, 'agent_dc': dc})
            obs_m, rew_m, _, _, info_m = model.step(
                {'agent_ls': ls, 'agent_dc': dc, 'agent_bat': bat})
            ref_bat = _act(actor, reference.begin_step({'agent_ls': _NOOP, 'agent_dc': _HOLD}))
            _, rew_r, _, _, info_r = reference.step(
                {'agent_ls': _NOOP, 'agent_dc': _HOLD, 'agent_bat': ref_bat})

        assert bat_obs.tobytes() == _padded(native).tobytes()
        assert obs[0].tobytes() == np.asarray(obs_m['agent_ls'], dtype=np.float32).tobytes()
        assert obs[1].tobytes() == _padded(obs_m['agent_dc']).tobytes()
        assert obs[2].tobytes() == _padded(obs_m['agent_bat']).tobytes()
        # trio_lockstep gives the three agents one shared reward in each simulator.
        assert rew_m['agent_ls'] == rew_m['agent_dc'] == rew_m['agent_bat']
        assert rew_r['agent_ls'] == rew_r['agent_dc'] == rew_r['agent_bat']
        expected = float(rew_m['agent_ls'] - rew_r['agent_ls'])
        assert rewards == [[expected]] * 3, (step, rewards, expected)
        assert infos[0]['lockstep_reference_battery_action'] == ref_bat
        assert infos[0]['lockstep_reference_bill_c'] == \
            info_r['agent_ls']['total_price_cost_this_step_c']
        assert infos[0]['lockstep_reference_clamp_steps'] == \
            info_r['agent_ls']['lockstep_clamp_steps']
        assert infos[0]['lockstep_clamp_steps'] == info_m['agent_ls']['lockstep_clamp_steps']
        rewards_seen.append(expected)
        moved |= ref_bat != bat
        clamped += info_m['agent_ls']['lockstep_clamp_steps']
    assert any(value != 0.0 for value in rewards_seen)
    assert moved and clamped > 0.0, (moved, clamped)
    env.close()


def test_reference_sees_only_the_noop_and_the_hold():
    _, frozen, block, _ = _fixture()
    env = _make(_trio_args(block, frozen))
    seen = []
    reference = env.reference_env
    real_begin, real_step = reference.begin_step, reference.step

    def spy_begin(actions):
        seen.append(dict(actions))
        return real_begin(actions)

    def spy_step(actions):
        seen.append({'agent_ls': actions['agent_ls'], 'agent_dc': actions['agent_dc']})
        return real_step(actions)

    reference.begin_step, reference.step = spy_begin, spy_step
    _reset(env)
    for step in range(_STEPS):
        _trio_step(env, _policy(step), _cooling(step), _battery_plan(step))
    assert len(seen) == 2 * _STEPS
    assert all(actions == {'agent_ls': _NOOP, 'agent_dc': _HOLD} for actions in seen), seen[:4]
    env.close()


def test_noop_and_hold_with_the_frozen_batterys_own_choice_earn_exactly_zero():
    _, frozen, block, actor = _fixture()
    env = _make(_trio_args(block, frozen))
    _reset(env)
    for step in range(_STEPS):
        with _quiet():
            bat_obs = env.begin_step(np.array([[_NOOP], [_HOLD]]))
            bat = _act(actor, bat_obs[:_BAT_NATIVE])
            _, _, rewards, dones, infos, _ = env.step(np.array([[_NOOP], [_HOLD], [bat]]))
        assert rewards == [[0.0]] * 3, (step, rewards)
        assert dones == [step == _STEPS - 1] * 3, (step, dones)
        assert infos[0]['lockstep_battery_action'] == bat
        assert infos[0]['lockstep_reference_battery_action'] == bat
        assert infos[0]['lockstep_reward'] == 0.0
    assert infos[0]['_harl_truncated'] is True and infos[0]['_harl_terminated'] is False
    env.close()


# --- Protocol ----------------------------------------------------------------

def test_step_needs_a_matching_begin_step_and_a_refused_call_changes_nothing():
    _, frozen, block, _ = _fixture()
    env = _make(_trio_args(block, frozen))
    _reset(env)
    three = np.array([[_NOOP], [_HOLD], [_NOOP]])

    _expect(RuntimeError, 'begin_step must precede step', env.step, three)
    _expect(ValueError, 'begin_step expects 2 actions', env.begin_step, np.array([[0]]))
    with _quiet():
        env.begin_step(np.array([[0], [2]]))
    _expect(RuntimeError, 'begin_step already called', env.begin_step, np.array([[0], [2]]))
    _expect(ValueError, 'workload action differs from begin_step: 2 != 0', env.step,
            np.array([[2], [2], [_NOOP]]))
    _expect(ValueError, 'cooling action differs from begin_step: 1 != 2', env.step,
            np.array([[0], [1], [_NOOP]]))
    _expect(ValueError, 'step expects 3 actions', env.step, np.array([[0], [2]]))
    # The refused calls left the interval completable.
    with _quiet():
        result = env.step(np.array([[0], [2], [_NOOP]]))
    assert result[3] == [False] * 3
    _expect(RuntimeError, 'begin_step must precede step', env.step, three)

    # A reset clears a pending interval.
    with _quiet():
        env.begin_step(np.array([[0], [2]]))
    _reset(env)
    _expect(RuntimeError, 'begin_step must precede step', env.step, three)
    with _quiet():
        env.begin_step(np.array([[0], [2]]))
    env.close()


def test_reference_sees_the_same_random_state_and_the_process_matches_one_simulator():
    from harl.envs.sustaindc.lockstep import _rng_state

    _, frozen, block, _ = _fixture()
    args = _trio_args(block, frozen)
    env = _make(args)
    states = {'model': [], 'reference': []}
    for which, sim in (('model', env.model_env), ('reference', env.reference_env)):
        real = sim.begin_step

        def spy(actions, real=real, which=which):
            states[which].append(_state_key(_rng_state()))
            return real(actions)

        sim.begin_step = spy

    def drive(step_fn):
        # Random draws a caller makes between begin_step and step, as a sampling policy does.
        for step in range(8):
            step_fn(step)
        return random.random(), float(np.random.random()), float(torch.rand(1))

    def trio_step(step):
        with _quiet():
            env.begin_step(np.array([[_policy(step)], [_cooling(step)]]))
            random.random(), np.random.random(), torch.rand(3)
            env.step(np.array([[_policy(step)], [_cooling(step)], [_battery_plan(step)]]))

    _seed_all(11)
    _reset(env)
    leftover = drive(trio_step)
    assert len(states['model']) == len(states['reference']) == 8
    assert states['model'] == states['reference']

    plain = _plain_sim(args)
    _seed_all(11)
    with _quiet():
        plain.reset(seed=_SEED, options=_OPTIONS)

    def plain_step(step):
        actions = {'agent_ls': _policy(step), 'agent_dc': _cooling(step)}
        with _quiet():
            plain.begin_step(dict(actions))
            random.random(), np.random.random(), torch.rand(3)
            plain.step(dict(actions, agent_bat=_battery_plan(step)))

    assert drive(plain_step) == leftover
    env.close()


# --- Worker processes --------------------------------------------------------

def test_two_worker_processes_step_the_trio_env():
    from harl.utils.envs_tools import get_num_agents, make_eval_env, make_train_env

    _, frozen, block, _ = _fixture()
    for factory in (make_train_env, make_eval_env):
        with _quiet():
            vec = factory('sustaindc', 3, 2, _trio_args(block, frozen))
        try:
            assert get_num_agents('sustaindc', {}, vec) == 3 and vec.n_agents == 3
            obs, s_obs, avail = vec.reset()
            assert obs.shape == (2, 3, _OBS_LEN) and s_obs.shape == (2, 3, _TRIO_CRITIC)
            assert avail.shape == (2, 3, 3)
            bat_obs = vec.begin_step(np.full((2, 2, 1), _NOOP))
            assert bat_obs.shape == (2, _OBS_LEN) and bat_obs.dtype == np.float32
            obs, s_obs, rewards, dones, infos, avail = vec.step(np.full((2, 3, 1), _NOOP))
            assert obs.shape == (2, 3, _OBS_LEN) and s_obs.shape == (2, 3, _TRIO_CRITIC)
            assert rewards.shape == (2, 3, 1)
            assert (rewards[:, 0] == rewards[:, 1]).all() and (rewards[:, 0] == rewards[:, 2]).all()
            assert dones.shape == (2, 3) and not dones.any()
            assert all(len(info) == 3 for info in infos)
        finally:
            vec.close()


def test_in_process_vec_env_seeds_the_trio_env_like_the_workload_env():
    from harl.envs.sustaindc.lockstep import LockstepTrioEnv
    from harl.utils.envs_tools import make_eval_env, make_train_env

    _, frozen, block, _ = _fixture()
    with _quiet():
        train = make_train_env('sustaindc', 3, 1, _trio_args(block, frozen))
        evaluation = make_eval_env('sustaindc', 3, 1, _trio_args(block, frozen))
    try:
        assert isinstance(train.envs[0], LockstepTrioEnv) and train.envs[0]._seed == 3
        assert isinstance(evaluation.envs[0], LockstepTrioEnv)
        assert evaluation.envs[0]._seed == 150000
        assert train.n_agents == 3
    finally:
        train.close()
        evaluation.close()


# --- Added physics -----------------------------------------------------------

def test_trio_runs_under_added_physics_and_the_reference_still_earns_zero():
    _, frozen, block, actor = _fixture()
    args = _with_physics(_trio_args(block, frozen, physics_added=list(_PHYSICS)))
    env = _make(args)
    assert env.model_env.cooling_plant['model'] == 'sourced'
    assert env.reference_env.cooling_plant['model'] == 'sourced'
    _reset(env)
    for step in range(8):
        with _quiet():
            bat_obs = env.begin_step(np.array([[_NOOP], [_HOLD]]))
            bat = _act(actor, bat_obs[:_BAT_NATIVE])
            _, _, rewards, _, _, _ = env.step(np.array([[_NOOP], [_HOLD], [bat]]))
        assert rewards == [[0.0]] * 3, (step, rewards)
    env.close()
    # Without the list the added keys are refused as a mismatch.
    _expect(ValueError, 'differ from the frozen battery configuration: carbon', _make,
            _with_physics(_trio_args(block, frozen)))


# --- Fixed-month validator ---------------------------------------------------

def test_validator_scores_noop_and_hold_with_the_frozen_battery_as_the_battery_alone():
    _fixture()                   # fill the shared cache before the calendar fixture adds to it
    directory, frozen, block, actor = _calendar_fixture()
    trio_dir, alone_dir = Path(directory) / 'v-trio', Path(directory) / 'v-trio-alone'
    noop = _ScriptedWorkload(lambda step: _NOOP)
    hold = _ScriptedWorkload(lambda step: _HOLD)
    trio = _validate(_trio_args(block, frozen), [noop, hold, _SlicedBattery(actor)], trio_dir)
    alone = _validate(frozen, [actor], alone_dir)

    assert noop.step == hold.step == 28 * 96
    assert _selection(trio) == _selection(alone)
    rows, alone_rows = _trace(trio_dir), _trace(alone_dir)
    assert len(rows) == len(alone_rows) == 28 * 96
    assert [row['action/ls'] for row in rows] == [str(_NOOP)] * len(rows)
    assert [row['action/dc'] for row in rows] == [str(_HOLD)] * len(rows)
    assert [row['action/bat'] for row in rows] == [row['action/bat'] for row in alone_rows]
    assert len({row['action/bat'] for row in rows}) > 1, 'the stand-in actor must move the battery'


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
