"""Joint lockstep environment ``harl.envs.sustaindc.lockstep.LockstepJointEnv``.

The workload agent and the battery agent both learn. Each step runs two
simulators from the same configuration and start:

- M, where the workload agent's action and the battery agent's action are applied;
- R, the reference, where the workload always takes the noop and the frozen
  battery actor dispatches from R's own current-timing observation.

Both learners earn one reward: M's workload_lockstep reward minus R's. The
critic sees M's workload observation, M's native battery observation, R's
normalized running peak and charge, then a two-agent identity.

``lockstep.learn_battery`` selects this environment; without it the workload-only
environment is built exactly as before. These tests pin:

- the switch, its type check and the runner's sequential battery index;
- the interface the runners expect from two agents with different native spaces;
- the critic contents and the observation padding;
- that R only ever sees the noop and the reward equals an independent
  two-simulator reconstruction;
- that a noop workload with the frozen battery's own choices earns zero;
- the begin_step/step protocol, seeding and worker processes;
- the fixed-month validator on the joint environment.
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
    _NOOP, _OBS_LEN, _OPTIONS, _SEED, _STEPS, _ScriptedWorkload, _act, _calendar_fixture,
    _expect, _fixture, _m_args, _plain, _policy, _quiet, _rewrite_config, _selection, _trace,
    _validate)

_BAT_NATIVE = 32                 # the battery's own observation width
_JOINT_CRITIC = 79               # ls 43 + battery 32 + R peak and charge 2 + identity 2


def _joint_args(block, frozen, **extra):
    return _m_args(dict(block, learn_battery=True, **extra), frozen)


def _make_joint(args):
    from harl.envs.sustaindc.lockstep import make_lockstep_env
    with _quiet():
        return make_lockstep_env(copy.deepcopy(args))


def _battery_plan(step):
    # Charge, idle, discharge in turn: a learner's actions, unrelated to the frozen actor's.
    return step % 3


def _joint_step(env, ls_action, bat_action):
    with _quiet():
        bat_obs = env.begin_step(np.array([[ls_action]]))
        result = env.step(np.array([[ls_action], [bat_action]]))
    return bat_obs, result


def _reset(env):
    with _quiet():
        return env.reset(seed=_SEED, options=_OPTIONS)


def _seed_all(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def _state_key(state):
    python, numpy, tensor = state
    return (python, numpy[0], numpy[1].tobytes(), numpy[2:], tensor.numpy().tobytes())


def _plain_sim(args):
    with _quiet():
        sim = SustainDC(EnvConfig(_plain(args)))
        sim.reset(seed=_SEED, options=_OPTIONS)
    return sim


# --- Switch ------------------------------------------------------------------

def test_sequential_battery_index_follows_learn_battery():
    from harl.envs.sustaindc.sequential import sequential_battery_index

    _, frozen, block, _ = _fixture()
    assert sequential_battery_index(_joint_args(block, frozen)) == 1
    assert sequential_battery_index(_m_args(block, frozen)) is None
    assert sequential_battery_index(_m_args(dict(block, learn_battery=False), frozen)) is None
    _expect(ValueError, 'lockstep.learn_battery must be true or false',
            sequential_battery_index, _m_args(dict(block, learn_battery='yes'), frozen))


def test_factory_builds_the_joint_env_only_when_learn_battery_is_true():
    from harl.envs.sustaindc.lockstep import LockstepJointEnv, LockstepWorkloadEnv

    _, frozen, block, _ = _fixture()
    joint = _make_joint(_joint_args(block, frozen))
    assert type(joint) is LockstepJointEnv and joint.n_agents == 2
    joint.close()
    # Switch off: absent or false builds the workload-only environment, unchanged.
    for args in (_m_args(block, frozen), _m_args(dict(block, learn_battery=False), frozen)):
        env = _make_joint(args)
        assert type(env) is LockstepWorkloadEnv and env.n_agents == 1
        env.close()


def test_learn_battery_must_be_a_boolean():
    _, frozen, block, _ = _fixture()
    for bad in ('yes', 1, 0, None, 'true'):
        _expect(ValueError, 'lockstep.learn_battery must be true or false', _make_joint,
                _m_args(dict(block, learn_battery=bad), frozen))
    _expect(ValueError, 'lockstep.learning is unknown', _make_joint,
            _m_args(dict(block, learning=True), frozen))


# --- Interface ---------------------------------------------------------------

def test_joint_interface_has_two_agents_with_padded_observations():
    _, frozen, block, _ = _fixture()
    args = _joint_args(block, frozen)
    env = _make_joint(args)
    assert env.n_agents == 2 and env.discrete
    assert env.agents == ['agent_ls', 'agent_bat']
    assert [space.shape for space in env.observation_space] == [(_OBS_LEN,)] * 2
    assert [space.shape for space in env.share_observation_space] == [(_JOINT_CRITIC,)] * 2
    assert [space.n for space in env.action_space] == [3, 3]

    obs, s_obs, avail = _reset(env)
    plain = _plain_sim(args)
    with _quiet():
        expected = plain.reset(seed=_SEED, options=_OPTIONS)
    assert len(obs) == 2 and all(o.shape == (_OBS_LEN,) and o.dtype == np.float32 for o in obs)
    assert obs[0].tobytes() == np.asarray(expected['agent_ls'], dtype=np.float32).tobytes()
    assert obs[1][:_BAT_NATIVE].tobytes() == np.asarray(
        expected['agent_bat'], dtype=np.float32).tobytes()
    assert not obs[1][_BAT_NATIVE:].any(), 'padding must be zeros'
    assert isinstance(s_obs, np.ndarray) and s_obs.dtype == np.float32
    assert s_obs.shape == (2, _JOINT_CRITIC)
    assert np.asarray(avail).tolist() == [[1, 1, 1], [1, 1, 1]]
    assert np.asarray(env.get_avail_actions()).tolist() == [[1, 1, 1], [1, 1, 1]]

    _, (obs, s_obs, rewards, dones, infos, avail) = _joint_step(env, _NOOP, _NOOP)
    assert len(obs) == 2 and s_obs.shape == (2, _JOINT_CRITIC)
    assert len(rewards) == 2 and all(len(row) == 1 for row in rewards)
    assert dones == [False, False] and len(infos) == 2
    assert np.asarray(avail).tolist() == [[1, 1, 1]] * 2
    env.close()


def test_infos_are_distinct_and_carry_the_battery_action():
    _, frozen, block, _ = _fixture()
    env = _make_joint(_joint_args(block, frozen))
    _reset(env)
    reference_moved = False
    for step in range(48):
        bat = _battery_plan(step)
        _, (_, _, rewards, _, infos, _) = _joint_step(env, _policy(step), bat)
        assert infos[0] is not infos[1]
        assert infos[0]['lockstep_battery_action'] == infos[1]['lockstep_battery_action'] == bat
        assert infos[0]['lockstep_reward'] == infos[1]['lockstep_reward'] == rewards[0][0]
        reference_moved |= infos[0]['lockstep_reference_battery_action'] != bat
    assert reference_moved, 'the frozen reference must choose differently from the plan'
    env.close()


# --- Critic and padding ------------------------------------------------------

def _joint_critic_check(env, obs, s_obs):
    reference, model = env.reference_env, env.model_env
    assert isinstance(s_obs, np.ndarray) and s_obs.dtype == np.float32
    assert s_obs.shape == (2, _JOINT_CRITIC), s_obs.shape
    assert not obs[1][_BAT_NATIVE:].any()
    shared = np.concatenate((obs[0], obs[1][:_BAT_NATIVE], np.array(
        [reference.price_m.get_decision_normalized_peak(),
         reference.bat_env.get_battery_soc()], dtype=np.float32)))
    identities = np.eye(2, dtype=np.float32)
    for row in range(2):
        assert s_obs[row].tobytes() == np.concatenate((shared, identities[row])).tobytes(), row
    return ((reference.price_m.get_decision_normalized_peak(), reference.bat_env.get_battery_soc())
            != (model.price_m.get_decision_normalized_peak(), model.bat_env.get_battery_soc()))


def test_critic_adds_native_battery_reference_peak_soc_and_identity():
    _, frozen, block, _ = _fixture()
    env = _make_joint(_joint_args(block, frozen))
    assert env.model_env is not env.reference_env
    obs, s_obs, _ = _reset(env)
    assert not _joint_critic_check(env, obs, s_obs)
    differs = False
    for step in range(_STEPS):
        _, (obs, s_obs, _, _, _, _) = _joint_step(env, _policy(step), _battery_plan(step))
        differs |= _joint_critic_check(env, obs, s_obs)
    assert differs, 'R state must differ from M state somewhere under a learner policy'
    env.close()


# --- Reward and observations -------------------------------------------------

def test_reward_and_observations_match_two_independent_simulators():
    _, frozen, block, actor = _fixture()
    args = _joint_args(block, frozen)
    env = _make_joint(args)
    _reset(env)
    model, reference = _plain_sim(args), _plain_sim(args)
    rewards_seen, moved = [], False
    for step in range(_STEPS):
        ls, bat = _policy(step), _battery_plan(step)
        bat_obs, (obs, _, rewards, _, infos, _) = _joint_step(env, ls, bat)
        with _quiet():
            native = model.begin_step({'agent_ls': ls})
            obs_m, rew_m, _, _, _ = model.step({'agent_ls': ls, 'agent_bat': bat})
            ref_bat = _act(actor, reference.begin_step({'agent_ls': _NOOP}))
            _, rew_r, _, _, _ = reference.step({'agent_ls': _NOOP, 'agent_bat': ref_bat})

        assert bat_obs.shape == (_OBS_LEN,) and bat_obs.dtype == np.float32
        assert bat_obs[:_BAT_NATIVE].tobytes() == np.asarray(native, dtype=np.float32).tobytes()
        assert not bat_obs[_BAT_NATIVE:].any()
        assert obs[0].tobytes() == np.asarray(obs_m['agent_ls'], dtype=np.float32).tobytes()
        assert obs[1][:_BAT_NATIVE].tobytes() == np.asarray(
            obs_m['agent_bat'], dtype=np.float32).tobytes()
        expected = float(rew_m['agent_ls'] - rew_r['agent_ls'])
        assert rewards == [[expected], [expected]], (step, rewards, expected)
        assert infos[0]['lockstep_reference_battery_action'] == ref_bat
        rewards_seen.append(expected)
        moved |= ref_bat != bat
    assert any(value != 0.0 for value in rewards_seen)
    assert moved
    env.close()


def test_reference_sees_only_the_noop_workload():
    _, frozen, block, _ = _fixture()
    env = _make_joint(_joint_args(block, frozen))
    seen = []
    reference = env.reference_env
    real_begin, real_step = reference.begin_step, reference.step

    def spy_begin(actions):
        seen.append(dict(actions))
        return real_begin(actions)

    def spy_step(actions):
        seen.append({'agent_ls': actions['agent_ls']})
        return real_step(actions)

    reference.begin_step, reference.step = spy_begin, spy_step
    _reset(env)
    for step in range(_STEPS):
        _joint_step(env, _policy(step), _battery_plan(step))
    assert len(seen) == 2 * _STEPS
    assert all(actions == {'agent_ls': _NOOP} for actions in seen), seen[:4]
    env.close()


def test_noop_workload_with_the_frozen_batterys_own_choice_earns_exactly_zero():
    _, frozen, block, actor = _fixture()
    env = _make_joint(_joint_args(block, frozen))
    _reset(env)
    for step in range(_STEPS):
        with _quiet():
            bat_obs = env.begin_step(np.array([[_NOOP]]))
            bat = _act(actor, bat_obs[:_BAT_NATIVE])
            _, _, rewards, dones, infos, _ = env.step(np.array([[_NOOP], [bat]]))
        assert rewards == [[0.0], [0.0]], (step, rewards)
        assert dones == [step == _STEPS - 1] * 2, (step, dones)
        assert infos[0]['lockstep_battery_action'] == bat
        assert infos[0]['lockstep_reference_battery_action'] == bat
        assert infos[0]['lockstep_reward'] == 0.0
    assert infos[0]['_harl_truncated'] is True and infos[0]['_harl_terminated'] is False
    env.close()


# --- Protocol ----------------------------------------------------------------

def test_step_needs_a_matching_begin_step_and_a_refused_call_changes_nothing():
    _, frozen, block, _ = _fixture()
    env = _make_joint(_joint_args(block, frozen))
    _reset(env)
    both = np.array([[_NOOP], [_NOOP]])

    _expect(RuntimeError, 'begin_step must precede step', env.step, both)
    _expect(ValueError, 'begin_step expects 1 actions', env.begin_step, np.array([[0, 1]]))
    with _quiet():
        env.begin_step(np.array([[0]]))
    _expect(RuntimeError, 'begin_step already called', env.begin_step, np.array([[0]]))
    _expect(ValueError, 'workload action differs from begin_step', env.step,
            np.array([[2], [_NOOP]]))
    _expect(ValueError, 'step expects 2 actions', env.step, np.array([[0]]))
    # The refused calls left the interval completable.
    with _quiet():
        result = env.step(np.array([[0], [_NOOP]]))
    assert result[3] == [False, False]
    _expect(RuntimeError, 'begin_step must precede step', env.step, both)

    # A reset clears a pending interval.
    with _quiet():
        env.begin_step(np.array([[0]]))
    _reset(env)
    _expect(RuntimeError, 'begin_step must precede step', env.step, both)
    with _quiet():
        env.begin_step(np.array([[0]]))
    env.close()


def test_reference_sees_the_same_random_state_and_the_process_matches_one_simulator():
    from harl.envs.sustaindc.lockstep import _rng_state

    _, frozen, block, _ = _fixture()
    args = _joint_args(block, frozen)
    env = _make_joint(args)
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

    def joint_step(step):
        with _quiet():
            env.begin_step(np.array([[_policy(step)]]))
            random.random(), np.random.random(), torch.rand(3)
            env.step(np.array([[_policy(step)], [_battery_plan(step)]]))

    _seed_all(11)
    _reset(env)
    leftover = drive(joint_step)
    assert len(states['model']) == len(states['reference']) == 8
    assert states['model'] == states['reference']

    plain = _plain_sim(args)
    _seed_all(11)
    with _quiet():
        plain.reset(seed=_SEED, options=_OPTIONS)

    def plain_step(step):
        with _quiet():
            plain.begin_step({'agent_ls': _policy(step)})
            random.random(), np.random.random(), torch.rand(3)
            plain.step({'agent_ls': _policy(step), 'agent_bat': _battery_plan(step)})

    assert drive(plain_step) == leftover
    env.close()


# --- Worker processes --------------------------------------------------------

def test_two_worker_processes_step_the_joint_env():
    from harl.utils.envs_tools import get_num_agents, make_eval_env, make_train_env

    _, frozen, block, _ = _fixture()
    for factory in (make_train_env, make_eval_env):
        with _quiet():
            vec = factory('sustaindc', 3, 2, _joint_args(block, frozen))
        try:
            assert get_num_agents('sustaindc', {}, vec) == 2 and vec.n_agents == 2
            obs, s_obs, avail = vec.reset()
            assert obs.shape == (2, 2, _OBS_LEN) and s_obs.shape == (2, 2, _JOINT_CRITIC)
            assert avail.shape == (2, 2, 3)
            bat_obs = vec.begin_step(np.full((2, 1, 1), _NOOP))
            assert bat_obs.shape == (2, _OBS_LEN) and bat_obs.dtype == np.float32
            obs, s_obs, rewards, dones, infos, avail = vec.step(np.full((2, 2, 1), _NOOP))
            assert obs.shape == (2, 2, _OBS_LEN) and s_obs.shape == (2, 2, _JOINT_CRITIC)
            assert rewards.shape == (2, 2, 1) and (rewards[:, 0] == rewards[:, 1]).all()
            assert dones.shape == (2, 2) and not dones.any()
            assert all(len(info) == 2 for info in infos)
        finally:
            vec.close()


def test_in_process_vec_env_seeds_the_joint_env_like_the_workload_env():
    from harl.envs.sustaindc.lockstep import LockstepJointEnv
    from harl.utils.envs_tools import make_eval_env, make_train_env

    _, frozen, block, _ = _fixture()
    with _quiet():
        train = make_train_env('sustaindc', 3, 1, _joint_args(block, frozen))
        evaluation = make_eval_env('sustaindc', 3, 1, _joint_args(block, frozen))
    try:
        assert isinstance(train.envs[0], LockstepJointEnv) and train.envs[0]._seed == 3
        assert isinstance(evaluation.envs[0], LockstepJointEnv)
        assert evaluation.envs[0]._seed == 150000
        assert train.n_agents == 2
    finally:
        train.close()
        evaluation.close()


# --- Refusals ----------------------------------------------------------------

def test_joint_env_applies_the_same_frozen_battery_checks():
    directory, frozen, block, _ = _fixture()
    mismatched = _joint_args(block, frozen)
    mismatched['battery'] = dict(mismatched['battery'], initial_soc=0.4)
    _expect(ValueError, 'differ from the frozen battery configuration: battery', _make_joint,
            mismatched)
    _expect(ValueError, 'config_sha256 mismatch', _make_joint,
            _joint_args(dict(block, config_sha256='0' * 64), frozen))
    edited = _rewrite_config(directory, block, 'joint-agents',
                             lambda c: c['env_args'].update(agents=['agent_ls', 'agent_bat']))
    _expect(ValueError, "frozen agents must be ['agent_bat']", _make_joint,
            _joint_args(edited, frozen))


# --- Fixed-month validator ---------------------------------------------------

class _SlicedBattery:
    """The frozen battery actor behind the padded 43-wide observation."""

    def __init__(self, actor):
        self.actor = actor

    def act(self, obs, state, mask, avail, deterministic=False):
        return self.actor.act(np.asarray(obs)[..., :_BAT_NATIVE], state, mask, avail,
                              deterministic=deterministic)


def test_validator_scores_a_noop_workload_and_the_frozen_battery_as_the_battery_alone():
    _fixture()                   # fill the shared cache before the calendar fixture adds to it
    directory, frozen, block, actor = _calendar_fixture()
    joint_dir, alone_dir = Path(directory) / 'v-joint', Path(directory) / 'v-joint-alone'
    noop = _ScriptedWorkload(lambda step: _NOOP)
    joint = _validate(_joint_args(block, frozen), [noop, _SlicedBattery(actor)], joint_dir)
    alone = _validate(frozen, [actor], alone_dir)

    assert noop.step == 28 * 96
    assert _selection(joint) == _selection(alone)
    rows, alone_rows = _trace(joint_dir), _trace(alone_dir)
    assert len(rows) == len(alone_rows) == 28 * 96
    assert [row['action/ls'] for row in rows] == [str(_NOOP)] * len(rows)
    assert [row['action/bat'] for row in rows] == [row['action/bat'] for row in alone_rows]
    assert len({row['action/bat'] for row in rows}) > 1, 'the stand-in actor must move the battery'


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
