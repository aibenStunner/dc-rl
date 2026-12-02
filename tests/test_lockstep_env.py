"""Lockstep workload environment ``harl.envs.sustaindc.lockstep``.

The workload agent trains beside a frozen battery actor. Each step runs two
simulators from the same configuration and start:

- M, where the workload agent's action is applied;
- R, the reference, where the workload always takes the noop.

The frozen actor dispatches the battery in both, from each simulator's own
current-timing battery observation. The reward is M's workload_lockstep reward
minus R's, so the noop earns exactly zero. The critic sees M's workload
observation plus R's normalized running peak and state of charge.

These tests pin:

- that the noop earns zero at every step;
- that R only ever sees the noop, and the reward equals an independent
  two-simulator reconstruction;
- that R reproduces the frozen battery-only run, bill and actions;
- the critic contents, seeding, runner interface and refusals.
"""
import contextlib
import copy
import hashlib
import io
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml

from tests._harness import run_module_tests
from sustaindc_env import EnvConfig, SustainDC

_ROOT = Path(__file__).resolve().parent.parent
_SEED = 102
_FEBRUARY_FIRST_DAY = 31
_OPTIONS = {'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0}
_STEPS = 192                     # two days of 15-minute intervals
_NOOP = 1
_OBS_LEN = 43
_CRITIC_LEN = 46
_WORKLOAD = {'mode': 'peak_limit', 'rule': 'agent', 'peak_floor_kw': 5500.0,
             'observe_peak_context': True}


def _load_yaml(name):
    with open(_ROOT / name) as handle:
        return yaml.safe_load(handle)


def _frozen_args(**overrides):
    args = _load_yaml('harl/configs/envs_cfgs/sustaindc_battery_only_week.yaml')
    args.update(episode_start_policy='valid_midnight', days_per_episode=2)
    args.update(overrides)
    return args


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _write_frozen(directory, frozen):
    """Save a stand-in frozen battery actor and its config; return the lockstep block."""
    from harl.algorithms.actors import ALGO_REGISTRY
    from harl.envs.sustaindc.harlsustaindc_env import HARLSustainDCEnv

    algo_args = _load_yaml('harl/configs/algos_cfgs/happo_battery_only.yaml')
    with _quiet():
        spaces_env = HARLSustainDCEnv(copy.deepcopy(frozen))
    obs_space, act_space = spaces_env.observation_space[0], spaces_env.action_space[0]
    spaces_env.close()
    torch.manual_seed(0)
    actor = ALGO_REGISTRY['happo']({**algo_args['model'], **algo_args['algo']},
                                   obs_space, act_space, device=torch.device('cpu'))
    directory = Path(directory)
    checkpoint = directory / 'actor_agent0.pt'
    torch.save(actor.actor.state_dict(), checkpoint)
    config = directory / 'config.json'
    config.write_text(json.dumps({'main_args': {'algo': 'happo'}, 'algo_args': algo_args,
                                  'env_args': frozen}))
    block = {'config_path': str(config), 'config_sha256': _sha(config),
             'checkpoint_path': str(checkpoint), 'checkpoint_sha256': _sha(checkpoint)}
    return block, actor


def _rewrite_config(directory, block, name, edit):
    """Copy the frozen config with ``edit`` applied; return a block naming the copy."""
    config = json.loads(Path(block['config_path']).read_text())
    edit(config)
    path = Path(directory) / name
    path.mkdir(exist_ok=True)
    path = path / 'config.json'
    path.write_text(json.dumps(config))
    return dict(block, config_path=str(path), config_sha256=_sha(path))


def _m_args(block, frozen):
    args = copy.deepcopy(frozen)
    args.update(agents=['agent_ls', 'agent_bat'], reward={'mode': 'workload_lockstep'},
                workload=copy.deepcopy(_WORKLOAD), lockstep=copy.deepcopy(block))
    return args


def _plain(m_args):
    return {key: value for key, value in copy.deepcopy(m_args).items() if key != 'lockstep'}


def _make(m_args):
    from harl.envs.sustaindc.lockstep import LockstepWorkloadEnv
    with _quiet():
        return LockstepWorkloadEnv(copy.deepcopy(m_args))


def _act(actor, bat_obs):
    with torch.no_grad():
        action, _ = actor.act(np.asarray(bat_obs, dtype=np.float32)[None],
                              np.zeros((1, 1, 64), dtype=np.float32),
                              np.ones((1, 1), dtype=np.float32),
                              np.ones((1, 3), dtype=np.float32), deterministic=True)
    return int(np.asarray(action).reshape(-1)[0])


def _policy(step):
    # Each day: defer from 00:00 to 10:00, drain from 10:00 to 18:00, else noop.
    # The actuator defers only what the import cap requires, and in this scenario
    # the planned import exceeds the cap mainly in the early hours.
    interval = step % 96
    if interval < 40:
        return 0
    return 2 if interval < 72 else _NOOP


def _step(env, action):
    with _quiet():
        return env.step(np.array([[action]]))


def _run(env, policy, steps=_STEPS):
    with _quiet():
        first = env.reset(seed=_SEED, options=_OPTIONS)
    return first, [_step(env, policy(step)) for step in range(steps)]


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


_CACHE = {}


def _fixture():
    """One stand-in frozen actor per module run: (directory, frozen, block, actor)."""
    if not _CACHE:
        directory = tempfile.mkdtemp(prefix='lockstep_test_')
        frozen = _frozen_args()
        block, actor = _write_frozen(directory, frozen)
        _CACHE['value'] = (directory, frozen, block, actor)
    return _CACHE['value']


# --- Reward ------------------------------------------------------------------

def test_noop_earns_exactly_zero_every_step_and_truncates_only_at_the_end():
    _, frozen, block, _ = _fixture()
    env = _make(_m_args(block, frozen))
    _, rows = _run(env, lambda step: _NOOP)
    for step, (_, _, rewards, dones, infos, _) in enumerate(rows):
        assert rewards == [[0.0]], (step, rewards)
        assert dones == [step == _STEPS - 1], (step, dones)
        assert infos[0]['lockstep_reward'] == 0.0
    assert infos[0]['_harl_truncated'] is True
    assert infos[0]['_harl_terminated'] is False
    env.close()


def test_reference_sees_only_the_noop_and_reward_matches_two_simulators():
    _, frozen, block, actor = _fixture()
    m_args = _m_args(block, frozen)
    env = _make(m_args)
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
    _, rows = _run(env, _policy)
    assert len(seen) == 2 * _STEPS
    assert all(actions == {'agent_ls': _NOOP} for actions in seen), seen[:4]

    # Independent reconstruction: two plain simulators driven by the same actor.
    sims = []
    for _ in range(2):
        with _quiet():
            sim = SustainDC(EnvConfig(_plain(m_args)))
            sim.reset(seed=_SEED, options=_OPTIONS)
        sims.append(sim)
    expected, actions = [], []
    for step in range(_STEPS):
        step_rewards, step_actions = [], []
        for sim, ls_action in zip(sims, (_policy(step), _NOOP)):
            with _quiet():
                bat_action = _act(actor, sim.begin_step({'agent_ls': ls_action}))
                _, rew, _, _, _ = sim.step({'agent_ls': ls_action, 'agent_bat': bat_action})
            step_rewards.append(rew['agent_ls'])
            step_actions.append(bat_action)
        expected.append(step_rewards[0] - step_rewards[1])
        actions.append(tuple(step_actions))
    got = [row[2][0][0] for row in rows]
    assert got == expected
    assert [(row[4][0]['lockstep_battery_action'],
             row[4][0]['lockstep_reference_battery_action']) for row in rows] == actions
    assert any(value != 0.0 for value in got)
    env.close()


def test_reference_reproduces_the_frozen_battery_alone():
    _, frozen, block, actor = _fixture()
    from harl.envs.sustaindc.harlsustaindc_env import HARLSustainDCEnv

    env = _make(_m_args(block, frozen))
    _, rows = _run(env, _policy)
    with _quiet():
        alone = HARLSustainDCEnv(copy.deepcopy(frozen))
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


# --- Critic ------------------------------------------------------------------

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
    env = _make(_m_args(block, frozen))
    assert env.model_env is not env.reference_env
    with _quiet():
        obs, s_obs, _ = env.reset(seed=_SEED, options=_OPTIONS)
    assert not _critic_check(env, obs, s_obs)
    differs = False
    for step in range(_STEPS):
        obs, s_obs, _, _, _, _ = _step(env, _policy(step))
        differs |= _critic_check(env, obs, s_obs)
    assert differs, 'R state must differ from M state somewhere under a non-noop policy'
    env.close()


# --- Seeding -----------------------------------------------------------------

def _seed_all(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def test_unseeded_resets_start_both_simulators_together_and_match_a_plain_env():
    _, frozen, block, _ = _fixture()
    m_args = _m_args(block, frozen)
    env = _make(m_args)
    env.seed(0)
    _seed_all(7)
    observations, days = [], []
    for _ in range(3):
        with _quiet():
            obs, _, _ = env.reset()
        observations.append(obs[0].copy())
        model, reference = env.model_env, env.reference_env
        key_m = (model.t_m.day, model.t_m.hour, model.t_m.total_timesteps)
        key_r = (reference.t_m.day, reference.t_m.hour, reference.t_m.total_timesteps)
        assert key_m == key_r, (key_m, key_r)
        days.append(key_m[0])
    leftover = (random.random(), float(np.random.random()), float(torch.rand(1)))
    assert len(set(days)) > 1, days

    # The same resets on one plain simulator, seeds 1, 2, 3, as the HARL wrapper does.
    with _quiet():
        sim = SustainDC(EnvConfig(_plain(m_args)))
    _seed_all(7)
    for seed, expected in zip((1, 2, 3), observations):
        np.random.seed(seed)
        with _quiet():
            obs = sim.reset()
        assert obs['agent_ls'].tobytes() == expected.tobytes(), seed
    assert (random.random(), float(np.random.random()), float(torch.rand(1))) == leftover
    env.close()


# --- Runner interface --------------------------------------------------------

def test_runner_interface_has_one_workload_agent():
    from harl.envs.sustaindc.sequential import sequential_battery_index

    _, frozen, block, _ = _fixture()
    m_args = _m_args(block, frozen)
    env = _make(m_args)
    assert env.n_agents == 1 and env.discrete is True
    assert env.observation_space[0].shape == (_OBS_LEN,)
    assert env.share_observation_space[0].shape == (_CRITIC_LEN,)
    assert env.action_space[0].n == 3
    with _quiet():
        obs, s_obs, avail = env.reset(seed=_SEED, options=_OPTIONS)
    assert len(obs) == 1 and obs[0].shape == (_OBS_LEN,) and obs[0].dtype == np.float32
    assert s_obs.shape == (1, _CRITIC_LEN)
    assert avail == [[1, 1, 1]] and env.get_avail_actions() == [[1, 1, 1]]
    obs, s_obs, rewards, dones, infos, avail = _step(env, _NOOP)
    assert len(obs) == 1 and s_obs.shape == (1, _CRITIC_LEN)
    assert rewards == [[0.0]] and dones == [False] and len(infos) == 1
    assert avail == [[1, 1, 1]]
    assert env.env_args['lockstep'] == block
    assert sequential_battery_index(m_args) is None
    env.close()


# --- Refusals ----------------------------------------------------------------

def test_refuses_mismatched_or_unverifiable_frozen_battery():
    directory, frozen, block, _ = _fixture()
    from harl.envs.sustaindc.lockstep import LockstepWorkloadEnv

    def make(args):
        with _quiet():
            LockstepWorkloadEnv(args)

    mismatched = _m_args(block, frozen)
    mismatched['battery'] = dict(mismatched['battery'], initial_soc=0.4)
    _expect(ValueError, 'differ from the frozen battery configuration: battery', make,
            mismatched)
    missing = _m_args(block, frozen)
    del missing['lockstep']
    _expect(ValueError, 'lockstep block is required', make, missing)
    for key in ('config_sha256', 'checkpoint_sha256'):
        _expect(ValueError, f'{key} mismatch', make, _m_args(dict(block, **{key: '0' * 64}), frozen))
    edits = {
        'agents': (lambda c: c['env_args'].update(agents=['agent_ls', 'agent_bat']),
                   "frozen agents must be ['agent_bat']"),
        'algo': (lambda c: c['main_args'].update(algo='mappo'), "frozen algo must be 'happo'"),
        'share': (lambda c: c['algo_args']['algo'].update(share_param=True),
                  'frozen actor must not share parameters'),
    }
    for name, (edit, message) in edits.items():
        _expect(ValueError, message, make,
                _m_args(_rewrite_config(directory, block, name, edit), frozen))


# --- Runner factories --------------------------------------------------------

def test_factories_build_the_lockstep_env_only_when_the_block_is_present():
    from harl.envs.sustaindc.harlsustaindc_env import HARLSustainDCEnv
    from harl.envs.sustaindc.lockstep import LockstepWorkloadEnv
    from harl.utils.envs_tools import make_eval_env, make_render_env, make_train_env

    _, frozen, block, _ = _fixture()
    with _quiet():
        train = make_train_env('sustaindc', 3, 1, _m_args(block, frozen))
        evaluation = make_eval_env('sustaindc', 3, 1, _m_args(block, frozen))
        plain = make_train_env('sustaindc', 3, 1, copy.deepcopy(frozen))
    try:
        # The runners' seed offsets carry over: seed + rank*1000 and seed*50000.
        assert isinstance(train.envs[0], LockstepWorkloadEnv) and train.envs[0]._seed == 3
        assert isinstance(evaluation.envs[0], LockstepWorkloadEnv)
        assert evaluation.envs[0]._seed == 150000
        assert train.n_agents == 1
        # Switch off: without a lockstep block the factory is unchanged.
        assert type(plain.envs[0]) is HARLSustainDCEnv
    finally:
        for vec in (train, evaluation, plain):
            vec.close()
    _expect(NotImplementedError, 'lockstep', make_render_env, 'sustaindc', 3,
            _m_args(block, frozen))


def test_two_worker_processes_step_the_lockstep_env():
    from harl.utils.envs_tools import make_train_env

    _, frozen, block, _ = _fixture()
    with _quiet():
        vec = make_train_env('sustaindc', 3, 2, _m_args(block, frozen))
    try:
        obs, s_obs, avail = vec.reset()
        assert obs.shape == (2, 1, _OBS_LEN) and s_obs.shape == (2, 1, _CRITIC_LEN)
        assert avail.shape == (2, 1, 3)
        noop = np.full((2, 1, 1), _NOOP)
        obs, s_obs, rewards, dones, infos, avail = vec.step(noop)
        assert obs.shape == (2, 1, _OBS_LEN) and s_obs.shape == (2, 1, _CRITIC_LEN)
        assert rewards.shape == (2, 1, 1) and np.all(rewards == 0.0)
        assert dones.shape == (2, 1) and not dones.any()
        assert all(info[0]['lockstep_reward'] == 0.0 for info in infos)
    finally:
        vec.close()


# --- Fixed-month validator ---------------------------------------------------
# Selection runs whole calendar months, as the frozen A8 run was trained, so
# these fixtures keep the week configuration's calendar-month episodes.

_SELECTION_KEYS = (
    'episode/tariff/cost/total_c', 'grid_peak_kw', 'restoration_adjusted_bill_c',
    'episode/terminal/soc_restore_grid_kwh', 'episode/terminal/soc_restore_cost_c',
    'episode/service/queue_overflow_forced_steps', 'episode/service/overdue_steps',
    'episode/thermal/clamp_steps', 'episode/thermal/capacity_exceeded_steps',
)


class _ScriptedWorkload:
    """A workload actor stand-in that plays ``policy(step)`` deterministically."""

    def __init__(self, policy):
        self.policy, self.step = policy, 0

    def act(self, obs, state, mask, avail, deterministic=False):
        assert deterministic
        action = self.policy(self.step)
        self.step += 1
        return torch.tensor([[action]]), torch.as_tensor(state)


def _calendar_fixture():
    """A frozen stand-in trained-config on calendar-month episodes."""
    if 'calendar' not in _CACHE:
        directory = tempfile.mkdtemp(prefix='lockstep_calendar_')
        frozen = _load_yaml('harl/configs/envs_cfgs/sustaindc_battery_only_week.yaml')
        assert frozen['episode_start_policy'] == 'calendar_month'
        block, actor = _write_frozen(directory, frozen)
        _CACHE['calendar'] = (directory, frozen, block, actor)
    return _CACHE['calendar']


def _validate(env_args, actors, output_dir):
    from harl.envs.sustaindc.fixed_month_validation import ValidationCase, validate_fixed_months
    with _quiet():
        return validate_fixed_months(
            env_args=copy.deepcopy(env_args), actors=actors, recurrent_n=1, rnn_hidden_size=64,
            seed=_SEED, event=1, output_dir=Path(output_dir),
            cases=(ValidationCase('february', _FEBRUARY_FIRST_DAY),))


def _trace(output_dir):
    import csv
    with open(Path(output_dir) / 'event-1-february.csv') as handle:
        return list(csv.DictReader(handle))


def _selection(result):
    return {key: result.aggregate[key] for key in _SELECTION_KEYS}


def test_validator_scores_a_noop_workload_as_the_frozen_battery_alone():
    directory, frozen, block, actor = _calendar_fixture()
    lockstep_dir, alone_dir = Path(directory) / 'v-lockstep', Path(directory) / 'v-alone'
    noop = _ScriptedWorkload(lambda step: _NOOP)
    lockstep = _validate(_m_args(block, frozen), [noop], lockstep_dir)
    alone = _validate(frozen, [actor], alone_dir)

    assert noop.step == 28 * 96
    assert _selection(lockstep) == _selection(alone)
    rows, alone_rows = _trace(lockstep_dir), _trace(alone_dir)
    assert len(rows) == len(alone_rows) == 28 * 96
    assert [row['action/ls'] for row in rows] == [str(_NOOP)] * len(rows)
    assert [row['action/bat'] for row in rows] == [row['action/bat'] for row in alone_rows]
    assert len({row['action/bat'] for row in rows}) > 1, 'the stand-in actor must move the battery'


def _direct_month(m_args, actor, policy):
    """M run directly: plain SustainDC, the frozen battery deciding from current timing."""
    with _quiet():
        env = SustainDC(EnvConfig(_plain(m_args)))
        env.reset(seed=_SEED, options=_OPTIONS)
    trace = []
    for step in range(28 * 96):
        ls_action = policy(step)
        with _quiet():
            bat_action = _act(actor, env.begin_step({'agent_ls': ls_action}))
            _, _, _, trunc, info = env.step({'agent_ls': ls_action, 'agent_bat': bat_action})
        info = info['agent_ls']
        trace.append((ls_action, bat_action, info['bat_grid_import_kwh'],
                      info['total_price_cost_this_step_c']))
    assert trunc['agent_ls'], 'February must end on its last interval'
    return trace, info


def test_validator_scores_a_moving_workload_as_its_own_simulator():
    # The lockstep validator reports M, the training simulator, step for step.
    directory, frozen, block, actor = _calendar_fixture()
    lockstep_dir = Path(directory) / 'v-moving'
    lockstep = _validate(_m_args(block, frozen), [_ScriptedWorkload(_policy)], lockstep_dir)
    direct, last = _direct_month(_m_args(block, frozen), actor, _policy)

    rows = _trace(lockstep_dir)
    assert [(int(row['action/ls']), int(row['action/bat']),
             float(row['battery/bat_grid_import_kwh']),
             float(row['tariff/total_price_cost_this_step_c'])) for row in rows] == direct
    bill = 0.0
    for _, _, _, cost in direct:
        bill += cost
    refill = last['bat_terminal_soc_restore_grid_kwh']
    assert np.isclose(lockstep.aggregate['episode/tariff/cost/total_c'], bill, rtol=1e-12)
    assert lockstep.aggregate['grid_peak_kw'] == max(row[2] * 4.0 for row in direct)
    assert lockstep.aggregate['episode/terminal/soc_restore_grid_kwh'] == refill
    assert lockstep.aggregate['episode/terminal/soc_restore_cost_c'] == (
        0.0 if refill == 0.0 else refill * last['bat_terminal_soc_reference_price_c_per_kwh'])
    assert len({row[0] for row in direct}) == 3
    assert len({row[1] for row in direct}) > 1, 'the stand-in actor must move the battery'


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
