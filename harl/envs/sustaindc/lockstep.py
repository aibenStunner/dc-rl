"""Lockstep environments: an agent trains beside a frozen battery.

Two simulators run from the same configuration and the same start:

- M, the training run, applies the learners' actions;
- R, the reference, always applies one fixed reference action in their place.

A frozen battery actor dispatches the battery in R, each time from R's own
current-timing battery observation. The reward is M's lockstep reward minus
R's, so the reference action with the frozen battery's own choices earns
exactly zero.

``LockstepWorkloadEnv`` trains the workload agent alone against the workload
noop, and cooling is the fixed hold of the configuration. The reward mode is
``workload_lockstep``, so the summed reward is the scaled difference in
refill-adjusted month cost, less the overdue penalty. The frozen actor also
dispatches M's battery, and the critic sees M's workload observation, then R's
normalized running peak and R's state of charge, then a one-agent identity. M's
own peak and charge are already in its observation.

``LockstepJointEnv``, selected by ``lockstep.learn_battery: true``, trains the
workload agent and the battery agent together on that one shared reward. The
battery agent decides after the workload, so the runner calls ``begin_step``
with the workload action first. The critic sees M's workload observation, M's
native battery observation, R's normalized running peak and state of charge,
then a two-agent identity.

``LockstepCoolingEnv``, selected by ``lockstep.learn_cooling: true``, trains the
cooling agent alone against the setpoint hold, beside the in-environment
peak-cap workload rule. The frozen actor also dispatches M's battery. The reward
mode is ``cooling_lockstep``: the workload reward's cost and overdue terms, less
clamp and cooling-capacity penalties. The critic is laid out as the workload
agent's, with M's cooling observation first.

``LockstepTrioEnv``, selected when both switches are true, trains the workload,
cooling and battery agents together on one shared reward. R takes the workload
noop and the setpoint hold, and the frozen actor dispatches R's battery only.
The reward mode is ``trio_lockstep``, with the terms of ``cooling_lockstep``.
The runner calls ``begin_step`` with the workload and cooling actions, then the
battery decides. The critic sees M's workload observation, M's native cooling
and battery observations, R's normalized running peak and state of charge,
then a three-agent identity.

``make_lockstep_env`` builds the right one from ``env_args``.
``env_args['lockstep']`` names the frozen actor's ``config.json`` and
``actor_agent0.pt`` with their SHA-256 digests. Apart from ``agents``,
``reward``, ``workload`` and ``lockstep``, ``env_args`` must equal the frozen
run's ``env_args`` exactly, so the battery runs under the conditions it was
trained in. The one exception is ``lockstep.physics_added``, a list of key paths
from ``PHYSICS_KEYS`` that ``env_args`` sets and the frozen run's configuration
does not have. Each listed path is compared as if the frozen run had set it to
the same value, so the battery then runs under physics its own run did not
model. A path the frozen run already set is refused.
"""
import contextlib
import copy
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from sustaindc_env import EnvConfig, SustainDC

LOCKSTEP_KEYS = ('config_path', 'config_sha256', 'checkpoint_path', 'checkpoint_sha256')
OPTIONAL_LOCKSTEP_KEYS = ('learn_battery', 'learn_cooling', 'physics_added')
# Physics switches lockstep.physics_added may add to the frozen configuration.
PHYSICS_KEYS = ('carbon', 'cooling_plant', 'electrical',
                'pricing.options.optimization_cap_basis', 'weather.clock')
# Keys the training configuration may set differently from the frozen run.
_TRAINING_ONLY_KEYS = ('agents', 'reward', 'workload', 'lockstep')
_BATTERY_AGENTS = ['agent_bat']
_WORKLOAD_NOOP = 1
_COOLING_HOLD = 1


def _rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _set_rng_state(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


def _verified_bytes(block, path_key, sha_key):
    data = Path(block[path_key]).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != block[sha_key]:
        raise ValueError(f'lockstep.{sha_key} mismatch: {block[path_key]} has {digest}')
    return data


def load_frozen_battery(block):
    """Return ``(config, actor)`` for the frozen battery named by a lockstep block.

    Both files are read once and checked against their digests before use. The
    actor is built on the CPU, loaded with ``weights_only=True`` and left in eval
    mode.
    """
    from harl.algorithms.actors import ALGO_REGISTRY
    from harl.envs.sustaindc.harlsustaindc_env import HARLSustainDCEnv

    if not isinstance(block, dict):
        raise ValueError('a lockstep block is required in env_args')
    for key in LOCKSTEP_KEYS:
        if key not in block:
            raise ValueError(f'lockstep.{key} is required')
    unknown = set(block) - set(LOCKSTEP_KEYS) - set(OPTIONAL_LOCKSTEP_KEYS)
    if unknown:
        raise ValueError(f'lockstep.{min(unknown)} is unknown')
    config = json.loads(_verified_bytes(block, 'config_path', 'config_sha256'))
    state_bytes = _verified_bytes(block, 'checkpoint_path', 'checkpoint_sha256')

    algorithm = config['main_args'].get('algo')
    if algorithm != 'happo':
        raise ValueError(f"frozen algo must be 'happo', not {algorithm!r}")
    algo_args = config['algo_args']
    if algo_args['algo'].get('share_param'):
        raise ValueError('frozen actor must not share parameters')
    agents = list(config['env_args'].get('agents', []))
    if agents != _BATTERY_AGENTS:
        raise ValueError(f"frozen agents must be ['agent_bat'], not {agents}")

    with contextlib.redirect_stdout(io.StringIO()):
        spaces_env = HARLSustainDCEnv(copy.deepcopy(config['env_args']))
    try:
        actor = ALGO_REGISTRY['happo']({**algo_args['model'], **algo_args['algo']},
                                       spaces_env.observation_space[0],
                                       spaces_env.action_space[0],
                                       device=torch.device('cpu'))
    finally:
        spaces_env.close()
    state = torch.load(io.BytesIO(state_bytes), map_location='cpu', weights_only=True)
    actor.actor.load_state_dict(state, strict=True)
    actor.actor.eval()
    return config, actor


def _check_matches_frozen(env_args, frozen_env_args):
    ours = {k: v for k, v in env_args.items() if k not in _TRAINING_ONLY_KEYS}
    theirs = {k: v for k, v in frozen_env_args.items() if k not in _TRAINING_ONLY_KEYS}
    for key in sorted(set(ours) | set(theirs)):
        if key not in ours or key not in theirs or ours[key] != theirs[key]:
            raise ValueError(f'env_args differ from the frozen battery configuration: {key}')


def learns_battery(block):
    """Whether a lockstep block asks for the joint environment (default: it does not)."""
    if not isinstance(block, dict) or 'learn_battery' not in block:
        return False
    value = block['learn_battery']
    if not isinstance(value, bool):
        raise ValueError('lockstep.learn_battery must be true or false')
    return value


def learns_cooling(block):
    """Whether a lockstep block asks for the cooling environment (default: it does not)."""
    if not isinstance(block, dict) or 'learn_cooling' not in block:
        return False
    value = block['learn_cooling']
    if not isinstance(value, bool):
        raise ValueError('lockstep.learn_cooling must be true or false')
    return value


def _lookup(mapping, path):
    """``(found, value)`` for a dotted key path through nested dicts."""
    node = mapping
    for part in path.split('.'):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _listed_physics(block, env_args):
    """The key paths ``lockstep.physics_added`` lists, each checked against ``env_args``."""
    if not isinstance(block, dict) or 'physics_added' not in block:
        return ()
    listed = block['physics_added']
    if not isinstance(listed, list) or not all(isinstance(path, str) for path in listed):
        raise ValueError('lockstep.physics_added must be a list of key paths')
    seen = set()
    for path in listed:
        if path not in PHYSICS_KEYS:
            raise ValueError(f'lockstep.physics_added: {path!r} is not a physics key')
        if path in seen:
            raise ValueError(f'lockstep.physics_added lists {path!r} twice')
        seen.add(path)
        if not _lookup(env_args, path)[0]:
            raise ValueError(f'lockstep.physics_added: {path!r} is not in env_args')
    return tuple(listed)


def _with_added_physics(frozen_env_args, env_args, paths):
    """A copy of the frozen ``env_args`` with each listed path set as ``env_args`` sets it."""
    frozen = copy.deepcopy(frozen_env_args)
    for path in paths:
        if _lookup(frozen, path)[0]:
            raise ValueError(
                f'lockstep.physics_added: {path!r} is already in the frozen configuration')
        node = frozen
        parts = path.split('.')
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = copy.deepcopy(_lookup(env_args, path)[1])
    return frozen


class LockstepWorkloadEnv:
    """One workload agent, a frozen battery, and a noop-workload reference run."""

    _LEARNS_BATTERY = False
    _LEARNS_COOLING = False
    _SIM_AGENTS = ['agent_ls', 'agent_bat']
    _REWARD_MODE = 'workload_lockstep'
    _LEARNER = 'agent_ls'
    _REFERENCE_ACTION = _WORKLOAD_NOOP
    _REFERENCE_NAME = 'noop'

    def __init__(self, env_args):
        self.env_args = env_args
        block = env_args.get('lockstep')
        if block is None:
            raise ValueError('a lockstep block is required in env_args')
        if learns_battery(block) != self._LEARNS_BATTERY:
            raise ValueError(f'lockstep.learn_battery is {learns_battery(block)}: '
                             'build the environment with make_lockstep_env')
        if learns_cooling(block) != self._LEARNS_COOLING:
            raise ValueError(f'lockstep.learn_cooling is {learns_cooling(block)}: '
                             'build the environment with make_lockstep_env')
        physics = _listed_physics(block, env_args)
        self.frozen_config, self._actor = load_frozen_battery(block)
        _check_matches_frozen(
            env_args, _with_added_physics(self.frozen_config['env_args'], env_args, physics))
        model_args = self.frozen_config['algo_args']['model']
        self._rnn_shape = (1, model_args['recurrent_n'], model_args['hidden_sizes'][-1])

        sim_args = {k: v for k, v in env_args.items() if k != 'lockstep'}
        config = EnvConfig(copy.deepcopy(sim_args))
        if list(config['agents']) != self._SIM_AGENTS:
            raise ValueError(f'lockstep agents must be {self._SIM_AGENTS}')
        if config['reward']['mode'] != self._REWARD_MODE:
            raise ValueError(f'lockstep requires reward.mode {self._REWARD_MODE!r}')
        with contextlib.redirect_stdout(io.StringIO()):
            self.model_env = SustainDC(EnvConfig(copy.deepcopy(sim_args)))
            self.reference_env = SustainDC(EnvConfig(copy.deepcopy(sim_args)))

        self.n_agents = 1
        self.discrete = True
        self.agents = [self._LEARNER]
        learner_space = self.model_env.observation_space[0]
        self.observation_space = [learner_space]
        self.action_space = [self.model_env.action_space[0]]
        self.share_observation_space = [spaces.Box(
            low=-np.inf, high=np.inf, shape=(learner_space.shape[0] + 3,), dtype=np.float32)]
        self._seed = 0
        self._rnn = {}

    # --- Frozen battery ---------------------------------------------------

    def _battery_action(self, which, bat_obs):
        # The battery is the simulators' last agent.
        with torch.no_grad():
            action, rnn = self._actor.act(
                np.asarray(bat_obs, dtype=np.float32)[None],
                self._rnn[which],
                np.ones((1, 1), dtype=np.float32),
                np.ones((1, self.model_env.action_space[-1].n), dtype=np.float32),
                deterministic=True,
            )
        self._rnn[which] = np.asarray(rnn, dtype=np.float32)
        return int(np.asarray(action).reshape(-1)[0])

    def _advance(self, which, env, action):
        bat_obs = env.begin_step({self._LEARNER: action})
        bat_action = self._battery_action(which, bat_obs)
        obs, rew, term, trunc, info = env.step({self._LEARNER: action, 'agent_bat': bat_action})
        return obs, rew, term, trunc, info, bat_action

    # --- Interface --------------------------------------------------------

    def _critic(self, learner_obs):
        reference = self.reference_env
        extra = np.array([reference.price_m.get_decision_normalized_peak(),
                          reference.bat_env.get_battery_soc(), 1.0], dtype=np.float32)
        return np.concatenate((np.asarray(learner_obs, dtype=np.float32), extra))[None]

    @staticmethod
    def _reset_one(env, seed, options):
        # Same branches as the PettingZoo wrapper the battery was trained under.
        if not options:
            np.random.seed(seed)
            return env.reset()
        return env.reset(seed=seed, options=options)

    def _start(self, seed, options):
        """Start both simulators together and return M's observation dict."""
        if seed is None:
            self._seed += 1
            seed = self._seed
        else:
            self._seed = seed
        # R starts from the random state M started from, so both draw the same
        # start; the process continues from M's state, as with one simulator.
        before = _rng_state()
        obs = self._reset_one(self.model_env, seed, options)
        after = _rng_state()
        _set_rng_state(before)
        self._reset_one(self.reference_env, seed, options)
        _set_rng_state(after)
        clocks = [(env.t_m.day, env.t_m.hour, env.t_m.total_timesteps)
                  for env in (self.model_env, self.reference_env)]
        if clocks[0] != clocks[1]:
            raise RuntimeError(f'lockstep simulators started apart: {clocks}')
        self._rnn = {which: np.zeros(self._rnn_shape, dtype=np.float32)
                     for which in ('model', 'reference')}
        return obs

    def _checked_ends(self, info_r, term_m, trunc_m, term_r, trunc_r):
        """``(terminated, truncated)`` once R is known to be overdue-free and in step with M."""
        learner = self._LEARNER
        if info_r[learner]['lockstep_overdue_tasks'] != 0:
            raise RuntimeError(f'the {self._REFERENCE_NAME} reference run left tasks overdue')
        terminated, truncated = bool(term_m[learner]), bool(trunc_m[learner])
        if (terminated, truncated) != (bool(term_r[learner]), bool(trunc_r[learner])):
            raise RuntimeError('lockstep simulators ended apart')
        return terminated, truncated

    def _step_info(self, info_m, info_r, rew_m, rew_r, bat_m, bat_r, terminated, truncated):
        """``(reward, info)``: the lockstep reward and M's info with the lockstep extras."""
        learner = self._LEARNER
        reference_info = info_r[learner]
        reward = float(rew_m[learner] - rew_r[learner])
        info = dict(info_m[learner])
        info.update({
            'lockstep_reward': reward,
            'lockstep_battery_action': bat_m,
            'lockstep_reference_battery_action': bat_r,
            'lockstep_reference_bill_c': reference_info['total_price_cost_this_step_c'],
            'lockstep_reference_cost_c': reference_info['lockstep_cost_c'],
            'lockstep_reference_reward': float(rew_r[learner]),
            '_harl_terminated': terminated,
            '_harl_truncated': truncated,
        })
        return reward, info

    def reset(self, seed=None, options=None):
        obs = self._start(seed, options)
        learner_obs = np.asarray(obs[self._LEARNER], dtype=np.float32)
        return [learner_obs], self._critic(learner_obs), self.get_avail_actions()

    def step(self, actions):
        action = int(np.asarray(actions).reshape(-1)[0])
        before = _rng_state()
        obs, rew_m, term_m, trunc_m, info_m, bat_m = self._advance(
            'model', self.model_env, action)
        after = _rng_state()
        _set_rng_state(before)
        _, rew_r, term_r, trunc_r, info_r, bat_r = self._advance(
            'reference', self.reference_env, self._REFERENCE_ACTION)
        _set_rng_state(after)

        terminated, truncated = self._checked_ends(info_r, term_m, trunc_m, term_r, trunc_r)
        reward, info = self._step_info(info_m, info_r, rew_m, rew_r, bat_m, bat_r,
                                       terminated, truncated)
        learner_obs = np.asarray(obs[self._LEARNER], dtype=np.float32)
        return ([learner_obs], self._critic(learner_obs), [[reward]], [terminated or truncated],
                [info], self.get_avail_actions())

    def seed(self, seed):
        self._seed = seed

    def get_avail_actions(self):
        return [[1] * self.action_space[0].n]

    def close(self):
        # The simulators hold no files or processes, and SustainDC.close refers to
        # an attribute it never sets, so there is nothing to release here.
        pass


class LockstepJointEnv(LockstepWorkloadEnv):
    """Workload and battery agents learn together on the one lockstep reward.

    The battery agent decides after the workload, so the runner first calls
    ``begin_step`` with the workload action and gets the battery's observation,
    then ``step`` with both actions; ``step`` must repeat the workload action.
    Both agents' observations are padded with zeros to the workload's width, as
    HARL pads agents with different native spaces. One environment serves one
    interval at a time, so each worker process holds its own.
    """

    _LEARNS_BATTERY = True
    # The agents that decide before the battery, workload first: name, R's action, label.
    _EARLY = (('agent_ls', _WORKLOAD_NOOP, 'workload'),)

    def __init__(self, env_args):
        super().__init__(env_args)
        n_agents = len(self._EARLY) + 1
        native = self.model_env.observation_space[:n_agents]
        self._obs_len = native[0].shape[0]
        # Native widths of every agent after the workload, the battery last.
        self._natives = [space.shape[0] for space in native[1:]]
        labels = [label for _, _, label in self._EARLY[1:]] + ['battery']
        for label, width in zip(labels, self._natives):
            if width > self._obs_len:
                raise ValueError(f'the {label} observation is wider than the workload observation')
        self.n_agents = n_agents
        self.agents = [name for name, _, _ in self._EARLY] + ['agent_bat']
        self.observation_space = [native[0]] + [spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._obs_len,), dtype=np.float32)
            for _ in self._natives]
        self.action_space = list(self.model_env.action_space[:n_agents])
        critic_len = self._obs_len + sum(self._natives) + 2 + self.n_agents
        self.share_observation_space = [spaces.Box(
            low=-np.inf, high=np.inf, shape=(critic_len,), dtype=np.float32)
            for _ in range(self.n_agents)]
        self._pending = None

    # --- Observations -----------------------------------------------------

    def _pad(self, native):
        native = np.asarray(native, dtype=np.float32).reshape(-1)
        padded = np.zeros(self._obs_len, dtype=np.float32)
        padded[:native.size] = native
        return padded

    def _joint_observations(self, obs):
        return [np.asarray(obs['agent_ls'], dtype=np.float32)] + [
            self._pad(obs[name]) for name in self.agents[1:]]

    def _joint_critic(self, obs):
        reference = self.reference_env
        natives = [padded[:width] for padded, width in zip(obs[1:], self._natives)]
        shared = np.concatenate((
            obs[0], *natives,
            np.array([reference.price_m.get_decision_normalized_peak(),
                      reference.bat_env.get_battery_soc()], dtype=np.float32)))
        return np.concatenate((np.tile(shared, (self.n_agents, 1)),
                               np.eye(self.n_agents, dtype=np.float32)), axis=1)

    # --- Interface --------------------------------------------------------

    def reset(self, seed=None, options=None):
        self._pending = None
        obs = self._joint_observations(self._start(seed, options))
        return obs, self._joint_critic(obs), self.get_avail_actions()

    def begin_step(self, actions):
        """Run the workload and cooling for the interval; return the battery's observation."""
        flat = np.asarray(actions).reshape(-1)
        if flat.size != self.n_agents - 1:
            raise ValueError(f'begin_step expects {self.n_agents - 1} actions, got {flat.size}')
        if self._pending is not None:
            raise RuntimeError('begin_step already called for this interval; call step next')
        early = tuple(int(action) for action in flat)
        # R sees the random state M saw, and the process continues from M's.
        before = _rng_state()
        bat_obs = self.model_env.begin_step(self._early_actions(early))
        after = _rng_state()
        _set_rng_state(before)
        reference_obs = self.reference_env.begin_step(self._reference_actions())
        reference_battery = self._battery_action('reference', reference_obs)
        _set_rng_state(after)
        self._pending = (early, reference_battery)
        return self._pad(bat_obs)

    def _early_actions(self, early):
        return {name: action for (name, _, _), action in zip(self._EARLY, early)}

    def _reference_actions(self):
        return {name: reference for name, reference, _ in self._EARLY}

    def step(self, actions):
        if self._pending is None:
            raise RuntimeError('begin_step must precede step')
        flat = np.asarray(actions).reshape(-1)
        if flat.size != self.n_agents:
            raise ValueError(f'step expects {self.n_agents} actions, got {flat.size}')
        early, reference_battery = self._pending
        for (_, _, label), given, expected in zip(self._EARLY, flat, early):
            if int(given) != expected:
                raise ValueError(f'{label} action differs from begin_step: '
                                 f'{int(given)} != {expected}')
        bat_action = int(flat[-1])

        before = _rng_state()
        obs, rew_m, term_m, trunc_m, info_m = self.model_env.step(
            dict(self._early_actions(early), agent_bat=bat_action))
        after = _rng_state()
        _set_rng_state(before)
        _, rew_r, term_r, trunc_r, info_r = self.reference_env.step(
            dict(self._reference_actions(), agent_bat=reference_battery))
        _set_rng_state(after)
        self._pending = None

        terminated, truncated = self._checked_ends(info_r, term_m, trunc_m, term_r, trunc_r)
        reward, info = self._step_info(info_m, info_r, rew_m, rew_r, bat_action,
                                       reference_battery, terminated, truncated)
        observations = self._joint_observations(obs)
        done = terminated or truncated
        return (observations, self._joint_critic(observations),
                [[reward] for _ in range(self.n_agents)], [done] * self.n_agents,
                [info] + [dict(info) for _ in range(self.n_agents - 1)],
                self.get_avail_actions())

    def get_avail_actions(self):
        return [[1] * space.n for space in self.action_space]


class _ReferenceThermalInfo:
    """Adds R's clamp and cooling-capacity counts to the step info."""

    def _step_info(self, info_m, info_r, *rest):
        reward, info = super()._step_info(info_m, info_r, *rest)
        reference_info = info_r[self._LEARNER]
        info['lockstep_reference_clamp_steps'] = reference_info['lockstep_clamp_steps']
        info['lockstep_reference_capacity_steps'] = reference_info['lockstep_capacity_steps']
        return reward, info


class LockstepCoolingEnv(_ReferenceThermalInfo, LockstepWorkloadEnv):
    """One cooling agent beside the workload rule and a frozen battery; R holds the setpoint."""

    _LEARNS_COOLING = True
    _SIM_AGENTS = ['agent_dc', 'agent_bat']
    _REWARD_MODE = 'cooling_lockstep'
    _LEARNER = 'agent_dc'
    _REFERENCE_ACTION = _COOLING_HOLD
    _REFERENCE_NAME = 'hold'


class LockstepTrioEnv(_ReferenceThermalInfo, LockstepJointEnv):
    """Workload, cooling and battery agents learn together on the one lockstep reward.

    The workload and cooling agents decide first, so the runner calls
    ``begin_step`` with both their actions, then ``step`` with all three; ``step``
    must repeat both. R takes the workload noop and the setpoint hold, and the
    frozen battery actor dispatches R's battery.
    """

    _LEARNS_COOLING = True
    _SIM_AGENTS = ['agent_ls', 'agent_dc', 'agent_bat']
    _REWARD_MODE = 'trio_lockstep'
    _REFERENCE_NAME = 'noop and hold'
    _EARLY = (('agent_ls', _WORKLOAD_NOOP, 'workload'), ('agent_dc', _COOLING_HOLD, 'cooling'))


def make_lockstep_env(env_args):
    """The lockstep environment ``env_args['lockstep']`` asks for."""
    block = env_args.get('lockstep')
    joint, cooling = learns_battery(block), learns_cooling(block)
    if joint and cooling:
        return LockstepTrioEnv(env_args)
    if cooling:
        return LockstepCoolingEnv(env_args)
    return (LockstepJointEnv if joint else LockstepWorkloadEnv)(env_args)
