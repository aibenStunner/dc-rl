"""Pipeline lockstep environment: any learner set beside rule or noop partners.

Two simulators run in lockstep from the same configuration, the same start and
the same random state:

- M, where each learner applies its own action and every other agent follows
  its partner mode;
- R, the reference, where each learner takes its reference action, workload 1,
  cooling 1 or battery 2, and each partner runs exactly as in M, from R's own
  state.

All three agents are always in the simulators' agent list, because the
``trio_lockstep`` reward accepts no other list, so this wrapper supplies every
action that is not a learner's. Partner modes:

- ``noop``: workload 1, cooling 1, battery 2, the reference actions of
  ``partner_rules.NOOP_ACTIONS``.
- ``rule``, workload: the simulator's own peak-cap rule,
  ``env.ls_env.peak_cap_action(env._workload_peak_context(dc))``, called with
  the cooling action of the same interval. The in-simulator
  ``workload.rule: peak_cap`` refuses a listed workload agent, so the wrapper
  calls the rule itself. Both calls only read state, and ``begin_step``
  changes nothing before the workload runs, so the wrapper sees exactly what
  the in-simulator rule would.
- ``rule``, cooling: ``cooling_tracking_action`` toward
  ``cooling_rule_setpoint_c`` from the current setpoint
  ``env.dc_env.raw_curr_stpt``.
- ``rule``, battery: ``battery_greedy_action`` with the running peak and the
  state of charge read before ``begin_step``, and this interval's facility load
  and PV read after it.

Each interval runs in a fixed order. ``begin_step`` takes the learners that
decide before the battery. When the battery learns, the runner must call it
before ``step``, as with ``LockstepJointEnv``, and ``step`` refuses otherwise.
When the battery does not learn, ``begin_step`` is refused and ``step`` runs
the same path itself:

1. For M and R, read the running peak and the state of charge.
2. Resolve cooling, then workload, for M and R.
3. ``begin_step`` M, then R from the random state M started from; the process
   continues from M's random state, as with one simulator.
4. In ``step``, resolve the battery for M and R, then step M, then R, under the
   same random-state discipline.

Every learner receives M's ``trio_lockstep`` team reward minus R's. With every
learner at its reference action M and R are identical, so the reward is
exactly zero.

Observations follow decision D2. Each actor sees its native observation,
zero-padded to the widest learner's width. The critic sees M's three native
observations in simulator order, then R's normalized running peak and R's
state of charge, then a one-hot learner index.

``pipeline_lockstep.seeded_months: true`` makes a reset without options draw
its month start uniformly from ``_MONTH_START_DAYS`` with a generator that
``seed`` sets, and pass it as ``init_day`` in the reset options. A reset with
options uses them and leaves the draw untouched.

With no learners, which only scoring uses, the reward, done and info lists hold
one entry each, M's, so a scorer reads every step the way it reads a learner's.

``pipeline_lockstep.action_adapter: three_bin``, optional and absent by default,
puts the continuous-action algorithms behind the three-bin adapter
(``harl.utils.action_adapters``). Each learner's action space is then
``Box(-1, 1, (1,))``, there are no available-action masks, and ``begin_step`` and
``step`` map every learner action to its bin with ``three_bin`` before anything
acts, so the simulators, the partners and R see exactly the discrete actions they
see without the adapter. Integer actions are refused, because they are bins
already: validation plays the environment without the adapter
(``validation_env_args``) and quantizes in the actor. Without the key nothing
here changes.
"""
import contextlib
import copy
import io
import numbers
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from harl.envs.sustaindc.lockstep import LockstepWorkloadEnv, _rng_state, _set_rng_state
from harl.envs.sustaindc.partner_rules import (
    NOOP_ACTIONS,
    battery_greedy_action,
    cooling_tracking_action,
    validate_cooling_target,
)
from harl.utils.action_adapters import ACTION_ADAPTERS, three_bin_space, three_bins
from sustaindc_env import EnvConfig, SustainDC
from utils.managers.pricing.models.hydro_quebec import _MONTH_START_DAYS

PIPELINE_AGENTS = ('agent_ls', 'agent_dc', 'agent_bat')
PARTNER_MODES = ('rule', 'noop')
_BLOCK_KEYS = ('learners', 'partners', 'cooling_rule_setpoint_c', 'seeded_months')
# Keys a block may hold and need not: the action adapter of the continuous-action algorithms.
_OPTIONAL_KEYS = ('action_adapter',)
_REWARD_MODE = 'trio_lockstep'
_LABELS = {'agent_ls': 'workload', 'agent_dc': 'cooling', 'agent_bat': 'battery'}
_STEPS_PER_HOUR = 4
# The agent whose simulator reward and info the wrapper reads. trio_lockstep pays
# all three agents one team reward, and SustainDC gives every agent the same info.
_TEAM = 'agent_ls'
# Reset exactly as the lockstep environments do.
_reset_one = LockstepWorkloadEnv._reset_one


@dataclass(frozen=True)
class PipelineBlock:
    """A validated ``pipeline_lockstep`` block."""

    learners: tuple[str, ...]
    partners: Mapping[str, str]
    cooling_rule_setpoint_c: float
    seeded_months: bool


def validate_pipeline_block(env_args: Mapping) -> PipelineBlock:
    """The ``pipeline_lockstep`` block of ``env_args``, checked; ``ValueError`` names the fix."""
    if not isinstance(env_args, Mapping):
        raise ValueError('env_args must be a mapping')
    if 'lockstep' in env_args:
        raise ValueError('env_args also holds a lockstep block; use pipeline_lockstep alone')
    block = env_args.get('pipeline_lockstep')
    if not isinstance(block, Mapping):
        raise ValueError('a pipeline_lockstep block is required in env_args')
    agents = env_args.get('agents')
    if not isinstance(agents, (list, tuple)) or list(agents) != list(PIPELINE_AGENTS):
        raise ValueError(f'pipeline_lockstep agents must be {list(PIPELINE_AGENTS)}, not {agents!r}')
    reward = env_args.get('reward')
    mode = reward.get('mode') if isinstance(reward, Mapping) else None
    if mode != _REWARD_MODE:
        raise ValueError(f'pipeline_lockstep requires reward.mode {_REWARD_MODE!r}, not {mode!r}')

    unknown = set(block) - set(_BLOCK_KEYS) - set(_OPTIONAL_KEYS)
    if unknown:
        raise ValueError(f'pipeline_lockstep.{min(unknown, key=repr)} is unknown')
    for key in _BLOCK_KEYS:
        if key not in block:
            raise ValueError(f'pipeline_lockstep.{key} is required')

    learners = block['learners']
    if not isinstance(learners, (list, tuple)):
        raise ValueError('pipeline_lockstep.learners must be a list of agent names')
    for name in learners:
        if name not in PIPELINE_AGENTS:
            raise ValueError(f'pipeline_lockstep.learners: unknown agent {name!r}')
        if list(learners).count(name) > 1:
            raise ValueError(f'pipeline_lockstep.learners lists {name} twice')
    if list(learners) != sorted(learners, key=PIPELINE_AGENTS.index):
        raise ValueError(f'pipeline_lockstep.learners must be in simulator order '
                         f'{list(PIPELINE_AGENTS)}, not {list(learners)}')

    partners = block['partners']
    if not isinstance(partners, Mapping):
        raise ValueError('pipeline_lockstep.partners must be a mapping of agent to rule or noop')
    for name, partner_mode in partners.items():
        if name not in PIPELINE_AGENTS:
            raise ValueError(f'pipeline_lockstep.partners: unknown agent {name!r}')
        if name in learners:
            raise ValueError(f'pipeline_lockstep: {name} is both a learner and a partner')
        if not isinstance(partner_mode, str) or partner_mode not in PARTNER_MODES:
            raise ValueError(f"pipeline_lockstep.partners.{name} must be 'rule' or 'noop', "
                             f'not {partner_mode!r}')
    for name in PIPELINE_AGENTS:
        if name not in learners and name not in partners:
            raise ValueError(f'pipeline_lockstep: {name} is neither a learner nor a partner; '
                             'give it a partner mode')

    setpoint = block['cooling_rule_setpoint_c']
    if isinstance(setpoint, bool) or not isinstance(setpoint, numbers.Real):
        raise ValueError(f'pipeline_lockstep.cooling_rule_setpoint_c must be a number, not {setpoint!r}')
    try:
        setpoint = validate_cooling_target(setpoint)
    except ValueError as exc:
        raise ValueError(f'pipeline_lockstep.cooling_rule_setpoint_c: {exc}') from None

    seeded = block['seeded_months']
    if not isinstance(seeded, bool):
        raise ValueError(f'pipeline_lockstep.seeded_months must be true or false, not {seeded!r}')

    if 'action_adapter' in block:
        adapter = block['action_adapter']
        if not isinstance(adapter, str) or adapter not in ACTION_ADAPTERS:
            raise ValueError(f'pipeline_lockstep.action_adapter must be one of {list(ACTION_ADAPTERS)}, '
                             f'not {adapter!r}')

    # A fresh plain dict, never the caller's, so the block deep-copies, pickles
    # and serializes with dataclasses.asdict, which a mapping proxy refuses.
    return PipelineBlock(
        learners=tuple(learners),
        partners={name: partners[name] for name in PIPELINE_AGENTS if name in partners},
        cooling_rule_setpoint_c=setpoint,
        seeded_months=seeded,
    )


def pipeline_action_adapter(env_args: Mapping) -> str | None:
    """The block's checked ``action_adapter``, or None when it has none."""
    validate_pipeline_block(env_args)
    return env_args['pipeline_lockstep'].get('action_adapter')


def validation_env_args(env_args: Mapping) -> Mapping:
    """The environment fixed-month validation plays for ``env_args``: the same one, without the action adapter.

    A validation actor of an adapter algorithm acts in bins already (``ThreeBinActor``), so it plays the
    environment whose learners take the discrete actions the adapter would have produced. Without an adapter
    ``env_args`` itself comes back, the same object; with one, a deep copy whose block lacks the key.
    """
    block = env_args.get('pipeline_lockstep') if isinstance(env_args, Mapping) else None
    if not isinstance(block, Mapping) or 'action_adapter' not in block:
        return env_args
    stripped = copy.deepcopy(dict(env_args))
    del stripped['pipeline_lockstep']['action_adapter']
    return stripped


class PipelineLockstepEnv:
    """M and R in lockstep for any learner set; the interface of ``LockstepJointEnv``.

    The battery decides after the workload and cooling, so when it learns the
    runner first calls ``begin_step`` with the earlier learners' actions and gets
    the battery's observation, then ``step`` with every learner's action;
    ``step`` must repeat the earlier ones and refuses to run without
    ``begin_step``. When the battery does not learn, ``step`` alone runs the
    interval. One environment serves one interval at a time, so each worker
    process holds its own.
    """

    def __init__(self, env_args):
        self.block = validate_pipeline_block(env_args)
        self.env_args = env_args
        sim_args = {key: value for key, value in env_args.items() if key != 'pipeline_lockstep'}
        with contextlib.redirect_stdout(io.StringIO()):
            self.model_env = SustainDC(EnvConfig(copy.deepcopy(sim_args)))
            self.reference_env = SustainDC(EnvConfig(copy.deepcopy(sim_args)))

        learners = self.block.learners
        self.n_agents = len(learners)
        self.action_adapter = env_args['pipeline_lockstep'].get('action_adapter')
        self.discrete = self.action_adapter is None
        self.agents = list(learners)
        self._battery_learns = 'agent_bat' in learners
        # The learners that decide before the battery, in simulator order.
        self._early = tuple(name for name in learners if name != 'agent_bat')

        native = {name: self.model_env.observation_space[index]
                  for index, name in enumerate(PIPELINE_AGENTS)}
        self._obs_len = max((native[name].shape[0] for name in learners), default=0)
        self.observation_space = [
            native[name] if native[name].shape[0] == self._obs_len else spaces.Box(
                low=-np.inf, high=np.inf, shape=(self._obs_len,), dtype=np.float32)
            for name in learners]
        if self.action_adapter is None:
            self.action_space = [self.model_env.action_space[PIPELINE_AGENTS.index(name)]
                                 for name in learners]
        else:
            self.action_space = [three_bin_space() for _ in learners]
        critic_len = sum(space.shape[0] for space in native.values()) + 2 + self.n_agents
        self.share_observation_space = [spaces.Box(
            low=-np.inf, high=np.inf, shape=(critic_len,), dtype=np.float32)
            for _ in learners]
        self._seed = 0
        self._month_rng = np.random.default_rng(self._seed)
        self._pending = None

    # --- Observations -----------------------------------------------------

    def _pad(self, native):
        native = np.asarray(native, dtype=np.float32).reshape(-1)
        padded = np.zeros(self._obs_len, dtype=np.float32)
        padded[:native.size] = native
        return padded

    def _observations(self, obs):
        return [self._pad(obs[name]) for name in self.agents]

    def _critic(self, obs):
        reference = self.reference_env
        shared = np.concatenate(
            [np.asarray(obs[name], dtype=np.float32).reshape(-1) for name in PIPELINE_AGENTS]
            + [np.array([reference.price_m.get_decision_normalized_peak(),
                         reference.bat_env.get_battery_soc()], dtype=np.float32)])
        return np.concatenate((np.tile(shared, (self.n_agents, 1)),
                               np.eye(self.n_agents, dtype=np.float32)), axis=1)

    # --- Actions ----------------------------------------------------------

    def _learner_actions(self, flat):
        """The discrete action of each learner action in ``flat``: itself, or its bin behind the adapter."""
        if self.action_adapter is None:
            return tuple(int(action) for action in flat)
        if flat.size and flat.dtype.kind != 'f':
            raise ValueError(f'the {self.action_adapter} adapter takes continuous actions in [-1, 1], not '
                             f'{flat.dtype} actions, which are bins already; validation plays the environment '
                             'without the adapter (validation_env_args)')
        return three_bins(flat)

    def _sims(self):
        return (('model', self.model_env), ('reference', self.reference_env))

    def _early_action(self, name, which, env, learned, dc_action=None):
        """Workload or cooling action for one simulator: learner, reference or partner."""
        if name in learned:
            return learned[name] if which == 'model' else NOOP_ACTIONS[name]
        if self.block.partners[name] == 'noop':
            return NOOP_ACTIONS[name]
        if name == 'agent_dc':
            return cooling_tracking_action(float(env.dc_env.raw_curr_stpt),
                                           self.block.cooling_rule_setpoint_c)
        return int(env.ls_env.peak_cap_action(env._workload_peak_context(dc_action)))

    def _battery_action(self, which, env, given, peak_and_soc):
        """``(action, rule inputs or None)`` for one simulator's battery."""
        if self._battery_learns:
            return (given['agent_bat'] if which == 'model' else NOOP_ACTIONS['agent_bat']), None
        if self.block.partners['agent_bat'] == 'noop':
            return NOOP_ACTIONS['agent_bat'], None
        running_peak_kw, soc = peak_and_soc
        inputs = {
            'running_peak_kw': running_peak_kw,
            'soc': soc,
            'load_kw': float(env.dc_info['dc_total_power_kW']),
            'pv_kw': float(env.pv_m.get_current_ac_kwh()) * _STEPS_PER_HOUR,
        }
        return battery_greedy_action(**inputs), inputs

    def _begin(self, early):
        """Run workload and cooling in M and R; return M's native battery observation."""
        learned = dict(zip(self._early, early))
        peak_and_soc = {which: (float(env.price_m.state.running_peak_kw),
                                float(env.bat_env.get_battery_soc()))
                        for which, env in self._sims()}
        actions = {}
        for which, env in self._sims():
            dc = self._early_action('agent_dc', which, env, learned)
            ls = self._early_action('agent_ls', which, env, learned, dc)
            actions[which] = {'agent_ls': ls, 'agent_dc': dc}
        # R sees the random state M saw, and the process continues from M's.
        before = _rng_state()
        bat_obs = self.model_env.begin_step(dict(actions['model']))
        after = _rng_state()
        _set_rng_state(before)
        self.reference_env.begin_step(dict(actions['reference']))
        _set_rng_state(after)
        self._pending = {'early': early, 'actions': actions, 'peak_and_soc': peak_and_soc}
        return bat_obs

    # --- Interface --------------------------------------------------------

    def _draw_init_day(self):
        return int(_MONTH_START_DAYS[int(self._month_rng.integers(len(_MONTH_START_DAYS)))])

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
        obs = _reset_one(self.model_env, seed, options)
        after = _rng_state()
        _set_rng_state(before)
        _reset_one(self.reference_env, seed, options)
        _set_rng_state(after)
        clocks = [(env.t_m.day, env.t_m.hour, env.t_m.total_timesteps)
                  for env in (self.model_env, self.reference_env)]
        if clocks[0] != clocks[1]:
            raise RuntimeError(f'pipeline simulators started apart: {clocks}')
        return obs

    def reset(self, seed=None, options=None):
        self._pending = None
        if not options and self.block.seeded_months:
            options = {'init_day': self._draw_init_day(), 'init_hour': 0}
        obs = self._start(seed, options)
        return self._observations(obs), self._critic(obs), self.get_avail_actions()

    def begin_step(self, actions):
        """Run the workload and cooling for the interval; return the battery's observation."""
        if not self._battery_learns:
            raise RuntimeError('begin_step is only for a learning battery; call step')
        flat = np.asarray(actions).reshape(-1)
        if flat.size != self.n_agents - 1:
            raise ValueError(f'begin_step expects {self.n_agents - 1} actions, got {flat.size}')
        if self._pending is not None:
            raise RuntimeError('begin_step already called for this interval; call step next')
        return self._pad(self._begin(self._learner_actions(flat)))

    def step(self, actions):
        if self._battery_learns and self._pending is None:
            # The battery must decide on this interval's load, which only
            # begin_step shows it; refuse before anything runs.
            raise RuntimeError('begin_step must precede step')
        flat = np.asarray(actions).reshape(-1)
        if flat.size != self.n_agents:
            raise ValueError(f'step expects {self.n_agents} actions, got {flat.size}')
        given = dict(zip(self.agents, self._learner_actions(flat)))
        early = tuple(given[name] for name in self._early)
        if self._pending is None:
            self._begin(early)
        else:
            for name, expected in zip(self._early, self._pending['early']):
                if given[name] != expected:
                    raise ValueError(f'{_LABELS[name]} action differs from begin_step: '
                                     f'{given[name]} != {expected}')
        pending = self._pending

        applied, battery_inputs = {}, {}
        for which, env in self._sims():
            battery, inputs = self._battery_action(which, env, given,
                                                   pending['peak_and_soc'][which])
            applied[which] = dict(pending['actions'][which], agent_bat=battery)
            battery_inputs[which] = inputs
        before = _rng_state()
        obs, rew_m, term_m, trunc_m, info_m = self.model_env.step(dict(applied['model']))
        after = _rng_state()
        _set_rng_state(before)
        _, rew_r, term_r, trunc_r, info_r = self.reference_env.step(dict(applied['reference']))
        _set_rng_state(after)
        self._pending = None

        terminated, truncated = bool(term_m[_TEAM]), bool(trunc_m[_TEAM])
        if (terminated, truncated) != (bool(term_r[_TEAM]), bool(trunc_r[_TEAM])):
            raise RuntimeError('pipeline simulators ended apart')
        reward, info = self._step_info(info_m, info_r, rew_m, rew_r, applied,
                                       battery_inputs['model'], terminated, truncated)
        observations = self._observations(obs)
        done = terminated or truncated
        slots = max(self.n_agents, 1)
        infos = [info] + [self._copy_info(info) for _ in range(slots - 1)]
        return (observations, self._critic(obs), [[reward] for _ in range(slots)],
                [done] * slots, infos, self.get_avail_actions())

    def _step_info(self, info_m, info_r, rew_m, rew_r, applied, battery_inputs,
                   terminated, truncated):
        """``(reward, info)``: the lockstep reward and M's info with the lockstep extras.

        The keys are those of ``LockstepTrioEnv._step_info``, plus
        ``pipeline_actions``, the three actions M applied, and, when the battery
        is a rule partner, ``pipeline_battery_inputs``, what M's rule read.
        """
        reference_info = info_r[_TEAM]
        reward = float(rew_m[_TEAM] - rew_r[_TEAM])
        info = dict(info_m[_TEAM])
        info.update({
            'lockstep_reward': reward,
            'lockstep_battery_action': applied['model']['agent_bat'],
            'lockstep_reference_battery_action': applied['reference']['agent_bat'],
            'lockstep_reference_bill_c': reference_info['total_price_cost_this_step_c'],
            'lockstep_reference_cost_c': reference_info['lockstep_cost_c'],
            'lockstep_reference_reward': float(rew_r[_TEAM]),
            '_harl_terminated': terminated,
            '_harl_truncated': truncated,
            'lockstep_reference_clamp_steps': reference_info['lockstep_clamp_steps'],
            'lockstep_reference_capacity_steps': reference_info['lockstep_capacity_steps'],
            'pipeline_actions': dict(applied['model']),
        })
        if battery_inputs is not None:
            info['pipeline_battery_inputs'] = dict(battery_inputs)
        return reward, info

    @staticmethod
    def _copy_info(info):
        copied = dict(info)
        for key in ('pipeline_actions', 'pipeline_battery_inputs'):
            if key in copied:
                copied[key] = dict(copied[key])
        return copied

    def seed(self, seed):
        self._seed = seed
        self._month_rng = np.random.default_rng(seed)

    def get_avail_actions(self):
        if self.action_adapter is not None:
            return None             # a Box action has no mask, as the off-policy runners expect
        return [[1] * space.n for space in self.action_space]

    def close(self):
        # The simulators hold no files or processes, and SustainDC.close refers to
        # an attribute it never sets, so there is nothing to release here.
        pass


def make_pipeline_env(env_args: Mapping) -> PipelineLockstepEnv:
    """The pipeline lockstep environment ``env_args['pipeline_lockstep']`` asks for."""
    return PipelineLockstepEnv(env_args)
