"""The thesis pipeline's configuration, its stage names and its per-seed HARL configs.

``harl/configs/pipeline/thesis.yaml`` declares a run. ``load_pipeline_config`` turns it into
a frozen ``PipelineConfig`` and refuses an unknown key, a missing key, a wrong type, a
``schema_version`` other than 1 and anything that would break the protocol: months that
overlap, a pair order that is not the three pairs, a warm-up as long as its stage.

Stages, in order: ``preflight``, ``baselines``, ``prior-<name>`` for each prior in
``prior_order``, ``pair-<a>-<b>`` for each pair in ``pair_order``, ``joint``, ``final`` and
``report``. ``stage_learners`` names the agents a training stage trains, always in
simulator order, ``agent_ls``, ``agent_dc``, ``agent_bat``, because the battery must stay
the last learner for ``begin_step``.

``seed_config`` writes the ``--load_config`` file ``train_sustaindc.py`` reads, for one
algorithm, stage and seed, from the algorithm's yaml and the pipeline environment. It
overrides only what decision 6 and the budget name, and leaves every other yaml key as it
is:

* ``algo.gamma`` for every algorithm, ``model.lr`` and ``model.critic_lr``, and
  ``algo.entropy_coef`` for happo, haa2c and mappo only. hatrpo has no such key, and hasac
  keeps its fixed ``alpha``.
* ``algo.entropy_schedules``, ``{agent: {start, end}}``, only when the config sets the optional
  ``entropy_schedules`` key, and only in a listed prior of happo, haa2c or mappo. Such a config
  runs preflight, baselines and its listed priors and refuses every other stage.
* In a pair stage and the joint stage, ``model.lr`` becomes ``pair_lr`` or ``joint_lr`` for
  each algorithm whose ``lr`` drives its policy. hatrpo's does not, so it keeps ``lr``.
* The budget of the stage kind: ``train.num_env_steps``, ``n_rollout_threads`` and
  ``episode_length`` for every algorithm, and ``eval.fixed_month_validation.retain_top_k``.
  For the four on-policy algorithms, also ``train.eval_interval`` in updates and
  ``train.actor_warmup_updates`` in a pair stage and the joint stage. For the off-policy
  algorithms, the groups in ``OFF_POLICY_GROUPS``: hasac and had3qn (``port``) and haddpg,
  hatd3, maddpg and matd3 (``opt_in``), ``train.eval_interval`` in environment steps,
  ``eval_every_updates x episode_length x n_rollout_threads`` (163,840), and in a pair stage
  and the joint stage ``train.actor_warmup_updates``: the budget's warm-up, whose runner holds
  the actors for that many updates' worth of environment steps (327,680), and 0 for had3qn.
  In a SMOKE seed config of those six only, also ``train.train_interval`` and
  ``train.warmup_steps``, so that a smoke stage takes real gradient updates
  (``smoke_off_policy_schedule``). A real seed config never moves either key.
* ``eval.fixed_month_validation``: the A2 protocol on the validation months at the
  scenario seed, whatever the training seed.
* For the six off-policy algorithms, real and smoke alike, ``eval.use_eval`` is false. The
  off-policy runner builds its legacy evaluation environments (``n_eval_rollout_threads`` of
  them, 12 to 20 in the yamls) only when ``use_eval`` is true, and only its legacy ``eval`` path
  reads them, a path fixed-month validation replaces. No on-policy config moves the key.
* For haddpg, hatd3, maddpg and matd3 only, ``pipeline_lockstep.action_adapter: three_bin`` in
  the environment (``action_adapter_of``), which puts each learner on ``Box(-1, 1, (1,))`` and
  quantizes its action. ``seed_config`` refuses them without ``allow_continuous_adapter``.
* ``train.init_actors`` in a pair or joint stage, one entry per learner.
* The logger: W&B settings from the config, the caller's logger block merged in, the run's
  ``log_dir``, and ``pipeline_scalars`` on.

Nothing here names the held-out trace. ``seed_config`` always trains on the training trace.
A caller scoring the held-out trace builds its own environment arguments.
"""
from __future__ import annotations

import copy
import itertools
import json
import numbers
import posixpath
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath

import yaml

from harl.envs.sustaindc.fixed_month_validation import month_steps
from harl.envs.sustaindc.partner_rules import RECHARGE_SOC, validate_cooling_target
from harl.envs.sustaindc.pipeline_env import PIPELINE_AGENTS, validate_pipeline_block
from harl.utils.action_adapters import THREE_BIN
from harl.utils.pretrained_actors import actor_warmup_updates, initial_actor_entries
from harl.utils.tracking import normalize_wandb_config
from pipeline.records import sha256_file
from utils.jobs.config import JOB_SOURCES
from utils.jobs.schema import manifest_strings, read_manifest
from utils.utils_cf import obtain_paths
from sustaindc_env import EnvConfig

SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parent.parent
ALGO_CONFIG_DIR = ROOT / 'harl' / 'configs' / 'algos_cfgs'
ENV_YAML = 'harl/configs/envs_cfgs/sustaindc_pipeline.yaml'
THESIS_YAML = 'harl/configs/pipeline/thesis.yaml'

PRIORS = ('workload', 'cooling', 'battery')
AGENT_OF_PRIOR = {'workload': 'agent_ls', 'cooling': 'agent_dc', 'battery': 'agent_bat'}
# ready: the on-policy runners, which support current battery timing, fixed-month
# validation, warm start and warm-up. port: the off-policy runners the pipeline ports.
# opt_in: continuous-action algorithms, which run only behind the adapter flag.
ALGORITHM_GROUPS = {'happo': 'ready', 'hatrpo': 'ready', 'haa2c': 'ready', 'mappo': 'ready',
                    'hasac': 'port', 'had3qn': 'port',
                    'haddpg': 'opt_in', 'hatd3': 'opt_in', 'maddpg': 'opt_in', 'matd3': 'opt_in'}
ON_POLICY_ALGORITHMS = tuple(name for name, group in ALGORITHM_GROUPS.items() if group == 'ready')
# The groups the off-policy runners train. They count eval_interval in environment steps, take D7's warm-up in
# those steps, build no legacy evaluation environments and need the smoke schedule.
OFF_POLICY_GROUPS = ('port', 'opt_in')
# Decision 6: the entropy setting applies where an algorithm has the knob.
ENTROPY_ALGORITHMS = ('happo', 'haa2c', 'mappo')
# The algorithms whose ``model.lr`` drives the policy's optimizer, from reading the code (by name, because
# line numbers drift):
#   happo, haa2c, mappo   Adam built in OnPolicyBase.__init__ (harl/algorithms/actors/on_policy_base.py),
#                         stepped in each class's update(): HAPPO, HAA2C and MAPPO.
#   hasac, haddpg, hatd3, maddpg, matd3   Adam built in the actor class's __init__ (HASAC and HADDPG, which
#                         HATD3, MADDPG and MATD3 inherit), stepped in OffPolicyHARunner.train and
#                         OffPolicyMARunner.train.
#   had3qn                the per-agent Q-network is the policy, Adam built in HAD3QN.__init__, stepped in
#                         OffPolicyHARunner.train.
# hatrpo builds the same Adam in OnPolicyBase.__init__ and never steps it. Its policy moves by a
# conjugate-gradient step and a line search in HATRPO.update, sized by kl_threshold.
POLICY_LR_ALGORITHMS = ('happo', 'haa2c', 'mappo', 'hasac', 'had3qn', 'haddpg', 'hatd3', 'maddpg', 'matd3')

_OTHER_STAGES = ('preflight', 'baselines', 'final', 'report')
# The three pairs, each in PRIORS order: workload with cooling, workload with battery,
# cooling with battery.
_PAIRS = tuple(itertools.combinations(PRIORS, 2))
# The validation months are named as fmv's DEFAULT_CASES names them.
VALIDATION_NAMES = ('winter', 'spring', 'summer', 'autumn')
_MONTHS_PER_SET = len(VALIDATION_NAMES)
_FMV_GATES = ('require_zero_queue_overflow', 'require_zero_overdue_steps',
              'require_zero_thermal_clamp_steps', 'require_zero_capacity_exceeded_steps',
              'require_zero_terminal_backlog')
_PARTNER_MODES = ('rule', 'noop')
_WANDB_MODES = ('online', 'offline', 'disabled')
_HEX = frozenset('0123456789abcdef')

SOURCE_GLOBS = (
    'pipeline/**/*.py',
    'train_pipeline.py',
    'train_sustaindc.py',
    'sustaindc_env.py',
    'envs/**/*.py',
    'utils/**/*.py',
    'harl/**/*.py',
    # The environment yaml is not a glob: source_digests hashes the one cfg.env_config names.
    THESIS_YAML,
    # The generated seed configs are built from these, so an edit to one changes a run.
    'harl/configs/algos_cfgs/*.yaml',
)


# --- Small checks -------------------------------------------------------------

def _is_int(value) -> bool:
    return type(value) is int


def _is_number(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _int(label, value, *, minimum=1):
    if not _is_int(value) or value < minimum:
        kind = 'a positive integer' if minimum == 1 else f'an integer of at least {minimum}'
        raise ValueError(f'{label} must be {kind}, not {value!r}')
    return value


def _number(label, value, *, minimum=None, exclusive=True):
    if not _is_number(value) or value != value or value in (float('inf'), float('-inf')):
        raise ValueError(f'{label} must be a number, not {value!r}')
    if minimum is not None and (value <= minimum if exclusive else value < minimum):
        relation = 'above' if exclusive else 'at least'
        raise ValueError(f'{label} must be {relation} {minimum}, not {value!r}')
    return float(value)


def _string(label, value):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{label} must be a non-empty string, not {value!r}')
    return value


def _relative_path(label, value):
    _string(label, value)
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'{label} must be a path inside dc-rl, not {value!r}')
    return value


def _exact_keys(label, raw, keys):
    """``raw`` as a mapping with exactly ``keys``; ``ValueError`` names the first problem."""
    where = f'{label}: ' if label else ''
    if not isinstance(raw, Mapping):
        raise ValueError(f'{label or "the pipeline config"} must be a mapping, not {type(raw).__name__}')
    for key in raw:
        if key not in keys:
            raise ValueError(f'{where}unknown key {key!r}')
    for key in keys:
        if key not in raw:
            raise ValueError(f'{where}missing key {key!r}')
    return raw


def _tuple_of(label, value, check, *, size=None):
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f'{label} must be a list, not {value!r}')
    items = tuple(value)
    if size is not None and len(items) != size:
        raise ValueError(f'{label} must hold exactly {size} entries, not {len(items)}')
    for item in items:
        check(label, item)
    if len(set(items)) != len(items):
        raise ValueError(f'{label} must not repeat an entry, got {list(items)}')
    return items


class FrozenMap(Mapping):
    """A read-only mapping that compares, hashes, copies and pickles like its items."""

    def __init__(self, items):
        self._items = dict(items)

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self) -> Iterator:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self) -> int:
        return hash(tuple(sorted(self._items.items())))

    def __repr__(self) -> str:
        return f'FrozenMap({self._items!r})'


# --- Sections of the config -----------------------------------------------------

@dataclass(frozen=True)
class Partners(Mapping):
    """What each agent does when it is not learning, by prior name.

    Read it as ``partners.cooling`` or ``partners['cooling']``.
    """
    workload: str
    cooling: str
    battery: str

    def __post_init__(self):
        for prior in PRIORS:
            mode = getattr(self, prior)
            if not isinstance(mode, str) or mode not in _PARTNER_MODES:
                raise ValueError(f"partners.{prior} must be 'rule' or 'noop', not {mode!r}")

    def __getitem__(self, prior):
        if prior not in PRIORS:
            raise KeyError(prior)
        return getattr(self, prior)

    def __iter__(self) -> Iterator:
        return iter(PRIORS)

    def __len__(self) -> int:
        return len(PRIORS)


@dataclass(frozen=True)
class Rules:
    """The declared parameters of the rule partners. The pipeline never tunes them."""
    workload_floor_kw: float
    cooling_setpoint_c: float
    battery_recharge_soc: float

    def __post_init__(self):
        _number('rules.workload_floor_kw', self.workload_floor_kw, minimum=0.0)
        if not _is_number(self.cooling_setpoint_c):
            raise ValueError(f'rules.cooling_setpoint_c must be a number, not {self.cooling_setpoint_c!r}')
        try:
            validate_cooling_target(self.cooling_setpoint_c)
        except ValueError as exc:
            raise ValueError(f'rules.cooling_setpoint_c: {exc}') from None
        if self.battery_recharge_soc != RECHARGE_SOC or not _is_number(self.battery_recharge_soc):
            raise ValueError(f'rules.battery_recharge_soc must be {RECHARGE_SOC}, the value the battery '
                             f'rule in partner_rules.py applies, not {self.battery_recharge_soc!r}')


@dataclass(frozen=True)
class Hyperparameters:
    """The shared task settings of decision 6, and the pair and joint actor rates."""
    gamma: float
    lr: float
    critic_lr: float
    entropy_coef: float
    pair_lr: float
    joint_lr: float

    def __post_init__(self):
        gamma = _number('shared_hyperparameters.gamma', self.gamma, minimum=0.0)
        if gamma > 1.0:
            raise ValueError(f'shared_hyperparameters.gamma must be at most 1, not {self.gamma!r}')
        for name in ('lr', 'critic_lr', 'pair_lr', 'joint_lr'):
            _number(f'shared_hyperparameters.{name}', getattr(self, name), minimum=0.0)
        _number('shared_hyperparameters.entropy_coef', self.entropy_coef, minimum=0.0, exclusive=False)


@dataclass(frozen=True)
class EntropySchedule:
    """One prior's linear entropy schedule: its learner's coefficient falls from ``start`` to ``end`` over the stage.

    The runner applies it beside ``lr_decay``, once per update; ``seed_config`` writes it as
    ``algo.entropy_schedules`` for happo, haa2c and mappo only.
    """
    start: float
    end: float

    def __post_init__(self):
        start = _number('start', self.start, minimum=0.0, exclusive=False)
        end = _number('end', self.end, minimum=0.0, exclusive=False)
        if end > start:
            raise ValueError(f'end {end} must be at most start {start}: the schedule falls over the stage')
        object.__setattr__(self, 'start', start)
        object.__setattr__(self, 'end', end)


@dataclass(frozen=True)
class StageBudget:
    """One stage kind's budget. ``warmup_updates`` is 0 for a prior."""
    updates: int
    n_rollout_threads: int
    episode_length: int
    eval_every_updates: int
    retain_top_k: int
    warmup_updates: int = 0

    def __post_init__(self):
        for name in ('updates', 'n_rollout_threads', 'episode_length', 'eval_every_updates', 'retain_top_k'):
            _int(name, getattr(self, name))
        _int('warmup_updates', self.warmup_updates, minimum=0)
        if self.warmup_updates >= self.updates:
            raise ValueError(f'warmup_updates {self.warmup_updates} leaves no candidate update '
                             f'in {self.updates} updates')
        if self.last_event < 1:
            raise ValueError(f'eval_every_updates {self.eval_every_updates} gives no candidate validation '
                             f'event in {self.updates} updates with {self.warmup_updates} warm-up updates')

    @property
    def last_event(self) -> int:
        """The last candidate validation event. Warm-up validations are records, never candidates."""
        return (self.updates // self.eval_every_updates) - (self.warmup_updates // self.eval_every_updates)


@dataclass(frozen=True)
class Budget:
    prior: StageBudget
    pair: StageBudget
    joint: StageBudget

    def __post_init__(self):
        if self.prior.warmup_updates != 0:
            raise ValueError('budget.prior has no warm-up: a prior starts from random weights')


@dataclass(frozen=True)
class Criteria:
    prior_bar_noop_fraction: float
    team_min_months_below: int
    team_demand_tolerance_c: float
    reconciliation_tolerance_c: float

    def __post_init__(self):
        _number('criteria.prior_bar_noop_fraction', self.prior_bar_noop_fraction, minimum=0.0, exclusive=False)
        _int('criteria.team_min_months_below', self.team_min_months_below)
        if self.team_min_months_below > _MONTHS_PER_SET:
            raise ValueError(f'criteria.team_min_months_below is {self.team_min_months_below}, '
                             f'but each month set holds {_MONTHS_PER_SET} months')
        _number('criteria.team_demand_tolerance_c', self.team_demand_tolerance_c, minimum=0.0, exclusive=False)
        _number('criteria.reconciliation_tolerance_c', self.reconciliation_tolerance_c, minimum=0.0, exclusive=False)


def _month_start(label, day):
    if not _is_int(day):
        raise ValueError(f'{label} must hold integers, not {day!r}')
    try:
        month_steps(day)
    except ValueError:
        raise ValueError(f'{label} must hold calendar-month start days, not {day!r}') from None


@dataclass(frozen=True)
class Months:
    """Month starts as init days of a non-leap year. The three sets must not overlap."""
    validation: tuple
    selection: tuple
    test: tuple

    def __post_init__(self):
        sets = {}
        for name in ('validation', 'selection', 'test'):
            days = _tuple_of(f'months.{name}', getattr(self, name), _month_start, size=_MONTHS_PER_SET)
            object.__setattr__(self, name, days)
            sets[name] = set(days)
        for first, second in (('validation', 'selection'), ('validation', 'test'), ('selection', 'test')):
            shared = sets[first] & sets[second]
            if shared:
                raise ValueError(f'months.{first} and months.{second} overlap on {sorted(shared)}')


@dataclass(frozen=True)
class Traces:
    train: str
    heldout: str

    def __post_init__(self):
        for name in ('train', 'heldout'):
            value = _string(f'traces.{name}', getattr(self, name))
            if '/' in value or '\\' in value:
                raise ValueError(f'traces.{name} must be a file name under data/Workload, not {value!r}')
        if self.train == self.heldout:
            raise ValueError('traces.heldout must differ from traces.train')


@dataclass(frozen=True)
class Wandb:
    mode: str
    project: str
    entity: str | None

    def __post_init__(self):
        if self.mode not in _WANDB_MODES:
            raise ValueError(f'wandb.mode must be one of {list(_WANDB_MODES)}, not {self.mode!r}')
        _string('wandb.project', self.project)
        if self.entity is not None:
            _string('wandb.entity', self.entity)


@dataclass(frozen=True)
class Smoke:
    updates: int
    pair_updates: int
    pair_warmup_updates: int
    joint_updates: int
    joint_warmup_updates: int
    n_rollout_threads: int
    episode_length: int
    eval_every_updates: int
    months: tuple

    def __post_init__(self):
        for name in ('updates', 'pair_updates', 'joint_updates', 'n_rollout_threads', 'episode_length',
                     'eval_every_updates'):
            _int(f'smoke.{name}', getattr(self, name))
        for name in ('pair_warmup_updates', 'joint_warmup_updates'):
            _int(f'smoke.{name}', getattr(self, name), minimum=0)
        object.__setattr__(self, 'months', _tuple_of('smoke.months', self.months, _month_start))
        if not self.months:
            raise ValueError('smoke.months must hold at least one month')
        # The same checks as a real stage's, so a smoke stage can always be built.
        for name, updates, warmup in (('pair', self.pair_updates, self.pair_warmup_updates),
                                      ('joint', self.joint_updates, self.joint_warmup_updates)):
            try:
                StageBudget(updates=updates, warmup_updates=warmup, n_rollout_threads=self.n_rollout_threads,
                            episode_length=self.episode_length, eval_every_updates=self.eval_every_updates,
                            retain_top_k=1)
            except ValueError as exc:
                raise ValueError(f'smoke.{name}_warmup_updates: {exc}') from None
        try:
            StageBudget(updates=self.updates, n_rollout_threads=self.n_rollout_threads,
                        episode_length=self.episode_length, eval_every_updates=self.eval_every_updates,
                        retain_top_k=1)
        except ValueError as exc:
            raise ValueError(f'smoke.updates: {exc}') from None


def _locked_record(label, path, digest):
    _relative_path(f'{label} path', path)
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in _HEX for char in digest):
        raise ValueError(f'{label} {path} must have a 64 lowercase hex SHA-256, not {digest!r}')


def _is_pair_of_priors(pair) -> bool:
    return (isinstance(pair, Sequence) and not isinstance(pair, (str, bytes))
            and tuple(pair) in _PAIRS)


@dataclass(frozen=True)
class PipelineConfig:
    """A validated pipeline config. Every field is immutable."""
    schema_version: int
    results_root: str
    env_config: str
    seeds: tuple
    scenario_seed: int
    prior_order: tuple
    pair_order: tuple
    partners: Partners
    rules: Rules
    shared_hyperparameters: Hyperparameters
    budget: Budget
    criteria: Criteria
    months: Months
    traces: Traces
    wandb: Wandb
    smoke: Smoke
    workers: int
    locked_records: FrozenMap
    # Prior name to its EntropySchedule. Empty, the default, for every shipped config: the key is optional.
    entropy_schedules: FrozenMap = field(default_factory=lambda: FrozenMap({}))

    def __post_init__(self):
        if not _is_int(self.schema_version) or self.schema_version != SCHEMA_VERSION:
            raise ValueError(f'schema_version must be {SCHEMA_VERSION}, not {self.schema_version!r}')
        _relative_path('results_root', self.results_root)
        _relative_path('env_config', self.env_config)
        seeds = _tuple_of('seeds', self.seeds, lambda label, seed: _int(f'{label} entry', seed, minimum=0))
        if not seeds:
            raise ValueError('seeds must hold at least one seed')
        object.__setattr__(self, 'seeds', seeds)
        _int('scenario_seed', self.scenario_seed, minimum=0)
        _int('workers', self.workers)

        prior_order = tuple(self.prior_order) if isinstance(self.prior_order, Sequence) \
            and not isinstance(self.prior_order, (str, bytes)) else self.prior_order
        if not isinstance(prior_order, tuple) or sorted(prior_order, key=str) != sorted(PRIORS):
            raise ValueError(f'prior_order must name {list(PRIORS)} once each, not {self.prior_order!r}')
        object.__setattr__(self, 'prior_order', prior_order)

        schedules = self.entropy_schedules
        if not isinstance(schedules, Mapping):
            raise ValueError(f'entropy_schedules must be a mapping of prior name to {{start, end}}, not {schedules!r}')
        for prior, schedule in schedules.items():
            if prior not in PRIORS:
                raise ValueError(f'entropy_schedules.{prior} is not one of {list(PRIORS)}')
            if not isinstance(schedule, EntropySchedule):
                raise ValueError(f'entropy_schedules.{prior} must be an EntropySchedule, not {schedule!r}')
        # The scope stays a prefix of stage_names, so --until-stage prior-<last listed> selects it exactly, and the
        # first prior, whose seed config the scoring stages read (stages._scoring_seed_config), stays inside it.
        if set(prior_order[:len(schedules)]) != set(schedules):
            raise ValueError(f'entropy_schedules lists {list(schedules)}, so prior_order must start with them: '
                             'a scheduled run trains those priors and nothing else')
        object.__setattr__(self, 'entropy_schedules',
                           FrozenMap({prior: schedules[prior] for prior in prior_order if prior in schedules}))

        raw_pairs = self.pair_order
        if isinstance(raw_pairs, (str, bytes)) or not isinstance(raw_pairs, Sequence):
            raise ValueError(f'pair_order must be a list of the three pairs, not {raw_pairs!r}')
        pairs = tuple(tuple(pair) if isinstance(pair, Sequence) and not isinstance(pair, (str, bytes)) else pair
                      for pair in raw_pairs)
        for pair in pairs:
            if not _is_pair_of_priors(pair):
                raise ValueError(f'pair_order entry {pair!r} is not a pair of {list(PRIORS)} written in that '
                                 f'order, one of {[list(known) for known in _PAIRS]}')
        if len(pairs) != len(_PAIRS) or set(pairs) != set(_PAIRS):
            raise ValueError(f'pair_order must list each of the three pairs {[list(p) for p in _PAIRS]} '
                             f'exactly once, not {[list(p) for p in pairs]}')
        object.__setattr__(self, 'pair_order', pairs)

        if not isinstance(self.locked_records, FrozenMap):
            if not isinstance(self.locked_records, Mapping):
                raise ValueError(f'locked_records must be a mapping, not {self.locked_records!r}')
            object.__setattr__(self, 'locked_records', FrozenMap(self.locked_records))
        for path, digest in self.locked_records.items():
            _locked_record('locked_records', path, digest)

        missing = [day for day in self.smoke.months if day not in self.months.validation]
        if missing:
            raise ValueError(f'smoke.months {missing} are not validation months {list(self.months.validation)}')


# --- Loading ------------------------------------------------------------------

_TOP_KEYS = ('schema_version', 'results_root', 'env_config', 'seeds', 'scenario_seed', 'prior_order',
             'pair_order', 'partners', 'rules', 'shared_hyperparameters', 'budget', 'criteria', 'months',
             'traces', 'wandb', 'smoke', 'workers', 'locked_records')
# Keys a config may leave out. Without them it is today's config, with the same digest.
_OPTIONAL_TOP_KEYS = ('entropy_schedules',)
_BUDGET_KEYS = ('updates', 'n_rollout_threads', 'episode_length', 'eval_every_updates', 'retain_top_k')


def _section(label, raw, cls):
    """``cls`` built from the mapping ``raw``, which must hold exactly the dataclass fields."""
    names = tuple(item for item in cls.__dataclass_fields__)
    _exact_keys(label, raw, names)
    return cls(**{name: raw[name] for name in names})


def _stage_budget(label, raw, *, warmup):
    keys = _BUDGET_KEYS + (('warmup_updates',) if warmup else ())
    _exact_keys(label, raw, keys)
    try:
        return StageBudget(**{key: raw[key] for key in keys})
    except ValueError as exc:
        raise ValueError(f'{label}: {exc}') from None


def _build(label, cls, raw):
    try:
        return _section(label, raw, cls)
    except ValueError as exc:
        text = str(exc)
        raise ValueError(text if text.startswith(label) else f'{label}: {text}') from None


def _entropy_schedules(raw: Mapping) -> FrozenMap:
    """The optional ``entropy_schedules`` key: absent is none; present, a non-empty mapping of prior to {start, end}."""
    if 'entropy_schedules' not in raw:
        return FrozenMap({})
    value = raw['entropy_schedules']
    if not isinstance(value, Mapping):
        raise ValueError('entropy_schedules must be a mapping of prior name to {start, end}')
    if not value:
        raise ValueError('entropy_schedules must name at least one prior; leave the key out for none')
    schedules = {}
    for prior, schedule in value.items():
        if prior not in PRIORS:
            raise ValueError(f'entropy_schedules.{prior} is not one of {list(PRIORS)}')
        schedules[prior] = _build(f'entropy_schedules.{prior}', EntropySchedule, schedule)
    return FrozenMap(schedules)


def parse_pipeline_config(raw: Mapping) -> PipelineConfig:
    """The ``PipelineConfig`` for a parsed pipeline yaml, or ``ValueError`` naming the first problem."""
    if not isinstance(raw, Mapping):
        raise ValueError(f'the pipeline config must be a mapping, not {type(raw).__name__}')
    version = raw.get('schema_version')
    if not _is_int(version) or version != SCHEMA_VERSION:
        raise ValueError(f'schema_version must be {SCHEMA_VERSION}, not {version!r}')
    _exact_keys('', {key: value for key, value in raw.items() if key not in _OPTIONAL_TOP_KEYS}, _TOP_KEYS)

    budget = _exact_keys('budget', raw['budget'], ('prior', 'pair', 'joint'))
    smoke = raw['smoke']
    return PipelineConfig(
        schema_version=version,
        results_root=raw['results_root'],
        env_config=raw['env_config'],
        seeds=raw['seeds'],
        scenario_seed=raw['scenario_seed'],
        prior_order=raw['prior_order'],
        pair_order=raw['pair_order'],
        partners=_build('partners', Partners, raw['partners']),
        rules=_build('rules', Rules, raw['rules']),
        shared_hyperparameters=_build('shared_hyperparameters', Hyperparameters, raw['shared_hyperparameters']),
        budget=Budget(prior=_stage_budget('budget.prior', budget['prior'], warmup=False),
                      pair=_stage_budget('budget.pair', budget['pair'], warmup=True),
                      joint=_stage_budget('budget.joint', budget['joint'], warmup=True)),
        criteria=_build('criteria', Criteria, raw['criteria']),
        months=_build('months', Months, raw['months']),
        traces=_build('traces', Traces, raw['traces']),
        wandb=_build('wandb', Wandb, raw['wandb']),
        smoke=_build('smoke', Smoke, smoke),
        workers=raw['workers'],
        locked_records=raw['locked_records'],
        entropy_schedules=_entropy_schedules(raw),
    )


def load_pipeline_config(path) -> PipelineConfig:
    """Load and validate a pipeline yaml. Unknown keys and ``schema_version`` other than 1 raise ``ValueError``."""
    with open(path, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    return parse_pipeline_config(raw)


# --- Stages -------------------------------------------------------------------

def pair_stage_name(pair: Sequence[str]) -> str:
    """``pair-<a>-<b>`` for one of the three pairs, each written in prior order."""
    if not _is_pair_of_priors(pair):
        raise ValueError(f'a pair is two of {list(PRIORS)} written in that order, one of '
                         f'{[list(known) for known in _PAIRS]}, not {pair!r}')
    first, second = pair
    return f'pair-{first}-{second}'


def stage_kind(stage: str) -> str:
    """``prior``, ``pair``, ``joint`` or ``other`` for preflight, baselines, final and report."""
    if isinstance(stage, str):
        if stage in _OTHER_STAGES:
            return 'other'
        if stage == 'joint':
            return 'joint'
        if stage.startswith('prior-') and stage[len('prior-'):] in PRIORS:
            return 'prior'
        if stage in {pair_stage_name(pair) for pair in _PAIRS}:
            return 'pair'
    raise ValueError(f'{stage!r} is not a stage name')


def stage_names(cfg: PipelineConfig) -> tuple[str, ...]:
    """Every stage in run order for ``cfg``."""
    return (('preflight', 'baselines')
            + tuple(f'prior-{prior}' for prior in cfg.prior_order)
            + tuple(pair_stage_name(pair) for pair in cfg.pair_order)
            + ('joint', 'final', 'report'))


def stage_learners(cfg: PipelineConfig, stage: str) -> tuple[str, ...]:
    """The agents a training stage trains, in simulator order."""
    kind = stage_kind(stage)
    if kind == 'prior':
        return (AGENT_OF_PRIOR[stage[len('prior-'):]],)
    if kind == 'pair':
        _, first, second = stage.split('-')
        return (AGENT_OF_PRIOR[first], AGENT_OF_PRIOR[second])
    if kind == 'joint':
        return PIPELINE_AGENTS
    raise ValueError(f'stage {stage!r} has no learners')


def _training_budget(cfg: PipelineConfig, stage: str, smoke: bool) -> StageBudget:
    """The budget of a training stage's kind, or the smoke budget in its place."""
    kind = stage_kind(stage)
    if kind not in ('prior', 'pair', 'joint'):
        raise ValueError(f'stage {stage!r} has no training budget')
    if not smoke:
        return getattr(cfg.budget, kind)
    tiny = cfg.smoke
    updates, warmup = {'prior': (tiny.updates, 0),
                       'pair': (tiny.pair_updates, tiny.pair_warmup_updates),
                       'joint': (tiny.joint_updates, tiny.joint_warmup_updates)}[kind]
    return StageBudget(updates=updates, warmup_updates=warmup, n_rollout_threads=tiny.n_rollout_threads,
                       episode_length=tiny.episode_length, eval_every_updates=tiny.eval_every_updates,
                       retain_top_k=getattr(cfg.budget, kind).retain_top_k)


def actor_warmup_updates_of(algo: str, budget: StageBudget) -> int:
    """The critic-only warm-up ``algo``'s seed config takes in a stage of ``budget``: the budget's, or 0 for had3qn.

    D7: had3qn takes no warm-up. A warm-started had3qn run validates once before its first update instead,
    outside the validation schedule, so none of its scheduled validations is a warm-up record.
    """
    return 0 if algo == 'had3qn' else budget.warmup_updates


def expected_last_event(cfg: PipelineConfig, *, stage: str, smoke: bool, algo: str | None = None) -> int:
    """The last candidate validation event a clean run of ``stage`` writes.

    It is the ``validation_event`` in the run's ``models/last/last.json``: every runner saves that snapshot
    at each candidate validation and never at a warm-up record, which keeps its own counter. A stage
    validates every ``eval_every_updates`` updates' worth of steps, and the validations inside the
    algorithm's warm-up are records. ``algo`` None is the on-policy schedule, the budget's own warm-up.
    """
    budget = _training_budget(cfg, stage, smoke)
    if algo is None:
        return budget.last_event
    return replace(budget, warmup_updates=actor_warmup_updates_of(algo, budget)).last_event


def smoke_off_policy_schedule(budget: StageBudget, algo_args: Mapping, *, algo: str, stage: str) -> dict:
    """``train.train_interval`` and ``train.warmup_steps`` of a SMOKE stage of an off-policy algorithm.

    The off-policy runners fill the replay buffer with ``warmup_steps`` random environment steps, then loop
    ``num_env_steps // n_rollout_threads`` times, running ``update_per_train x train_interval`` gradient
    updates after every ``train_interval``-th loop step. The yaml's 10,000 and 2,048 are longer than a smoke
    stage, a few hundred loop steps, so a smoke stage would validate and never update. Both values come from
    the smoke budget instead:

    * ``train_interval`` is ``episode_length``: one training burst per update's worth of loop steps, so
      validation event ``k`` follows ``k x eval_every_updates`` bursts, as on-policy validation follows updates.
    * ``warmup_steps`` is the smallest whole number of updates' worth of environment steps
      (``episode_length x n_rollout_threads`` each) that holds one batch. The buffer cannot sample a batch
      from fewer rows than ``algo.batch_size``: it raises an ``IndexError``. Current battery timing holds the
      newest transition back, so the first burst still sees at least this many rows.

    Neither value touches the validation schedule, which counts ``eval_interval`` environment steps of the
    loop, or ``expected_last_event``. A budget that would take fewer than two gradient updates is refused.
    """
    batch_size = algo_args['algo']['batch_size']
    if not _is_int(batch_size) or batch_size < 1:
        raise ValueError(f'{algo}.yaml algo.batch_size must be a positive integer, not {batch_size!r}')
    unit = budget.episode_length * budget.n_rollout_threads
    schedule = {'train_interval': budget.episode_length, 'warmup_steps': -(-batch_size // unit) * unit}
    bursts = (budget.updates * budget.episode_length) // schedule['train_interval']
    updates = bursts * int(algo_args['train']['update_per_train'] * schedule['train_interval'])
    if updates < 2:
        raise ValueError(f'the smoke budget gives {algo} stage {stage} only {updates} gradient updates; a smoke '
                         'stage must take at least two gradient updates, so raise smoke.episode_length or '
                         'the smoke updates')
    return schedule


# --- Environment and seed configs ----------------------------------------------

def action_adapter_of(algo: str) -> str | None:
    """The action adapter ``algo``'s environment carries: ``three_bin`` for the ``opt_in`` group, else None."""
    return THREE_BIN if ALGORITHM_GROUPS.get(algo) == 'opt_in' else None


def _load_yaml(path: Path) -> dict:
    with open(path, encoding='utf-8') as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f'{path} must hold a mapping')
    return loaded


def workload_source_of(args: Mapping) -> str:
    """``workload.source`` of an environment yaml or of its env args, ``utilization`` when it is absent."""
    workload = args.get('workload')
    return workload.get('source', 'utilization') if isinstance(workload, Mapping) else 'utilization'


def trained_portion(env_args: Mapping) -> str | None:
    """The trace or job portion ``env_args`` reads: ``jobs.portion_file`` for a job source, else ``workload_file``."""
    if workload_source_of(env_args) in JOB_SOURCES:
        jobs = env_args.get('jobs')
        return jobs.get('portion_file') if isinstance(jobs, Mapping) else None
    return env_args.get('workload_file')


def pipeline_env_args(cfg: PipelineConfig, *, learners: Sequence[str],
                      partners: Mapping[str, str] | None = None, workload_file: str, smoke: bool,
                      action_adapter: str | None = None) -> dict:
    """The environment arguments for one learner set, as a fresh dict.

    It is the pipeline environment yaml with this stage's ``pipeline_lockstep`` block,
    the declared rule parameters from ``cfg.rules`` and the named workload trace. The trace goes in
    ``workload_file``, or, when the yaml's ``workload.source`` is a job source, in ``jobs.portion_file``:
    ``workload_file`` names the portion file then, and the yaml must have a ``jobs`` block.
    ``partners`` maps each agent that is not a learner to ``rule`` or ``noop``; absent,
    each takes the config's setting for its prior. ``smoke`` never changes the
    environment, so a smoke stage trains on the same simulator as a real one.
    ``action_adapter``, absent by default, adds ``pipeline_lockstep.action_adapter``: the
    environment a continuous algorithm trains on (``action_adapter_of``).
    """
    if not isinstance(workload_file, str) or not workload_file:
        raise ValueError(f'workload_file must be a trace file name, not {workload_file!r}')
    if not isinstance(smoke, bool):
        raise ValueError(f'smoke must be true or false, not {smoke!r}')
    learners = list(learners)
    if partners is None:
        partners = {agent: cfg.partners[prior] for prior, agent in AGENT_OF_PRIOR.items()
                    if agent not in learners}
    args = _load_yaml(ROOT / cfg.env_config)
    if workload_source_of(args) in JOB_SOURCES:
        jobs = args.get('jobs')
        if not isinstance(jobs, dict):
            raise ValueError(f'{cfg.env_config} sets a job workload source but has no jobs block')
        jobs['portion_file'] = workload_file
    else:
        args['workload_file'] = workload_file
    args['workload']['peak_floor_kw'] = cfg.rules.workload_floor_kw
    args['pipeline_lockstep'] = {
        'learners': learners,
        'partners': dict(partners),
        'cooling_rule_setpoint_c': cfg.rules.cooling_setpoint_c,
        'seeded_months': True,
    }
    if action_adapter is not None:
        args['pipeline_lockstep']['action_adapter'] = action_adapter
    validate_pipeline_block(args)
    return args


def _validation_block(cfg: PipelineConfig, budget: StageBudget, smoke: bool) -> dict:
    """The A2 fixed-month protocol on the validation months at the scenario seed.

    A real run turns the five hard gates on. A smoke run turns them off: it trains a few hundred steps, so its
    policy sits at initialization, drives the setpoint to a bound and clamps on every later step, and a stage
    that no candidate can pass proves nothing about the stage. Strict eligibility (``strict_eligible`` asks for
    the four source readings, present and finite, before these rules decide) is the same in both.
    """
    names = dict(zip(cfg.months.validation, VALIDATION_NAMES))
    days = cfg.smoke.months if smoke else cfg.months.validation
    block = {'enabled': True, 'seed': cfg.scenario_seed}
    block.update({gate: not smoke for gate in _FMV_GATES})
    block['max_terminal_soc_restore_grid_kwh'] = None
    block['retain_top_k'] = budget.retain_top_k
    block['cases'] = [[names[day], day] for day in days]
    return block


def _merge(base: dict, extra: Mapping) -> dict:
    """``extra`` merged into ``base``, recursing into mappings."""
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _logger_block(cfg: PipelineConfig, algo_args: dict, logger: Mapping | None, log_dir: Path,
                  smoke: bool) -> dict:
    block = algo_args.get('logger')
    block = dict(block) if isinstance(block, dict) else {}
    wandb = dict(block.get('wandb') or {})
    # D6: a smoke run does not upload unless the caller asks for it.
    mode = 'offline' if smoke and cfg.wandb.mode == 'online' else cfg.wandb.mode
    wandb.update(mode=mode, enabled=mode != 'disabled', project=cfg.wandb.project, entity=cfg.wandb.entity)
    block['wandb'] = wandb
    if logger:
        _merge(block, logger)
    block['wandb'] = normalize_wandb_config({'wandb': block['wandb']})
    block['log_dir'] = str(log_dir)
    block['pipeline_scalars'] = True
    return block


def _algo_yaml(algo: str) -> dict:
    return _load_yaml(ALGO_CONFIG_DIR / f'{algo}.yaml')


def seed_config(cfg: PipelineConfig, *, algo: str, stage: str, seed: int, learners: Sequence[str],
                log_dir: Path, logger: Mapping | None = None, init_actors: list[dict] | None = None,
                allow_continuous_adapter: bool = False, smoke: bool = False) -> dict:
    """The ``--load_config`` JSON for one algorithm, training stage and seed.

    A pair or joint stage needs ``init_actors``, one ``{path, sha256, obs_dim}`` entry per
    learner, and a prior must have none. ``logger`` is merged over the config's W&B settings
    and the algorithm's logger block. The four continuous algorithms are refused unless
    ``allow_continuous_adapter`` is true, and only their environment carries
    ``pipeline_lockstep.action_adapter: three_bin``. A ``smoke`` config of an off-policy algorithm
    (``OFF_POLICY_GROUPS``) also sets ``train.train_interval`` and ``train.warmup_steps`` from the smoke
    budget (``smoke_off_policy_schedule``); no other config does. Every off-policy config, real or smoke,
    sets ``eval.use_eval`` false; no on-policy config does. A config with ``entropy_schedules`` refuses a stage
    outside ``entropy_schedule_scope`` before any other check.
    """
    schedule = entropy_schedule_block(cfg, algo=algo, stage=stage)
    group = ALGORITHM_GROUPS.get(algo)
    if group is None:
        raise ValueError(f'unknown algorithm {algo!r}, choose from {sorted(ALGORITHM_GROUPS)}')
    if group == 'opt_in' and not allow_continuous_adapter:
        raise ValueError(f'{algo} acts on continuous actions and runs only behind the three-bin adapter; '
                         'pass allow_continuous_adapter (--allow-continuous-adapter) to use it')
    kind = stage_kind(stage)
    if kind not in ('prior', 'pair', 'joint'):
        raise ValueError(f'stage {stage!r} trains nothing, so it has no seed config')
    expected = stage_learners(cfg, stage)
    if tuple(learners) != expected:
        raise ValueError(f'learners {list(learners)} are not the learners of stage {stage}, {list(expected)}')
    if not _is_int(seed) or seed not in cfg.seeds:
        raise ValueError(f'seed {seed!r} is not one of the config seeds {list(cfg.seeds)}')

    algo_args = _algo_yaml(algo)
    section, model, train = algo_args['algo'], algo_args['model'], algo_args['train']
    if section.get('share_param') is not False:
        raise ValueError(f'{algo}.yaml sets algo.share_param to {section.get("share_param")!r}; the '
                         'pipeline gives each agent its own actor, so share_param must be false')
    hyper = cfg.shared_hyperparameters
    algo_args['seed'].update(seed_specify=True, seed=seed)
    section['gamma'] = hyper.gamma
    if algo in ENTROPY_ALGORITHMS:
        if 'entropy_coef' not in section:
            raise ValueError(f'{algo}.yaml has no algo.entropy_coef to set')
        section['entropy_coef'] = hyper.entropy_coef
    if schedule:
        section['entropy_schedules'] = schedule
    model['lr'] = hyper.lr
    if kind != 'prior' and algo in POLICY_LR_ALGORITHMS:
        model['lr'] = hyper.pair_lr if kind == 'pair' else hyper.joint_lr
    model['critic_lr'] = hyper.critic_lr

    budget = _training_budget(cfg, stage, smoke)
    train['n_rollout_threads'] = budget.n_rollout_threads
    train['episode_length'] = budget.episode_length
    train['num_env_steps'] = budget.updates * budget.episode_length * budget.n_rollout_threads
    if algo in ON_POLICY_ALGORITHMS:
        train['eval_interval'] = budget.eval_every_updates
        if kind != 'prior':
            train['actor_warmup_updates'] = budget.warmup_updates
    elif group in OFF_POLICY_GROUPS:
        # The off-policy runners validate every eval_interval environment steps of their
        # training loop, the same steps as eval_every_updates on-policy updates. The warm-up
        # stays in updates' worth of those steps (D7); had3qn takes none.
        train['eval_interval'] = budget.eval_every_updates * budget.episode_length * budget.n_rollout_threads
        if kind != 'prior':
            train['actor_warmup_updates'] = actor_warmup_updates_of(algo, budget)
        if smoke:
            # Only a smoke stage: it is too short to reach the yaml's random fill and training interval, so
            # it would never take a gradient step. A real stage keeps both yaml values.
            train.update(smoke_off_policy_schedule(budget, algo_args, algo=algo, stage=stage))
        # Fixed-month validation (set below) replaces the runner's legacy evaluation, the only reader of the
        # evaluation environments: off_policy_base_runner builds them when eval.use_eval is true, and only
        # eval() steps them, from the legacy branch that fixed-month validation pre-empts. Building them for
        # nothing was measured at about 4 GB and 64 to 75 s per seed for hasac and had3qn (Task 22a round 2: the
        # real 16-thread prior config, 12 evaluation threads, a loaded Mac), so an off-policy seed builds none.
        # The four opt-in algorithms take the same switch, with 20 evaluation threads in their yamls, and were
        # not measured.
        algo_args['eval']['use_eval'] = False
    algo_args['eval']['fixed_month_validation'] = _validation_block(cfg, budget, smoke)

    if kind == 'prior':
        if init_actors is not None:
            raise ValueError(f'init_actors is for pair and joint stages; {stage} starts from random weights')
    else:
        if not isinstance(init_actors, (list, tuple)):
            raise ValueError(f'init_actors is required for {stage}: one entry per learner, '
                             f'{len(learners)} here, not {init_actors!r}')
        train['init_actors'] = [copy.deepcopy(entry) for entry in init_actors]
        initial_actor_entries(algo_args, len(learners))
    if algo in ON_POLICY_ALGORITHMS:
        actor_warmup_updates(algo_args, supported=True)

    algo_args['logger'] = _logger_block(cfg, algo_args, logger, Path(log_dir), smoke)
    config = {
        'main_args': {'algo': algo, 'env': 'sustaindc'},
        'algo_args': algo_args,
        'env_args': pipeline_env_args(cfg, learners=learners, workload_file=cfg.traces.train, smoke=smoke,
                                      action_adapter=action_adapter_of(algo)),
    }
    try:
        # Return exactly what the file will hold: JSON types only, no NaN.
        return json.loads(json.dumps(config, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'the {stage} seed config is not plain JSON: {exc}') from None


# --- Entropy schedules ------------------------------------------------------------

def entropy_schedule_scope(cfg: PipelineConfig) -> tuple[str, ...]:
    """The stages a config with ``entropy_schedules`` may run: preflight, baselines and the listed priors.

    ``()`` for a config without the key, which may run every stage.
    """
    if not cfg.entropy_schedules:
        return ()
    return ('preflight', 'baselines',
            *(f'prior-{prior}' for prior in cfg.prior_order if prior in cfg.entropy_schedules))


def check_entropy_schedule_scope(cfg: PipelineConfig, stages: Sequence[str]) -> None:
    """``ValueError`` when ``cfg`` has ``entropy_schedules`` and a stage in ``stages`` lies outside its scope."""
    scope = entropy_schedule_scope(cfg)
    if not scope:
        return
    refused = [stage for stage in stages if stage not in scope]
    if refused:
        raise ValueError(f'entropy_schedules limits this config to {", ".join(scope)}, so {", ".join(refused)} '
                         f'cannot run. Pass --until-stage {scope[-1]}')


def entropy_schedule_block(cfg: PipelineConfig, *, algo: str, stage: str) -> dict[str, dict[str, float]]:
    """``algo.entropy_schedules`` for one seed config: ``{agent: {start, end}}``, or ``{}`` when none applies.

    Refuses a stage outside the scope for every algorithm. Inside it, only a listed prior of happo, haa2c or mappo
    gets a schedule; the other algorithms have no entropy coefficient to schedule.
    """
    if not cfg.entropy_schedules:
        return {}
    check_entropy_schedule_scope(cfg, (stage,))
    if algo not in ENTROPY_ALGORITHMS or not stage.startswith('prior-'):
        return {}
    prior = stage[len('prior-'):]
    schedule = cfg.entropy_schedules[prior]
    return {AGENT_OF_PRIOR[prior]: {'start': schedule.start, 'end': schedule.end}}


def entropy_schedule_record(cfg: PipelineConfig, *, algo: str, stage: str) -> dict | None:
    """What a selection record notes about the schedule: the config, what applied, and why nothing did. ``None``
    without ``entropy_schedules``."""
    if not cfg.entropy_schedules:
        return None
    applied = entropy_schedule_block(cfg, algo=algo, stage=stage)
    return {'config': {prior: {'start': schedule.start, 'end': schedule.end}
                       for prior, schedule in cfg.entropy_schedules.items()},
            'applied': applied,
            'note': None if algo in ENTROPY_ALGORITHMS
            else f'entropy_schedules has no effect: {algo} has no entropy setting'}


# --- Source digests -------------------------------------------------------------

# The physics part of a run's sources: what decides the numbers a simulator gives for the same actions. A prior taken
# with --priors-from is compared with this run on it (``physics_digests``). ``harl/configs/envs_cfgs/`` holds the
# environment yamls, so a run that hashed another one than this run's differs on it.
PHYSICS_PREFIXES = ('envs/', 'utils/', 'harl/envs/', 'data/', 'harl/configs/envs_cfgs/')
PHYSICS_FILES = ('sustaindc_env.py',)
_DIGEST_STAGE = 'source digests'


def _digest_stop(reason: str):
    """A ``PipelineStop`` for the source digests. Imported here, because ``pipeline.stages`` imports this module."""
    from pipeline.stages import PipelineStop
    return PipelineStop(_DIGEST_STAGE, reason)


def _heldout_name(cfg) -> str:
    """The held-out trace's file name, from ``cfg.traces.heldout`` only. A config without a readable one stops."""
    name = getattr(getattr(cfg, 'traces', None), 'heldout', None)
    if not isinstance(name, str) or not name or '/' in name or '\\' in name:
        raise _digest_stop('the config has no readable traces.heldout, so the held-out trace could not be kept out '
                           'of the digests')
    return name


def _env_yaml(root: Path, cfg) -> dict:
    """The environment yaml ``cfg.env_config`` names, parsed. One that cannot be read stops, naming it."""
    try:
        return _load_yaml(Path(root) / cfg.env_config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise _digest_stop(f'the environment yaml {cfg.env_config} cannot be read, so the files it names cannot be '
                           f'listed: {error}') from None


def _inside(key: str, name: str) -> str:
    """``name`` normalised to a path relative to the dc-rl root. A path outside the root stops, naming ``key``."""
    path = posixpath.normpath(str(name))
    if posixpath.isabs(path) or path == '..' or path.startswith('../'):
        raise _digest_stop(f'{key} names a data file outside dc-rl, which the source digests cannot follow')
    return path


def _job_data_files(root: Path, cfg, env: Mapping, heldout: str) -> list[tuple[str, str]]:
    """``(key, path)`` of each data file a job source names: the dataset manifest under ``data/Workload``,
    ``jobs.power_table`` and, for a generator dataset, the spec file its manifest records.

    Every name is checked against the held-out portion before anything is opened: ``jobs.portion_file`` or
    ``jobs.dataset`` naming it stops, and so does a manifest any of whose strings holds its name. A job source with
    no ``jobs`` block or no ``jobs.dataset`` stops, and so does a manifest that cannot be read. A manifest not yet
    written is skipped, as any missing file is here; preflight reports it. No stop prints the held-out name.
    """
    jobs = env.get('jobs')
    if not isinstance(jobs, Mapping):
        raise _digest_stop(f'{cfg.env_config} sets a job workload source but has no jobs block')
    for key in ('portion_file', 'dataset'):
        name = jobs.get(key)
        if isinstance(name, str) and PurePosixPath(posixpath.normpath(name)).name == heldout:
            raise _digest_stop(f'{cfg.env_config} names the held-out portion in jobs.{key}. No stage before the '
                               'final one may read it, so the environment yaml must name another file')
    dataset = jobs.get('dataset')
    if not isinstance(dataset, str) or not dataset:
        raise _digest_stop(f'{cfg.env_config} sets a job workload source but names no jobs.dataset, so its manifest '
                           'cannot be hashed')
    manifest_path = _inside('jobs.dataset', f'data/Workload/{dataset}')
    named = [('jobs.dataset', manifest_path)]
    power_table = jobs.get('power_table')
    if isinstance(power_table, str) and power_table:
        named.append(('jobs.power_table', power_table))
    if not (Path(root) / manifest_path).is_file():
        return named
    try:
        manifest = read_manifest(Path(root) / manifest_path)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        detail = str(error).replace(heldout, '<the held-out portion>')
        raise _digest_stop(f'the manifest jobs.dataset names cannot be read, so its names cannot be checked against '
                           f'the held-out portion: {detail}') from None
    if any(heldout in text for text in manifest_strings(manifest)):
        raise _digest_stop(f'the manifest {dataset} names the held-out portion. A manifest names only the training '
                           'portion, so prepare the dataset again')
    # Both are name checks only: the held-out file is never opened here. A job run trains on traces.train and the
    # final stage loads traces.heldout, which JobWorkloadManager._read_portion accepts only under this name pattern.
    if cfg.traces.train != manifest.training['file']:
        raise _digest_stop(f'traces.train is not the training portion the manifest {dataset} records, '
                           f'{manifest.training["file"]}. A job-source run trains on that portion, and no stage '
                           'before the final one may read the held-out portion')
    if re.fullmatch(re.escape(manifest.dataset_id) + r'-h-[0-9a-f]{12}\.csv\.gz', heldout) is None:
        raise _digest_stop(f'traces.heldout is not named like a held-out portion of dataset '
                           f'{manifest.dataset_id!r} ({manifest.dataset_id}-h-<12 hex digits>.csv.gz), so the final '
                           'stage could not load it')
    spec_file = manifest.provenance.get('spec_file') if manifest.kind == 'generator' else None
    if isinstance(spec_file, str) and spec_file:
        named.append(('generator spec_file', spec_file))
    return named


def _named_data_files(root: Path, cfg) -> list[str]:
    """Every data file a run of ``cfg`` reads, relative to ``root``, in a fixed order, never the held-out trace.

    The training trace, ``data/Workload/<cfg.traces.train>``, then the files ``cfg.env_config`` names, each key
    resolved as ``sustaindc_env.SustainDC`` resolves it, with ``EnvConfig``'s default for a key the yaml leaves out:

    * ``workload_file``, when the yaml names one, under ``data/Workload``; the pipeline trains on the training trace;
    * for a job ``workload.source``, the files ``_job_data_files`` lists: the dataset manifest, the power table and a
      generator's spec; the training portion is ``cfg.traces.train``;
    * the weather file of ``location``, ``utils_cf.obtain_paths``, under ``data/Weather``; PV reads the same file;
    * ``cintensity_file`` under ``data/CarbonIntensity``, or the location's own file when it is empty;
    * ``pricing.config_file``, relative to the dc-rl root, and for a ``time_series`` model the ``csv_file`` its
      parameter file names;
    * ``dc_config_file``, relative to ``utils/``.

    A file the yaml names that is the held-out trace stops, naming the key and never the file. So do a file outside
    dc-rl, a location the simulator does not know and a yaml that cannot be read.
    """
    heldout = _heldout_name(cfg)
    env = _env_yaml(root, cfg)
    defaults = EnvConfig.DEFAULT_CONFIG

    def value(key):
        return env.get(key, defaults[key])

    named = [('traces.train', f'data/Workload/{cfg.traces.train}')]
    if isinstance(env.get('workload_file'), str) and env['workload_file']:
        named.append(('workload_file', f'data/Workload/{env["workload_file"]}'))
    if workload_source_of(env) in JOB_SOURCES:
        named += _job_data_files(root, cfg, env, heldout)
    location = value('location')
    try:
        carbon_location, weather = obtain_paths(str(location))
    except ValueError:
        raise _digest_stop(f'location {location!r} in {cfg.env_config} names no weather file the simulator '
                           'knows') from None
    named.append(('location', f'data/Weather/{weather}'))
    carbon = value('cintensity_file')
    named.append(('cintensity_file', f'data/CarbonIntensity/{carbon}' if carbon
                  else f'data/CarbonIntensity/{carbon_location}_NG_&_avgCI.csv'))
    pricing = value('pricing')
    config_file = pricing.get('config_file') if isinstance(pricing, Mapping) else None
    if isinstance(config_file, str) and config_file:
        named.append(('pricing.config_file', config_file))
        if pricing.get('model') == 'time_series':
            try:
                parameters = _load_yaml(Path(root) / _inside('pricing.config_file', config_file))
            except (OSError, ValueError, yaml.YAMLError):
                parameters = {}
            if isinstance(parameters.get('csv_file'), str) and parameters['csv_file']:
                named.append(('pricing csv_file', parameters['csv_file']))
    dc_config = value('dc_config_file')
    if isinstance(dc_config, str) and dc_config:
        named.append(('dc_config_file', f'utils/{dc_config}'))

    names = []
    for key, name in named:
        path = _inside(key, name)
        if PurePosixPath(path).name == heldout:
            raise _digest_stop(f'{cfg.env_config} names the held-out trace in {key}. No stage before the final one '
                               'may read it, so the environment yaml must name another file')
        if path not in names:
            names.append(path)
    return names


def source_digests(root: Path, cfg) -> dict[str, str]:
    """SHA-256 of every source and data file a run of ``cfg`` depends on, by path relative to ``root``.

    The files are those ``SOURCE_GLOBS`` match, the environment yaml ``cfg.env_config`` names, and the data files
    ``_named_data_files`` lists for it. A name that matches nothing, such as a file not yet written, is skipped.
    The held-out trace, named by ``cfg.traces.heldout`` alone, is never hashed or opened, so no stage before the
    final one touches it.
    """
    root = Path(root)
    heldout = _heldout_name(cfg)
    names = _named_data_files(root, cfg)
    found = {}
    for pattern in SOURCE_GLOBS:
        for path in root.glob(pattern):
            if '__pycache__' not in path.parts and path.name != heldout and path.is_file():
                found[path.relative_to(root).as_posix()] = path
    for name in [cfg.env_config, *names]:
        path = root / name
        if path.is_file():
            found[name] = path
    return {name: sha256_file(found[name]) for name in sorted(found)}


def physics_digests(digests: Mapping[str, str], cfg, root: Path = ROOT) -> dict[str, str]:
    """The physics part of a source digest map: ``envs/``, ``utils/``, ``harl/envs/``, ``data/``, the environment
    yamls, ``sustaindc_env.py``, and the environment yaml of ``cfg`` and the data files it names wherever they sit."""
    named = set(_named_data_files(root, cfg)) | {cfg.env_config}
    return {path: digest for path, digest in digests.items()
            if path.startswith(PHYSICS_PREFIXES) or path in PHYSICS_FILES or path in named}
