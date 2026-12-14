"""Task 23: the three-bin adapter runs haddpg, hatd3, maddpg and matd3 through the pipeline.

The four continuous-action algorithms act on a Box action in [-1, 1]. Every SustainDC agent takes one of three
discrete actions. ``harl.utils.action_adapters.three_bin`` maps a value below -1/3 to action 0, a value above 1/3
to action 2 and anything else to action 1, so -1/3 and 1/3 map to 1. The pieces pinned here:

1. The environment. ``pipeline_lockstep.action_adapter: three_bin`` gives every learner the action space
   ``Box(-1, 1, (1,))``, and the wrapper quantizes each learner's action with ``three_bin`` before it acts. Partners
   and the reference simulator are unchanged, and without the key nothing changes at all. Stepping the adapter
   environment with continuous actions is the plain environment stepped with their bins.
2. The configs and the command line. ``seed_config`` writes the key only for the ``opt_in`` group, which it refuses
   without ``allow_continuous_adapter``. The four take the off-policy port's settings: ``eval_interval`` in
   environment steps, the D7 warm-up in a pair and the joint stage, no legacy evaluation environments, and the smoke
   schedule. ``--allow-continuous-adapter`` reaches every seed config the stages build, and a real or smoke run
   accepts the four with the flag and refuses them without it.
3. Validation. A validation actor plays ``three_bin`` of the policy's action with no exploration noise
   (``ThreeBinActor``) on the environment without the adapter, so the runner, the transfer gate and the month scorer
   use one rule, and the adapter is never applied twice.
4. Training. The D7 warm-up holds the actors and their target networks while the critics train. Under the pipeline's
   ``state_type: FP`` the continuous critics see every agent's view of a sample, so the joint actions are repeated once
   per view. A tiny real run of each algorithm trains and writes its validation events.

The two real-month tests share one pool of spawned processes (``_real_results``) and take about a quarter of an hour.
Nothing here imports wandb or opens a trace other than the training trace. Run standalone:
``python tests/test_continuous_adapter.py``.
"""
import contextlib
import copy
import csv
import dataclasses
import hashlib
import io
import json
import math
import multiprocessing
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from gymnasium import spaces

from tests._harness import run_module_tests
import train_pipeline
from harl.algorithms.actors import ALGO_REGISTRY
from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc.fixed_month_validation import ValidationCase, ValidationResult, month_steps
from harl.envs.sustaindc.pipeline_env import PIPELINE_AGENTS, make_pipeline_env, validate_pipeline_block
from harl.runners import RUNNER_REGISTRY
from pipeline import stages
from pipeline.config import (
    ALGORITHM_GROUPS,
    ROOT,
    THESIS_YAML,
    _training_budget,
    expected_last_event,
    load_pipeline_config,
    pipeline_env_args,
    seed_config,
    smoke_off_policy_schedule,
    stage_kind,
    stage_learners,
)
from pipeline.records import read_record, sha256_file, write_record

CFG = load_pipeline_config(ROOT / THESIS_YAML)
ADAPTER = ('haddpg', 'hatd3', 'maddpg', 'matd3')
DISCRETE = ('happo', 'hatrpo', 'haa2c', 'mappo', 'hasac', 'had3qn')
TRAINING_STAGES = ('prior-workload', 'prior-cooling', 'prior-battery', 'pair-workload-battery',
                   'pair-workload-cooling', 'pair-cooling-battery', 'joint')
_TRAINING_TRACE = 'Alibaba_CPU_Data_Hourly_1.csv'
_NATIVE = {'agent_ls': 43, 'agent_dc': 29, 'agent_bat': 32}
_PAIR = 'pair-workload-battery'
_PAIR_LEARNERS = ('agent_ls', 'agent_bat')
_WIDTH = 43
_FEBRUARY = ('february', 31)
_SCENARIO_SEED = 102
_ACTION_COLUMNS = {'agent_ls': 'action/ls', 'agent_dc': 'action/dc', 'agent_bat': 'action/bat'}
_LOG_DIR = Path(tempfile.gettempdir()) / 'task23-unused' / 'harl'
# Weight seeds and scale of the saved test networks. At this scale the noise-free action of each learner falls in
# more than one bin over a February of the real wrapper, so every check below can see a wrong bin (picked by probe).
_NET_SEEDS = {'agent_ls': 38, 'agent_dc': 12, 'agent_bat': 37}
_NET_SCALE = 0.2
_REAL_TIMEOUT_S = 5400
_REAL = {}


# --- Helpers ------------------------------------------------------------------------------------

def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as error:
        return error
    raise AssertionError(f'expected {exc_type.__name__} from {getattr(fn, "__name__", fn)}')


@contextlib.contextmanager
def _patched(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def _box(width):
    return spaces.Box(-np.inf, np.inf, (width,), np.float32)


def _init(learners, root=None):
    """Placeholder ``init_actors`` entries at the learners' native widths, as a dry run writes them."""
    return [{'path': f'placeholder/actor_agent{index}.pt', 'sha256': f'{index + 1:x}' * 64,
             'obs_dim': _NATIVE[agent]} for index, agent in enumerate(learners)]


def _seed(algo, stage, *, smoke=False, allow=True, init=None, cfg=CFG, seed=1):
    learners = list(stage_learners(cfg, stage))
    if init is None and stage_kind(stage) != 'prior':
        init = _init(learners)
    return seed_config(cfg, algo=algo, stage=stage, seed=seed, learners=learners, log_dir=_LOG_DIR,
                       init_actors=init, allow_continuous_adapter=allow, smoke=smoke)


def _env_args(learners, *, adapter=None):
    """The pipeline environment on the training trace, with the adapter key when asked; any other trace is refused."""
    args = pipeline_env_args(CFG, learners=list(learners), workload_file=CFG.traces.train, smoke=False)
    if args['workload_file'] != _TRAINING_TRACE:
        raise RuntimeError(f'refusing workload_file {args["workload_file"]!r}')
    if adapter is not None:
        args['pipeline_lockstep']['action_adapter'] = adapter
    return args


def _adapter_algo_args(algo, *, stage='prior-battery', init=None):
    return _seed(algo, stage, init=init)['algo_args']


def _adapter_agent(algo, agent_name, *, seed=None):
    """A fresh ``algo`` agent at ``agent_name``'s native width, on the adapter's action space."""
    from harl.utils.action_adapters import three_bin_space

    algo_args = _adapter_algo_args(algo)
    torch.manual_seed(_NET_SEEDS[agent_name] if seed is None else seed)
    agent = ALGO_REGISTRY[algo]({**algo_args['model'], **algo_args['algo']}, _box(_NATIVE[agent_name]),
                                three_bin_space())
    with torch.no_grad():
        for parameter in agent.actor.parameters():
            parameter.normal_(0.0, _NET_SCALE)
    return agent


def _save(agent, agent_name, path):
    """``agent``'s policy saved as the runners save ``actor_agent<i>.pt``; its init entry."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agent.actor.state_dict(), path)
    return {'path': str(path), 'sha256': sha256_file(path), 'obs_dim': _NATIVE[agent_name]}


def _saved(algo, learners, directory, *, seeds=None):
    """One saved network per learner, in learner order: ``(entries, agents)``."""
    entries, agents = [], []
    for index, name in enumerate(learners):
        agent = _adapter_agent(algo, name, seed=None if seeds is None else seeds[index])
        entries.append(_save(agent, name, Path(directory) / f'actor_agent{index}.pt'))
        agents.append(agent)
    return entries, agents


def _noise_free_bins(agent, native_obs):
    """``three_bin`` of ``agent``'s policy output with no noise, computed here from the network itself."""
    from harl.utils.action_adapters import three_bin

    with torch.no_grad():
        values = agent.actor(torch.as_tensor(np.asarray(native_obs, dtype=np.float32)))
    return [three_bin(float(value)) for value in values.reshape(-1)]


def _digest(module_or_state):
    state = module_or_state.state_dict() if hasattr(module_or_state, 'state_dict') else module_or_state
    hasher = hashlib.sha256()
    for key in sorted(state):
        hasher.update(key.encode())
        hasher.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def _file_digest(path):
    return _digest(torch.load(path, weights_only=True))


def _same(left, right, where='value'):
    """Exact equality of nested results: arrays by value and dtype, floats bit for bit, NaN equal to NaN."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        left, right = np.asarray(left), np.asarray(right)
        assert left.shape == right.shape and left.dtype == right.dtype, (where, left.shape, right.shape)
        assert np.array_equal(left, right, equal_nan=left.dtype.kind == 'f'), where
    elif isinstance(left, dict):
        assert isinstance(right, dict) and sorted(left) == sorted(right), (where, sorted(left), sorted(right))
        for key in left:
            _same(left[key], right[key], f'{where}.{key}')
    elif isinstance(left, (list, tuple)):
        assert isinstance(right, (list, tuple)) and len(left) == len(right), where
        for index, (a, b) in enumerate(zip(left, right)):
            _same(a, b, f'{where}[{index}]')
    elif isinstance(left, float) and isinstance(right, float) and math.isnan(left):
        assert math.isnan(right), where
    else:
        assert type(left) is type(right) and left == right, (where, left, right)


# --- 1. The adapter itself ------------------------------------------------------------------------

def test_three_bin_boundaries():
    from harl.utils.action_adapters import ACTION_ADAPTERS, three_bin, three_bin_space, three_bins

    assert ACTION_ADAPTERS == ('three_bin',)
    # The brief's points: the edges map to the middle bin.
    assert three_bin(-1 / 3) == 1 and three_bin(1 / 3) == 1
    assert three_bin(-0.34) == 0 and three_bin(0.34) == 2
    # The whole line, and the neighbours of each edge on both sides.
    for value, expected in ((-1.0, 0), (-0.5, 0), (0.0, 1), (0.2, 1), (-0.2, 1), (0.5, 2), (1.0, 2),
                            (np.nextafter(-1 / 3, -1.0), 0), (np.nextafter(-1 / 3, 0.0), 1),
                            (np.nextafter(1 / 3, 0.0), 1), (np.nextafter(1 / 3, 1.0), 2),
                            (-math.inf, 0), (math.inf, 2)):
        got = three_bin(value)
        assert type(got) is int and got == expected, (value, got, expected)
    # A float32 action is compared as the number it is: float32(1/3) lies above 1/3, so it is action 2.
    assert float(np.float32(1 / 3)) > 1 / 3 and three_bin(np.float32(1 / 3)) == 2
    assert float(np.float32(-1 / 3)) < -1 / 3 and three_bin(np.float32(-1 / 3)) == 0
    assert three_bin(np.float32(0.3333333)) == 1
    # NaN is in no bin.
    for bad in (math.nan, np.float32('nan')):
        _raises(ValueError, three_bin, bad)
    # The many-value form is the one-value form, element by element, whatever the array's shape and dtype.
    values = np.concatenate([np.linspace(-1.0, 1.0, 601), [-1 / 3, 1 / 3, -0.34, 0.34]])
    for dtype in (np.float32, np.float64):
        cast = values.astype(dtype)
        got = three_bins(cast.reshape(-1, 1))
        assert got == tuple(three_bin(value) for value in cast), dtype
        assert all(type(item) is int for item in got)
    assert three_bins(np.zeros((0, 1), np.float32)) == ()
    # The adapter's action space: a fresh Box(-1, 1, (1,)) each time, so seeding one never touches another.
    space, other = three_bin_space(), three_bin_space()
    assert isinstance(space, spaces.Box) and space.shape == (1,) and space.dtype == np.float32
    assert float(space.low[0]) == -1.0 and float(space.high[0]) == 1.0
    assert space is not other and space == other


# --- 2. The environment ---------------------------------------------------------------------------

def _random_actions(steps, count, seed):
    """Continuous actions in [-1, 1], with the edges and their float32 neighbours in the first intervals."""
    values = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(steps, count)).astype(np.float32)
    edges = [-1.0, 1.0, 0.0, -1 / 3, 1 / 3, -0.34, 0.34, np.float32(1 / 3), np.float32(-1 / 3), 0.3333333]
    for index, value in enumerate(edges):
        values[index % steps, index % count] = value
    return values


def _play(env, actions, *, bins):
    """Reset on February at the scenario seed and play every interval; the whole trajectory.

    ``bins`` plays ``three_bin`` of each continuous action, as integers, on an environment without the adapter.
    """
    from harl.utils.action_adapters import three_bins

    trajectory = []
    with _quiet():
        obs, share, avail = env.reset(seed=_SCENARIO_SEED, options={'init_day': _FEBRUARY[1], 'init_hour': 0})
        trajectory.append(('reset', obs, share))
        for row in actions:
            given = np.asarray(three_bins(row), dtype=np.int64).reshape(-1, 1) if bins else row.reshape(-1, 1)
            if 'agent_bat' in env.agents:
                early = given[:-1] if len(given) > 1 else np.zeros((0, 1), dtype=np.int64)
                trajectory.append(('begin', env.begin_step(early)))
            obs, share, rewards, dones, infos, _ = env.step(given)
            trajectory.append(('step', obs, share, rewards, dones, infos))
    return trajectory


def test_box_action_space_with_adapter():
    from harl.envs.sustaindc.pipeline_env import pipeline_action_adapter, validation_env_args
    from harl.utils.action_adapters import three_bins

    # Each partner kind is a rule partner in one of these stages, and each uses more than one action there.
    partner_actions = {}
    for stage in ('prior-workload', 'prior-battery', _PAIR, 'pair-cooling-battery', 'joint'):
        learners = stage_learners(CFG, stage)
        plain_args, adapter_args = _env_args(learners), _env_args(learners, adapter='three_bin')
        # The block is the same block with or without the key, and the key reads back.
        assert validate_pipeline_block(adapter_args) == validate_pipeline_block(plain_args)
        assert dataclasses.asdict(validate_pipeline_block(adapter_args)) == \
            dataclasses.asdict(validate_pipeline_block(plain_args))
        assert pipeline_action_adapter(adapter_args) == 'three_bin' and pipeline_action_adapter(plain_args) is None
        # Validation plays the environment without the adapter; without one the arguments come back as they are.
        before = copy.deepcopy(adapter_args)
        stripped = validation_env_args(adapter_args)
        assert stripped == plain_args and adapter_args == before
        assert validation_env_args(plain_args) is plain_args
        with _quiet():
            plain, adapter = make_pipeline_env(plain_args), make_pipeline_env(adapter_args)
        try:
            # Each learner acts on Box(-1, 1, (1,)); nothing else about the spaces changes.
            assert [type(space) for space in plain.action_space] == [spaces.Discrete] * len(learners)
            assert all(space.n == 3 for space in plain.action_space) and plain.discrete is True
            assert plain.get_avail_actions() == [[1, 1, 1]] * len(learners)
            for space in adapter.action_space:
                assert isinstance(space, spaces.Box) and space.shape == (1,) and space.dtype == np.float32
                assert float(space.low[0]) == -1.0 and float(space.high[0]) == 1.0
            assert len({id(space) for space in adapter.action_space}) == len(learners), 'one space per learner'
            assert adapter.discrete is False and adapter.get_avail_actions() is None
            assert adapter.observation_space == plain.observation_space
            assert adapter.share_observation_space == plain.share_observation_space
            assert adapter.agents == plain.agents and dict(adapter.block.partners) == dict(plain.block.partners)
            # Continuous actions on the adapter are their bins on the plain environment, interval for interval,
            # partners and the reference simulator included.
            actions = _random_actions(24, len(learners), seed=7 + len(learners))
            got, want = _play(adapter, actions, bins=False), _play(plain, actions, bins=True)
            _same(got, want, stage)
            applied = [entry[5][0]['pipeline_actions'] for entry in got if entry[0] == 'step']
            for row, actions_applied in zip(actions, applied):
                assert [actions_applied[name] for name in learners] == list(three_bins(row)), (stage, row)
            for name in adapter.block.partners:
                partner_actions.setdefault(name, set()).update(actions_applied[name] for actions_applied in applied)
            seen = {tuple(three_bins(row)) for row in actions}
            assert all(len({bins[index] for bins in seen}) == 3 for index in range(len(learners))), stage
            # The adapter takes continuous actions only: integer actions are bins already, and NaN is no action.
            with _quiet():
                adapter.reset(seed=_SCENARIO_SEED, options={'init_day': _FEBRUARY[1], 'init_hour': 0})
            ints = np.ones((len(learners), 1), dtype=np.int64)
            nan = np.full((len(learners), 1), np.nan, dtype=np.float32)
            floats = np.zeros((len(learners), 1), dtype=np.float32)
            if 'agent_bat' in learners:
                if len(learners) > 1:
                    error = _raises(ValueError, adapter.begin_step, ints[:-1])
                    assert 'continuous' in str(error) and 'validation_env_args' in str(error), str(error)
                    _raises(ValueError, adapter.begin_step, nan[:-1])
                    assert adapter._pending is None, 'a refused begin_step must leave the interval unstarted'
                with _quiet():
                    adapter.begin_step(floats[:-1] if len(learners) > 1 else np.zeros((0, 1), dtype=np.int64))
            error = _raises(ValueError, adapter.step, ints)
            assert 'continuous' in str(error) and 'validation_env_args' in str(error), str(error)
            _raises(ValueError, adapter.step, nan)
        finally:
            plain.close()
            adapter.close()
    # A partner that acted on its bin would show: every partner kind used more than one action above.
    assert sorted(partner_actions) == sorted(PIPELINE_AGENTS), partner_actions
    assert all(len(actions) > 1 for actions in partner_actions.values()), partner_actions
    # An unknown adapter is refused by name, and so is one of the wrong type.
    args = _env_args(_PAIR_LEARNERS)
    for bad in ('five_bin', 'THREE_BIN', '', 3, True, None, ['three_bin']):
        args['pipeline_lockstep']['action_adapter'] = bad
        error = _raises(ValueError, validate_pipeline_block, args)
        assert 'pipeline_lockstep.action_adapter' in str(error) and 'three_bin' in str(error), (bad, str(error))
    args['pipeline_lockstep']['action_adapter'] = 'three_bin'
    args['pipeline_lockstep']['extra'] = 1
    assert 'pipeline_lockstep.extra is unknown' in str(_raises(ValueError, validate_pipeline_block, args))


# --- 3. Configs, the command line and the stages -------------------------------------------------

def test_refused_without_flag():
    for algo in ADAPTER:
        assert ALGORITHM_GROUPS[algo] == 'opt_in', algo
        for stage in TRAINING_STAGES:
            error = _raises(ValueError, _seed, algo, stage, allow=False)
            assert 'allow_continuous_adapter' in str(error) and algo in str(error), str(error)
            for smoke in (False, True):
                block = _seed(algo, stage, smoke=smoke)['env_args']['pipeline_lockstep']
                assert block['action_adapter'] == 'three_bin', (algo, stage, smoke)
                validate_pipeline_block(_seed(algo, stage, smoke=smoke)['env_args'])
    # The six discrete algorithms never carry the key, flag or not.
    for algo in DISCRETE:
        for stage in TRAINING_STAGES:
            for allow in (False, True):
                assert 'action_adapter' not in _seed(algo, stage, allow=allow)['env_args']['pipeline_lockstep']
    # The command line: without the flag, a usage error in a real run and a dry run alike; with it, accepted.
    for algo in ADAPTER:
        for dry_run in (False, True):
            error = _raises(train_pipeline.UsageError, train_pipeline.parse_algos, algo,
                            allow_continuous_adapter=False, dry_run=dry_run)
            assert '--allow-continuous-adapter' in str(error) and algo in str(error), str(error)
            assert train_pipeline.parse_algos(algo, allow_continuous_adapter=True, dry_run=dry_run) == [algo]
        assert train_pipeline.parse_algos(f'happo,{algo},hasac', allow_continuous_adapter=True) == \
            ['happo', algo, 'hasac']
    assert 'opt_in' not in train_pipeline._PENDING, train_pipeline._PENDING
    from tests.test_train_pipeline_cli import SMOKE_ARGS, _env as _cli_env, _expect_code

    with _cli_env() as env:
        for algo in ADAPTER:
            out = _expect_code(env, 2, '--algo', algo, *SMOKE_ARGS)
            assert '--allow-continuous-adapter' in out and algo in out, out
            out = _expect_code(env, 2, '--algo', f'happo,{algo}', *SMOKE_ARGS)
            assert '--allow-continuous-adapter' in out, out
            assert not env.results.exists(), 'a refused algorithm still created a run'
        for algo in ADAPTER:
            out = _expect_code(env, 0, '--algo', algo, '--allow-continuous-adapter', *SMOKE_ARGS)
            assert 'cannot run yet' not in out and 'not built yet' not in out, out
        assert env.results.exists()


def test_adapter_seed_configs_take_the_off_policy_schedule():
    from harl.runners.off_policy_base_runner import check_validation_interval, off_policy_actor_warmup_steps

    for algo in ADAPTER:
        yaml_train = _seed(algo, 'prior-battery', smoke=False)['algo_args']['train']
        for stage in TRAINING_STAGES:
            kind = stage_kind(stage)
            for smoke in (False, True):
                where = (algo, stage, 'smoke' if smoke else 'real')
                algo_args = _seed(algo, stage, smoke=smoke)['algo_args']
                train, budget = algo_args['train'], _training_budget(CFG, stage, smoke)
                unit = budget.episode_length * budget.n_rollout_threads
                # eval_interval counts environment steps, as for hasac and had3qn, and is whole updates.
                assert train['eval_interval'] == budget.eval_every_updates * unit, where
                assert check_validation_interval(train) == unit, where
                # D7's warm-up in a pair and the joint stage, none in a prior.
                if kind == 'prior':
                    assert 'actor_warmup_updates' not in train, where
                else:
                    assert train['actor_warmup_updates'] == budget.warmup_updates > 0, where
                    assert off_policy_actor_warmup_steps(algo_args, algo=algo) == budget.warmup_updates * unit, where
                    updates = stages._total_updates({'algo_args': algo_args})
                    every = budget.eval_every_updates
                    assert stages._warmup_updates_validated(stage, algo, train, updates) == \
                        list(range(every, budget.warmup_updates + 1, every)), where
                assert expected_last_event(CFG, stage=stage, smoke=smoke, algo=algo) == \
                    budget.updates // budget.eval_every_updates - \
                    (0 if kind == 'prior' else budget.warmup_updates // budget.eval_every_updates), where
                # No legacy evaluation environments, and the smoke schedule in smoke configs only.
                assert algo_args['eval']['use_eval'] is False, where
                schedule = {key: train[key] for key in ('train_interval', 'warmup_steps')}
                if smoke:
                    assert schedule == smoke_off_policy_schedule(budget, algo_args, algo=algo, stage=stage), where
                else:
                    assert schedule == {key: yaml_train[key] for key in schedule} == \
                        {'train_interval': 50, 'warmup_steps': 10000}, where
    # The thesis numbers, written out once.
    joint = _seed('maddpg', 'joint')['algo_args']['train']
    assert (joint['eval_interval'], joint['actor_warmup_updates'], joint['num_env_steps']) == (163840, 20, 1966080)
    assert stages._warmup_updates_validated('joint', 'maddpg', joint, 120) == [10, 20]


def _stage_ctx(algo, root, *, allow, smoke=False):
    return stages.PipelineContext(
        run_root=Path(root), algo_dir=Path(root) / algo, cfg=CFG, algo=algo, console=None,
        tracker=SimpleNamespace(group='task23-run', mode='disabled'), manifest=None, smoke=smoke, workers=1,
        continue_on_unready_prior=False, priors_from=None, trainer=(), allow_continuous_adapter=allow)


def test_the_command_line_and_the_stages_hand_the_flag_to_every_seed_config():
    from tests.test_train_pipeline_cli import SMOKE_ARGS, _env as _cli_env, _expect_code

    # The command line puts the flag on the context every stage reads.
    seen = []
    real = train_pipeline.build_pipeline_stages

    def capture(ctx, **seams):
        seen.append((ctx.algo, ctx.allow_continuous_adapter))
        return real(ctx, **seams)

    with _cli_env() as env, _patched(train_pipeline, 'build_pipeline_stages', capture):
        _expect_code(env, 0, '--algo', 'maddpg', '--allow-continuous-adapter', *SMOKE_ARGS)
        _expect_code(env, 0, '--algo', 'happo', *SMOKE_ARGS)
        _expect_code(env, 0, '--algo', 'hasac', '--allow-continuous-adapter', *SMOKE_ARGS)
    assert seen == [('maddpg', True), ('happo', False), ('hasac', True)], seen
    # Every seed config a stage builds, and the scoring config, carry the adapter for the four.
    root = Path(tempfile.mkdtemp(prefix='task23-ctx-'))
    try:
        for algo in ADAPTER:
            for smoke in (False, True):
                ctx = _stage_ctx(algo, root, allow=True, smoke=smoke)
                for stage in TRAINING_STAGES:
                    learners = stage_learners(CFG, stage)
                    init = None if stage_kind(stage) == 'prior' else _init(learners)
                    configs = stages._build_configs(ctx, stage, init_actors=init, reference_lines=None)
                    assert sorted(configs) == sorted(CFG.seeds), (algo, stage)
                    for seed, item in configs.items():
                        assert item.config['env_args']['pipeline_lockstep']['action_adapter'] == 'three_bin'
                        assert item.config == json.loads(item.data), (algo, stage, seed)
                assert stages._scoring_seed_config(ctx)['env_args']['pipeline_lockstep']['action_adapter'] == \
                    'three_bin'
                assert stages._actor_class(ctx) == 'DeterministicPolicy', algo
            without = _stage_ctx(algo, root, allow=False)
            error = _raises(ValueError, stages._build_configs, without, 'prior-battery', init_actors=None,
                            reference_lines=None)
            assert 'allow_continuous_adapter' in str(error), str(error)
            _raises(ValueError, stages._scoring_seed_config, without)
        # The flag changes nothing for a discrete algorithm.
        for algo in ('happo', 'hasac'):
            for stage in ('prior-battery', _PAIR):
                learners = stage_learners(CFG, stage)
                init = None if stage_kind(stage) == 'prior' else _init(learners)
                built = [stages._build_configs(_stage_ctx(algo, root, allow=allow), stage, init_actors=init,
                                               reference_lines=None) for allow in (False, True)]
                assert {seed: item.data for seed, item in built[0].items()} == \
                    {seed: item.data for seed, item in built[1].items()}, (algo, stage)
            assert stages._actor_class(_stage_ctx(algo, root, allow=True)) == \
                stages._actor_class(_stage_ctx(algo, root, allow=False))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_compare_puts_adapter_algos_in_their_own_table():
    from pipeline.report import compare
    from tests.test_pipeline_final import _final_rig, _snapshot, _workspace
    from tests.test_pipeline_report import _clone_algo, _run_chain, _section, _tables, _usd, _verdict_total

    def ranked(text):
        _, discrete_body = _section(text, 'Discrete algorithms')
        _, optin_body = _section(text, 'Opt-in algorithms')
        return discrete_body, optin_body

    with _workspace() as ws:
        for algo, joint_base in (('happo', 85500.0), ('mappo', 85000.0)):
            with _final_rig(workspace=ws, algo=algo) as rig:
                rig.bases[('joint', 'heldout')] = joint_base
                _run_chain(rig)
        _clone_algo(ws, 'happo', 'hasac', delta_c=-1000.0)                      # a discrete algorithm, ranked first
        before_adapters = compare(ws.base, 'run')
        discrete_before, optin_before = ranked(before_adapters)
        assert 'No algorithm of this group has a verified final stage in this run.' in optin_before
        # All four adapter algorithms, each billing less than every discrete one.
        for algo, delta_c in (('matd3', -9000.0), ('haddpg', -12000.0), ('maddpg', -10500.0), ('hatd3', -15000.0)):
            _clone_algo(ws, 'happo', algo, delta_c=delta_c)
        snapshot = _snapshot(ws.base)
        text = compare(ws.base, 'run')
        assert _snapshot(ws.base) == snapshot, 'compare writes nothing'
    discrete_body, optin_body = ranked(text)
    (_, discrete), = _tables(discrete_body)
    (_, optin), = _tables(optin_body)
    # The adapter algorithms rank among themselves, lowest bill first, with ranks of their own.
    assert [row['Algorithm'] for row in optin] == ['hatd3', 'haddpg', 'maddpg', 'matd3'], optin
    assert [row['Rank'] for row in optin] == ['1', '2', '3', '4']
    # The discrete table is exactly what it was before they arrived, although every adapter bill is lower.
    assert discrete_body == discrete_before, 'adding adapter algorithms moved the discrete table'

    def dollars(row):
        return float(row['Joint four months'].replace('$', '').replace(',', ''))

    assert sorted(row['Algorithm'] for row in discrete) == ['happo', 'hasac', 'mappo']
    assert [row['Rank'] for row in discrete] == ['1', '2', '3']
    for table in (discrete, optin):
        assert [dollars(row) for row in table] == sorted(dollars(row) for row in table), table
    assert not {row['Algorithm'] for row in discrete} & set(ADAPTER)
    assert not {row['Algorithm'] for row in optin} & set(DISCRETE)
    assert 'never against the discrete algorithms' in '\n'.join(optin_body)
    assert max(dollars(row) for row in optin) < min(dollars(row) for row in discrete)
    assert '## Not ranked' not in text


# --- 4. Validation actors, the gate and the scorer ------------------------------------------------

def _probe_obs(agent_name, count=300, seed=19):
    """Random native observations, zero-padded to the pair's width."""
    native = np.random.default_rng(seed).normal(0.0, 3.0, size=(count, _NATIVE[agent_name])).astype(np.float32)
    return native, np.concatenate([native, np.zeros((count, _WIDTH - native.shape[1]), np.float32)], axis=1)


def _rng_states():
    import random
    return random.getstate(), repr(np.random.get_state()), torch.get_rng_state()


def _check_three_bin_acts(actor, agent, agent_name, padded, native):
    """``actor`` plays three_bin of the noise-free action, draws nothing and passes the state back."""
    expected = _noise_free_bins(agent, native)
    before = _rng_states()
    for row in range(len(padded)):
        action, state = actor.act(padded[row:row + 1], np.zeros((1, 1, 1), np.float32), np.ones((1, 1), np.float32),
                                  None, deterministic=True)
        assert action.dtype == torch.int64 and tuple(action.shape) == (1, 1), action
        assert int(action.reshape(-1)[0]) == expected[row], (agent_name, row)
        assert tuple(state.shape) == (1, 1, 1)
    after = _rng_states()
    assert before[0] == after[0] and before[1] == after[1] and torch.equal(before[2], after[2]), \
        'a validation act drew random numbers'
    return expected


def test_validation_actor_plays_three_bin_of_the_noise_free_action():
    from harl.utils.action_adapters import three_bin_space
    from harl.utils.pretrained_actors import (
        CONTINUOUS_ADAPTER_ALGORITHMS, OffPolicyObservationSlice, ThreeBinActor, build_initial_off_policy_agent,
        build_validation_actor, validation_actor, validation_network, validation_state_shape)

    assert CONTINUOUS_ADAPTER_ALGORITHMS == ADAPTER == \
        tuple(name for name, group in ALGORITHM_GROUPS.items() if group == 'opt_in')
    root = Path(tempfile.mkdtemp(prefix='task23-actor-'))
    try:
        for algo in ADAPTER:
            algo_args = _adapter_algo_args(algo)
            assert 'recurrent_n' not in algo_args['model']
            assert validation_state_shape(algo, algo_args) == (1, 1), algo
            entries, agents = _saved(algo, _PAIR_LEARNERS, root / algo)
            for index, (entry, agent, name) in enumerate(zip(entries, agents, _PAIR_LEARNERS)):
                # The rule on a live agent.
                actor = validation_actor(agent, algo=algo)
                assert type(actor) is ThreeBinActor and actor.agent is agent and validation_network(actor) is agent.actor
                native, _ = _probe_obs(name)
                bins = _check_three_bin_acts(actor, agent, name, native, native)
                assert len(set(bins)) == 3, (algo, name, sorted(set(bins)))
                error = _raises(ValueError, actor.act, native[:1], np.zeros((1, 1, 1), np.float32),
                                np.ones((1, 1), np.float32), None, deterministic=False)
                assert 'deterministic' in str(error)
                # Built from its file inside the pair's observation, given the discrete action space the gate and the
                # scorer pass: the policy is the saved one, on the adapter's space, sliced when narrower.
                for given in (spaces.Discrete(3), three_bin_space()):
                    built = build_validation_actor(entry, index=index, algo=algo, algo_args=algo_args,
                                                   obs_space=_box(_WIDTH), act_space=given, device=torch.device('cpu'))
                    assert type(built) is ThreeBinActor and type(built.agent) is ALGO_REGISTRY[algo], algo
                    network = validation_network(built)
                    assert isinstance(network, OffPolicyObservationSlice) is (_NATIVE[name] < _WIDTH), (algo, name)
                    assert _digest(network) == _file_digest(entry['path'])
                    assert float(built.agent.low[0]) == -1.0 and float(built.agent.high[0]) == 1.0
                    native, padded = _probe_obs(name, seed=29)
                    _check_three_bin_acts(built, agent, name, padded, native)
                for wrong in (spaces.Discrete(5), spaces.Box(-2.0, 2.0, (1,), np.float32), spaces.Box(-1, 1, (2,))):
                    _raises(ValueError, build_validation_actor, entry, index=index, algo=algo, algo_args=algo_args,
                            obs_space=_box(_WIDTH), act_space=wrong, device=torch.device('cpu'))
                # The warm-start builder refreshes the target policy from the saved one, sliced the same way.
                warm = build_initial_off_policy_agent(entry, index=index, algo=algo, algo_args=algo_args,
                                                      obs_space=_box(_WIDTH), act_space=three_bin_space(),
                                                      device=torch.device('cpu'))
                assert _digest(warm.actor) == _digest(warm.target_actor) == _file_digest(entry['path'])
                assert isinstance(warm.target_actor, OffPolicyObservationSlice) is (_NATIVE[name] < _WIDTH)
                assert all(not parameter.requires_grad for parameter in warm.target_actor.parameters())
                _, padded = _probe_obs(name, seed=31)
                with torch.no_grad():
                    assert torch.equal(warm.get_actions(padded, False), warm.actor(torch.as_tensor(padded)))
            # Another algorithm's agent is never driven by this rule.
            other = 'hasac'
            hasac_args = _seed(other, 'prior-battery')['algo_args']
            hasac = ALGO_REGISTRY[other]({**hasac_args['model'], **hasac_args['algo']}, _box(32), spaces.Discrete(3))
            assert algo in str(_raises(ValueError, validation_actor, hasac, algo=algo))
            assert 'hasac' in str(_raises(ValueError, validation_actor, agents[0], algo='hasac'))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _accelerator():
    """A device other than the CPU when this machine has one, else the CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _module_tensors(module):
    """Every tensor ``module`` holds: parameters, buffers and plain tensor attributes such as ``scale``."""
    for sub in module.modules():
        yield from sub.parameters(recurse=False)
        yield from sub.buffers(recurse=False)
        yield from (value for value in vars(sub).values() if isinstance(value, torch.Tensor))


def _live_adapter_agents(algo, device):
    """The pair's training agents on ``device``, each policy sliced to its native width as the runner builds it."""
    from harl.utils.action_adapters import three_bin_space
    from harl.utils.pretrained_actors import OffPolicyObservationSlice

    algo_args = _adapter_algo_args(algo)
    agents = []
    for name in _PAIR_LEARNERS:
        torch.manual_seed(_NET_SEEDS[name])
        agent = ALGO_REGISTRY[algo]({**algo_args['model'], **algo_args['algo']}, _box(_NATIVE[name]),
                                    three_bin_space(), device)
        with torch.no_grad():
            for parameter in agent.actor.parameters():
                parameter.normal_(0.0, _NET_SCALE)
        if _NATIVE[name] < _WIDTH:
            agent.actor = OffPolicyObservationSlice(agent.actor, _NATIVE[name])
        agents.append(agent)
    return agents


def _training_state(agents):
    return [(_digest(agent.actor), _digest(agent.target_actor), agent.tpdv['device'],
             [(id(p), p.device) for p in agent.actor.parameters()]) for agent in agents]


def test_runner_validation_actors_play_a_cpu_copy_and_leave_the_training_policy_alone():
    from harl.runners.off_policy_base_runner import OffPolicyBaseRunner
    from harl.utils.pretrained_actors import ThreeBinActor, validation_actor, validation_network

    device, cpu = _accelerator(), torch.device('cpu')
    print('accelerator', device, flush=True)
    for algo in ADAPTER:
        live = _live_adapter_agents(algo, device)
        before = _training_state(live)
        runner = SimpleNamespace(actor=live, args={'algo': algo}, device=device)
        actors = OffPolicyBaseRunner._validation_actors(runner)
        assert len(actors) == len(live)
        for agent, actor, name in zip(live, actors, _PAIR_LEARNERS):
            assert type(actor) is ThreeBinActor, algo
            # The validation actor plays a CPU copy, never the training agent or its network.
            copied = validation_network(actor)
            assert actor.agent is not agent and copied is not agent.actor, (algo, name)
            assert actor.agent.tpdv['device'] == cpu, (algo, name, actor.agent.tpdv)
            assert all(tensor.device == cpu for tensor in _module_tensors(copied)), (algo, name)
            assert all(getattr(actor.agent, key).device == cpu for key in ('low', 'high', 'scale', 'mean')), algo
            assert not {id(p) for p in copied.parameters()} & {id(p) for p in agent.actor.parameters()}
            assert _digest(copied) == _digest(agent.actor), (algo, name)
            # It acts as three_bin of the noise-free output of that CPU network and draws nothing.
            _, padded = _probe_obs(name, seed=37)
            _check_three_bin_acts(actor, SimpleNamespace(actor=copied), name, padded, padded)
        # The training policy keeps its device, its parameter objects and its weights.
        assert _training_state(live) == before, algo
        assert all(p.device.type == device.type for agent in live for p in agent.actor.parameters()), algo
        # A later training update does not reach an earlier validation actor's copy.
        copied_digest = _digest(validation_network(actors[0]))
        with torch.no_grad():
            next(live[0].actor.parameters()).add_(1.0)
        assert _digest(validation_network(actors[0])) == copied_digest != _digest(live[0].actor), algo
    # The discrete algorithms keep driving their live networks, exactly as before.
    for algo in ('hasac', 'had3qn'):
        args = _seed(algo, 'prior-battery')['algo_args']
        agents = [ALGO_REGISTRY[algo]({**args['model'], **args['algo']}, _box(32), spaces.Discrete(3))
                  for _ in range(2)]
        runner = SimpleNamespace(actor=agents, args={'algo': algo}, device=cpu)
        for agent, actor in zip(agents, OffPolicyBaseRunner._validation_actors(runner)):
            expected = validation_actor(agent, algo=algo)
            assert type(actor) is type(expected) and validation_network(actor) is validation_network(expected), algo


def test_gate_and_scorer_drive_adapter_actors_by_the_same_rule():
    from pipeline import gates, score_month
    from harl.utils.pretrained_actors import OffPolicyObservationSlice, ThreeBinActor, validation_network
    from tests.test_off_policy_gate_scorer import _fake_month, _fake_plain, _pair_observations, _summary

    observations = _pair_observations()
    root = Path(tempfile.mkdtemp(prefix='task23-gate-'))
    try:
        for algo in ADAPTER:
            algo_args = _adapter_algo_args(algo, stage=_PAIR, init=_init(_PAIR_LEARNERS))
            entries, agents = _saved(algo, _PAIR_LEARNERS, root / algo / 'actors')
            others, _ = _saved(algo, _PAIR_LEARNERS, root / algo / 'others', seeds=(41, 42))
            # The twin check compares the continuous outputs the bins come from.
            for index, (entry, agent, name) in enumerate(zip(entries, agents, _PAIR_LEARNERS)):
                padded, native = gates.build_twin(entry, index=index, algo=algo, algo_args=algo_args,
                                                  obs_space=_box(_WIDTH), act_space=spaces.Discrete(3))
                assert type(padded) is ThreeBinActor and type(native) is ThreeBinActor
                real = observations[name]
                wide, narrow = gates.twin_logits(padded, native, real, native_dim=_NATIVE[name],
                                                 model=algo_args['model'])
                with torch.no_grad():
                    direct = agent.actor(torch.as_tensor(real[:, :_NATIVE[name]]))
                assert wide.shape == (len(real), 1) and torch.equal(wide, narrow) and torch.equal(wide, direct)
                _, stranger = gates.build_twin(others[index], index=index, algo=algo, algo_args=algo_args,
                                               obs_space=_box(_WIDTH), act_space=spaces.Discrete(3))
                assert not torch.equal(*gates.twin_logits(padded, stranger, real, native_dim=_NATIVE[name],
                                                          model=algo_args['model']))
            # The frozen month plays the adapter actors at (1, 1), each interval three_bin of the noise-free action.
            seen = []
            with _patched(gates.fmv, 'validate_fixed_months', _fake_month(observations, seen)), \
                    _patched(gates, '_drive_plain', _fake_plain()):
                result = gates._frozen_month(_env_args(_PAIR_LEARNERS), 'february', _FEBRUARY[1],
                                             learners=list(_PAIR_LEARNERS), entries=entries, algo=algo,
                                             algo_args=algo_args)
            (call,) = seen
            assert (call['recurrent_n'], call['rnn_hidden_size']) == (1, 1), algo
            assert [type(recorder.padded) for recorder in call['actors']] == [ThreeBinActor] * 2
            steps = month_steps(_FEBRUARY[1])
            for twin in result['twins']:
                assert twin['calls'] == steps and twin['logits_equal'] is True, (algo, twin)
            for agent, name in zip(agents, _PAIR_LEARNERS):
                cycle = np.resize(np.arange(len(observations[name])), steps)
                expected = _noise_free_bins(agent, observations[name][cycle][:, :_NATIVE[name]])
                assert [row[name] for row in call['rows']] == expected, (algo, name)
                assert len(set(expected)) > 1, (algo, name)
            # The scorer: the request carries the seed config's environment, adapter included. It validates on the
            # environment without the adapter, with the same actors at (1, 1), their networks in eval mode.
            config_env = _seed(algo, _PAIR)['env_args']
            assert config_env['pipeline_lockstep']['action_adapter'] == 'three_bin'
            request = {'env_args': config_env, 'algo': algo, 'algo_args': algo_args, 'actors': entries,
                       'case': list(_FEBRUARY), 'seed': _SCENARIO_SEED, 'event': 2,
                       'label': f'replay {_PAIR} s1 e2 february', 'smoke': False}
            request_path, out = root / algo / 'request.json', root / algo / 'out.json'
            write_record(request_path, request, smoke=False)
            calls = []

            def validate(**kwargs):
                calls.append(kwargs)
                (case,) = kwargs['cases']
                month = {'name': case.name, 'init_day': case.init_day, 'steps': month_steps(case.init_day),
                         'summary': _summary()}
                return ValidationResult(event=kwargs['event'], cases=(month,), aggregate=fmv._aggregate_cases([month]))

            assert score_month.main(['--request', str(request_path), '--out', str(out)], validate=validate) == 0
            (kwargs,) = calls
            expected_env = copy.deepcopy(config_env)
            del expected_env['pipeline_lockstep']['action_adapter']
            assert kwargs['env_args'] == expected_env, 'the scorer must validate on the environment without the adapter'
            assert (kwargs['recurrent_n'], kwargs['rnn_hidden_size']) == (1, 1)
            for actor, agent, entry, name in zip(kwargs['actors'], agents, entries, _PAIR_LEARNERS):
                assert type(actor) is ThreeBinActor
                network = validation_network(actor)
                assert not network.training and isinstance(network, OffPolicyObservationSlice) is (_NATIVE[name] < _WIDTH)
                native, padded = _probe_obs(name, seed=37)
                _check_three_bin_acts(actor, agent, name, padded, native)
            assert read_record(out, allow_smoke=False)['summary'] == _summary()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _gate_seed_configs(algo, stage, directory, *, init=None, edit=None):
    """The three seed configs of ``stage`` written as files, ``edit`` applied to each; ``{seed: path}``."""
    paths = {}
    for seed in CFG.seeds:
        learners = list(stage_learners(CFG, stage))
        config = seed_config(CFG, algo=algo, stage=stage, seed=seed, learners=learners,
                             log_dir=Path(directory) / f'logs-{seed}', init_actors=init,
                             allow_continuous_adapter=ALGORITHM_GROUPS[algo] == 'opt_in')
        if edit is not None:
            edit(config)
        paths[seed] = Path(directory) / f'seed-{seed}.json'
        paths[seed].write_text(json.dumps(config), encoding='utf-8')
    return paths


def test_both_gates_expect_the_adapter_in_exactly_the_adapter_seed_configs():
    from pipeline import gates
    from pipeline.lineage import ActorRef
    from harl.utils.pretrained_actors import ThreeBinActor
    from tests.test_off_policy_gate_scorer import _fake_month, _fake_plain, _pair_observations

    def add_adapter(config):
        config['env_args']['pipeline_lockstep']['action_adapter'] = 'three_bin'

    def drop_adapter(config):
        del config['env_args']['pipeline_lockstep']['action_adapter']

    def prior_checks(algo, edit):
        with tempfile.TemporaryDirectory(prefix='task23-prior-gate-') as tmp:
            paths = _gate_seed_configs(algo, 'prior-battery', tmp, edit=edit)
            with _patched(gates, '_run_jobs', lambda jobs, workers: {}):    # no month runs: only the config checks
                record = gates.run_prior_gate(CFG, prior='battery', seed_configs=paths, workers=1,
                                              out=Path(tmp) / 'gate.json', smoke=False)
        checks = {check['name']: check for check in record['checks']}
        return checks['seed_configs'], checks['shapes']['values']['seed_config_env_args_equal']

    for algo in ('maddpg', 'hatd3'):
        seeds, shapes = prior_checks(algo, None)
        assert seeds['passed'] is True and set(shapes.values()) == {True}, (algo, seeds['detail'], shapes)
        seeds, shapes = prior_checks(algo, drop_adapter)
        assert seeds['passed'] is False and 'env args differ' in seeds['detail'] and set(shapes.values()) == {False}
    for algo in ('happo', 'hasac'):
        seeds, shapes = prior_checks(algo, None)
        assert seeds['passed'] is True and set(shapes.values()) == {True}, (algo, seeds['detail'])
        seeds, _ = prior_checks(algo, add_adapter)
        assert seeds['passed'] is False and 'env args differ' in seeds['detail'], (algo, seeds['detail'])

    # A whole transfer gate on adapter actors passes, its frozen months played by ThreeBinActor at (1, 1).
    observations = _pair_observations()
    for algo in ('maddpg', 'haddpg'):
        with tempfile.TemporaryDirectory(prefix='task23-transfer-') as tmp:
            tmp = Path(tmp)
            refs = {}
            for name in _PAIR_LEARNERS:
                origin = f'prior-{"workload" if name == "agent_ls" else "battery"}'
                relative = f'{origin}/seed-1/actor_agent0.pt'
                entry = _save(_adapter_agent(algo, name), name, tmp / relative)
                refs[name] = ActorRef(agent=name, path=relative, sha256=entry['sha256'], obs_dim=_NATIVE[name],
                                      origin_stage=origin, seed=1, event=1)
            paths = _gate_seed_configs(algo, _PAIR, tmp, init=[refs[name].init_entry() for name in _PAIR_LEARNERS])
            seen = []

            def pool(jobs, workers):
                results = {}
                for job in jobs:
                    name = job.fn.__name__
                    if name == '_frozen_month':
                        results[job.key] = job.fn(**job.kwargs)
                    elif name == 'reference_zero_month':
                        results[job.key] = {'steps': month_steps(job.kwargs['init_day']), 'nonzero_steps': 0,
                                            'max_abs_reward': 0.0}
                    elif name == '_env_spaces':
                        results[job.key] = gates._expected_spaces(list(_PAIR_LEARNERS))
                    else:
                        raise AssertionError(f'unexpected gate job {name}')
                return results

            with _patched(gates, '_run_jobs', pool), \
                    _patched(gates.fmv, 'validate_fixed_months', _fake_month(observations, seen)), \
                    _patched(gates, '_drive_plain', _fake_plain()):
                record = gates.run_transfer_gate(CFG, stage=_PAIR, incoming=refs, seed_configs=paths, workers=1,
                                                 out=tmp / 'gate.json', smoke=False, root=tmp)
            failing = [(check['name'], check['detail']) for check in record['checks'] if not check['passed']]
            assert record['passed'] is True and record['algo'] == algo, (algo, failing)
            assert 'action_adapter' not in record['env_args']['pipeline_lockstep'], 'the gate plays the plain wrapper'
            assert len(seen) == len(CFG.months.validation)
            for call in seen:
                assert [type(recorder.padded) for recorder in call['actors']] == [ThreeBinActor] * 2
                assert (call['recurrent_n'], call['rnn_hidden_size']) == (1, 1)


# --- 5. Training -----------------------------------------------------------------------------------

def test_fp_critic_actions_repeat_once_per_stacked_view():
    from harl.algorithms.critics import CRITIC_REGISTRY
    from harl.runners.off_policy_base_runner import OffPolicyBaseRunner
    from harl.utils.action_adapters import three_bin_space

    batch, width = 5, 7
    rng = np.random.default_rng(3)
    for algo in ADAPTER:
        algo_args = _adapter_algo_args(algo)
        for agents in (1, 2, 3):
            fp = SimpleNamespace(state_type='FP', num_agents=agents)
            ep = SimpleNamespace(state_type='EP', num_agents=agents)
            sp_actions = rng.uniform(-1, 1, size=(agents, batch, 1)).astype(np.float32)
            next_actions = [torch.as_tensor(rng.uniform(-1, 1, size=(batch, 1)).astype(np.float32))
                            for _ in range(agents)]
            # EP: untouched, the very objects.
            same_actions, same_next = OffPolicyBaseRunner._fp_joint_actions(ep, sp_actions, next_actions)
            assert same_actions is sp_actions and same_next is next_actions
            joint = torch.zeros(batch, agents)
            assert OffPolicyBaseRunner._fp_policy_actions(ep, joint) is joint
            # FP: row view x batch + sample holds the sample's joint action, for every view.
            tiled, tiled_next = OffPolicyBaseRunner._fp_joint_actions(fp, sp_actions, next_actions)
            assert tiled.shape == (agents, agents * batch, 1) and len(tiled_next) == agents
            for view in range(agents):
                for sample in range(batch):
                    row = view * batch + sample
                    assert np.array_equal(tiled[:, row], sp_actions[:, sample]), (agents, view, sample)
                    for agent in range(agents):
                        assert torch.equal(tiled_next[agent][row], next_actions[agent][sample])
            policy = torch.as_tensor(rng.uniform(-1, 1, size=(batch, agents)).astype(np.float32), dtype=torch.float32)
            policy_rows = OffPolicyBaseRunner._fp_policy_actions(fp, policy)
            assert policy_rows.shape == (agents * batch, agents)
            assert all(torch.equal(policy_rows[view * batch:(view + 1) * batch], policy) for view in range(agents))
            # The critic reads each view's observation with the sample's joint action, and trains on the batch.
            share = rng.normal(size=(agents * batch, width)).astype(np.float32)
            critic = CRITIC_REGISTRY[algo]({**algo_args['train'], **algo_args['model'], **algo_args['algo']},
                                           _box(width), [three_bin_space() for _ in range(agents)], agents, 'FP')
            values = critic.get_values(share, policy_rows)
            for view in range(agents):
                for sample in range(batch):
                    row = view * batch + sample
                    direct = critic.critic(torch.as_tensor(share[row:row + 1]), policy[sample:sample + 1])
                    assert torch.allclose(values[row:row + 1], direct, rtol=0, atol=1e-6)
            critic.turn_on_grad()
            before = _digest(critic.critic)
            ones = np.ones((agents * batch, 1), np.float32)
            critic.train(share, tiled, ones, ones * 0, ones * 0, share, tiled_next, ones * 0.99)
            assert _digest(critic.critic) != before, (algo, agents)


def _tiny_train(algo_args, *, warmup_updates=None, num_env_steps=8):
    """One thread, updates of 4 steps, 8 random fill steps, a batch of 8, validation every update."""
    algo_args['train'].update(n_rollout_threads=1, episode_length=4, warmup_steps=8, train_interval=4,
                              update_per_train=1, use_linear_lr_decay=False, eval_interval=4,
                              num_env_steps=num_env_steps)
    if warmup_updates is not None:
        algo_args['train']['actor_warmup_updates'] = warmup_updates
    algo_args['algo'].update(buffer_size=64, batch_size=8)
    algo_args['eval']['fixed_month_validation']['cases'] = [list(_FEBRUARY)]
    logger = algo_args['logger']
    logger['wandb'] = dict(logger['wandb'], enabled=False, mode='disabled')
    return algo_args


def _instrumented_run(algo, config, root):
    """The real runner on ``config`` with validation replaced by a recorder; what it saw.

    At each validation the recorder keeps the runner's flags, the actor, target and critic digests and the
    validation actors' bins on probes. A spy on the training environment keeps every action it was given and every
    action it applied.
    """
    from harl.utils.action_adapters import three_bins

    algo_args, env_args = config['algo_args'], config['env_args']
    algo_args['logger']['log_dir'] = str(Path(root) / 'runs')
    args = {'algo': algo, 'env': 'sustaindc', 'exp_name': f'task23-{algo}'}
    seen = {'validations': [], 'steps': []}
    with _quiet():
        runner = RUNNER_REGISTRY[algo](args, algo_args, env_args)
    try:
        seen['start'] = {'actors': [_digest(agent.actor) for agent in runner.actor],
                         'targets': [_digest(agent.target_actor) for agent in runner.actor],
                         'critic': _digest(runner.critic.critic),
                         'critic_target': _digest(runner.critic.target_critic)}
        seen['validation_env_args'] = runner.env_args
        seen['action_spaces'] = list(runner.envs.action_space)
        env = runner.envs.envs[0]
        real_step = env.step

        def step(actions):
            result = real_step(actions)
            seen['steps'].append((np.array(actions, copy=True), dict(result[4][0]['pipeline_actions'])))
            return result

        env.step = step

        def validate(*, warmup):
            actors = runner._validation_actors()
            probes = []
            for actor, agent in zip(actors, runner.actor):
                obs = np.random.default_rng(5).normal(0.0, 3.0, size=(4, runner.envs.observation_space[0].shape[0]))
                obs = obs.astype(np.float32)
                width = getattr(agent.actor, 'native_dim', obs.shape[1])
                obs[:, width:] = 0.0
                acts = [int(actor.act(obs[row:row + 1], np.zeros((1, 1, 1), np.float32), np.ones((1, 1), np.float32),
                                      None, deterministic=True)[0].reshape(-1)[0]) for row in range(len(obs))]
                with torch.no_grad():
                    expected = list(three_bins(agent.actor(torch.as_tensor(obs)).numpy()))
                probes.append((acts, expected))
            seen['validations'].append({
                'step': runner.train_env_steps, 'warmup': warmup, 'in_actor_warmup': runner.in_actor_warmup(),
                'total_it': runner.total_it, 'actor_types': [type(actor).__name__ for actor in actors],
                'actors': [_digest(agent.actor) for agent in runner.actor],
                'targets': [_digest(agent.target_actor) for agent in runner.actor],
                'critic': _digest(runner.critic.critic), 'critic_target': _digest(runner.critic.target_critic),
                'probes': probes})

        runner._validate = validate
        with _quiet():
            runner.run()
        seen['total_it'] = runner.total_it
    finally:
        runner.close()
    return seen


def test_runner_trains_every_adapter_algorithm_with_a_critic_only_warm_up():
    from harl.utils.action_adapters import three_bins

    root = Path(tempfile.mkdtemp(prefix='task23-runner-'))
    try:
        for algo in ADAPTER:
            # The joint stage: three learners under FP, warm-started, one update of warm-up then one full update.
            learners = list(PIPELINE_AGENTS)
            entries, _ = _saved(algo, learners, root / algo / 'frozen')
            config = _seed(algo, 'joint', init=entries)
            _tiny_train(config['algo_args'], warmup_updates=1)
            seen = _instrumented_run(algo, config, root / algo)
            loaded = [_file_digest(entry['path']) for entry in entries]
            assert seen['start']['actors'] == loaded == seen['start']['targets'], algo
            assert [space.shape for space in seen['action_spaces']] == [(1,)] * 3
            assert 'action_adapter' not in seen['validation_env_args']['pipeline_lockstep'], algo
            assert seen['total_it'] == 8, (algo, seen['total_it'])
            warm, candidate = seen['validations']
            assert (warm['step'], warm['warmup'], warm['in_actor_warmup'], warm['total_it']) == (4, True, True, 4)
            assert (candidate['step'], candidate['warmup'], candidate['total_it']) == (8, False, 8)
            # During the warm-up the critic and its target train, and the actors and their targets hold, bit for bit.
            assert warm['actors'] == loaded and warm['targets'] == loaded, algo
            assert warm['critic'] != seen['start']['critic'], algo
            assert warm['critic_target'] != seen['start']['critic_target'], algo
            # After it every actor moves.
            assert all(after != before for after, before in zip(candidate['actors'], loaded)), algo
            assert candidate['critic'] != warm['critic']
            for record in seen['validations']:
                assert record['actor_types'] == ['ThreeBinActor'] * 3
                for acts, expected in record['probes']:
                    assert acts == expected, (algo, record['step'])
            # Every interval the environment got continuous actions and applied their bins.
            assert len(seen['steps']) == 16                                        # 8 random fill + 8 training
            for given, applied in seen['steps']:
                assert given.dtype.kind == 'f' and np.all(np.abs(given) <= 1.0), given
                assert [applied[name] for name in learners] == list(three_bins(given)), (given, applied)
        # A prior: the battery alone, from random weights, no warm-up; it trains its actor from the first update.
        config = _seed('maddpg', 'prior-battery')
        _tiny_train(config['algo_args'])
        seen = _instrumented_run('maddpg', config, root / 'prior')
        assert seen['total_it'] == 8 and [record['in_actor_warmup'] for record in seen['validations']] == [False] * 2
        assert seen['validations'][0]['actors'] != seen['start']['actors']
        # Validation of an adapter algorithm needs the adapter, and is refused before anything is built.
        config = _seed('haddpg', 'prior-battery')
        _tiny_train(config['algo_args'])
        del config['env_args']['pipeline_lockstep']['action_adapter']
        error = _raises(ValueError, RUNNER_REGISTRY['haddpg'], {'algo': 'haddpg', 'env': 'sustaindc', 'exp_name': 'x'},
                        config['algo_args'], config['env_args'])
        assert 'action_adapter' in str(error), str(error)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --- 6. Real months ---------------------------------------------------------------------------------

def _tiny_pair_config(algo, entries, root):
    """The pair stage's seed config cut to one thread: a one-update warm-up record, then a candidate."""
    config = _seed(algo, _PAIR, init=entries)
    _tiny_train(config['algo_args'], warmup_updates=1)
    config['algo_args']['logger']['log_dir'] = str(Path(root) / algo / 'runs')
    if config['env_args']['workload_file'] != _TRAINING_TRACE:
        raise RuntimeError('the tiny run trains on the training trace only')
    return json.loads(json.dumps(config))


def _trace_actions(path):
    with Path(path).open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    return {name: [int(row[column]) for row in rows] for name, column in _ACTION_COLUMNS.items()}


def _runner_job(algo, config):
    """A real tiny run of the pair stage through the adapter: its records, files and what it did."""
    from harl.utils.action_adapters import three_bins

    out = io.StringIO()
    applied = []
    snapshots = []
    with contextlib.redirect_stdout(out):
        runner = RUNNER_REGISTRY[algo]({'algo': algo, 'env': 'sustaindc', 'exp_name': f'task23-real-{algo}'},
                                       config['algo_args'], config['env_args'])
        try:
            env = runner.envs.envs[0]
            real_step, real_validate = env.step, runner._validate

            def step(actions):
                result = real_step(actions)
                learned = [result[4][0]['pipeline_actions'][name] for name in _PAIR_LEARNERS]
                applied.append(learned == list(three_bins(actions)) and np.asarray(actions).dtype.kind == 'f')
                return result

            def validate(*, warmup):
                snapshots.append({'warmup': warmup, 'total_it': runner.total_it,
                                  'actors': [_digest(agent.actor) for agent in runner.actor],
                                  'targets': [_digest(agent.target_actor) for agent in runner.actor],
                                  'types': [type(actor).__name__ for actor in runner._validation_actors()]})
                real_validate(warmup=warmup)

            env.step = step
            runner._validate = validate
            runner.run()
        finally:
            runner.close()
    save_dir = Path(runner.save_dir)
    candidate = save_dir / 'candidates' / 'event-1'
    return {
        'warmup': json.loads((save_dir / 'warmup' / 'event-1' / 'validation.json').read_text(encoding='utf-8')),
        'candidate': json.loads((candidate / 'validation.json').read_text(encoding='utf-8')),
        'warmup_events': sorted(p.name for p in (save_dir / 'warmup').iterdir() if p.name.startswith('event-')),
        'candidate_events': sorted(p.name for p in (save_dir / 'candidates').iterdir() if p.name.startswith('event-')),
        'last_event': json.loads((save_dir / 'last' / 'last.json').read_text(encoding='utf-8'))['validation_event'],
        'candidate_actors': [str(candidate / f'actor_agent{index}.pt') for index in range(len(_PAIR_LEARNERS))],
        'warmup_trace': _trace_actions(save_dir / 'warmup' / 'traces' / 'event-1-february.csv'),
        'snapshots': snapshots, 'applied': applied, 'total_it': int(runner.total_it),
        'validation_has_adapter': 'action_adapter' in runner.env_args['pipeline_lockstep'],
        'printed': out.getvalue(), 'wandb_imported': 'wandb' in sys.modules,
    }


class _Recording:
    """A validation actor that keeps every observation it is handed and every action it returns."""

    def __init__(self, actor):
        self.actor, self.observations, self.actions = actor, [], []

    def act(self, obs, rnn_states, masks, available_actions=None, deterministic=True):
        action, state = self.actor.act(obs, rnn_states, masks, available_actions, deterministic)
        self.observations.append(np.array(obs, dtype=np.float32, copy=True).reshape(-1))
        self.actions.append(int(action.reshape(-1)[0]))
        return action, state


def _recorded_job(algo, entries, algo_args, env_args):
    """The validator on February with the adapter actors recorded: the month, the observations, the actions."""
    from harl.envs.sustaindc.pipeline_env import validation_env_args
    from harl.utils.pretrained_actors import build_validation_actor, validation_state_shape

    actors = [_Recording(build_validation_actor(entry, index=index, algo=algo, algo_args=algo_args,
                                                obs_space=_box(_WIDTH), act_space=spaces.Discrete(3),
                                                device=torch.device('cpu')))
              for index, entry in enumerate(entries)]
    recurrent_n, hidden = validation_state_shape(algo, algo_args)
    with tempfile.TemporaryDirectory(prefix='task23-recorded-') as tmp, contextlib.redirect_stdout(io.StringIO()):
        outcome = fmv.validate_fixed_months(env_args=validation_env_args(env_args), actors=actors,
                                            recurrent_n=recurrent_n, rnn_hidden_size=hidden, seed=_SCENARIO_SEED,
                                            event=0, output_dir=Path(tmp), cases=(ValidationCase(*_FEBRUARY),))
        trace = _trace_actions(Path(tmp) / f'event-0-{_FEBRUARY[0]}.csv')
    (month,) = outcome.cases
    return {'month': month, 'trace': trace, 'observations': [np.stack(actor.observations) for actor in actors],
            'actions': [actor.actions for actor in actors]}


def _gate_job(algo, entries, algo_args, env_args):
    from pipeline import gates

    return gates._call(gates._frozen_month, {'env_args': env_args, 'name': _FEBRUARY[0], 'init_day': _FEBRUARY[1],
                                             'learners': list(_PAIR_LEARNERS), 'entries': entries, 'algo': algo,
                                             'algo_args': algo_args})


def _score_job(requests, outs):
    from pipeline.launcher import score_parallel

    score_parallel(requests, outs, workers=len(requests))
    return [read_record(out, allow_smoke=False) for out in outs]


def _request(algo, config, actors, event, label):
    return {'env_args': config['env_args'], 'algo': algo, 'algo_args': config['algo_args'], 'actors': actors,
            'case': list(_FEBRUARY), 'seed': _SCENARIO_SEED, 'event': event, 'label': label, 'smoke': False}


def _real_results():
    """Every real month both slow tests read, run once for the module in one pool of spawned processes.

    Each algorithm's tiny pair run validates February twice (its warm-up record and its first candidate). For
    maddpg the frozen pair is also scored three more ways: the validator with recorded actors, the gate's own
    frozen-month job and the production scorer child. Then the scorer replays each run's candidate from its files.
    """
    if 'results' in _REAL:
        return _REAL['results']
    root = Path(tempfile.mkdtemp(prefix='task23-real-'))
    try:
        frozen, configs = {}, {}
        for algo in ADAPTER:
            frozen[algo], _ = _saved(algo, _PAIR_LEARNERS, root / algo / 'frozen')
            configs[algo] = _tiny_pair_config(algo, frozen[algo], root)
        gate_env = _env_args(_PAIR_LEARNERS)
        pool = multiprocessing.get_context('spawn').Pool(processes=7, maxtasksperchild=1)
        try:
            runner_jobs = {algo: pool.apply_async(_runner_job, (algo, configs[algo])) for algo in ADAPTER}
            maddpg = configs['maddpg']
            recorded_job = pool.apply_async(_recorded_job, ('maddpg', frozen['maddpg'], maddpg['algo_args'],
                                                            maddpg['env_args']))
            gate_job = pool.apply_async(_gate_job, ('maddpg', frozen['maddpg'], maddpg['algo_args'], gate_env))
            frozen_job = pool.apply_async(_score_job, (
                [_request('maddpg', maddpg, frozen['maddpg'], 0, f'frozen {_PAIR} maddpg february')],
                [root / 'maddpg' / 'score' / 'frozen.json']))
            recorded = recorded_job.get(_REAL_TIMEOUT_S)
            gate = gate_job.get(_REAL_TIMEOUT_S)
            (scored,) = frozen_job.get(_REAL_TIMEOUT_S)
            runs = {algo: job.get(_REAL_TIMEOUT_S) for algo, job in runner_jobs.items()}
            requests = [_request(algo, configs[algo],
                                 [{'path': path, 'sha256': sha256_file(path), 'obs_dim': _NATIVE[name]}
                                  for path, name in zip(runs[algo]['candidate_actors'], _PAIR_LEARNERS)],
                                 1, f'replay {_PAIR} {algo} e1 february') for algo in ADAPTER]
            outs = [root / algo / 'score' / 'candidate.json' for algo in ADAPTER]
            replayed = dict(zip(ADAPTER, pool.apply_async(_score_job, (requests, outs)).get(_REAL_TIMEOUT_S)))
            pool.close()
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()
        frozen_digests = {algo: [_file_digest(entry['path']) for entry in frozen[algo]] for algo in ADAPTER}
        candidate_moved = {algo: [sha256_file(path) != entry['sha256'] for path, entry in
                                  zip(runs[algo]['candidate_actors'], frozen[algo])] for algo in ADAPTER}
        nets = {name: _adapter_agent('maddpg', name) for name in _PAIR_LEARNERS}
        for name, entry in zip(_PAIR_LEARNERS, frozen['maddpg']):
            assert _digest(nets[name].actor) == _file_digest(entry['path']), 'the recomputed network is the frozen one'
        expected = [_noise_free_bins(nets[name], obs[:, :_NATIVE[name]])
                    for name, obs in zip(_PAIR_LEARNERS, recorded['observations'])]
        _REAL['results'] = {'runs': runs, 'recorded': recorded, 'gate': gate, 'scored': scored, 'replayed': replayed,
                            'frozen_digests': frozen_digests, 'candidate_moved': candidate_moved,
                            'expected_bins': expected, 'rules': maddpg['algo_args']['eval']['fixed_month_validation']}
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return _REAL['results']


def test_a_tiny_real_run_of_each_adapter_algorithm_trains_and_writes_its_validation_events():
    from pipeline.selection import replay_mismatches

    results = _real_results()
    steps = month_steps(_FEBRUARY[1])
    for algo in ADAPTER:
        run = results['runs'][algo]
        assert run['total_it'] == 8, (algo, run['total_it'])                 # two bursts of four gradient updates
        assert run['warmup_events'] == ['event-1'] and run['candidate_events'] == ['event-1'], (algo, run)
        assert run['last_event'] == 1, algo
        for report in (run['warmup'], run['candidate']):
            (case,) = report['cases']
            assert case['name'] == 'february' and case['steps'] == steps, (algo, case['name'], case['steps'])
        warm, candidate = run['snapshots']
        assert (warm['warmup'], warm['total_it'], candidate['warmup'], candidate['total_it']) == (True, 4, False, 8)
        assert warm['types'] == candidate['types'] == ['ThreeBinActor', 'ThreeBinActor'], algo
        # The warm-up record is the frozen pair's: four critic-only updates left the actors and targets as loaded.
        assert warm['actors'] == warm['targets'] == results['frozen_digests'][algo], algo
        assert all(results['candidate_moved'][algo]), (algo, 'the candidate must differ from the frozen pair')
        assert run['applied'] and all(run['applied']), (algo, 'every training interval applies three_bin of floats')
        assert run['validation_has_adapter'] is False, algo
        printed = run['printed']
        assert 'fixed-month validation at step 4 / 8 (warm-up record)' in printed, (algo, printed[-2000:])
        assert 'fixed-month validation at step 8 / 8' in printed and 'Evaluation at step' not in printed
        assert run['wandb_imported'] is False, algo
        # The scorer replays the trained candidate from its exported files exactly, as the stages replay a winner.
        (case,) = run['candidate']['cases']
        assert replay_mismatches(case['summary'], results['replayed'][algo]['summary']) == [], algo
        # Both learners use more than one bin in the warm-up month, so a bin error would show.
        for name in _PAIR_LEARNERS:
            assert len(set(run['warmup_trace'][name])) > 1, (algo, name)
        print('EVIDENCE', json.dumps({
            'algo': algo, 'total_it': run['total_it'], 'warmup_bill_c': fmv.restoration_adjusted_bill_c(
                run['warmup']['cases'][0]['summary']),
            'candidate_bill_c': fmv.restoration_adjusted_bill_c(case['summary']),
            'replayed_bill_c': fmv.restoration_adjusted_bill_c(results['replayed'][algo]['summary']),
            'warmup_bins': {name: np.bincount(run['warmup_trace'][name], minlength=3).tolist()
                            for name in _PAIR_LEARNERS}}), flush=True)


def test_adapter_validation_is_deterministic_and_plays_three_bin_of_the_noise_free_action():
    from pipeline import gates
    from pipeline.selection import _month_bill_c, load_validation_report, replay_mismatches, warmup_reproduces

    results = _real_results()
    recorded, gate, scored = results['recorded'], results['gate'], results['scored']
    steps = month_steps(_FEBRUARY[1])
    # Every interval's action is three_bin of the noise-free policy output on what the validator handed the actor,
    # and that is the action the month applied.
    for index, name in enumerate(_PAIR_LEARNERS):
        assert len(recorded['actions'][index]) == steps
        assert recorded['actions'][index] == results['expected_bins'][index], name
        assert recorded['trace'][name] == recorded['actions'][index], name
        assert len(set(recorded['actions'][index])) > 1, (name, 'the month must use more than one bin')
    # The same frozen actors on the same month: the recorded validator, the scorer child and the gate's job agree
    # exactly, and the maddpg run's warm-up record, after four critic-only updates, is the same month again.
    summary = recorded['month']['summary']
    assert replay_mismatches(summary, scored['summary']) == []
    assert replay_mismatches(summary, gate['month']['summary']) == []
    (reconciliation, twins), frozen = gates._frozen_checks({'frozen/february': gate}, {'february': _FEBRUARY[1]},
                                                          CFG.criteria.reconciliation_tolerance_c, results['rules'])
    assert reconciliation.passed and twins.passed, (reconciliation.detail, twins.detail)
    with tempfile.TemporaryDirectory(prefix='task23-warmup-') as tmp:
        path = Path(tmp) / 'warmup.json'
        path.write_text(json.dumps(results['runs']['maddpg']['warmup']), encoding='utf-8')
        report = load_validation_report(path)
    (warmup_case,) = report.cases
    assert replay_mismatches(warmup_case['summary'], summary) == []
    assert warmup_reproduces([report], {'february': frozen['february']['adjusted_bill_c']},
                             tolerance_c=CFG.criteria.reconciliation_tolerance_c)
    assert _month_bill_c(warmup_case) == frozen['february']['adjusted_bill_c']
    assert results['runs']['maddpg']['warmup_trace']['agent_ls'] == recorded['trace']['agent_ls']
    assert results['runs']['maddpg']['warmup_trace']['agent_bat'] == recorded['trace']['agent_bat']
    print('EVIDENCE', json.dumps({
        'recorded_adjusted_bill_c': fmv.restoration_adjusted_bill_c(summary),
        'scorer_adjusted_bill_c': fmv.restoration_adjusted_bill_c(scored['summary']),
        'gate_adjusted_bill_c': frozen['february']['adjusted_bill_c'], 'gate_bill_c': frozen['february']['bill_c'],
        'gate_plain_bill_c': reconciliation.values['months']['february']['plain_bill_c'],
        'warmup_adjusted_bill_c': _month_bill_c(warmup_case), 'steps': steps,
        'bins': {name: np.bincount(recorded['actions'][index], minlength=3).tolist()
                 for index, name in enumerate(_PAIR_LEARNERS)}}), flush=True)


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
