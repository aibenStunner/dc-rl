"""Task 22a: hasac and had3qn run through the pipeline, and a smoke run of them really trains.

Three behaviours, each pinned here:

1. The guard. A real run, and a smoke run, accepts the ``port`` group (hasac, had3qn) as it accepts
   the ``ready`` group. Since Task 23 it accepts the ``opt_in`` group (haddpg, hatd3, maddpg, matd3) too,
   with ``--allow-continuous-adapter``, and without the flag refuses it with the message it always had.

2. The smoke schedule. The off-policy runners train every ``train_interval`` loop steps and fill the
   replay buffer with ``warmup_steps`` random environment steps first. The yaml's 10,000 and 2,048 are
   far longer than a smoke stage (128 to 192 loop steps), so a smoke stage would validate and never take
   a gradient step. In SMOKE seed configs of the ``port`` group only, ``seed_config`` sets both keys from
   the smoke budget: ``train_interval`` is ``episode_length`` (one training burst per update's worth of
   loop steps), and ``warmup_steps`` is the smallest whole number of updates' worth of environment steps
   that holds one ``batch_size`` batch (the buffer cannot sample a batch from fewer rows). A real seed
   config never carries them. The tests work the runner's loop out independently of ``seed_config``
   (``_model``) and then drive the real runner on a prior and on the joint stage with its validation
   stubbed out (``test_the_real_runner_...``), so the arithmetic is the loop's own.

3. Live progress. The off-policy runner prints no per-update line. Under fixed-month validation the one
   progress line it prints is ``... fixed-month validation at step S / N``, once per validation, so
   ``pipeline.console.read_seed_progress`` reads that line: the update is ``S`` over the steps of one
   update, and the pace is the time from ``launch.json``'s ``started`` to the log's last write over the
   updates done. The fixtures ``tests/fixtures/pipeline/seed_log_offpolicy_<algo>.txt`` are real
   ``train.log`` files of a tiny pair stage launched through ``pipeline.launcher.launch_seed``.

4. No legacy evaluation environments (Round 2). The yaml's ``eval.use_eval: True`` makes the off-policy
   runner build ``n_eval_rollout_threads`` (12) evaluation environments per seed, which only its legacy
   ``eval()`` steps, and ``run()`` never reaches that path once fixed-month validation is on. ``seed_config``
   writes ``eval.use_eval: false`` for the ``port`` group, real and smoke, and for no other group. The tests
   pin the key, read the runner's source for who touches the environments, and spy on the environment
   builders in a real run (``_counting_env_builders``): one training build, zero evaluation builds.

Nothing here imports wandb, scores a month or reads a held-out file. Run standalone:
``python3 tests/test_pipeline_port_algos.py``.
"""
import contextlib
import dataclasses
import io
import json
import math
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from tests.test_off_policy_gate_scorer import _new_network, _save
from tests.test_pipeline_config import OVERRIDDEN, _algo_yaml, _diff, _init, _expect
from tests.test_pipeline_console import _SAMPLE_LOG, _SAMPLE_STEPS, _SAMPLE_FPS, _SAMPLE_UPDATE
from tests.test_pipeline_stages import assert_raises
from tests.test_train_pipeline_cli import SMOKE_ARGS, _env, _expect_code
import train_pipeline
from harl.runners import RUNNER_REGISTRY
import harl.runners.off_policy_base_runner as off_policy_runner
from harl.runners.off_policy_base_runner import check_validation_interval, off_policy_actor_warmup_steps
from pipeline import stages
from pipeline.config import (
    ALGORITHM_GROUPS,
    ROOT,
    THESIS_YAML,
    Smoke,
    _training_budget,
    expected_last_event,
    load_pipeline_config,
    seed_config,
    stage_kind,
    stage_learners,
)
from pipeline.console import Console, read_seed_progress

CFG = load_pipeline_config(ROOT / THESIS_YAML)
PORT = tuple(name for name, group in ALGORITHM_GROUPS.items() if group == 'port')
OPT_IN = tuple(name for name, group in ALGORITHM_GROUPS.items() if group == 'opt_in')
ON_POLICY = tuple(name for name, group in ALGORITHM_GROUPS.items() if group == 'ready')
TRAINING_STAGES = ('prior-workload', 'prior-cooling', 'prior-battery', 'pair-workload-battery',
                   'pair-workload-cooling', 'pair-cooling-battery', 'joint')
LOG_DIR = Path('/tmp/pipeline-port-test/hasac/stages/x/seed-1/harl')
SCHEDULE_KEYS = ('train.warmup_steps', 'train.train_interval')
EVAL_KEY = 'eval.use_eval'
FIXTURES = _REPO_ROOT / 'tests' / 'fixtures' / 'pipeline'
OFF_POLICY_LOG = {algo: FIXTURES / f'seed_log_offpolicy_{algo}.txt' for algo in PORT}
VALIDATION_LINE = 'fixed-month validation at step'
PRE_UPDATE_LINE = 'fixed-month validation of the warm-started Q-networks before the first update'
# The tiny pair stage the fixtures come from: one thread, updates of 4 steps, 12 steps in all.
FIXTURE_TOTAL_UPDATES, FIXTURE_UNIT = 3, 4
NOW = datetime(2026, 12, 12, 9, 25, 0)
STARTED = datetime(2026, 12, 12, 9, 0, 0).astimezone()


# --- Helpers ---------------------------------------------------------------------------------

def _seed(algo, stage, *, smoke, cfg=CFG, seed=1):
    """One generated seed config, with placeholder actors for a pair or joint stage."""
    learners = list(stage_learners(cfg, stage))
    init = None if stage_kind(stage) == 'prior' else _init(learners)
    return seed_config(cfg, algo=algo, stage=stage, seed=seed, learners=learners, log_dir=LOG_DIR,
                       init_actors=init, allow_continuous_adapter=True, smoke=smoke)


def _model(config, *, algo):
    """What the off-policy runner's loop does with ``config``'s train block, worked out from its source.

    ``run`` fills the buffer with ``warmup_steps // n_rollout_threads`` random loop steps, then loops
    ``num_env_steps // n_rollout_threads`` steps. At loop step k (environment steps ``k x threads``) it
    stores the transition (current timing holds the newest one back, so the buffer holds one step less
    than it has taken), runs ``int(update_per_train x train_interval)`` updates when
    ``k % train_interval == 0``, and then validates when the environment steps are a multiple of
    ``eval_interval``. hasac's updates are critic-only while ``0 < env steps <= actor warm-up steps``,
    and that same window decides which of its validations is a warm-up record.
    """
    train = config['algo_args']['train']
    threads = train['n_rollout_threads']
    warm_steps = off_policy_actor_warmup_steps(config['algo_args'], algo=algo)
    fill = train['warmup_steps'] // threads
    updates, validations, bursts = [], [], []
    for step in range(1, train['num_env_steps'] // threads + 1):
        env_steps = step * threads
        in_warmup = 0 < env_steps <= warm_steps
        if step % train['train_interval'] == 0:
            rows = (fill + step - 1) * threads
            bursts.append({'step': step, 'rows': rows})
            updates += [(env_steps, in_warmup)] * int(train['update_per_train'] * train['train_interval'])
        if env_steps % train['eval_interval'] == 0:
            validations.append((env_steps, in_warmup))
    return {'updates': updates, 'validations': validations, 'bursts': bursts}


def _check_smoke_stage(cfg, algo, stage):
    """Every property a smoke stage of ``algo`` must have under ``cfg``'s smoke budget; returns the model."""
    config = _seed(algo, stage, smoke=True, cfg=cfg)
    algo_args = config['algo_args']
    train, budget = algo_args['train'], _training_budget(cfg, stage, True)
    where = f'{algo} {stage}'
    unit = budget.episode_length * budget.n_rollout_threads
    # The budget keys are the ones Task 21 maps; this task leaves them alone.
    assert train['num_env_steps'] == budget.updates * unit, where
    assert train['eval_interval'] == budget.eval_every_updates * unit, where
    assert check_validation_interval(train) == unit, where
    model = _model(config, algo=algo)
    # At least two gradient updates, in whole bursts.
    assert len(model['updates']) >= 2, (where, len(model['updates']))
    assert model['bursts'], where
    # The first batch can be sampled: the buffer holds a whole batch before the first update.
    batch = algo_args['algo']['batch_size']
    assert model['bursts'][0]['rows'] >= batch, (where, model['bursts'][0], batch)
    # Every validation the stage expects is still made: candidates and warm-up records.
    candidates = [event for event in model['validations'] if not event[1]]
    warmups = [event for event in model['validations'] if event[1]]
    assert len(candidates) == expected_last_event(cfg, stage=stage, smoke=True, algo=algo), (where, model)
    assert len(model['validations']) == budget.updates // budget.eval_every_updates, (where, model)
    if algo == 'hasac':
        assert len(warmups) == budget.warmup_updates // budget.eval_every_updates, (where, model)
        if stage_kind(stage) != 'prior':                  # a prior has no warm-up and the stage checks none
            schedule = stages._warmup_updates_validated(stage, algo, train, budget.updates)
            assert len(schedule) == len(warmups), (where, schedule, warmups)
            # Both update paths run: critic-only updates inside the warm-up window and full ones after it.
            critic_only = [warm for _, warm in model['updates']]
            assert any(critic_only) and not all(critic_only), (where, critic_only.count(True), len(critic_only))
    else:
        assert not warmups, where                       # had3qn has no warm-up window; its record precedes the loop
    return model


def _saved_entries(algo, learners, root):
    """One saved native-width network per learner, as the init entries a pair or joint stage takes."""
    return [_save(_new_network(algo, name, seed=index + 3), name, Path(root) / 'frozen' / f'actor_agent{index}.pt')
            for index, name in enumerate(learners)]


@contextlib.contextmanager
def _counting_env_builders():
    """Count the environments the off-policy runner builds, by its own builders; yields the counts.

    ``make_train_env`` and ``make_eval_env`` are called once each to build a vector environment, so a
    count of eval builds is a count of legacy evaluation environment sets. Both still build for real.
    """
    counts = {'train': 0, 'eval': 0}
    real_train, real_eval = off_policy_runner.make_train_env, off_policy_runner.make_eval_env

    def train(*args, **kwargs):
        counts['train'] += 1
        return real_train(*args, **kwargs)

    def evaluation(*args, **kwargs):
        counts['eval'] += 1
        return real_eval(*args, **kwargs)

    with mock.patch.object(off_policy_runner, 'make_train_env', train), \
            mock.patch.object(off_policy_runner, 'make_eval_env', evaluation):
        yield counts


def _run_smoke_stage(algo, stage, root):
    """The real runner on the smoke seed config of ``stage``, validation stubbed; what it did.

    Every training update is recorded with the runner's own warm-up flag, and every validation call
    with the flag the runner passed (hasac's warm-up records, had3qn's pre-update record). The buffer,
    the networks, the environments and the loop are real. Only ``_validate`` is replaced, because a
    month's validation takes minutes and is covered by the validation tests.
    """
    learners = list(stage_learners(CFG, stage))
    init = None if stage_kind(stage) == 'prior' else _saved_entries(algo, learners, root)
    config = seed_config(CFG, algo=algo, stage=stage, seed=1, learners=learners, log_dir=Path(root) / 'harl',
                         init_actors=init, smoke=True)
    algo_args = config['algo_args']
    logger = algo_args['logger']                        # eval.use_eval stays what seed_config wrote
    logger['wandb'] = dict(logger['wandb'], enabled=False, mode='disabled')
    args = {'algo': algo, 'env': 'sustaindc', 'exp_name': f'task22a-{algo}-{stage}'}
    seen = {'updates': [], 'validations': []}
    with contextlib.redirect_stdout(io.StringIO()), _counting_env_builders() as builds:
        runner = RUNNER_REGISTRY[algo](args, algo_args, config['env_args'])
        seen['env_builds'] = dict(builds)
        seen['eval_envs'] = runner.eval_envs
        train = runner.train

        def counting_train():
            seen['updates'].append((runner.train_env_steps, runner.in_actor_warmup()))
            train()

        runner.train = counting_train
        runner._validate = lambda *, warmup: seen['validations'].append((runner.train_env_steps, warmup))
        try:
            runner.run()
        finally:
            runner.close()
    seen['total_it'] = int(runner.total_it)
    return seen, config


# --- 1. The guard ----------------------------------------------------------------------------

def test_real_and_smoke_runs_accept_the_port_algorithms():
    for algo in PORT:
        assert train_pipeline.parse_algos(algo, allow_continuous_adapter=False) == [algo]
        assert train_pipeline.parse_algos(algo, allow_continuous_adapter=False, dry_run=True) == [algo]
    assert train_pipeline.parse_algos('happo,hasac,had3qn,mappo', allow_continuous_adapter=False) == \
        ['happo', 'hasac', 'had3qn', 'mappo']
    with _env() as env:
        for algos in ('hasac', 'had3qn', 'hasac,had3qn', 'happo,hasac'):
            out = _expect_code(env, 0, '--algo', algos, *SMOKE_ARGS)            # a smoke run is a real run here
            assert 'cannot run yet' not in out and 'not finished' not in out, out
        assert env.results.exists(), 'an accepted smoke run still made no run directory'
    for algo in PORT:                                                            # and a real run, in a fresh root
        with _env() as env:
            out = _expect_code(env, 0, '--algo', algo, '--wandb-mode', 'disabled', '--until-stage', 'preflight')
            assert 'cannot run yet' not in out, out
            assert env.results.exists(), 'an accepted real run still made no run directory'


def test_opt_in_algorithms_stay_refused_outside_a_dry_run_with_the_same_message():
    for algo in OPT_IN:
        # Task 23: with the flag a real run takes the opt-in group.
        assert train_pipeline.parse_algos(algo, allow_continuous_adapter=True) == [algo]
        assert train_pipeline.parse_algos(algo, allow_continuous_adapter=True, dry_run=True) == [algo]
        # Without the flag the older refusal still comes first, in a real run and a dry run alike.
        for dry_run in (False, True):
            error = assert_raises(train_pipeline.UsageError, train_pipeline.parse_algos, algo,
                                  allow_continuous_adapter=False, dry_run=dry_run)
            assert '--allow-continuous-adapter' in str(error), str(error)
    with _env() as env:
        for algo in OPT_IN:
            _expect_code(env, 0, '--algo', algo, '--allow-continuous-adapter', '--dry-run')
        for algo in OPT_IN:
            # Task 23: with the flag a smoke run takes them, alone and in a list with a port algorithm.
            out = _expect_code(env, 0, '--algo', f'hasac,{algo}', '--allow-continuous-adapter', *SMOKE_ARGS)
            assert 'cannot run yet' not in out, out


def test_the_module_says_the_port_runs_and_only_the_adapter_is_pending():
    assert set(train_pipeline._PENDING) == set(), train_pipeline._PENDING          # Task 23: nothing is pending
    doc = ' '.join(train_pipeline.__doc__.split())
    assert 'accepts only the ``ready`` group' not in doc, doc
    assert 'hasac' in doc and 'had3qn' in doc, 'the module docstring should name the port algorithms it accepts'
    source = (_REPO_ROOT / 'train_pipeline.py').read_text(encoding='utf-8')
    assert 'the off-policy port is not finished' not in source


# --- 2. The smoke schedule -------------------------------------------------------------------

def test_every_smoke_stage_of_a_port_algorithm_updates_twice_and_makes_every_validation():
    for algo in PORT:
        for stage in TRAINING_STAGES:
            _check_smoke_stage(CFG, algo, stage)


def test_the_smoke_schedule_is_derived_from_the_smoke_budget_and_the_batch():
    smoke = CFG.smoke
    unit = smoke.episode_length * smoke.n_rollout_threads
    for algo in PORT:
        batch = _algo_yaml(algo)['algo']['batch_size']
        for stage in TRAINING_STAGES:
            train = _seed(algo, stage, smoke=True)['algo_args']['train']
            assert train['train_interval'] == smoke.episode_length, (algo, stage)
            assert train['warmup_steps'] % unit == 0 and 0 <= train['warmup_steps'] - batch < unit, \
                (algo, stage, train['warmup_steps'], batch, unit)
    # Other smoke budgets move the values, and every property still holds.
    other = dataclasses.replace(CFG, smoke=Smoke(
        updates=4, pair_updates=5, pair_warmup_updates=2, joint_updates=6, joint_warmup_updates=2,
        n_rollout_threads=3, episode_length=8, eval_every_updates=2, months=CFG.smoke.months))
    for algo in PORT:
        for stage in TRAINING_STAGES:
            _check_smoke_stage(other, algo, stage)
            train = _seed(algo, stage, smoke=True, cfg=other)['algo_args']['train']
            assert train['train_interval'] == 8, (algo, stage, train['train_interval'])
            assert train['warmup_steps'] == 42 * 24, (algo, stage, train['warmup_steps'])   # ceil(1000 / 24) updates
    # A smoke budget that cannot reach two updates is refused, naming the stage and the algorithm.
    one = dataclasses.replace(CFG, smoke=Smoke(
        updates=1, pair_updates=2, pair_warmup_updates=1, joint_updates=2, joint_warmup_updates=1,
        n_rollout_threads=1, episode_length=1, eval_every_updates=1, months=CFG.smoke.months))
    for algo in PORT:
        _expect(ValueError, 'at least two gradient updates', _seed, algo, 'prior-battery', smoke=True, cfg=one)
        _seed(algo, 'pair-workload-battery', smoke=True, cfg=one)           # two updates are enough


def test_smoke_moves_only_the_schedule_keys_and_the_eval_key_and_only_for_the_port_group():
    for algo in PORT + OPT_IN:                                  # Task 23: the opt-in group takes the port's keys
        for stage in TRAINING_STAGES:
            moved = _diff(_algo_yaml(algo), _seed(algo, stage, smoke=True)['algo_args'])
            stray = sorted(key for key in moved if not key.startswith(OVERRIDDEN))
            assert stray == sorted((*SCHEDULE_KEYS, EVAL_KEY)), (algo, stage, stray)
            real = _diff(_algo_yaml(algo), _seed(algo, stage, smoke=False)['algo_args'])
            # A real config moves only the evaluation key, and no schedule key.
            assert sorted(key for key in real if not key.startswith(OVERRIDDEN)) == [EVAL_KEY], (algo, stage)
    for algo in ON_POLICY:
        for stage in TRAINING_STAGES:
            moved = _diff(_algo_yaml(algo), _seed(algo, stage, smoke=True)['algo_args'])
            stray = [key for key in moved if not key.startswith(OVERRIDDEN)]
            assert stray == [], (algo, stage, stray)


def test_a_real_seed_config_never_carries_the_smoke_schedule():
    for algo in ALGORITHM_GROUPS:
        yaml_train = _algo_yaml(algo)['train']
        for stage in TRAINING_STAGES:
            for seed in CFG.seeds:
                train = _seed(algo, stage, smoke=False, seed=seed)['algo_args']['train']
                for key in ('warmup_steps', 'train_interval'):
                    assert train.get(key) == yaml_train.get(key), (algo, stage, seed, key)
    # The thesis values, as they are in the yaml today: the smoke values are not these.
    train = _seed('hasac', 'joint', smoke=False)['algo_args']['train']
    smoke = _seed('hasac', 'joint', smoke=True)['algo_args']['train']
    assert (train['warmup_steps'], train['train_interval']) == (10000, 2048)
    assert (smoke['warmup_steps'], smoke['train_interval']) != (10000, 2048)


def test_the_real_runner_takes_the_smoke_schedule_in_every_stage_kind():
    """hasac and had3qn, a prior and the joint stage: real buffer, networks and loop, validation stubbed.

    The pair stages run the joint stage's code with two learners instead of three, and the arithmetic of every
    stage kind is pinned by ``_check_smoke_stage``. The environments dominate the time, about 80 s a stage.
    """
    for algo in PORT:
        for stage in ('prior-battery', 'joint'):
            root = Path(tempfile.mkdtemp(prefix=f'task22a-{algo}-'))
            try:
                seen, config = _run_smoke_stage(algo, stage, root)
            finally:
                shutil.rmtree(root, ignore_errors=True)
            model = _model(config, algo=algo)
            where = f'{algo} {stage}'
            # The seed config alone, with eval.use_eval as it wrote it, builds the training environments and
            # no legacy evaluation environment.
            assert seen['env_builds'] == {'train': 1, 'eval': 0}, (where, seen['env_builds'])
            assert seen['eval_envs'] is None, where
            assert seen['updates'] == model['updates'], (where, len(seen['updates']), len(model['updates']))
            assert seen['total_it'] == len(model['updates']) >= 2, (where, seen['total_it'])
            expected = list(model['validations'])
            if algo == 'had3qn' and stage_kind(stage) != 'prior':
                expected.insert(0, (0, True))                          # its record before the first update
            assert seen['validations'] == expected, (where, seen['validations'], expected)
            if algo == 'hasac' and stage_kind(stage) != 'prior':
                # Both update paths run: the critic-only warm-up and the full actor update.
                flags = [flag for _, flag in seen['updates']]
                assert any(flags) and not all(flags), (where, flags.count(True), len(flags))


# --- 2b. No legacy evaluation environments for the port group ---------------------------------

def test_port_seed_configs_build_no_evaluation_environments_and_no_other_group_changes():
    for algo in PORT:
        assert _algo_yaml(algo)['eval']['use_eval'] is True, f'{algo}.yaml changed: is the switch still needed?'
    for algo in ALGORITHM_GROUPS:
        yaml_eval = _algo_yaml(algo)['eval']
        for stage in TRAINING_STAGES:
            for smoke in (False, True):
                config_eval = _seed(algo, stage, smoke=smoke)['algo_args']['eval']
                where = (algo, stage, 'smoke' if smoke else 'real')
                if algo in PORT + OPT_IN:                       # Task 23: the opt-in group builds none either
                    assert config_eval['use_eval'] is False, where
                else:
                    assert config_eval['use_eval'] == yaml_eval['use_eval'], where       # the yaml's, untouched
                # Only the switch moves: the thread count stays the yaml's, whatever the group.
                assert config_eval['n_eval_rollout_threads'] == yaml_eval['n_eval_rollout_threads'], where


def _methods_that_read(path, attribute):
    """The names of the functions in ``path`` that read ``self.<attribute>`` or the string key ``attribute``."""
    import ast

    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    found = set()
    for function in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        for node in ast.walk(function):
            if (isinstance(node, ast.Attribute) and node.attr == attribute) or \
                    (isinstance(node, ast.Constant) and node.value == attribute):
                found.add(function.name)
    return found


def _eval_calls_in_run(path):
    """``(in the fixed-validation branch, in its else, in all of run())``: the counts of ``self.eval(...)`` calls."""
    import ast

    run = next(node for node in ast.walk(ast.parse(Path(path).read_text(encoding='utf-8')))
               if isinstance(node, ast.FunctionDef) and node.name == 'run')

    def calls(nodes):
        return sum(1 for node in nodes for call in ast.walk(node)
                   if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                   and call.func.attr == 'eval' and isinstance(call.func.value, ast.Name)
                   and call.func.value.id == 'self')

    fixed = [node for node in ast.walk(run) if isinstance(node, ast.If)
             and isinstance(node.test, ast.Attribute) and node.test.attr == 'fixed_validation_enabled']
    assert len(fixed) == 1, 'run() no longer branches once on self.fixed_validation_enabled'
    return calls(fixed[0].body), calls(fixed[0].orelse), calls(run.body)


def test_only_the_legacy_eval_path_reads_the_evaluation_environments():
    """Why ``eval.use_eval`` false is safe for the port group once fixed-month validation is on."""
    runners = _REPO_ROOT / 'harl' / 'runners'
    base = runners / 'off_policy_base_runner.py'
    # Only construction, the legacy eval() and close() touch the environments; nothing else in any runner does.
    assert _methods_that_read(base, 'eval_envs') == {'__init__', 'eval', 'close'}, _methods_that_read(base, 'eval_envs')
    for other in ('off_policy_ha_runner.py', 'off_policy_ma_runner.py', 'validation_mixin.py'):
        assert not _methods_that_read(runners / other, 'eval_envs'), other
    # eval() is called from run() in one place only: the else of ``if self.fixed_validation_enabled``.
    assert _eval_calls_in_run(base) == (0, 1, 1), _eval_calls_in_run(base)
    # The loggers size per-thread eval state only while an evaluation starts or steps.
    for logger in ('common/base_logger.py', 'envs/sustaindc/sustaindc_logger.py'):
        readers = _methods_that_read(_REPO_ROOT / 'harl' / logger, 'n_eval_rollout_threads')
        assert readers <= {'eval_init', 'eval_init_off_policy', 'eval_per_step'}, (logger, readers)


def _tiny_real_run(algo, root):
    """A real one-month run of ``algo`` on the training trace, as a pipeline prior seed config makes it.

    One thread, updates of 4 steps, 8 steps in all (two bursts of 4 updates), one validation of February at
    the end. Nothing about evaluation is set here: ``eval.use_eval`` and ``eval.n_eval_rollout_threads`` are
    what ``seed_config`` wrote. Run in its own process, so the spy sees only this runner's builds.
    """
    config = seed_config(CFG, algo=algo, stage='prior-battery', seed=1, learners=['agent_bat'],
                         log_dir=Path(root) / 'harl', smoke=False)
    algo_args = config['algo_args']
    algo_args['train'].update(n_rollout_threads=1, episode_length=4, warmup_steps=8, train_interval=4,
                              update_per_train=1, use_linear_lr_decay=False, eval_interval=8, num_env_steps=8)
    algo_args['algo'].update(buffer_size=64, batch_size=8)
    algo_args['eval']['fixed_month_validation']['cases'] = [['february', 31]]
    logger = algo_args['logger']
    logger['wandb'] = dict(logger['wandb'], enabled=False, mode='disabled')
    args = {'algo': algo, 'env': 'sustaindc', 'exp_name': f'task22a-tiny-{algo}'}
    out = io.StringIO()
    with contextlib.redirect_stdout(out), _counting_env_builders() as builds:
        try:
            runner = RUNNER_REGISTRY[algo](args, algo_args, config['env_args'])
        except Exception as error:               # noqa: BLE001 - reported with the builds that led to it
            return {'build_error': f'{type(error).__name__}: {error}', 'env_builds': dict(builds),
                    'use_eval': algo_args['eval']['use_eval']}
        result = {'use_eval': algo_args['eval']['use_eval'], 'env_builds': dict(builds),
                  'eval_envs_is_none': runner.eval_envs is None}
        try:
            if result['env_builds'] == {'train': 1, 'eval': 0}:      # a wrong build is reported without a long run
                runner.run()
        finally:
            runner.close()
    save_dir = Path(runner.save_dir)
    events = sorted(path.name for path in (save_dir / 'candidates').iterdir() if path.name.startswith('event-')) \
        if (save_dir / 'candidates').is_dir() else []
    report = save_dir / 'candidates' / 'event-1' / 'validation.json'
    last = save_dir / 'last' / 'last.json'
    result.update({
        'total_it': int(runner.total_it), 'candidate_events': events,
        'months': [case['name'] if 'name' in case else case.get('label') for case in
                   json.loads(report.read_text(encoding='utf-8'))['cases']] if report.is_file() else None,
        'last_event': json.loads(last.read_text(encoding='utf-8')).get('validation_event') if last.is_file() else None,
        'printed': out.getvalue(), 'wandb_imported': 'wandb' in sys.modules,
    })
    return result


def test_a_tiny_real_run_builds_no_evaluation_environment_and_still_writes_its_validation():
    """hasac and had3qn, real environments, networks, loop and one real February validation each."""
    roots = {algo: Path(tempfile.mkdtemp(prefix=f'task22a-tiny-{algo}-')) for algo in PORT}
    try:
        pool = multiprocessing.get_context('spawn').Pool(processes=len(PORT), maxtasksperchild=1)
        try:
            jobs = {algo: pool.apply_async(_tiny_real_run, (algo, str(roots[algo]))) for algo in PORT}
            results = {algo: job.get(3600) for algo, job in jobs.items()}
            pool.close()
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()
    finally:
        for root in roots.values():
            shutil.rmtree(root, ignore_errors=True)
    for algo, result in results.items():
        assert result['use_eval'] is False, (algo, result['use_eval'])
        assert result['env_builds'] == {'train': 1, 'eval': 0}, (algo, result['env_builds'], result.get('build_error'))
        assert 'build_error' not in result, (algo, result['build_error'])
        assert result['eval_envs_is_none'] is True, algo
        assert result['total_it'] == 8, (algo, result['total_it'])                # two bursts of 4 real updates
        assert result['candidate_events'] == ['event-1'], (algo, result['candidate_events'])
        assert result['months'] == ['february'], (algo, result['months'])
        assert result['last_event'] == 1, (algo, result['last_event'])
        assert f'Algo {algo} ' in result['printed'] and 'fixed-month validation at step 8 / 8' in result['printed']
        assert 'Evaluation at step' not in result['printed'], algo                # the legacy path never ran
        assert result['wandb_imported'] is False, algo


# --- 3. Live progress ------------------------------------------------------------------------

def _validation_lines(text):
    return [line for line in text.splitlines() if VALIDATION_LINE in line]


def _cut_after(text, count):
    """The log up to and including its ``count``-th fixed-month validation line, and nothing after."""
    lines, seen = [], 0
    for line in text.splitlines(keepends=True):
        lines.append(line)
        if VALIDATION_LINE in line:
            seen += 1
            if seen == count:
                break
    return ''.join(lines)


def _off_policy_seed(tmp, name, text, *, elapsed_s=None, launched=True):
    """``seed-1`` holding ``text`` as train.log, written ``elapsed_s`` after a ``launch.json`` start time."""
    seed_dir = Path(tmp) / name / 'seed-1'
    seed_dir.mkdir(parents=True)
    log = seed_dir / 'train.log'
    log.write_text(text, encoding='utf-8')
    if launched:
        (seed_dir / 'launch.json').write_text(json.dumps({'seed': 1, 'started': STARTED.isoformat(timespec='seconds')}),
                                              encoding='utf-8')
    if elapsed_s is not None:
        stamp = (STARTED + timedelta(seconds=elapsed_s)).timestamp()
        os.utime(log, (stamp, stamp))
    return seed_dir


def _fixture(algo):
    return OFF_POLICY_LOG[algo].read_text(encoding='utf-8')


def test_the_off_policy_fixtures_are_real_runner_logs():
    for algo, path in OFF_POLICY_LOG.items():
        text = _fixture(algo)
        lines = _validation_lines(text)
        steps = [int(re.search(r'at step (\d+) / (\d+)', line).group(1)) for line in lines if 'at step' in line]
        assert steps == [FIXTURE_UNIT * k for k in range(1, FIXTURE_TOTAL_UPDATES + 1)], (algo, steps)
        assert all(f'Algo {algo} ' in line and line.startswith('Env sustaindc Task ') for line in lines), lines
        assert 'start warmup' in text and 'finish warmup, start training' in text
        assert ('(warm-up record)' in lines[0]) == (algo == 'hasac'), lines[0]
        assert (PRE_UPDATE_LINE in text) == (algo == 'had3qn')
        assert all(f'/ {FIXTURE_TOTAL_UPDATES * FIXTURE_UNIT}' in line for line in lines if 'at step' in line)
        assert path.stat().st_size < 20000, f'{path.name} should stay a small fixture'


def test_the_console_reads_the_line_the_runner_prints():
    source = (_REPO_ROOT / 'harl' / 'runners' / 'off_policy_base_runner.py').read_text(encoding='utf-8')
    assert ("f\"fixed-month validation at step {self._total_env_steps()} / "
            "{self.algo_args['train']['num_env_steps']}\"") in source, \
        'the runner no longer prints the line pipeline/console.py reads; update both together'
    assert '" (warm-up record)"' in source


def test_an_off_policy_seed_shows_its_updates_and_an_eta():
    with tempfile.TemporaryDirectory() as raw:
        for algo in PORT:
            full = _fixture(algo)
            for done in (1, 2):
                # 600 s per update: the line for update ``done`` was written ``600 x done`` s after the start.
                seed_dir = _off_policy_seed(raw, f'{algo}-{done}', _cut_after(full, done),
                                            elapsed_s=600 * done)
                progress = read_seed_progress(seed_dir, total_updates=FIXTURE_TOTAL_UPDATES, now=NOW)
                assert (progress.seed, progress.update, progress.total_updates) == (1, done, 3), (algo, progress)
                assert math.isclose(progress.min_per_update, 10.0, rel_tol=1e-9), (algo, done, progress)
                expected = NOW + timedelta(seconds=(3 - done) * 600)
                assert abs(progress.eta - expected) < timedelta(milliseconds=1), (algo, done, progress.eta)
                assert (progress.last_event, progress.eligible) == (None, None), progress
            # The last line is update 3 of 3: done, so no ETA, and the pace is still read.
            seed_dir = _off_policy_seed(raw, f'{algo}-all', full, elapsed_s=1800)
            progress = read_seed_progress(seed_dir, total_updates=FIXTURE_TOTAL_UPDATES, now=NOW)
            assert (progress.update, progress.eta) == (3, None), (algo, progress)
            assert math.isclose(progress.min_per_update, 10.0, rel_tol=1e-9), progress


def test_an_off_policy_seed_counts_a_warm_up_record_and_ignores_the_pre_update_record():
    with tempfile.TemporaryDirectory() as raw:
        # hasac's first validation is a warm-up record at update 1 and still counts as progress.
        seed_dir = _off_policy_seed(raw, 'hasac', _cut_after(_fixture('hasac'), 1), elapsed_s=300)
        assert '(warm-up record)' in _validation_lines(_cut_after(_fixture('hasac'), 1))[0]
        progress = read_seed_progress(seed_dir, total_updates=3, now=NOW)
        assert progress.update == 1 and math.isclose(progress.min_per_update, 5.0), progress
        # had3qn's pre-update record names no step: update 0, so no pace and no ETA yet.
        text = _fixture('had3qn')
        head = text[:text.index(PRE_UPDATE_LINE)] + text[text.index(PRE_UPDATE_LINE):].splitlines(keepends=True)[0]
        assert VALIDATION_LINE not in head
        seed_dir = _off_policy_seed(raw, 'had3qn', head, elapsed_s=300)
        progress = read_seed_progress(seed_dir, total_updates=3, now=NOW)
        assert (progress.update, progress.min_per_update, progress.eta) == (0, None, None), progress


def test_an_off_policy_seed_without_timing_still_shows_its_updates():
    with tempfile.TemporaryDirectory() as raw:
        text = _cut_after(_fixture('hasac'), 2)
        # No launch.json: the count is there, the pace is not.
        progress = read_seed_progress(_off_policy_seed(raw, 'a', text, elapsed_s=900, launched=False),
                                      total_updates=3, now=NOW)
        assert (progress.update, progress.min_per_update, progress.eta) == (2, None, None), progress
        # A start time after the last write (a clock step) has no pace either.
        progress = read_seed_progress(_off_policy_seed(raw, 'b', text, elapsed_s=-30), total_updates=3, now=NOW)
        assert (progress.update, progress.min_per_update, progress.eta) == (2, None, None), progress
        # An unreadable launch.json is no start time.
        seed_dir = _off_policy_seed(raw, 'c', text, elapsed_s=900)
        (seed_dir / 'launch.json').chmod(0o644)
        (seed_dir / 'launch.json').write_text('{not json', encoding='utf-8')
        progress = read_seed_progress(seed_dir, total_updates=3, now=NOW)
        assert (progress.update, progress.min_per_update, progress.eta) == (2, None, None), progress


def test_the_off_policy_progress_scales_to_the_thesis_budget_and_ignores_a_cut_line():
    steps, unit = 1966080, 1024 * 16
    elapsed = 3 * 163840 / unit * 3600                  # 30 updates at an hour each
    with tempfile.TemporaryDirectory() as raw:
        lines = ''.join(f'Env sustaindc Task montreal Algo hasac Exp x fixed-month validation at step '
                        f'{163840 * k} / {steps}\n' for k in (1, 2, 3))
        progress = read_seed_progress(_off_policy_seed(raw, 'a', lines, elapsed_s=elapsed),
                                      total_updates=120, now=NOW)
        assert progress.update == 30 and progress.total_updates == 120, progress
        assert math.isclose(progress.min_per_update, 60.0, rel_tol=1e-9), progress
        assert abs(progress.eta - (NOW + timedelta(hours=90))) < timedelta(milliseconds=1), progress.eta
        # A last line cut off in the middle of a number is not a validation line.
        cut = lines + 'Env sustaindc Task montreal Algo hasac Exp x fixed-month validation at step 655360 / 1'
        assert read_seed_progress(_off_policy_seed(raw, 'b', cut, elapsed_s=elapsed), total_updates=120,
                                  now=NOW) == progress


def test_the_console_prints_an_off_policy_seed_with_its_pace():
    with tempfile.TemporaryDirectory() as raw:
        seed_dir = _off_policy_seed(raw, 'a', _cut_after(_fixture('hasac'), 2), elapsed_s=1200)
        progress = read_seed_progress(seed_dir, total_updates=3, now=NOW)
        out = io.StringIO()
        Console(Path(raw) / 'pipeline.log', stream=out, is_tty=True).progress([progress])
        line = out.getvalue().splitlines()[0]
        eta = NOW + timedelta(minutes=10)
        day = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')[eta.weekday()]
        assert 'update 2/3' in line and '10.0 min/update' in line and f'ETA {day} {eta:%H:%M}' in line, line


def test_on_policy_progress_is_unchanged_by_the_off_policy_reader():
    seconds = _SAMPLE_STEPS / (_SAMPLE_FPS + 0.5) / _SAMPLE_UPDATE
    text = _SAMPLE_LOG.read_text(encoding='utf-8')
    with tempfile.TemporaryDirectory() as raw:
        # The pace of an on-policy seed is the runner's own FPS, whatever launch.json and the mtime say.
        plain = _off_policy_seed(raw, 'plain', text, launched=False)
        timed = _off_policy_seed(raw, 'timed', text, elapsed_s=99999)
        for seed_dir in (plain, timed):
            progress = read_seed_progress(seed_dir, total_updates=12, now=NOW)
            assert (progress.update, progress.total_updates) == (6, 12), progress
            assert math.isclose(progress.min_per_update, seconds / 60, rel_tol=1e-12), progress
            assert abs(progress.eta - (NOW + timedelta(seconds=6 * seconds))) < timedelta(milliseconds=1), progress
        assert read_seed_progress(plain, total_updates=12, now=NOW) == read_seed_progress(timed, total_updates=12, now=NOW)
        # A log that somehow holds an off-policy line as well is still read by its on-policy lines.
        mixed = _off_policy_seed(raw, 'mixed', text + 'Env sustaindc Task t Algo hasac Exp x fixed-month validation '
                                                      'at step 24576 / 196608\n', elapsed_s=7200)
        assert read_seed_progress(mixed, total_updates=12, now=NOW) == read_seed_progress(plain, total_updates=12, now=NOW)
        # No update line and no validation line yet: nothing to show, as before.
        empty = _off_policy_seed(raw, 'empty', 'start warmup\n', elapsed_s=60)
        progress = read_seed_progress(empty, total_updates=12, now=NOW)
        assert (progress.update, progress.min_per_update, progress.eta) == (0, None, None), progress


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
