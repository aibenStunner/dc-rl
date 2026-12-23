"""Pipeline configuration: ``pipeline/config.py`` and its two yamls.

``harl/configs/pipeline/thesis.yaml`` declares a pipeline run: seeds, partners, rule
parameters, budgets, criteria, months, traces and W&B. ``sustaindc_pipeline.yaml`` is
the environment every training stage shares. ``pipeline/config.py`` loads the first,
names the stages, and writes each stage's per-seed HARL config from both. These tests
pin:

- the environment yaml against ``sustaindc_a10_c1.yaml`` and ``sustaindc_a10_c2.yaml``,
  key by key, so the A10 physics stack and the trio_lockstep reward cannot drift;
- the stage names, learners and order, and every refusal of a malformed config;
- the budgets, warm-up, learning rates and partners of each stage kind, for every
  algorithm, and that no other algorithm key moves off its yaml value;
- that the validation months and their seed 102 never follow the training seed;
- that nothing generated before the final stage names the held-out trace;
- the smoke budgets and its single month, the continuous-adapter refusal, and that
  every generated config turns the chart scalars on;
- the source digests, which skip an absent file and never open the held-out trace.

Only ``test_generated_env_args_build_the_wrapper`` builds a simulator, about 15 s.
"""
import contextlib
import copy
import dataclasses
import hashlib
import io
import json
import os
import pickle
import stat
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import yaml

from tests._harness import run_module_tests
from harl.envs.sustaindc.pipeline_env import (
    PIPELINE_AGENTS, make_pipeline_env, validate_pipeline_block)
from pipeline.config import (
    AGENT_OF_PRIOR, ALGORITHM_GROUPS, ENTROPY_ALGORITHMS, PRIORS, SOURCE_GLOBS, EntropySchedule, FrozenMap,
    check_entropy_schedule_scope, entropy_schedule_record, entropy_schedule_scope, expected_last_event,
    load_pipeline_config, pair_stage_name, pipeline_env_args, seed_config, source_digests,
    Traces, stage_kind, stage_learners, stage_names)
from pipeline import config as config_module
from pipeline import stages
from pipeline.records import sha256_file
from utils.utils_cf import obtain_paths

_THESIS_YAML = _ROOT / 'harl/configs/pipeline/thesis.yaml'
_ENV_DIR = _ROOT / 'harl/configs/envs_cfgs'
_ALGO_DIR = _ROOT / 'harl/configs/algos_cfgs'
_SOURCES = _ROOT / 'tests/fixtures/pipeline/SOURCES.json'

CFG = load_pipeline_config(_THESIS_YAML)
TRAIN = CFG.traces.train
HELDOUT_STEM = Path(CFG.traces.heldout).stem
# The shipped held-out file name, pinned by the SHA-256 of the name string so no test spells it. A config that
# names another held-out file fails the tests that compare against this pin.
HELDOUT_NAME_SHA256 = '2c365963ea1cfe7e17f6196a92d1e4baa221516e391a75f6e0de92886508c305'
STAND_IN_HELDOUT = 'stand-in-heldout-trace.csv'     # a made-up name for the temporary trees
ABSENT = '<absent>'

DISCRETE = ('happo', 'hatrpo', 'haa2c', 'mappo', 'hasac', 'had3qn')
CONTINUOUS = ('haddpg', 'hatd3', 'maddpg', 'matd3')
ON_POLICY = ('happo', 'hatrpo', 'haa2c', 'mappo')
# The algorithms whose `lr` drives the policy's optimizer, from reading the code
# (the optimizer lr table in the Task 7 report). hatrpo builds an Adam optimizer it never
# steps: its policy moves by a conjugate-gradient step and a line search.
POLICY_LR = ('happo', 'haa2c', 'mappo', 'hasac', 'had3qn', 'haddpg', 'hatd3', 'maddpg', 'matd3')
NATIVE = {'agent_ls': 43, 'agent_dc': 29, 'agent_bat': 32}
ALL_STAGES = ('prior-workload', 'prior-cooling', 'prior-battery', 'pair-workload-battery',
              'pair-workload-cooling', 'pair-cooling-battery', 'joint')
LOG_DIR = Path('/tmp/pipeline-config-test/happo/stages/x/seed-1/harl')
COMMON = dict(log_dir=LOG_DIR, logger={}, allow_continuous_adapter=False, smoke=False)

# The keys a generated seed config may move off its algorithm yaml, as dotted prefixes.
OVERRIDDEN = ('algo.gamma', 'algo.entropy_coef', 'algo.entropy_schedules', 'model.lr', 'model.critic_lr',
              'train.num_env_steps', 'train.n_rollout_threads', 'train.episode_length',
              'train.eval_interval', 'train.actor_warmup_updates', 'train.init_actors',
              'eval.fixed_month_validation', 'logger', 'seed.seed')


def _init(agents):
    """Placeholder ``init_actors`` entries, one per agent, at the agents' native widths."""
    return [{'path': f'results/pipeline/run/happo/stages/x/seed-1/harl/run/models/candidates/'
                     f'event-8/actor_agent{index}.pt',
             'sha256': f'{index + 1:x}' * 64, 'obs_dim': NATIVE[agent]}
            for index, agent in enumerate(agents)]


INIT = _init(PIPELINE_AGENTS)
INIT_PAIR = _init(['agent_ls', 'agent_bat'])


def _yaml(name):
    return yaml.safe_load((_ENV_DIR / name).read_text(encoding='utf-8'))


def _algo_yaml(algo):
    return yaml.safe_load((_ALGO_DIR / f'{algo}.yaml').read_text(encoding='utf-8'))


def _diff(left, right, prefix=''):
    """Every dotted key at which two parsed yamls differ, as {key: (left, right)}."""
    if isinstance(left, dict) and isinstance(right, dict):
        out = {}
        for key in sorted(set(left) | set(right)):
            path = f'{prefix}{key}'
            if key not in left or key not in right:
                out[path] = (left.get(key, ABSENT), right.get(key, ABSENT))
            else:
                out.update(_diff(left[key], right[key], f'{path}.'))
        return out
    return {} if left == right else {prefix.rstrip('.'): (left, right)}


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), f'{fragment!r} not in {str(exc)!r}'
    else:
        raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _seed(algo='happo', stage='prior-cooling', seed=1, cfg=None, **overrides):
    """One generated seed config, with placeholder actors for a pair or joint stage."""
    cfg = cfg or CFG
    learners = list(stage_learners(cfg, stage))
    init = None if stage_kind(stage) == 'prior' else _init(learners)
    kwargs = dict(COMMON, init_actors=init)
    kwargs.update(overrides)
    return seed_config(cfg, algo=algo, stage=stage, seed=seed, learners=learners, **kwargs)


def _raw():
    return yaml.safe_load(_THESIS_YAML.read_text(encoding='utf-8'))


def _load_changed(change):
    """The config ``change(raw)`` produces, written to a temp file and loaded back."""
    raw = _raw()
    change(raw)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'thesis.yaml'
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
        return load_pipeline_config(path)


@contextlib.contextmanager
def _algo_dir_with(algo, change):
    """Point the generator at a temp algorithm-yaml directory where ``change`` edited ``algo``."""
    raw = _algo_yaml(algo)
    change(raw)
    original = config_module.ALGO_CONFIG_DIR
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / f'{algo}.yaml').write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
        config_module.ALGO_CONFIG_DIR = Path(tmp)
        try:
            yield
        finally:
            config_module.ALGO_CONFIG_DIR = original


# --- The environment yaml ---------------------------------------------------

def test_pipeline_env_yaml_differs_from_c1_only_in_declared_keys():
    pipeline, c1, c2 = _yaml('sustaindc_pipeline.yaml'), _yaml('sustaindc_a10_c1.yaml'), _yaml('sustaindc_a10_c2.yaml')
    block = {'learners': ['agent_ls', 'agent_dc', 'agent_bat'], 'partners': {},
             'cooling_rule_setpoint_c': 15.0, 'seeded_months': True}
    expected = {
        'agents': (['agent_dc', 'agent_bat'], ['agent_ls', 'agent_dc', 'agent_bat']),
        'workload.rule': ('peak_cap', 'agent'),
        'workload.observe_peak_context': (ABSENT, True),
        'workload.peak_context_with_learned_cooling': (ABSENT, True),
        'reward.mode': ('cooling_lockstep', 'trio_lockstep'),
        'lockstep': (c1['lockstep'], ABSENT),
        'pipeline_lockstep': (ABSENT, block),
    }
    assert _diff(c1, pipeline) == expected
    # The learner floor is C1's rule floor already, so it is no difference from C1. It
    # is the number the config declares for the rules, and it differs from C2's 5500.
    assert pipeline['workload']['peak_floor_kw'] == 5000.0 == c1['workload']['peak_floor_kw']
    assert pipeline['workload']['peak_floor_kw'] == CFG.rules.workload_floor_kw
    # The reward is C2's trio_lockstep block, and against C2 only the learner floor and the
    # lockstep block differ.
    assert pipeline['reward'] == c2['reward']
    assert _diff(c2, pipeline) == {
        'workload.peak_floor_kw': (5500.0, 5000.0),
        'lockstep': (c2['lockstep'], ABSENT),
        'pipeline_lockstep': (ABSENT, block),
    }
    # As shipped, the file is a valid joint-stage block.
    parsed = validate_pipeline_block(pipeline)
    assert parsed.learners == PIPELINE_AGENTS and dict(parsed.partners) == {}
    assert pipeline['workload_file'] == TRAIN


# --- Stages -----------------------------------------------------------------

def test_stage_names_default_order():
    assert stage_names(CFG) == ('preflight', 'baselines', 'prior-workload', 'prior-cooling', 'prior-battery',
                                'pair-workload-battery', 'pair-workload-cooling', 'pair-cooling-battery',
                                'joint', 'final', 'report')
    assert stage_learners(CFG, 'pair-cooling-battery') == ('agent_dc', 'agent_bat')
    assert stage_learners(CFG, 'pair-workload-battery') == ('agent_ls', 'agent_bat')
    assert stage_learners(CFG, 'pair-workload-cooling') == ('agent_ls', 'agent_dc')
    for prior in PRIORS:
        assert stage_learners(CFG, f'prior-{prior}') == (AGENT_OF_PRIOR[prior],)
    assert stage_learners(CFG, 'joint') == PIPELINE_AGENTS
    for stage in ('preflight', 'baselines', 'final', 'report'):
        _expect(ValueError, 'no learners', stage_learners, CFG, stage)
    _expect(ValueError, 'not a stage', stage_learners, CFG, 'prior-gpu')


def test_stage_kind_and_pair_names():
    assert [stage_kind(stage) for stage in stage_names(CFG)] == [
        'other', 'other', 'prior', 'prior', 'prior', 'pair', 'pair', 'pair', 'joint', 'other', 'other']
    assert pair_stage_name(('workload', 'battery')) == 'pair-workload-battery'
    assert pair_stage_name(['cooling', 'battery']) == 'pair-cooling-battery'
    for bad in (('battery', 'workload'), ('cooling', 'cooling'), ('workload', 'gpu'), ('workload',)):
        _expect(ValueError, 'pair', pair_stage_name, bad)
    for bad in ('prior-gpu', 'pair-battery-workload', 'pair-workload', 'joint-2', 'final2', ''):
        _expect(ValueError, 'stage', stage_kind, bad)
    assert ALGORITHM_GROUPS == {'happo': 'ready', 'hatrpo': 'ready', 'haa2c': 'ready', 'mappo': 'ready',
                                'hasac': 'port', 'had3qn': 'port', 'haddpg': 'opt_in', 'hatd3': 'opt_in',
                                'maddpg': 'opt_in', 'matd3': 'opt_in'}
    assert AGENT_OF_PRIOR == {'workload': 'agent_ls', 'cooling': 'agent_dc', 'battery': 'agent_bat'}
    assert PRIORS == ('workload', 'cooling', 'battery')


def test_pair_order_validated():
    pairs = [['workload', 'battery'], ['workload', 'cooling'], ['cooling', 'battery']]
    good = _load_changed(lambda raw: raw.update(pair_order=[pairs[2], pairs[0], pairs[1]]))
    assert stage_names(good)[5:8] == ('pair-cooling-battery', 'pair-workload-battery', 'pair-workload-cooling')
    for bad in (
        pairs[:2],                                                    # a pair missing
        pairs + [['workload', 'battery']],                            # four pairs
        [pairs[0], pairs[0], pairs[2]],                               # a pair repeated, one missing
        [['battery', 'workload'], pairs[1], pairs[2]],                # out of prior order
        [['cooling', 'cooling'], pairs[1], pairs[2]],                 # the same agent twice
        [['workload', 'gpu'], pairs[1], pairs[2]],                    # an unknown name
        [pairs[0], pairs[1], 'cooling-battery'],                      # not a pair at all
        [],
        'workload-battery',
    ):
        _expect(ValueError, 'pair_order', _load_changed, lambda raw, bad=bad: raw.update(pair_order=bad))
    for bad in (['workload', 'cooling'], ['workload', 'cooling', 'cooling'],
                ['workload', 'cooling', 'gpu'], 'workload'):
        _expect(ValueError, 'prior_order', _load_changed, lambda raw, bad=bad: raw.update(prior_order=bad))
    reordered = _load_changed(lambda raw: raw.update(prior_order=['battery', 'workload', 'cooling']))
    assert stage_names(reordered)[2:5] == ('prior-battery', 'prior-workload', 'prior-cooling')


# --- Seed configs -----------------------------------------------------------

def test_budgets():
    prior = seed_config(CFG, algo='happo', stage='prior-cooling', seed=1, learners=['agent_dc'], **COMMON)
    assert prior['algo_args']['train']['num_env_steps'] == 1_638_400
    joint = seed_config(CFG, algo='happo', stage='joint', seed=1, learners=list(PIPELINE_AGENTS),
                        init_actors=INIT, **COMMON)
    assert joint['algo_args']['train']['num_env_steps'] == 1_966_080
    assert joint['algo_args']['train']['actor_warmup_updates'] == 20      # key path as a10-c2-make-configs.py uses
    pair = seed_config(CFG, algo='happo', stage='pair-workload-battery', seed=1, learners=['agent_ls', 'agent_bat'],
                       init_actors=INIT_PAIR, **COMMON)
    assert pair['algo_args']['train']['num_env_steps'] == 1_966_080
    assert pair['algo_args']['train']['actor_warmup_updates'] == 20

    for config in (prior, pair, joint):
        train = config['algo_args']['train']
        assert train['n_rollout_threads'] == 16 and train['episode_length'] == 1024
        assert train['eval_interval'] == 10
        assert config['algo_args']['eval']['fixed_month_validation']['retain_top_k'] == 5
        assert train['num_env_steps'] % (1024 * 16) == 0
        assert config['main_args'] == {'algo': 'happo', 'env': 'sustaindc'}
    # A prior starts fresh with no warm-up. A pair or joint stage starts from its incoming actors.
    assert 'actor_warmup_updates' not in prior['algo_args']['train']
    assert 'init_actors' not in prior['algo_args']['train']
    assert prior['algo_args']['train']['model_dir'] is None
    assert joint['algo_args']['train']['init_actors'] == INIT
    assert pair['algo_args']['train']['init_actors'] == INIT_PAIR
    # The budget is per stage kind: a pair stage follows budget.pair, not budget.joint.
    changed = dataclasses.replace(CFG, budget=dataclasses.replace(
        CFG.budget, pair=dataclasses.replace(CFG.budget.pair, updates=60, warmup_updates=10)))
    pair_changed = _seed(stage='pair-cooling-battery', cfg=changed)
    assert pair_changed['algo_args']['train']['num_env_steps'] == 60 * 1024 * 16
    assert pair_changed['algo_args']['train']['actor_warmup_updates'] == 10
    assert _seed(stage='joint', cfg=changed)['algo_args']['train']['num_env_steps'] == 1_966_080
    retained = dataclasses.replace(CFG, budget=dataclasses.replace(
        CFG.budget, prior=dataclasses.replace(CFG.budget.prior, retain_top_k=3)))
    assert _seed(cfg=retained)['algo_args']['eval']['fixed_month_validation']['retain_top_k'] == 3
    assert _seed(stage='joint', cfg=retained)['algo_args']['eval']['fixed_month_validation']['retain_top_k'] == 5
    # Every algorithm gets the same environment-step budget.
    for algo in DISCRETE:
        assert _seed(algo=algo)['algo_args']['train']['num_env_steps'] == 1_638_400
        assert _seed(algo=algo, stage='joint')['algo_args']['train']['num_env_steps'] == 1_966_080


def test_expected_last_event():
    for stage in ('prior-workload', 'prior-cooling', 'prior-battery', 'pair-workload-battery',
                  'pair-workload-cooling', 'pair-cooling-battery', 'joint'):
        assert expected_last_event(CFG, stage=stage, smoke=False) == 10, stage
        assert expected_last_event(CFG, stage=stage, smoke=True) == 2, stage
    # Candidates start after the warm-up validations, which are records only.
    changed = dataclasses.replace(CFG, budget=dataclasses.replace(
        CFG.budget, joint=dataclasses.replace(CFG.budget.joint, updates=130, warmup_updates=30)))
    assert expected_last_event(changed, stage='joint', smoke=False) == 10
    for stage in ('preflight', 'baselines', 'final', 'report'):
        _expect(ValueError, 'no training', expected_last_event, CFG, stage=stage, smoke=False)


def test_shared_settings_applied():
    for algo in DISCRETE:
        config = _seed(algo=algo)
        algo_args = config['algo_args']
        assert algo_args['algo']['gamma'] == 0.995, algo
        assert algo_args['model']['lr'] == 3e-4, algo
        assert algo_args['model']['critic_lr'] == 3e-4, algo
        yaml_algo = _algo_yaml(algo)['algo']
        if algo in ('happo', 'haa2c', 'mappo'):
            assert algo_args['algo']['entropy_coef'] == 0.1, algo
        else:
            assert 'entropy_coef' not in algo_args['algo'], algo     # hatrpo has none, and nobody gains one
        if algo == 'hasac':
            assert algo_args['algo']['alpha'] == yaml_algo['alpha'] == 0.001
            assert algo_args['algo']['auto_alpha'] is False
    # The shared settings also reach the four opt-in algorithms, behind the flag.
    for algo in CONTINUOUS:
        algo_args = _seed(algo=algo, allow_continuous_adapter=True)['algo_args']
        assert (algo_args['algo']['gamma'], algo_args['model']['lr'], algo_args['model']['critic_lr']) == \
            (0.995, 3e-4, 3e-4), algo
    # A changed shared setting changes the config.
    changed = dataclasses.replace(CFG, shared_hyperparameters=dataclasses.replace(
        CFG.shared_hyperparameters, gamma=0.9, lr=2e-4, critic_lr=5e-4, entropy_coef=0.05))
    args = _seed(cfg=changed)['algo_args']
    assert (args['algo']['gamma'], args['model']['lr'], args['model']['critic_lr'],
            args['algo']['entropy_coef']) == (0.9, 2e-4, 5e-4, 0.05)


def test_every_other_key_stays_at_the_yaml_value():
    for algo in DISCRETE + CONTINUOUS:
        for stage in ('prior-cooling', 'pair-workload-battery', 'joint'):
            algo_args = _seed(algo=algo, stage=stage, allow_continuous_adapter=True)['algo_args']
            moved = _diff(_algo_yaml(algo), algo_args)
            # Task 22a round 2 ruling, extended to the four continuous algorithms by Task 23: the off-policy
            # algorithms set eval.use_eval false, because their legacy evaluation environments are never read
            # under fixed-month validation. No on-policy algorithm may.
            allowed = OVERRIDDEN + (('eval.use_eval',) if algo in ('hasac', 'had3qn') + CONTINUOUS else ())
            stray = [key for key in moved if not key.startswith(allowed)]
            assert not stray, (algo, stage, {key: moved[key] for key in stray})
        # The yaml's own settings that a person might expect to change stay where they are.
        yaml_args = _algo_yaml(algo)
        assert algo_args['algo']['share_param'] is False is yaml_args['algo']['share_param']
        assert algo_args['train']['use_linear_lr_decay'] is yaml_args['train']['use_linear_lr_decay']
        assert algo_args['device'] == yaml_args['device']
        assert algo_args['render'] == yaml_args['render']


def test_team_lr_where_lr_drives_the_policy():
    for algo in DISCRETE + CONTINUOUS:
        for stage in ('prior-workload', 'prior-cooling', 'prior-battery'):
            model = _seed(algo=algo, stage=stage, allow_continuous_adapter=True)['algo_args']['model']
            assert (model['lr'], model['critic_lr']) == (3e-4, 3e-4), (algo, stage)
        for stage in ('pair-workload-battery', 'pair-workload-cooling', 'pair-cooling-battery', 'joint'):
            model = _seed(algo=algo, stage=stage, allow_continuous_adapter=True)['algo_args']['model']
            expected = 1e-4 if algo in POLICY_LR else 3e-4
            assert model['lr'] == expected, (algo, stage, model['lr'])
            assert model['critic_lr'] == 3e-4, (algo, stage)       # C2 kept the critic at 3e-4
    assert 'hatrpo' not in POLICY_LR
    # The pair and joint rates are separate keys.
    split = dataclasses.replace(CFG, shared_hyperparameters=dataclasses.replace(
        CFG.shared_hyperparameters, pair_lr=2e-4, joint_lr=5e-5))
    assert _seed(stage='pair-cooling-battery', cfg=split)['algo_args']['model']['lr'] == 2e-4
    assert _seed(stage='joint', cfg=split)['algo_args']['model']['lr'] == 5e-5
    assert _seed(stage='prior-cooling', cfg=split)['algo_args']['model']['lr'] == 3e-4


def test_share_param_true_refused():
    for algo in DISCRETE:
        assert _seed(algo=algo)['algo_args']['algo']['share_param'] is False, algo
    for algo in ('happo', 'hasac'):
        with _algo_dir_with(algo, lambda raw: raw['algo'].update(share_param=True)):
            _expect(ValueError, 'share_param', _seed, algo=algo)
            _expect(ValueError, 'share_param', _seed, algo=algo, stage='joint')


def test_validation_seed_stays_102():
    assert CFG.scenario_seed == 102
    for seed in (1, 2, 3):
        for algo in ('happo', 'hatrpo', 'haa2c', 'mappo'):
            algo_args = _seed(algo=algo, seed=seed)['algo_args']
            assert algo_args['eval']['fixed_month_validation']['seed'] == 102, (algo, seed)
            assert algo_args['seed'] == {'seed_specify': True, 'seed': seed}, (algo, seed)
    # The validation seed is the config's scenario seed, never the training seed.
    other = dataclasses.replace(CFG, scenario_seed=7)
    assert _seed(seed=2, cfg=other)['algo_args']['eval']['fixed_month_validation']['seed'] == 7
    _expect(ValueError, 'seed 9', _seed, seed=9)
    # The validation block is the A2 protocol on the four validation months, for every algorithm.
    fmv = _seed(algo='hatrpo')['algo_args']['eval']['fixed_month_validation']
    assert fmv == {
        'enabled': True, 'seed': 102, 'require_zero_queue_overflow': True, 'require_zero_overdue_steps': True,
        'require_zero_thermal_clamp_steps': True, 'require_zero_capacity_exceeded_steps': True,
        'require_zero_terminal_backlog': True,
        'max_terminal_soc_restore_grid_kwh': None, 'retain_top_k': 5,
        'cases': [['winter', 0], ['spring', 90], ['summer', 181], ['autumn', 273]]}


def test_no_generated_config_names_the_heldout_trace():
    assert CFG.traces.train == 'Alibaba_CPU_Data_Hourly_1.csv'
    assert hashlib.sha256(CFG.traces.heldout.encode('utf-8')).hexdigest() == HELDOUT_NAME_SHA256
    assert CFG.traces.heldout == f'{HELDOUT_STEM}.csv'
    for algo in DISCRETE:
        for stage in ALL_STAGES:
            for smoke in (False, True):
                text = json.dumps(_seed(algo=algo, stage=stage, smoke=smoke))
                assert HELDOUT_STEM not in text, (algo, stage, smoke)
                assert TRAIN in text
    learner_sets = ([], ['agent_ls'], ['agent_dc'], ['agent_bat'], ['agent_ls', 'agent_dc'],
                    ['agent_ls', 'agent_bat'], ['agent_dc', 'agent_bat'], list(PIPELINE_AGENTS))
    for learners in learner_sets:
        for smoke in (False, True):
            args = pipeline_env_args(CFG, learners=learners, workload_file=CFG.traces.train, smoke=smoke)
            assert HELDOUT_STEM not in json.dumps(args), learners
            assert args['workload_file'] == TRAIN
    # The pipeline's own files: the environment yaml never names the held-out trace; the pipeline
    # config declares it, and only there.
    assert HELDOUT_STEM not in (_ENV_DIR / 'sustaindc_pipeline.yaml').read_text(encoding='utf-8')
    assert HELDOUT_STEM in _THESIS_YAML.read_text(encoding='utf-8')
    assert HELDOUT_STEM not in Path(config_module.__file__).read_text(encoding='utf-8')


def test_smoke_budgets_and_one_month():
    for stage in ALL_STAGES:
        config = _seed(stage=stage, smoke=True)
        algo_args = config['algo_args']
        train = algo_args['train']
        assert algo_args['eval']['fixed_month_validation']['cases'] == [['winter', 0]], stage
        assert train['n_rollout_threads'] == 2 and train['episode_length'] == 64, stage
        assert train['eval_interval'] == 1, stage
        if stage_kind(stage) == 'prior':
            assert train['num_env_steps'] == 2 * 64 * 2
            assert 'actor_warmup_updates' not in train
        else:
            assert train['num_env_steps'] == 3 * 64 * 2
            assert train['actor_warmup_updates'] == 1
        # The month is the same scenario: seed 102, and the real run's four months are untouched.
        assert algo_args['eval']['fixed_month_validation']['seed'] == 102
        real = _seed(stage=stage)['algo_args']['eval']['fixed_month_validation']['cases']
        assert real == [['winter', 0], ['spring', 90], ['summer', 181], ['autumn', 273]]
    # Each smoke budget follows its own keys.
    varied = dataclasses.replace(CFG, smoke=dataclasses.replace(
        CFG.smoke, updates=4, pair_updates=5, pair_warmup_updates=2, joint_updates=7, joint_warmup_updates=3))
    assert _seed(stage='prior-battery', smoke=True, cfg=varied)['algo_args']['train']['num_env_steps'] == 4 * 128
    pair_train = _seed(stage='pair-workload-cooling', smoke=True, cfg=varied)['algo_args']['train']
    assert (pair_train['num_env_steps'], pair_train['actor_warmup_updates']) == (5 * 128, 2)
    joint_train = _seed(stage='joint', smoke=True, cfg=varied)['algo_args']['train']
    assert (joint_train['num_env_steps'], joint_train['actor_warmup_updates']) == (7 * 128, 3)
    # Smoke months follow the config, and must be validation months.
    changed = dataclasses.replace(CFG, smoke=dataclasses.replace(CFG.smoke, months=(90, 273)))
    assert _seed(smoke=True, cfg=changed)['algo_args']['eval']['fixed_month_validation']['cases'] == \
        [['spring', 90], ['autumn', 273]]
    _expect(ValueError, 'smoke.months', _load_changed, lambda raw: raw['smoke'].update(months=[31]))
    # Smoke leaves the environment as it is.
    for learners in ([], ['agent_dc'], list(PIPELINE_AGENTS)):
        assert pipeline_env_args(CFG, learners=learners, workload_file=TRAIN, smoke=True) == \
            pipeline_env_args(CFG, learners=learners, workload_file=TRAIN, smoke=False)
    # W&B stays off the network during smoke unless the caller asks, D6.
    assert _seed(smoke=True)['algo_args']['logger']['wandb']['mode'] == 'offline'
    assert _seed()['algo_args']['logger']['wandb']['mode'] == 'online'
    forced = _seed(smoke=True, logger={'wandb': {'mode': 'online'}})
    assert forced['algo_args']['logger']['wandb']['mode'] == 'online'


def test_continuous_algorithms_need_the_flag():
    for algo in CONTINUOUS:
        assert ALGORITHM_GROUPS[algo] == 'opt_in'
        _expect(ValueError, 'allow', seed_config, CFG, algo=algo, stage='prior-cooling', seed=1,
                learners=['agent_dc'], **COMMON)
        _expect(ValueError, algo, seed_config, CFG, algo=algo, stage='joint', seed=1,
                learners=list(PIPELINE_AGENTS), init_actors=INIT, **COMMON)
        config = _seed(algo=algo, allow_continuous_adapter=True)
        assert config['main_args']['algo'] == algo
    # The flag changes nothing for the six discrete algorithms.
    for algo in DISCRETE:
        assert _seed(algo=algo, allow_continuous_adapter=True) == _seed(algo=algo)
    _expect(ValueError, 'unknown algorithm', _seed, algo='ppo')


def test_pipeline_scalars_on_in_generated_configs():
    for algo in DISCRETE + CONTINUOUS:
        for stage in ALL_STAGES:
            for smoke in (False, True):
                logger = _seed(algo=algo, stage=stage, smoke=smoke, allow_continuous_adapter=True)['algo_args']['logger']
                assert logger['pipeline_scalars'] is True, (algo, stage, smoke)
    # The caller's logger block is merged in, and cannot turn the scalars off.
    lines = {'all-noop': {'winter': 1234.0}}
    caller = {'pipeline_reference_lines': lines, 'pipeline_scalars': False,
              'wandb': {'group': 'run-1', 'tags': ['prior-cooling'], 'mode': 'disabled'}}
    before = copy.deepcopy(caller)
    logger = _seed(logger=caller)['algo_args']['logger']
    assert caller == before                                      # the caller's mapping is untouched
    assert logger['pipeline_scalars'] is True
    assert logger['pipeline_reference_lines'] == lines
    assert logger['log_dir'] == str(LOG_DIR)
    wandb = logger['wandb']
    assert (wandb['group'], wandb['tags'], wandb['mode'], wandb['enabled']) == ('run-1', ['prior-cooling'], 'disabled', False)
    assert wandb['project'] == CFG.wandb.project == 'sustaindc-pipeline'
    default = _seed()['algo_args']['logger']['wandb']
    assert (default['mode'], default['enabled'], default['entity']) == ('online', True, None)
    assert default['failure_policy'] == 'local_only'


def test_on_policy_warmup_is_checked_by_the_runner_helper():
    # Every on-policy config is run through the runner's own warm-up check before it is returned,
    # so a config the runner would refuse never leaves seed_config. Off-policy runners have no warm-up.
    calls = []
    original = config_module.actor_warmup_updates

    def spy(algo_args, *, supported):
        calls.append((algo_args['train'].get('actor_warmup_updates'), supported))
        return original(algo_args, supported=supported)

    config_module.actor_warmup_updates = spy
    try:
        _seed(algo='happo', stage='prior-cooling')
        _seed(algo='mappo', stage='pair-workload-battery')
        _seed(algo='hasac', stage='joint')
    finally:
        config_module.actor_warmup_updates = original
    assert calls == [(None, True), (20, True)], calls


def test_seed_config_refuses_bad_calls():
    base = dict(algo='happo', seed=1, **COMMON)
    _expect(ValueError, 'learners', seed_config, CFG, stage='prior-cooling', learners=['agent_ls'], **base)
    _expect(ValueError, 'learners', seed_config, CFG, stage='pair-cooling-battery',
            learners=['agent_bat', 'agent_dc'], init_actors=INIT_PAIR, **base)
    _expect(ValueError, 'stage', seed_config, CFG, stage='final', learners=[], **base)
    _expect(ValueError, 'stage', seed_config, CFG, stage='baselines', learners=[], **base)
    # A prior never starts from saved actors. A pair or joint stage always does, one per learner.
    _expect(ValueError, 'init_actors', seed_config, CFG, stage='prior-cooling', learners=['agent_dc'],
            init_actors=_init(['agent_dc']), **base)
    _expect(ValueError, 'init_actors', seed_config, CFG, stage='joint', learners=list(PIPELINE_AGENTS), **base)
    _expect(ValueError, 'init_actors', seed_config, CFG, stage='pair-workload-battery',
            learners=['agent_ls', 'agent_bat'], init_actors=INIT, **base)
    bad = copy.deepcopy(INIT_PAIR)
    bad[0]['sha256'] = 'xyz'
    _expect(ValueError, 'sha256', seed_config, CFG, stage='pair-workload-battery',
            learners=['agent_ls', 'agent_bat'], init_actors=bad, **base)
    # The returned config is plain JSON, shares nothing with the caller's actors, and is the same
    # when the call is repeated.
    passed = copy.deepcopy(INIT_PAIR)
    config = seed_config(CFG, stage='pair-workload-battery', learners=['agent_ls', 'agent_bat'],
                         init_actors=passed, **base)
    assert json.loads(json.dumps(config, allow_nan=False)) == config
    assert _seed(logger={'note': ('a', 1)})['algo_args']['logger']['note'] == ['a', 1]
    _expect(ValueError, 'JSON', _seed, logger={'bad': Path('x')})
    config['algo_args']['train']['init_actors'][0]['path'] = 'changed'
    assert passed == INIT_PAIR
    assert _seed(stage='joint') == _seed(stage='joint')


def test_generated_env_args_build_the_wrapper():
    """Builds one real simulator pair, about 15 s."""
    args = pipeline_env_args(CFG, learners=['agent_dc'], workload_file=TRAIN, smoke=False)
    assert validate_pipeline_block(args).learners == ('agent_dc',)
    with contextlib.redirect_stdout(io.StringIO()):
        env = make_pipeline_env(args)
    assert env.agents == ['agent_dc']
    assert env.observation_space[0].shape == (NATIVE['agent_dc'],)
    assert env.share_observation_space[0].shape == (107,)       # D2: three native widths, 2, one learner


def test_env_args_take_rules_from_the_config():
    args = pipeline_env_args(CFG, learners=['agent_dc'], workload_file=TRAIN, smoke=False)
    assert args['pipeline_lockstep'] == {
        'learners': ['agent_dc'], 'partners': {'agent_ls': 'rule', 'agent_bat': 'rule'},
        'cooling_rule_setpoint_c': 15.0, 'seeded_months': True}
    assert args['agents'] == list(PIPELINE_AGENTS) and args['reward']['mode'] == 'trio_lockstep'
    assert 'lockstep' not in args
    assert args['workload'] == {'mode': 'peak_limit', 'rule': 'agent', 'peak_floor_kw': 5000.0,
                                'observe_peak_context': True, 'peak_context_with_learned_cooling': True}
    changed = dataclasses.replace(CFG, rules=dataclasses.replace(
        CFG.rules, workload_floor_kw=4500.0, cooling_setpoint_c=16.0))
    args = pipeline_env_args(changed, learners=['agent_dc'], workload_file=TRAIN, smoke=False)
    assert args['workload']['peak_floor_kw'] == 4500.0
    assert args['pipeline_lockstep']['cooling_rule_setpoint_c'] == 16.0
    # Learners are in simulator order, and every non-learner needs a partner.
    _expect(ValueError, 'simulator order', pipeline_env_args, CFG, learners=['agent_bat', 'agent_ls'],
            workload_file=TRAIN, smoke=False)
    _expect(ValueError, 'neither a learner nor a partner', pipeline_env_args, CFG, learners=['agent_dc'],
            partners={'agent_ls': 'rule'}, workload_file=TRAIN, smoke=False)
    scoring = pipeline_env_args(CFG, learners=[], workload_file=TRAIN, smoke=False)
    assert scoring['pipeline_lockstep']['partners'] == {name: 'rule' for name in PIPELINE_AGENTS}
    # Calls share nothing.
    scoring['workload']['peak_floor_kw'] = 1.0
    assert pipeline_env_args(CFG, learners=[], workload_file=TRAIN, smoke=False)['workload']['peak_floor_kw'] == 5000.0
    _expect(ValueError, 'workload_file', pipeline_env_args, CFG, learners=[], workload_file='', smoke=False)
    other = pipeline_env_args(CFG, learners=[], workload_file='Other_Trace.csv', smoke=False)
    assert other['workload_file'] == 'Other_Trace.csv'


def test_third_agent_partner_follows_config():
    pair = pipeline_env_args(CFG, learners=['agent_ls', 'agent_bat'], workload_file=TRAIN, smoke=False)
    assert pair['pipeline_lockstep']['partners'] == {'agent_dc': 'rule'}
    noop = dataclasses.replace(CFG, partners=dataclasses.replace(CFG.partners, cooling='noop'))
    pair = pipeline_env_args(noop, learners=['agent_ls', 'agent_bat'], workload_file=TRAIN, smoke=False)
    assert pair['pipeline_lockstep']['partners'] == {'agent_dc': 'noop'}
    assert _seed(stage='pair-workload-battery', cfg=noop)['env_args']['pipeline_lockstep']['partners'] == \
        {'agent_dc': 'noop'}
    # The other two pairs pick up the workload and battery settings, by agent.
    mixed = dataclasses.replace(CFG, partners=dataclasses.replace(CFG.partners, workload='noop', battery='rule'))
    assert pipeline_env_args(mixed, learners=['agent_dc', 'agent_bat'], workload_file=TRAIN,
                             smoke=False)['pipeline_lockstep']['partners'] == {'agent_ls': 'noop'}
    assert pipeline_env_args(mixed, learners=['agent_ls', 'agent_dc'], workload_file=TRAIN,
                             smoke=False)['pipeline_lockstep']['partners'] == {'agent_bat': 'rule'}
    # An explicit mapping wins over the config, and the joint stage has no partner.
    explicit = pipeline_env_args(CFG, learners=['agent_ls', 'agent_bat'], partners={'agent_dc': 'noop'},
                                 workload_file=TRAIN, smoke=False)
    assert explicit['pipeline_lockstep']['partners'] == {'agent_dc': 'noop'}
    assert _seed(stage='joint')['env_args']['pipeline_lockstep']['partners'] == {}
    # Every prior stage's two partners are the other two agents, per the config.
    assert _seed(stage='prior-cooling')['env_args']['pipeline_lockstep']['partners'] == \
        {'agent_ls': 'rule', 'agent_bat': 'rule'}


# --- Loading ----------------------------------------------------------------

def test_locked_records_are_the_five_a10_hashes():
    sources = json.loads(_SOURCES.read_text(encoding='utf-8'))
    names = ('a10-c1-gate-seed102.json', 'a10-c1-selection-seed102.json', 'a10-c2-selection-seed102.json',
             'a10-c2-transfer-gate-seed102.json', 'a10-physics-baseline-seed102.json')
    expected = {f'results/matched-evaluations/{name}': sources[f'results/matched-evaluations/{name}']['sha256']
                for name in names}
    assert dict(CFG.locked_records) == expected
    assert [value[:8] for value in expected.values()] == [
        'f4d23d68', 'eee0e12c', '44b07bc7', 'd749c963', '25a04816']
    assert all(len(value) == 64 for value in CFG.locked_records.values())
    # The file is the real thing, as shipped.
    assert CFG.seeds == (1, 2, 3) and CFG.scenario_seed == 102 and CFG.workers == 12
    assert CFG.results_root == 'results/pipeline'
    assert CFG.prior_order == PRIORS and len(CFG.pair_order) == 3
    for bad in ({'results/x.json': 'abc'}, {'/abs/x.json': 'a' * 64}, {'../x.json': 'a' * 64}):
        _expect(ValueError, 'locked_records', _load_changed, lambda raw, bad=bad: raw.update(locked_records=bad))


def test_shipped_config_values_are_the_declared_ones():
    """Every value of harl/configs/pipeline/thesis.yaml, as the plan declares it."""
    assert CFG.schema_version == 1
    assert CFG.results_root == 'results/pipeline'
    assert CFG.env_config == 'harl/configs/envs_cfgs/sustaindc_pipeline.yaml'
    assert (CFG.seeds, CFG.scenario_seed, CFG.workers) == ((1, 2, 3), 102, 12)
    assert CFG.prior_order == ('workload', 'cooling', 'battery')
    assert CFG.pair_order == (('workload', 'battery'), ('workload', 'cooling'), ('cooling', 'battery'))
    assert dataclasses.asdict(CFG.partners) == {'workload': 'rule', 'cooling': 'rule', 'battery': 'rule'}
    assert dataclasses.asdict(CFG.rules) == {
        'workload_floor_kw': 5000.0, 'cooling_setpoint_c': 15.0, 'battery_recharge_soc': 0.5}
    assert dataclasses.asdict(CFG.shared_hyperparameters) == {
        'gamma': 0.995, 'lr': 3.0e-4, 'critic_lr': 3.0e-4, 'entropy_coef': 0.1, 'pair_lr': 1.0e-4, 'joint_lr': 1.0e-4}
    stage = dict(n_rollout_threads=16, episode_length=1024, eval_every_updates=10, retain_top_k=5)
    assert dataclasses.asdict(CFG.budget) == {
        'prior': dict(updates=100, warmup_updates=0, **stage),
        'pair': dict(updates=120, warmup_updates=20, **stage),
        'joint': dict(updates=120, warmup_updates=20, **stage)}
    assert dataclasses.asdict(CFG.criteria) == {
        'prior_bar_noop_fraction': 0.001, 'team_min_months_below': 3, 'team_demand_tolerance_c': 0.5,
        'reconciliation_tolerance_c': 100.0}
    assert dataclasses.asdict(CFG.months) == {
        'validation': (0, 90, 181, 273), 'selection': (31, 120, 212, 304), 'test': (59, 151, 243, 334)}
    assert dataclasses.asdict(CFG.traces) == {
        'train': 'Alibaba_CPU_Data_Hourly_1.csv', 'heldout': CFG.traces.heldout}
    assert hashlib.sha256(CFG.traces.heldout.encode('utf-8')).hexdigest() == HELDOUT_NAME_SHA256
    assert dataclasses.asdict(CFG.wandb) == {'mode': 'online', 'project': 'sustaindc-pipeline', 'entity': None}
    assert dataclasses.asdict(CFG.smoke) == {
        'updates': 2, 'pair_updates': 3, 'pair_warmup_updates': 1, 'joint_updates': 3, 'joint_warmup_updates': 1,
        'n_rollout_threads': 2, 'episode_length': 64, 'eval_every_updates': 1, 'months': (0,)}
    assert CFG.entropy_schedules == {}
    # Every key of the file is commented, so a reader meets the meaning before the value.
    lines = _THESIS_YAML.read_text(encoding='utf-8').splitlines()
    for key in _raw():
        index = next(i for i, line in enumerate(lines) if line.startswith(f'{key}:'))
        assert index > 0 and lines[index - 1].lstrip().startswith('#'), key


def test_unknown_keys_and_schema_version_refused():
    _expect(ValueError, 'schema_version', _load_changed, lambda raw: raw.update(schema_version=2))
    _expect(ValueError, 'schema_version', _load_changed, lambda raw: raw.update(schema_version=True))
    _expect(ValueError, 'schema_version', _load_changed, lambda raw: raw.pop('schema_version'))
    # The schema version is judged before the keys, so a newer file reports its version, not its new keys.
    _expect(ValueError, 'schema_version', _load_changed, lambda raw: (raw.update(schema_version=2), raw.update(extra=1)))
    _expect(ValueError, 'extra', _load_changed, lambda raw: raw.update(extra=1))
    _expect(ValueError, 'seeds', _load_changed, lambda raw: raw.pop('seeds'))
    _expect(ValueError, 'extra', _load_changed, lambda raw: raw['budget']['prior'].update(extra=1))
    _expect(ValueError, 'warmup_updates', _load_changed, lambda raw: raw['budget']['prior'].update(warmup_updates=5))
    _expect(ValueError, 'extra', _load_changed, lambda raw: raw['rules'].update(extra=1))
    _expect(ValueError, 'extra', _load_changed, lambda raw: raw['smoke'].update(extra=1))
    _expect(ValueError, 'mapping', _load_changed, lambda raw: raw.update(budget=[1]))
    # A string where a number belongs is refused; YAML reads 3e-4 without a dot as a string.
    _expect(ValueError, 'lr', _load_changed, lambda raw: raw['shared_hyperparameters'].update(lr='3e-4'))
    _expect(ValueError, 'updates', _load_changed, lambda raw: raw['budget']['prior'].update(updates=100.0))
    _expect(ValueError, 'updates', _load_changed, lambda raw: raw['budget']['prior'].update(updates=True))
    _expect(ValueError, 'updates', _load_changed, lambda raw: raw['budget']['prior'].update(updates=0))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'x.yaml'
        path.write_text('- a\n- b\n', encoding='utf-8')
        _expect(ValueError, 'mapping', load_pipeline_config, path)
        path.write_text('schema_version: 1\n', encoding='utf-8')
        _expect(ValueError, 'missing', load_pipeline_config, path)


def test_config_sections_are_validated():
    _expect(ValueError, 'partners', _load_changed, lambda raw: raw['partners'].update(cooling='fast'))
    _expect(ValueError, 'partners', _load_changed, lambda raw: raw['partners'].pop('cooling'))
    _expect(ValueError, 'warmup_updates', _load_changed, lambda raw: raw['budget']['pair'].update(warmup_updates=120))
    _expect(ValueError, 'warmup_updates', _load_changed, lambda raw: raw['smoke'].update(joint_warmup_updates=3))
    _expect(ValueError, 'months', _load_changed, lambda raw: raw['months'].update(test=[0, 151, 243, 334]))
    _expect(ValueError, 'months', _load_changed, lambda raw: raw['months'].update(validation=[0, 90, 181]))
    _expect(ValueError, 'months', _load_changed, lambda raw: raw['months'].update(selection=[31, 120, 212, 5]))
    _expect(ValueError, 'traces', _load_changed, lambda raw: raw['traces'].update(heldout='Alibaba_CPU_Data_Hourly_1.csv'))
    _expect(ValueError, 'traces', _load_changed, lambda raw: raw['traces'].update(train='data/x.csv'))
    _expect(ValueError, 'battery_recharge_soc', _load_changed,
            lambda raw: raw['rules'].update(battery_recharge_soc=0.6))
    _expect(ValueError, 'cooling_setpoint_c', _load_changed, lambda raw: raw['rules'].update(cooling_setpoint_c=10.0))
    _expect(ValueError, 'workload_floor_kw', _load_changed, lambda raw: raw['rules'].update(workload_floor_kw=0.0))
    _expect(ValueError, 'seeds', _load_changed, lambda raw: raw.update(seeds=[1, 1, 2]))
    _expect(ValueError, 'seeds', _load_changed, lambda raw: raw.update(seeds=[]))
    _expect(ValueError, 'mode', _load_changed, lambda raw: raw['wandb'].update(mode='live'))
    _expect(ValueError, 'team_min_months_below', _load_changed,
            lambda raw: raw['criteria'].update(team_min_months_below=5))
    _expect(ValueError, 'gamma', _load_changed, lambda raw: raw['shared_hyperparameters'].update(gamma=1.5))
    _expect(ValueError, 'gamma', _load_changed, lambda raw: raw['shared_hyperparameters'].update(gamma=True))
    _expect(ValueError, 'lr', _load_changed, lambda raw: raw['shared_hyperparameters'].update(lr=float('nan')))
    _expect(ValueError, 'workers', _load_changed, lambda raw: raw.update(workers=0))
    # The shipped config survives a round trip through pickle, as a spawned scorer needs.
    assert pickle.loads(pickle.dumps(CFG)) == CFG
    assert copy.deepcopy(CFG) == CFG
    assert CFG.partners.cooling == CFG.partners['cooling'] == 'rule'
    assert dict(CFG.partners) == {'workload': 'rule', 'cooling': 'rule', 'battery': 'rule'}
    assert list(CFG.partners) == list(PRIORS) and len(CFG.partners) == 3
    _expect(KeyError, 'agent_dc', CFG.partners.__getitem__, 'agent_dc')
    try:
        CFG.seeds = (9,)
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError('the config must be frozen')


# --- Source digests ---------------------------------------------------------

def test_source_digests_cover_the_sources_and_skip_the_heldout():
    digests = source_digests(_ROOT, CFG)
    assert list(digests) == sorted(digests)
    for name in ('pipeline/config.py', 'pipeline/records.py', 'train_sustaindc.py', 'sustaindc_env.py',
                 'harl/envs/sustaindc/pipeline_env.py', 'harl/runners/validation_mixin.py', 'utils/reward_creator.py',
                 'envs/datacenter.py', 'harl/configs/pipeline/thesis.yaml',
                 'harl/configs/envs_cfgs/sustaindc_pipeline.yaml', 'harl/configs/algos_cfgs/happo.yaml',
                 f'data/Workload/{TRAIN}', 'data/CarbonIntensity/QC_NG_&_avgCI.csv',
                 'data/Weather/CAN_QC_Montreal-Trudeau.Intl.AP.716270_TMYx.2011-2025.epw',
                 'data/Pricing/hydro_quebec_2026.yaml', 'utils/dc_config.json'):
        assert name in digests, name
        assert digests[name] == sha256_file(_ROOT / name), name
    assert not any('__pycache__' in name or name.endswith('.pyc') for name in digests)
    assert not any(HELDOUT_STEM in name for name in digests)
    # The environment yaml is hashed because the config names it, not because a glob lists every one: the only
    # environment yaml in the digests is the config's own.
    assert [name for name in digests if name.startswith('harl/configs/envs_cfgs/')] == [CFG.env_config]
    # train_pipeline.py is listed, and hashed once it exists; its absence is never an error.
    assert 'train_pipeline.py' in SOURCE_GLOBS
    assert ('train_pipeline.py' in digests) == (_ROOT / 'train_pipeline.py').exists()
    assert source_digests(_ROOT, CFG) == digests


_EPW = obtain_paths('montreal')[1]
_TREE_DATA = ['data/Workload/train-stand-in.csv', 'data/Weather/' + _EPW, 'data/CarbonIntensity/carbon.csv',
              'custom/prices.yaml', 'custom/prices.csv', 'custom/dc.json']
_TREE_ENV = ('location: montreal\ncintensity_file: carbon.csv\nworkload_file: train-stand-in.csv\n'
             'dc_config_file: ../custom/dc.json\npricing: {model: time_series, config_file: custom/prices.yaml}\n')


def _tree_cfg(env_config='custom/env.yaml', train='train-stand-in.csv', heldout=STAND_IN_HELDOUT):
    """The shipped config pointed at a temporary tree's own environment yaml, with made-up trace names."""
    return dataclasses.replace(CFG, env_config=env_config, traces=Traces(train=train, heldout=heldout))


def _write_tree(root, files):
    for rel, text in files.items():
        target = Path(root) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')


@contextlib.contextmanager
def _unreadable(path):
    """``path`` with no permissions, so any attempt to open it fails, then restored."""
    os.chmod(path, 0)
    try:
        yield
    finally:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def test_source_digests_follow_the_config_env_yaml_and_its_data():
    """I1: the digests hash the environment yaml the config names and every data file that yaml names, resolved as
    the simulator resolves them, plus the training trace. The shipped environment yaml, which this config does not
    use, is not hashed. The held-out trace is never hashed, even where a widened glob reaches it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        files = {'pipeline/__init__.py': 'x = 1\n', 'pipeline/config.py': 'y = 2\n',
                 'harl/configs/envs_cfgs/sustaindc_pipeline.yaml': 'location: ny\n',
                 'custom/env.yaml': _TREE_ENV, 'custom/prices.yaml': 'csv_file: custom/prices.csv\n'}
        files.update({name: f'{name}\n' for name in _TREE_DATA if name not in files})
        files[f'data/Workload/{STAND_IN_HELDOUT}'] = 'secret trace\n'
        _write_tree(root, files)
        cfg = _tree_cfg()
        assert config_module._named_data_files(root, cfg) == _TREE_DATA
        locked = root / 'data/Workload' / STAND_IN_HELDOUT
        with _unreadable(locked):
            found = source_digests(root, cfg)
        assert set(found) == {'pipeline/__init__.py', 'pipeline/config.py', 'custom/env.yaml', *_TREE_DATA}, sorted(found)
        assert found['custom/dc.json'] == sha256_file(root / 'custom/dc.json')

        # An edit to the environment yaml, or to a data file it names, changes the digests.
        (root / 'custom/dc.json').write_text('edited\n', encoding='utf-8')
        edited = source_digests(root, cfg)
        assert [name for name in found if found[name] != edited[name]] == ['custom/dc.json']
        with (root / 'custom/env.yaml').open('a', encoding='utf-8') as handle:
            handle.write('# edited\n')
        assert source_digests(root, cfg)['custom/env.yaml'] != edited['custom/env.yaml']

        # The shipped globs match no bytecode and no trace, so widen them here: a glob that does reach a
        # __pycache__ file or the held-out trace still must not hash either one.
        cache = root / 'pipeline/__pycache__/config.cpython-310.pyc'
        cache.parent.mkdir()
        cache.write_bytes(b'bytecode')
        original = config_module.SOURCE_GLOBS
        config_module.SOURCE_GLOBS = original + ('pipeline/**/*', 'data/Workload/*')
        try:
            with _unreadable(locked):
                widened = source_digests(root, cfg)
        finally:
            config_module.SOURCE_GLOBS = original
        assert STAND_IN_HELDOUT not in ' '.join(widened) and not any('__pycache__' in name for name in widened)
        assert 'data/Workload/train-stand-in.csv' in widened

        # A minimal yaml takes the simulator's defaults for every file key it leaves out.
        (root / 'custom/minimal.yaml').write_text('location: montreal\n', encoding='utf-8')
        assert config_module._named_data_files(root, _tree_cfg('custom/minimal.yaml')) == [
            'data/Workload/train-stand-in.csv', 'data/Weather/' + _EPW, 'data/CarbonIntensity/NYIS_NG_&_avgCI.csv',
            'data/Pricing/hydro_quebec_2026.yaml', 'utils/dc_config.json']


def test_source_digests_refuse_what_they_cannot_hash_safely():
    """A config whose held-out entry cannot be read, an environment yaml that names the held-out trace, one that
    cannot be read, and a data file outside dc-rl each stop with a named reason, and the held-out name is never
    printed."""
    from pipeline.stages import PipelineStop
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_tree(root, {'pipeline/config.py': 'y = 2\n', 'custom/env.yaml': _TREE_ENV})
        bad = SimpleNamespace(env_config='custom/env.yaml', traces=SimpleNamespace(train='a.csv', heldout=None))
        _expect(PipelineStop, 'traces.heldout', source_digests, root, bad)
        for key, line in (('workload_file', f'workload_file: {STAND_IN_HELDOUT}'),
                          ('cintensity_file', f'cintensity_file: {STAND_IN_HELDOUT}'),
                          ('dc_config_file', f'dc_config_file: ../data/Workload/{STAND_IN_HELDOUT}')):
            (root / 'custom/named.yaml').write_text(f'location: montreal\n{line}\n', encoding='utf-8')
            try:
                source_digests(root, _tree_cfg('custom/named.yaml'))
            except PipelineStop as error:
                assert key in str(error) and 'held-out trace' in str(error), str(error)
                assert STAND_IN_HELDOUT not in str(error), 'the stop must not print the held-out name'
            else:
                raise AssertionError(f'an environment yaml naming the held-out trace in {key} must stop')
        _expect(PipelineStop, 'custom/absent.yaml', source_digests, root, _tree_cfg('custom/absent.yaml'))
        (root / 'custom/outside.yaml').write_text('location: montreal\ndc_config_file: ../../outside.json\n',
                                                 encoding='utf-8')
        _expect(PipelineStop, 'dc_config_file', source_digests, root, _tree_cfg('custom/outside.yaml'))
        (root / 'custom/nowhere.yaml').write_text('location: atlantis\n', encoding='utf-8')
        _expect(PipelineStop, 'location', source_digests, root, _tree_cfg('custom/nowhere.yaml'))


# The cooling exploration run's per-agent entropy schedule (spec 2026-12-15-cooling-entropy-exploration).
_SCHEDULED = {'cooling': {'start': 0.1, 'end': 0.001}}
_COOLING_FIRST = ('cooling', 'workload', 'battery')


def _with_schedule(schedules=_SCHEDULED, order=_COOLING_FIRST):
    return _load_changed(lambda raw: raw.update(entropy_schedules=copy.deepcopy(schedules), prior_order=list(order)))


def test_shipped_seed_configs_and_digest_are_unchanged_without_the_key():
    golden = json.loads((_ROOT / 'tests/fixtures/entropy_schedules/thesis-seed-configs.json').read_text())
    assert stages._config_sha256(CFG) == golden['config_sha256']
    assert len(golden['seed_configs']) == 140
    for key, digest in golden['seed_configs'].items():
        algo, stage, kind = key.split('/')
        config = _seed(algo, stage, smoke=kind == 'smoke', allow_continuous_adapter=True)
        data = (json.dumps(config, indent=2, sort_keys=True) + '\n').encode('utf-8')
        assert hashlib.sha256(data).hexdigest() == digest, f'{key}: regenerate only for an intended yaml change'


def test_entropy_schedules_are_validated():
    cases = [({'agent_dc': {'start': 0.1, 'end': 0.001}}, 'agent_dc'), ({}, 'at least one'),
             ([0.1, 0.001], 'mapping'), ({'cooling': {'start': 0.1}}, 'end'),
             ({'cooling': {'start': 0.1, 'end': 0.001, 'shape': 'linear'}}, 'shape'),
             ({'cooling': {'start': -0.1, 'end': 0.0}}, 'start'), ({'cooling': {'start': 0.1, 'end': float('nan')}}, 'end'),
             ({'cooling': {'start': True, 'end': 0.0}}, 'start'), ({'cooling': {'start': '0.1', 'end': 0.0}}, 'start'),
             ({'cooling': {'start': 0.1, 'end': 0.2}}, 'at most start')]
    for value, fragment in cases:
        _expect(ValueError, 'entropy_schedules', _with_schedule, value)
        _expect(ValueError, fragment, _with_schedule, value)
    _expect(ValueError, 'prior_order', _with_schedule, _SCHEDULED, ('workload', 'cooling', 'battery'))
    _expect(ValueError, 'prior_order', dataclasses.replace, CFG,                  # the thesis order puts workload first
            entropy_schedules=FrozenMap({'cooling': EntropySchedule(0.1, 0.001)}))
    assert _with_schedule({'cooling': {'start': 0.01, 'end': 0.01}}).entropy_schedules['cooling'] == EntropySchedule(0.01, 0.01)
    assert _with_schedule({'cooling': {'start': 0.1, 'end': 0}}).entropy_schedules['cooling'].end == 0.0


def test_entropy_schedule_scope_is_preflight_baselines_and_the_listed_priors():
    cfg = _with_schedule()
    assert entropy_schedule_scope(CFG) == ()
    check_entropy_schedule_scope(CFG, stage_names(CFG))                  # no key: every stage may run
    assert entropy_schedule_scope(cfg) == ('preflight', 'baselines', 'prior-cooling')
    names = stage_names(cfg)
    assert names[:3] == entropy_schedule_scope(cfg)
    check_entropy_schedule_scope(cfg, names[:3])
    for refused in names[3:]:                                            # other priors, pairs, joint, final, report
        _expect(ValueError, f'so {refused} cannot run. Pass --until-stage prior-cooling',
                check_entropy_schedule_scope, cfg, ('prior-cooling', refused))


def test_entropy_schedule_reaches_the_cooling_prior_and_no_other_stage():
    cfg = _with_schedule()
    unscheduled = dataclasses.replace(cfg, entropy_schedules=FrozenMap({}))
    for algo in ('happo', 'haa2c', 'mappo'):
        section = _seed(algo, 'prior-cooling', cfg=cfg)['algo_args']['algo']
        assert section['entropy_schedules'] == {'agent_dc': {'start': 0.1, 'end': 0.001}}
        assert section['entropy_coef'] == 0.1
    for algo in ('hatrpo', 'hasac', 'had3qn', 'haddpg', 'hatd3', 'maddpg', 'matd3'):
        assert _seed(algo, 'prior-cooling', cfg=cfg, allow_continuous_adapter=True) == \
            _seed(algo, 'prior-cooling', cfg=unscheduled, allow_continuous_adapter=True), algo
    for algo in ALGORITHM_GROUPS:
        for stage in ALL_STAGES:
            if stage != 'prior-cooling':
                _expect(ValueError, f'so {stage} cannot run', _seed, algo, stage, cfg=cfg,
                        allow_continuous_adapter=True)


def test_entropy_schedule_changes_the_digest_and_round_trips():
    cfg = _with_schedule()
    same_order = dataclasses.replace(CFG, prior_order=_COOLING_FIRST)
    assert stages._config_sha256(cfg) != stages._config_sha256(same_order)
    assert stages._config_sha256(dataclasses.replace(cfg, entropy_schedules=FrozenMap({}))) == \
        stages._config_sha256(same_order)
    assert pickle.loads(pickle.dumps(cfg)) == cfg and copy.deepcopy(cfg) == cfg


def test_entropy_schedule_record_names_what_applied():
    assert entropy_schedule_record(CFG, algo='happo', stage='prior-cooling') is None
    cfg = _with_schedule()
    assert entropy_schedule_record(cfg, algo='happo', stage='prior-cooling') == {
        'config': _SCHEDULED, 'applied': {'agent_dc': {'start': 0.1, 'end': 0.001}}, 'note': None}
    assert entropy_schedule_record(cfg, algo='hatrpo', stage='prior-cooling') == {
        'config': _SCHEDULED, 'applied': {}, 'note': 'entropy_schedules has no effect: hatrpo has no entropy setting'}
    _expect(ValueError, 'so prior-workload cannot run', entropy_schedule_record, cfg, algo='happo',
            stage='prior-workload')


# The cooling exploration's two yamls, beside the shipped thesis pair.
_EXPLORE_YAML = _ROOT / 'harl/configs/pipeline/thesis-cooling-explore.yaml'
_EXPLORE_ENV = 'harl/configs/envs_cfgs/sustaindc_pipeline_cooling_explore.yaml'


def test_exploration_configs_differ_from_the_thesis_configs_only_in_the_declared_keys():
    explore = yaml.safe_load(_EXPLORE_YAML.read_text(encoding='utf-8'))
    assert _diff(_raw(), explore) == {
        'env_config': ('harl/configs/envs_cfgs/sustaindc_pipeline.yaml', _EXPLORE_ENV),
        'prior_order': (['workload', 'cooling', 'battery'], ['cooling', 'workload', 'battery']),
        'entropy_schedules': (ABSENT, {'cooling': {'start': 0.1, 'end': 0.001}})}
    assert _diff(_yaml('sustaindc_pipeline.yaml'), _yaml(Path(_EXPLORE_ENV).name)) == {
        'cooling_plant.setpoint_step': (ABSENT, 'fixed')}
    cfg = load_pipeline_config(_EXPLORE_YAML)
    assert cfg.entropy_schedules == {'cooling': EntropySchedule(0.1, 0.001)} and cfg.env_config == _EXPLORE_ENV
    assert entropy_schedule_scope(cfg) == ('preflight', 'baselines', 'prior-cooling') == stage_names(cfg)[:3]
    lines = _EXPLORE_YAML.read_text(encoding='utf-8').splitlines()
    for key in explore:                                     # every key commented, as in thesis.yaml
        index = next(i for i, line in enumerate(lines) if line.startswith(f'{key}:'))
        assert lines[index - 1].lstrip().startswith('#'), key


def test_exploration_prior_cooling_seed_configs_differ_from_the_controls_only_by_schedule_and_setpoint_step():
    explore = load_pipeline_config(_EXPLORE_YAML)
    schedule = {'agent_dc': {'start': 0.1, 'end': 0.001}}
    for algo in ALGORITHM_GROUPS:
        for seed in CFG.seeds:
            for smoke in (False, True):
                control = _seed(algo, 'prior-cooling', seed, smoke=smoke, allow_continuous_adapter=True)
                ours = _seed(algo, 'prior-cooling', seed, cfg=explore, smoke=smoke, allow_continuous_adapter=True)
                expected = {'env_args.cooling_plant.setpoint_step': (ABSENT, 'fixed')}
                if algo in ENTROPY_ALGORITHMS:
                    expected['algo_args.algo.entropy_schedules'] = (ABSENT, schedule)
                assert _diff(control, ours) == expected, (algo, seed, smoke)


def test_exploration_baseline_scoring_config_matches_the_controls_apart_from_the_schedule():
    # Baselines and final score with _scoring_seed_config's algo_args, built from the first prior: prior-workload for
    # thesis.yaml, prior-cooling for the exploration. Apart from the cooling schedule they must be the same, so the
    # two runs' rule and all-noop bills stay like for like (plan Review Focus 5).
    explore = load_pipeline_config(_EXPLORE_YAML)
    assert CFG.prior_order[0] != explore.prior_order[0] == 'cooling'
    schedule = {'agent_dc': {'start': 0.1, 'end': 0.001}}
    with tempfile.TemporaryDirectory() as tmp:
        for algo in ALGORITHM_GROUPS:
            for smoke in (False, True):
                def scoring(cfg):
                    ctx = SimpleNamespace(cfg=cfg, algo=algo, algo_dir=Path(tmp) / algo,
                                          allow_continuous_adapter=True, smoke=smoke)
                    return stages._scoring_seed_config(ctx)['algo_args']
                expected = {'algo.entropy_schedules': (ABSENT, schedule)} if algo in ENTROPY_ALGORITHMS else {}
                assert _diff(scoring(CFG), scoring(explore)) == expected, (algo, smoke)


# The clamp penalty run (docs/superpowers/specs/2026-12-21-cooling-clamp-penalty-design.md): the exploration with
# reward.clamp_weight raised from 10.0 to 1000.0 and nothing else, so it compares with the exploration on one change.
_CLAMP_YAML = _ROOT / 'harl/configs/pipeline/thesis-cooling-clamp.yaml'
_CLAMP_ENV = 'harl/configs/envs_cfgs/sustaindc_pipeline_cooling_clamp.yaml'


def test_clamp_configs_differ_from_the_exploration_configs_only_in_the_clamp_weight():
    explore = yaml.safe_load(_EXPLORE_YAML.read_text(encoding='utf-8'))
    clamp = yaml.safe_load(_CLAMP_YAML.read_text(encoding='utf-8'))
    assert _diff(explore, clamp) == {'env_config': (_EXPLORE_ENV, _CLAMP_ENV)}
    assert _diff(_yaml(Path(_EXPLORE_ENV).name), _yaml(Path(_CLAMP_ENV).name)) == {
        'reward.clamp_weight': (10.0, 1000.0)}
    assert _yaml(Path(_CLAMP_ENV).name)['reward']['capacity_weight'] == 1000.0   # the two gates weigh the same
    cfg = load_pipeline_config(_CLAMP_YAML)
    assert cfg.entropy_schedules == {'cooling': EntropySchedule(0.1, 0.001)} and cfg.env_config == _CLAMP_ENV
    assert entropy_schedule_scope(cfg) == ('preflight', 'baselines', 'prior-cooling') == stage_names(cfg)[:3]
    lines = _CLAMP_YAML.read_text(encoding='utf-8').splitlines()
    for key in clamp:                                       # every key commented, as in thesis.yaml
        index = next(i for i, line in enumerate(lines) if line.startswith(f'{key}:'))
        assert lines[index - 1].lstrip().startswith('#'), key


def test_clamp_prior_cooling_seed_configs_differ_from_the_explorations_only_in_the_clamp_weight():
    explore = load_pipeline_config(_EXPLORE_YAML)
    clamp = load_pipeline_config(_CLAMP_YAML)
    for algo in ALGORITHM_GROUPS:
        for seed in CFG.seeds:
            for smoke in (False, True):
                theirs = _seed(algo, 'prior-cooling', seed, cfg=explore, smoke=smoke, allow_continuous_adapter=True)
                ours = _seed(algo, 'prior-cooling', seed, cfg=clamp, smoke=smoke, allow_continuous_adapter=True)
                assert _diff(theirs, ours) == {'env_args.reward.clamp_weight': (10.0, 1000.0)}, (algo, seed, smoke)


def test_clamp_baseline_scoring_config_matches_the_explorations():
    # Baselines score with _scoring_seed_config's algo_args, so equal algo_args keep the two runs' rule and
    # all-noop bills like for like; bills never read reward weights.
    explore = load_pipeline_config(_EXPLORE_YAML)
    clamp = load_pipeline_config(_CLAMP_YAML)
    with tempfile.TemporaryDirectory() as tmp:
        for algo in ALGORITHM_GROUPS:
            for smoke in (False, True):
                def scoring(cfg):
                    ctx = SimpleNamespace(cfg=cfg, algo=algo, algo_dir=Path(tmp) / algo,
                                          allow_continuous_adapter=True, smoke=smoke)
                    return stages._scoring_seed_config(ctx)['algo_args']
                assert _diff(scoring(explore), scoring(clamp)) == {}, (algo, smoke)


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
