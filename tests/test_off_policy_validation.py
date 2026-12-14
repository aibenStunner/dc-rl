"""Fixed-month validation, warm start and warm-up for hasac and had3qn, and their FP fixes.

The off-policy runners use the on-policy runners' ``ValidationMixin``. With
``eval.fixed_month_validation.enabled`` they validate every ``train.eval_interval``
environment steps of the training loop, retain candidates, export the winner and keep a
``last`` snapshot, and skip the legacy evaluate-and-save path. The validation actors act
deterministically: hasac's actor in deterministic mode, and for had3qn ``QNetActor``, the
argmax over one agent's Q-values. A validation never moves the training random streams.

Warm start (``train.init_actors``): hasac loads each agent's actor; had3qn loads each
agent's Q-network and then refreshes that agent's target network from it. Warm-up (D7):
hasac skips its actor and temperature updates for the first ``actor_warmup_updates``
updates' worth of environment steps (``actor_warmup_updates`` x ``episode_length`` x
``n_rollout_threads``, 327,680 in each pair stage and the joint stage) while the critics
train, and the validations in that window are warm-up records. had3qn takes no warm-up
and, when warm-started, validates once before its first update; that report is its
warm-up record. ``seed_config`` maps the pipeline budget onto the off-policy keys.

Under the pipeline's ``state_type: FP`` two failures predate this port: a single learner
crashed in ``OffPolicyBufferFP.update_end_flag``, and had3qn's ``DiscreteQCritic`` took
EP shapes only. Both are fixed at the root; every configuration that worked before is
unchanged.

Runs use a strict stand-in for the pipeline environment (from
``test_off_policy_current_timing``) or, for the FP updates, the real pipeline environment
on the training trace. Each run trains in a fresh interpreter. Validation is a recording
stand-in for ``validate_fixed_months``: it drives every validation actor through the
validator's ``act`` call with a fixed probe and returns a canned report, because a real
validation month takes minutes.

Run standalone: ``python3 tests/test_off_policy_validation.py``.
"""
import hashlib
import json
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from tests._harness import run_module_tests

_ROOT = Path(__file__).resolve().parent.parent
_TRAINING_TRACE = 'Alibaba_CPU_Data_Hourly_1.csv'
_TIMEOUT_SECONDS = 900
_STDERR_TAIL_LINES = 40
_DRIVER = ('import sys; from tests.test_off_policy_validation import _drive; '
           '_drive(sys.argv[1], sys.argv[2])')
_TRIO = ['agent_ls', 'agent_dc', 'agent_bat']
_PAIR = ['agent_ls', 'agent_bat']
_BATTERY = ['agent_bat']
_EPISODE = 8
_CASES = [['february', 31]]
_PROBE = (np.arange(6, dtype=np.float32) - 2.5) / 3.0   # one stand-in observation width
_BILL_C = 1_000_000.0
_CACHE = {}


# --- Driver: runs in a fresh interpreter ------------------------------------

def _summary(event, warmup):
    """A month summary every gate passes, whose bill falls with the event so the latest wins."""
    keys = ('episode/service/queue_overflow_forced_steps', 'episode/service/overdue_steps',
            'episode/thermal/clamp_steps', 'episode/thermal/capacity_exceeded_steps',
            'episode/terminal/soc_restore_grid_kwh', 'episode/terminal/soc_restore_cost_c',
            'episode/service/terminal_backlog_tasks', 'episode/workload/queue_overflow_forced_tasks',
            'episode/sla/overdue_task_steps', 'episode/thermal/crac_clamp_steps',
            'episode/thermal/cooling_capacity_exceeded_steps')
    summary = {key: 0.0 for key in keys}
    summary['episode/tariff/cost/total_c'] = _BILL_C - (0.0 if warmup else 1000.0 * event)
    summary['episode/tariff/cost/demand_increment_c'] = 5000.0
    summary['grid_peak_kw'] = 6000.0
    return summary


def _fake_validator(calls, phase, reseed):
    """``validate_fixed_months`` stand-in: act every actor once through the fmv call, return a canned report."""
    from harl.envs.sustaindc import fixed_month_validation as fmv

    def validate(*, env_args, actors, recurrent_n, rnn_hidden_size, seed, event, output_dir, cases):
        warmup = Path(output_dir).parent.name == 'warmup'
        state = np.zeros((1, recurrent_n, rnn_hidden_size), dtype=np.float32)
        acted = []
        for actor in actors:
            action, next_state = actor.act(_PROBE[None], state, np.ones((1, 1), np.float32),
                                           np.ones((1, 3), np.float32), deterministic=True)
            acted.append((int(action.cpu().numpy().reshape(-1)[0]), tuple(next_state.cpu().numpy().shape)))
        calls.append(dict(event=event, warmup=warmup, seed=seed, cases=[[c.name, c.init_day] for c in cases],
                          acted=acted, after_trains=phase['trains'],
                          actors=[_networks(actor) for actor in actors],
                          adapters=[type(actor).__name__ for actor in actors]))
        if reseed:
            # What building and seeding real validation environments does to the global generators.
            random.seed(7)
            np.random.seed(7)
            torch.manual_seed(7)
            random.random(), np.random.random(5), torch.rand(5)
        month = [dict(name=c.name, init_day=c.init_day, steps=1, summary=_summary(event, warmup)) for c in cases]
        return fmv.ValidationResult(event=event, cases=tuple(month), aggregate=fmv._aggregate_cases(month))

    return validate


def _networks(adapter):
    """The weights behind a validation adapter, as numpy arrays."""
    network = adapter.qnet if hasattr(adapter, 'qnet') else adapter.agent.actor
    return {name: tensor.detach().cpu().numpy().copy() for name, tensor in network.state_dict().items()}


def _state(module):
    return {name: tensor.detach().cpu().numpy().copy() for name, tensor in module.state_dict().items()}


def _make_init_actors(algo, root, agents, width):
    """One saved actor per agent, each with its own weights, as ``init_actors`` entries."""
    from gymnasium import spaces
    from harl.algorithms.actors import ALGO_REGISTRY
    from tests import test_off_policy_current_timing as timing

    algo_args = timing._algo_args(algo, root, False)
    entries, states = [], []
    for index in range(agents):
        torch.manual_seed(500 + index)
        agent = ALGO_REGISTRY[algo]({**algo_args['model'], **algo_args['algo']},
                                    spaces.Box(-np.inf, np.inf, (width,), np.float32), spaces.Discrete(3))
        with torch.no_grad():
            for parameter in agent.actor.parameters():
                parameter.normal_(0.0, 0.5)
        path = Path(root) / 'init' / f'actor_agent{index}.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(agent.actor.state_dict(), path)
        entries.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), obs_dim=width))
        states.append(_state(agent.actor))
    return entries, states


def _legacy_update_end_flag(self):
    """``OffPolicyBufferFP.update_end_flag`` before the single-learner fix, verbatim."""
    self.unfinished_index = (
        self.idx - np.arange(self.n_rollout_threads) - 1 + self.cur_size
    ) % self.cur_size
    self.end_flag = self.dones.copy().squeeze()  # FP: (batch_size, n_agents)
    self.end_flag[self.unfinished_index, :] = True


def _drive(root, spec_json):
    """Train one tiny run described by ``spec_json`` and pickle what it recorded to ``root/record.pkl``."""
    import harl.runners.off_policy_base_runner as base_module
    import harl.runners.validation_mixin as mixin_module
    from harl.common.buffers.off_policy_buffer_fp import OffPolicyBufferFP
    from harl.envs.env_wrappers import ShareDummyVecEnv
    from harl.runners import RUNNER_REGISTRY
    from tests import test_off_policy_current_timing as timing

    # The runner sets torch_threads 1; setting it first keeps torch from warning when the
    # saved actors below have already run parallel work.
    torch.set_num_threads(1)
    spec = json.loads(spec_json)
    root = Path(root)
    algo, learners, threads = spec['algo'], spec['learners'], spec.get('threads', 1)
    env_args = timing._env_args('current', learners)
    if spec.get('state_type'):
        env_args['state_type'] = spec['state_type']
    if env_args.get('workload_file') != _TRAINING_TRACE:
        raise RuntimeError(f"refusing workload_file {env_args.get('workload_file')!r}")
    real = spec.get('real', False)
    algo_args = timing._algo_args(algo, root, real, threads=threads)
    algo_args['train'].update(spec.get('train', {}))
    algo_args['eval']['use_eval'] = spec.get('use_eval', False)
    algo_args['algo'].update(spec.get('algo_overrides', {}))
    record = {}
    width = 6
    if spec.get('init_actors'):
        algo_args['train']['init_actors'], record['init_states'] = _make_init_actors(
            algo, root, len(learners), width)
    if spec.get('fmv'):
        algo_args['eval']['fixed_month_validation'] = dict(
            enabled=True, seed=102, cases=_CASES, retain_top_k=5,
            require_zero_thermal_clamp_steps=True, max_terminal_soc_restore_grid_kwh=None)
        algo_args['logger']['pipeline_scalars'] = spec.get('pipeline_scalars', False)
    calls, phase, order, trains = [], {'trains': 0}, [], []
    if spec.get('legacy_end_flag'):
        OffPolicyBufferFP.update_end_flag = _legacy_update_end_flag
    mixin_module.validate_fixed_months = _fake_validator(calls, phase, spec.get('reseed', False))

    args = {'algo': algo, 'env': 'sustaindc', 'exp_name': 'off-policy-validation'}
    log, env_phase = [], {'name': 'collect'}
    if real:
        runner = RUNNER_REGISTRY[algo](args, algo_args, env_args)
    else:
        def make(source, count):
            def factory(*_args, **_kwargs):
                return ShareDummyVecEnv([
                    (lambda rank=rank: timing._StrictPipelineStandIn(
                        source if count == 1 else f'{source}{rank}', len(learners), True, log, env_phase,
                        rank=rank, episode=_EPISODE - 3 * rank))
                    for rank in range(count)])
            return factory
        with patch.object(base_module, 'make_train_env', make('train', threads)), \
             patch.object(base_module, 'make_eval_env', make('eval', 1)):
            runner = RUNNER_REGISTRY[algo](args, algo_args, env_args)
    record['start_actors'] = [_state(agent.actor) for agent in runner.actor]
    if hasattr(runner.actor[0], 'target_actor'):
        record['start_targets'] = [_state(agent.target_actor) for agent in runner.actor]
    record['start_critic'] = _state(runner.critic.critic)
    scalars = []
    real_add_scalar = runner.writter.add_scalar

    def add_scalar(name, value, step):
        scalars.append((name, float(value), int(step)))
        return real_add_scalar(name, value, step)

    runner.writter.add_scalar = add_scalar
    real_train = runner.train

    def train():
        phase['trains'] += 1
        order.append('train')
        result = real_train()
        trains.append(dict(
            env_steps=int(getattr(runner, 'train_env_steps', -1)),
            actors=[_state(agent.actor) for agent in runner.actor],
            critic=_state(runner.critic.critic),
            runner_alpha=[float(a) for a in runner.alpha] if hasattr(runner, 'alpha') else None,
            critic_alpha=(float(runner.critic.alpha) if hasattr(runner.critic, 'alpha') else None)))
        return result

    runner.train = train
    real_validator = mixin_module.validate_fixed_months

    def validator(**kwargs):
        order.append('validate')
        return real_validator(**kwargs)

    mixin_module.validate_fixed_months = validator
    try:
        runner.run()
    finally:
        runner.close()
    buffer = runner.buffer
    record.update(
        agents=int(runner.num_agents), calls=calls, order=order, trains=trains, scalars=scalars,
        total_it=int(runner.total_it), cur_size=int(buffer.cur_size),
        buffer={name: (np.array(value, copy=True) if isinstance(value, np.ndarray)
                       else [np.array(v, copy=True) for v in value])
                for name, value in vars(buffer).items()
                if isinstance(value, np.ndarray)
                or (isinstance(value, list) and value and isinstance(value[0], np.ndarray))},
        end_actors=[_state(agent.actor) for agent in runner.actor],
        end_targets=([_state(agent.target_actor) for agent in runner.actor]
                     if hasattr(runner.actor[0], 'target_actor') else None),
        end_critic={name: _state(getattr(runner.critic, name))
                    for name in ('critic', 'critic2', 'target_critic', 'target_critic2')
                    if hasattr(runner.critic, name)},
        value_normalizer=(_state(runner.value_normalizer) if runner.value_normalizer is not None else None),
        rng=(repr(random.getstate()), repr(np.random.get_state()), torch.get_rng_state().numpy().tobytes()),
        actions=[(event['source'], event.get('kind'), event.get('actions')) for event in log],
        save_dir=str(runner.save_dir),
        files=sorted(str(path.relative_to(runner.save_dir)) for path in Path(runner.save_dir).rglob('*')
                     if path.is_file()),
    )
    # Exported and per-event actor bytes, read before the temporary tree goes.
    record['bytes'] = {name: (Path(runner.save_dir) / name).read_bytes() for name in record['files']
                       if name.endswith('.pt')}
    record['json'] = {name: json.loads((Path(runner.save_dir) / name).read_text()) for name in record['files']
                      if name.endswith('.json')}
    with open(root / 'record.pkl', 'wb') as handle:
        pickle.dump(record, handle)


# --- Parent: launch once per spec, then read what the run recorded ----------

def _run(name, **spec):
    """The record of one run, launched once per module; a failed launch raises every time."""
    if name not in _CACHE:
        root = Path(tempfile.mkdtemp(prefix='off-policy-validation-'))
        try:
            command = [sys.executable, *[f'-W{option}' for option in sys.warnoptions],
                       '-c', _DRIVER, str(root), json.dumps(spec)]
            result = subprocess.run(command, cwd=_ROOT, capture_output=True, text=True,
                                    timeout=_TIMEOUT_SECONDS)
            warnings = sorted({line.strip() for line in result.stderr.splitlines() if 'Warning' in line})
            for line in warnings:
                print(f'  [{name}] {line}')
            if result.returncode != 0:
                tail = '\n'.join(result.stderr.splitlines()[-_STDERR_TAIL_LINES:])
                _CACHE[name] = AssertionError(f'{name} run failed (exit {result.returncode}):\n{tail}')
            else:
                with open(root / 'record.pkl', 'rb') as handle:
                    _CACHE[name] = pickle.load(handle)
        finally:
            shutil.rmtree(root, ignore_errors=True)
    if isinstance(_CACHE[name], Exception):
        raise _CACHE[name]
    return _CACHE[name]


def _equal_states(left, right):
    return left.keys() == right.keys() and all(np.array_equal(left[k], right[k]) for k in left)


def _check_same_run(first, second, label):
    """Two runs trained identically: buffer, every network (had3qn's targets and the value
    normalizer included), environment actions, random streams."""
    assert first['buffer'].keys() == second['buffer'].keys(), label
    for name, value in first['buffer'].items():
        other = second['buffer'][name]
        if isinstance(value, list):
            assert len(value) == len(other), (label, name)
            assert all(np.array_equal(a, b) for a, b in zip(value, other)), (label, name)
        else:
            assert np.array_equal(value, other), (label, name)
    assert len(first['end_actors']) == len(second['end_actors']), label
    for left, right in zip(first['end_actors'], second['end_actors']):
        assert _equal_states(left, right), label
    assert first['end_critic'].keys() == second['end_critic'].keys(), label
    for name in first['end_critic']:
        assert _equal_states(first['end_critic'][name], second['end_critic'][name]), (label, name)
    assert (first['end_targets'] is None) == (second['end_targets'] is None), (label, 'end_targets')
    if first['end_targets'] is not None:
        assert len(first['end_targets']) == len(second['end_targets']), (label, 'end_targets')
        for left, right in zip(first['end_targets'], second['end_targets']):
            assert _equal_states(left, right), (label, 'end_targets')
    assert (first['value_normalizer'] is None) == (second['value_normalizer'] is None), (label, 'value_normalizer')
    if first['value_normalizer'] is not None:
        assert _equal_states(first['value_normalizer'], second['value_normalizer']), (label, 'value_normalizer')
    assert first['actions'] == second['actions'], label
    assert first['rng'] == second['rng'], label
    assert first['total_it'] == second['total_it'], label


def test_same_run_check_compares_targets_and_the_value_normalizer():
    """m5: two runs whose had3qn targets or value normalizers differ are not the same run."""
    def record():
        zeros = np.zeros(3, np.float32)
        return dict(buffer={'obs': zeros.copy(), 'views': [zeros.copy()]}, end_actors=[{'w': zeros.copy()}],
                    end_critic={'critic': {'w': zeros.copy()}}, actions=[('train', 'step', [1])], rng=('r',),
                    total_it=4, end_targets=[{'w': zeros.copy()}, {'w': zeros.copy()}],
                    value_normalizer={'running_mean': zeros.copy()})

    def differs(change, what):
        other = record()
        change(other)
        try:
            _check_same_run(record(), other, what)
        except AssertionError:
            return
        raise AssertionError(f'_check_same_run missed a difference in {what}')

    _check_same_run(record(), record(), 'identical')
    differs(lambda r: r['end_targets'][1]['w'].__setitem__(0, 1.0), 'a target network')
    differs(lambda r: r.__setitem__('end_targets', None), 'targets on one side only')
    differs(lambda r: r['end_targets'].pop(), 'the number of target networks')
    differs(lambda r: r['value_normalizer']['running_mean'].__setitem__(2, 0.5), 'the value normalizer')
    differs(lambda r: r.__setitem__('value_normalizer', None), 'a value normalizer on one side only')
    both_none = record(), record()
    for item in both_none:
        item.update(end_targets=None, value_normalizer=None)
    _check_same_run(*both_none, 'hasac without targets, had3qn without a normalizer')


# Tiny budgets, one thread, 8-step stand-in episodes: 8 random warm-up steps, then
# num_env_steps steps with one update every 4 and a validation every 8 environment steps.
# hasac learns under the pipeline's FP; had3qn under EP here, so its records fail only for
# what they test, and under FP in test_had3qn_fp_warm_started_run_validates_and_trains.
_HASAC_WARMUP = dict(
    algo='hasac', learners=_TRIO, init_actors=True, fmv=True,
    algo_overrides={'auto_alpha': True},
    train={'num_env_steps': 32, 'eval_interval': 8, 'actor_warmup_updates': 2, 'update_per_train': 0.25})
_HAD3QN_WARM = dict(
    algo='had3qn', learners=_TRIO, init_actors=True, fmv=True, state_type='EP', pipeline_scalars=True,
    train={'num_env_steps': 16, 'eval_interval': 8, 'actor_warmup_updates': 0, 'update_per_train': 0.25})


# --- FP: one real update under the pipeline config (ruling 1) ----------------

def _check_real_fp_update(algo, learners):
    record = _run(f'fp-{algo}-{len(learners)}', algo=algo, learners=learners, real=True,
                  train={'num_env_steps': 4})
    assert record['agents'] == len(learners)
    assert record['total_it'] == 4, record['total_it']     # one training round: update_per_train 1 x train_interval 4
    assert record['buffer']['dones'].shape[1:] == (len(learners), 1), record['buffer']['dones'].shape
    assert record['buffer']['end_flag'].shape[1:] == (len(learners),), record['buffer']['end_flag'].shape
    assert not _equal_states(record['start_critic'], record['end_critic']['critic']), 'critic did not train'


def test_hasac_fp_prior_stage_trains_a_real_update():
    """One learner under FP: the buffer used to squeeze its done flags to one dimension."""
    _check_real_fp_update('hasac', _BATTERY)


def test_had3qn_fp_prior_stage_trains_a_real_update():
    _check_real_fp_update('had3qn', _BATTERY)


def test_hasac_fp_pair_and_joint_stages_train_a_real_update():
    _check_real_fp_update('hasac', _PAIR)
    _check_real_fp_update('hasac', _TRIO)


def test_had3qn_fp_pair_and_joint_stages_train_a_real_update():
    """Two and three learners under FP: DiscreteQCritic used to take EP shapes only."""
    _check_real_fp_update('had3qn', _PAIR)
    _check_real_fp_update('had3qn', _TRIO)


def test_had3qn_fp_warm_started_run_validates_and_trains():
    """had3qn's whole pipeline path under FP: warm start, the pre-update record, candidates and updates."""
    record = _run('had3qn-warm-fp', **dict(_HAD3QN_WARM, state_type=None))
    assert record['total_it'] == 4
    assert [(call['event'], call['warmup']) for call in record['calls']] == [(1, True), (1, False), (2, False)]
    assert record['buffer']['dones'].shape[1:] == (3, 1)


def test_fp_buffer_of_a_multi_learner_run_is_unchanged():
    """A three-learner FP hasac run, with the fixed end flags and with the pre-fix ones, trains identically."""
    spec = dict(algo='hasac', learners=_TRIO, train={'num_env_steps': 12})
    fixed = _run('fp-trio-fixed', **spec)
    legacy = _run('fp-trio-legacy', legacy_end_flag=True, **spec)
    _check_same_run(fixed, legacy, 'fp trio')
    assert np.array_equal(fixed['buffer']['end_flag'], legacy['buffer']['end_flag'])
    assert fixed['buffer']['end_flag'].shape == (64, 3)


def test_fp_end_flag_keeps_the_agent_axis_and_matches_the_old_one_for_several_agents():
    from gymnasium import spaces
    from harl.common.buffers.off_policy_buffer_fp import OffPolicyBufferFP

    for agents in (1, 2, 3):
        args = dict(buffer_size=16, batch_size=8, n_step=3, n_rollout_threads=2, gamma=0.9)
        buffer = OffPolicyBufferFP(args, spaces.Box(-1, 1, (4,)), agents,
                                   [spaces.Box(-1, 1, (5,))] * agents, [spaces.Discrete(3)] * agents)
        rng = np.random.default_rng(agents)
        buffer.dones[:] = rng.random(buffer.dones.shape) < 0.3
        buffer.cur_size, buffer.idx = 12, 12
        buffer.update_end_flag()
        assert buffer.end_flag.shape == (16, agents), (agents, buffer.end_flag.shape)
        expected = buffer.dones[..., 0].copy()
        expected[[11, 10], :] = True
        assert np.array_equal(buffer.end_flag, expected), agents
        if agents > 1:
            old = SimpleNamespace(**vars(buffer))
            _legacy_update_end_flag(old)
            assert np.array_equal(buffer.end_flag, old.end_flag), agents


def test_had3qn_fp_critic_trains_every_view_on_the_joint_action():
    """FP stacks each agent's view of a sample, agent-major; each view takes the same joint action."""
    from gymnasium import spaces
    from harl.algorithms.critics.discrete_q_critic import DiscreteQCritic
    from tests import test_off_policy_current_timing as timing

    args = timing._algo_args('had3qn', '/tmp', False)
    merged = {**args['train'], **args['model'], **args['algo']}
    torch.manual_seed(3)
    critic = DiscreteQCritic(merged, spaces.Box(-1, 1, (4,)), [spaces.Discrete(3)] * 2, 2, 'FP')
    reference = DiscreteQCritic(merged, spaces.Box(-1, 1, (4,)), [spaces.Discrete(3)] * 2, 2, 'FP')
    reference.critic.load_state_dict(critic.critic.state_dict())
    reference.target_critic.load_state_dict(critic.target_critic.state_dict())
    reference.critic_optimizer = torch.optim.Adam(reference.critic.parameters(), lr=reference.critic_lr)
    rng = np.random.default_rng(0)
    batch = 5
    share = rng.normal(size=(2 * batch, 4)).astype(np.float32)
    next_share = rng.normal(size=(2 * batch, 4)).astype(np.float32)
    actions = rng.integers(0, 3, size=(2, batch, 1)).astype(np.float32)
    next_actions = [torch.tensor(rng.integers(0, 3, size=(batch, 1))) for _ in range(2)]
    reward = rng.normal(size=(2 * batch, 1)).astype(np.float32)
    term = (rng.random((2 * batch, 1)) < 0.3).astype(np.float32)
    gamma = np.full((2 * batch, 1), 0.9, np.float32)
    critic.turn_on_grad()
    critic.train(share, actions, reward, term, term, next_share, next_actions, gamma)
    # By hand: joint action a0 + 3 a1, tiled over the two views.
    joint = torch.tensor(actions[0] + 3 * actions[1], dtype=torch.int64).repeat(2, 1)
    next_joint = (next_actions[0] + 3 * next_actions[1]).repeat(2, 1)
    reference.turn_on_grad()
    target = (torch.tensor(reward) + torch.tensor(gamma)
              * torch.gather(reference.target_critic(torch.tensor(next_share)), 1, next_joint)
              * (1 - torch.tensor(term)))
    loss = torch.nn.functional.mse_loss(torch.gather(reference.critic(torch.tensor(share)), 1, joint), target)
    reference.critic_optimizer.zero_grad()
    loss.backward()
    reference.critic_optimizer.step()
    assert _equal_states(_state(critic.critic), _state(reference.critic))
    # The agents' updates read the mean of the views' Q-values, one row per sample.
    with torch.no_grad():
        update_actions, get_values = critic.train_values(share, [torch.tensor(a, dtype=torch.int64) for a in actions])
        mean = critic.critic(torch.tensor(share)).reshape(2, batch, 9).mean(dim=0)
        assert torch.equal(get_values(), torch.gather(mean, 1, joint[:batch]))
        update_actions(0)
        expected = torch.argmax(torch.gather(mean, 1, critic.get_joint_idx(
            [torch.tensor(a, dtype=torch.int64) for a in actions], 0)), dim=-1, keepdim=True)
        assert torch.equal(get_values(), torch.gather(
            mean, 1, expected + 3 * torch.tensor(actions[1], dtype=torch.int64)))


# --- Validation, candidates and export ----------------------------------------

def test_hasac_validation_writes_candidates_and_manifest():
    record = _run('hasac-validation', algo='hasac', learners=_TRIO, fmv=True, pipeline_scalars=True,
                  use_eval=True, train={'num_env_steps': 16, 'eval_interval': 8})
    calls = record['calls']
    assert [(call['event'], call['warmup']) for call in calls] == [(1, False), (2, False)]
    assert all(call['cases'] == _CASES and call['seed'] == 102 for call in calls)
    assert all(call['adapters'] == ['DeterministicPolicyActor'] * 3 for call in calls)
    assert all(shape == (1, 1, 1) for call in calls for _, shape in call['acted'])
    files = set(record['files'])
    for event in (1, 2):
        for name in ('validation.json', 'actor_agent0.pt', 'actor_agent1.pt', 'actor_agent2.pt',
                     'critic_agent.pt', 'critic_agent2.pt', 'target_critic_agent.pt',
                     'target_critic_agent2.pt', 'value_normalizer.pt'):
            assert f'candidates/event-{event}/{name}' in files, (event, name)
    manifest = record['json']['candidates/manifest.json']
    assert [item['event'] for item in manifest['candidates']] == [1, 2]
    assert all(item['eligible'] for item in manifest['candidates'])
    assert record['json']['last/last.json']['validation_event'] == 2
    # Event 2 has the lower bill, so its actors are exported, byte for byte.
    for index in range(3):
        assert record['bytes'][f'actor_agent{index}.pt'] == record['bytes'][f'candidates/event-2/actor_agent{index}.pt']
    # The legacy evaluate-and-save path is off: no evaluation episode ran.
    assert not [source for source, _, _ in record['actions'] if source == 'eval']
    assert 'warmup' not in {name.split('/')[0] for name in files}
    # Chart scalars at the training loop's environment steps; the 8-step random fill is left out.
    steps = sorted({step for name, _, step in record['scalars'] if name.startswith('validation/')})
    assert steps == [8, 16], steps


def test_validation_counts_environment_steps_across_threads():
    """Two threads: eval_interval 8 is every 4 loop steps, not every 8, and charts at 8 and 16.

    The interval must be whole updates (m3), so an update here is 4 x 2 = 8 environment steps.
    """
    record = _run('hasac-two-threads', algo='hasac', learners=_TRIO, threads=2, fmv=True, pipeline_scalars=True,
                  train={'num_env_steps': 16, 'eval_interval': 8, 'update_per_train': 0.25, 'episode_length': 4})
    assert [(call['event'], call['warmup'], call['after_trains']) for call in record['calls']] == \
        [(1, False, 1), (2, False, 2)]
    assert [train['env_steps'] for train in record['trains']] == [8, 16]
    steps = sorted({step for name, _, step in record['scalars'] if name.startswith('validation/')})
    assert steps == [8, 16], steps


def test_validation_actors_are_deterministic_and_draw_no_random_numbers():
    from gymnasium import spaces
    from harl.algorithms.actors.hasac import HASAC
    from harl.runners.off_policy_base_runner import DeterministicPolicyActor
    from tests import test_off_policy_current_timing as timing

    args = timing._algo_args('hasac', '/tmp', False)
    torch.manual_seed(11)
    agent = HASAC({**args['model'], **args['algo']}, spaces.Box(-np.inf, np.inf, (6,), np.float32),
                  spaces.Discrete(3))
    with torch.no_grad():
        for parameter in agent.actor.parameters():
            parameter.normal_(0.0, 1.0)
    obs = np.random.default_rng(1).normal(size=(40, 6)).astype(np.float32)
    avail = np.ones((40, 3), np.float32)
    mode = agent.actor.get_logits(obs, avail).argmax(dim=-1, keepdim=True)
    assert len(set(mode.reshape(-1).tolist())) > 1, 'probe needs more than one mode'
    actor = DeterministicPolicyActor(agent)
    torch_state, np_state = torch.get_rng_state(), np.random.get_state()
    for _ in range(3):
        action, state = actor.act(obs, np.zeros((40, 1, 1), np.float32), np.ones((40, 1), np.float32), avail,
                                  deterministic=True)
        assert torch.equal(action, mode)
        assert isinstance(state, torch.Tensor) and state.shape == (40, 1, 1)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert repr(np.random.get_state()) == repr(np_state)
    try:
        actor.act(obs, np.zeros((40, 1, 1)), np.ones((40, 1)), avail, deterministic=False)
    except ValueError as exc:
        assert 'deterministic' in str(exc)
    else:
        raise AssertionError('a stochastic validation act must be refused')


def test_had3qn_qnet_actor_is_greedy():
    from harl.runners.off_policy_base_runner import QNetActor

    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, obs):
            # Q-values close enough that sampling from them would often miss the argmax.
            return self.scale * torch.stack([obs[:, 0], obs[:, 1], obs[:, 2]], dim=-1) * 0.01

    obs = np.random.default_rng(2).normal(size=(64, 6)).astype(np.float32)
    expected = torch.tensor(obs[:, :3]).argmax(dim=-1, keepdim=True)
    actor = QNetActor(Fixed())
    torch_state, np_state, py_state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    for _ in range(5):
        action, state = actor.act(obs, np.zeros((64, 1, 1), np.float32), np.ones((64, 1), np.float32),
                                  np.ones((64, 3), np.float32), deterministic=True)
        assert torch.equal(action, expected)
        assert isinstance(state, torch.Tensor) and state.shape == (64, 1, 1)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert repr(np.random.get_state()) == repr(np_state)
    assert random.getstate() == py_state
    try:
        actor.act(obs, np.zeros((64, 1, 1)), np.ones((64, 1)), None, deterministic=False)
    except ValueError as exc:
        assert 'deterministic' in str(exc)
    else:
        raise AssertionError('a stochastic validation act must be refused')


def test_validation_does_not_touch_training_random_streams():
    """With validation on, a run trains exactly as with it off, though each validation reseeds every generator."""
    for algo, extra in (('hasac', dict(learners=_TRIO)),
                        ('had3qn', dict(learners=_TRIO, state_type='EP', init_actors=True))):
        spec = dict(algo=algo, train={'num_env_steps': 16, 'eval_interval': 8}, **extra)
        on = _run(f'rng-{algo}-on', fmv=True, reseed=True, **spec)
        off = _run(f'rng-{algo}-off', **spec)
        assert len(on['calls']) == (3 if algo == 'had3qn' else 2), (algo, len(on['calls']))
        assert not off['calls']
        _check_same_run(on, off, algo)


# --- Warm start --------------------------------------------------------------

def _stand_in_runner(algo, root, learners, **train):
    import harl.runners.off_policy_base_runner as base_module
    from harl.envs.env_wrappers import ShareDummyVecEnv
    from harl.runners import RUNNER_REGISTRY
    from tests import test_off_policy_current_timing as timing

    env_args = timing._env_args('current', learners)
    algo_args = timing._algo_args(algo, root, False)
    algo_args['train'].update(train)

    def make(*_args, **_kwargs):
        return ShareDummyVecEnv([lambda: timing._StrictPipelineStandIn('train', len(learners), True, [],
                                                                      {'name': 'init'})])

    with patch.object(base_module, 'make_train_env', make), patch.object(base_module, 'make_eval_env', make):
        return RUNNER_REGISTRY[algo]({'algo': algo, 'env': 'sustaindc', 'exp_name': 'round-trip'},
                                     algo_args, env_args)


def _warm_started(algo):
    """A trio runner warm-started from three distinct saved actors, and those actors' weights."""
    root = Path(tempfile.mkdtemp(prefix='off-policy-warm-start-'))
    try:
        entries, states = _make_init_actors(algo, root, 3, 6)
        runner = _stand_in_runner(algo, root, _TRIO, init_actors=entries)
        try:
            actors = [_state(agent.actor) for agent in runner.actor]
            targets = ([_state(agent.target_actor) for agent in runner.actor]
                       if hasattr(runner.actor[0], 'target_actor') else None)
        finally:
            runner.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    for index in range(2):
        assert not _equal_states(states[index], states[index + 1])
    return actors, targets, states


def test_had3qn_warm_start_sets_target_equal_to_qnet():
    actors, targets, states = _warm_started('had3qn')
    for index in range(3):
        assert _equal_states(actors[index], states[index]), index    # agent i holds entry i's Q-network
        assert _equal_states(targets[index], states[index]), index   # and its target is refreshed from it


def test_hasac_warm_start_loads_each_actor_from_its_entry():
    actors, targets, states = _warm_started('hasac')
    assert targets is None
    for index in range(3):
        assert _equal_states(actors[index], states[index]), index


def test_checkpoint_files_round_trip_through_init_actors():
    """``_write_checkpoint_files`` saves each family's networks, and its actor files warm-start a new run."""
    expected = {'hasac': {'actor_agent0.pt', 'actor_agent1.pt', 'critic_agent.pt', 'critic_agent2.pt',
                          'target_critic_agent.pt', 'target_critic_agent2.pt', 'value_normalizer.pt'},
                'had3qn': {'actor_agent0.pt', 'actor_agent1.pt', 'target_actor_agent0.pt',
                           'target_actor_agent1.pt', 'critic_agent.pt', 'target_critic_agent.pt'}}
    for algo in ('hasac', 'had3qn'):
        root = Path(tempfile.mkdtemp(prefix='off-policy-round-trip-'))
        try:
            first = _stand_in_runner(algo, root / 'a', _PAIR)
            try:
                with torch.no_grad():
                    for index, agent in enumerate(first.actor):
                        for parameter in agent.actor.parameters():
                            parameter.add_(0.1 * (index + 1))
                checkpoint = root / 'checkpoint'
                checkpoint.mkdir()
                first._write_checkpoint_files(checkpoint)
                assert {path.name for path in checkpoint.iterdir()} == expected[algo], algo
                for index, agent in enumerate(first.actor):
                    assert _equal_states(torch.load(checkpoint / f'actor_agent{index}.pt'), _state(agent.actor))
                assert _equal_states(torch.load(checkpoint / 'critic_agent.pt'), _state(first.critic.critic))
                entries = [dict(path=str(checkpoint / f'actor_agent{index}.pt'),
                                sha256=hashlib.sha256((checkpoint / f'actor_agent{index}.pt').read_bytes()).hexdigest(),
                                obs_dim=6) for index in range(2)]
                second = _stand_in_runner(algo, root / 'b', _PAIR, init_actors=entries)
                try:
                    for index in range(2):
                        assert _equal_states(_state(second.actor[index].actor), _state(first.actor[index].actor))
                        if algo == 'had3qn':
                            assert _equal_states(_state(second.actor[index].target_actor),
                                                 _state(first.actor[index].actor))
                finally:
                    second.close()
            finally:
                first.close()
        finally:
            shutil.rmtree(root, ignore_errors=True)


def test_warm_start_slices_a_narrower_saved_network():
    """A saved network narrower than the runner's observation reads only its native values, target included."""
    from gymnasium import spaces
    from harl.algorithms.actors import ALGO_REGISTRY
    from harl.runners.off_policy_base_runner import build_initial_off_policy_agent
    from tests import test_off_policy_current_timing as timing

    root = Path(tempfile.mkdtemp(prefix='off-policy-slice-'))
    try:
        for algo in ('hasac', 'had3qn'):
            args = timing._algo_args(algo, root, False)
            torch.manual_seed(21)
            native = ALGO_REGISTRY[algo]({**args['model'], **args['algo']},
                                         spaces.Box(-np.inf, np.inf, (4,), np.float32), spaces.Discrete(3))
            path = root / f'{algo}.pt'
            torch.save(native.actor.state_dict(), path)
            entry = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), obs_dim=4)
            agent = build_initial_off_policy_agent(
                entry, index=0, algo=algo, algo_args=args, obs_space=spaces.Box(-np.inf, np.inf, (6,), np.float32),
                act_space=spaces.Discrete(3), device=torch.device('cpu'))
            obs = np.random.default_rng(4).normal(size=(30, 4)).astype(np.float32)
            padded = np.concatenate([obs, np.zeros((30, 2), np.float32)], axis=1)
            if algo == 'hasac':
                assert torch.equal(agent.get_actions(padded, np.ones((30, 3)), False),
                                   native.get_actions(obs, np.ones((30, 3)), False))
                assert torch.equal(agent.actor.get_logits(padded, None), native.actor.get_logits(obs, None))
            else:
                assert torch.equal(agent.actor(torch.tensor(padded)), native.actor(torch.tensor(obs)))
                assert torch.equal(agent.get_target_actions(padded), native.actor(torch.tensor(obs)).argmax(-1, True))
                assert _equal_states(_state(agent.target_actor), _state(native.actor))
            assert _equal_states(_state(agent.actor), _state(native.actor))
            bad = padded.copy()
            bad[0, 5] = 1.0
            try:
                agent.actor(torch.tensor(bad)) if algo == 'had3qn' else agent.get_actions(bad, None, False)
            except ValueError as exc:
                assert 'padding' in str(exc)
            else:
                raise AssertionError(f'{algo}: nonzero padding must be refused')
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --- Warm-up -----------------------------------------------------------------

def test_hasac_actor_frozen_during_warmup_steps():
    """Updates in the first 2 x 8 x 1 = 16 loop steps train the critics only; actors and temperatures stay."""
    record = _run('hasac-warmup', **_HASAC_WARMUP)
    trains = record['trains']
    assert [train['env_steps'] for train in trains] == [4, 8, 12, 16, 20, 24, 28, 32]
    start = record['init_states']
    previous_critic = record['start_critic']
    for train in trains[:4]:
        assert all(_equal_states(actor, saved) for actor, saved in zip(train['actors'], start)), train['env_steps']
        assert train['runner_alpha'] == [1.0, 1.0, 1.0], train['runner_alpha']
        assert train['critic_alpha'] == 1.0, train['critic_alpha']
        assert not _equal_states(train['critic'], previous_critic), train['env_steps']
        previous_critic = train['critic']
    first = trains[4]
    assert all(not _equal_states(actor, saved) for actor, saved in zip(first['actors'], start))
    assert all(alpha != 1.0 for alpha in first['runner_alpha']) and first['critic_alpha'] != 1.0
    # The validations inside the window are warm-up records of the unchanged actors.
    calls = record['calls']
    assert [(call['event'], call['warmup'], call['after_trains']) for call in calls] == \
        [(1, True, 2), (2, True, 4), (1, False, 6), (2, False, 8)]
    for call in calls[:2]:
        assert all(_equal_states(actor, saved) for actor, saved in zip(call['actors'], start))
    files = set(record['files'])
    assert {'warmup/event-1/validation.json', 'warmup/event-2/validation.json'} <= files
    assert not [name for name in files if name.startswith('warmup/') and name.endswith('.pt')]
    assert [item['event'] for item in record['json']['candidates/manifest.json']['candidates']] == [1, 2]


def test_had3qn_pre_update_validation_is_the_warmup_record():
    from pipeline.selection import load_validation_report, warmup_reproduces

    record = _run('had3qn-warm', **_HAD3QN_WARM)
    calls, order = record['calls'], record['order']
    assert order[0] == 'validate' and order[1] == 'train', order[:3]
    assert [(call['event'], call['warmup'], call['after_trains']) for call in calls] == \
        [(1, True, 0), (1, False, 2), (2, False, 4)]
    assert calls[0]['adapters'] == ['QNetActor'] * 3
    for actor, saved in zip(calls[0]['actors'], record['init_states']):
        assert _equal_states(actor, saved)           # the warm-started Q-networks, before any update
    files = set(record['files'])
    assert 'warmup/event-1/validation.json' in files and 'warmup/event-2/validation.json' not in files
    # Charted at the training loop's environment steps: the record before any step at 0, then k x 8.
    steps = [step for name, _, step in record['scalars'] if name == 'validation/total/bill_usd']
    assert steps == [0, 8, 16], steps
    assert not [name for name in files if name.startswith('warmup/') and name.endswith('.pt')]
    root = Path(tempfile.mkdtemp(prefix='off-policy-warmup-record-'))
    try:
        path = root / 'validation.json'
        path.write_text(json.dumps(record['json']['warmup/event-1/validation.json']))
        report = load_validation_report(path)
        assert report.event == 1
        comparator = {case['name']: case['summary']['episode/tariff/cost/total_c'] for case in report.cases}
        assert warmup_reproduces([report], comparator, tolerance_c=100.0)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    # Without a warm start there is no frozen policy to reproduce, so no record.
    cold = _run('had3qn-cold', **dict(_HAD3QN_WARM, init_actors=False))
    assert [(call['event'], call['warmup']) for call in cold['calls']] == [(1, False), (2, False)]
    assert cold['order'][0] == 'train'


def test_off_policy_warmup_and_validation_settings_are_refused_where_undefined():
    from harl.runners.off_policy_base_runner import OffPolicyBaseRunner

    def refused(algo, fragment, **train_and_eval):
        root = Path(tempfile.mkdtemp(prefix='off-policy-refusal-'))
        try:
            from tests import test_off_policy_current_timing as timing
            algo_args = timing._algo_args(algo, root, False)
            algo_args['train'].update(train_and_eval.get('train', {}))
            algo_args['eval']['fixed_month_validation'] = train_and_eval.get(
                'fmv', dict(enabled=True, cases=_CASES))
            try:
                OffPolicyBaseRunner({'algo': algo, 'env': 'sustaindc', 'exp_name': 'refused'}, algo_args,
                                    timing._env_args('current'))
            except ValueError as exc:
                assert fragment in str(exc), (fragment, str(exc))
            else:
                raise AssertionError(f'{algo}: expected a refusal naming {fragment!r}')
        finally:
            shutil.rmtree(root, ignore_errors=True)

    refused('had3qn', 'does not support it', train={'actor_warmup_updates': 1, 'num_env_steps': 64})
    refused('haddpg', 'fixed_month_validation')
    refused('hasac', 'eval_interval', train={'n_rollout_threads': 3, 'eval_interval': 8})


def test_off_policy_warmup_steps_read_no_episode_length_without_a_warmup():
    """m1: no warm-up is 0 steps, read before episode_length, which the DDPG-family yamls do not have."""
    import yaml
    from harl.runners.off_policy_base_runner import off_policy_actor_warmup_steps

    def stock(algo):
        return yaml.safe_load((_ROOT / f'harl/configs/algos_cfgs/{algo}.yaml').read_text())

    for algo in ('haddpg', 'hatd3', 'maddpg', 'matd3', 'hasac', 'had3qn'):
        args = stock(algo)
        if algo not in ('hasac', 'had3qn'):
            assert 'episode_length' not in args['train'], algo
        assert off_policy_actor_warmup_steps(args, algo=algo) == 0, algo
        args['train']['actor_warmup_updates'] = 0
        assert off_policy_actor_warmup_steps(args, algo=algo) == 0, algo
    # A positive warm-up still counts updates' worth of training-loop environment steps.
    args = stock('hasac')
    args['train'].update(actor_warmup_updates=2, n_rollout_threads=3)
    args['eval']['fixed_month_validation'] = {'enabled': True}
    assert off_policy_actor_warmup_steps(args, algo='hasac') == 2 * 1024 * 3


def test_validation_interval_must_be_whole_updates_as_the_stage_check_requires():
    """m3: under fixed-month validation eval_interval must be a multiple of episode_length x n_rollout_threads.

    The runner and the pipeline's warm-up check (``stages._warmup_updates_validated``) accept the
    same intervals, so a run the stage would stop is refused before it trains.
    """
    from harl.runners.off_policy_base_runner import OffPolicyBaseRunner, check_validation_interval
    from pipeline.stages import PipelineStop, _warmup_updates_validated

    for episode in (4, 8):
        for threads in (1, 2, 3):
            for interval in (4, 8, 12, 16, 24, 48, 96):
                train = dict(episode_length=episode, n_rollout_threads=threads, eval_interval=interval,
                             actor_warmup_updates=0)
                try:
                    unit = check_validation_interval(train)
                    runner_accepts = True
                    assert unit == episode * threads
                except ValueError as exc:
                    runner_accepts = False
                    assert 'eval_interval' in str(exc) and str(episode * threads) in str(exc), str(exc)
                try:
                    _warmup_updates_validated('pair-workload-battery', 'hasac', train, 10_000)
                    stage_accepts = True
                except PipelineStop:
                    stage_accepts = False
                assert runner_accepts == stage_accepts == (interval % (episode * threads) == 0), \
                    (episode, threads, interval, runner_accepts, stage_accepts)
    for interval in (0, -8, 8.0, '8', None):
        try:
            check_validation_interval(dict(episode_length=8, n_rollout_threads=1, eval_interval=interval))
        except ValueError as exc:
            assert 'eval_interval' in str(exc), str(exc)
        else:
            raise AssertionError(f'eval_interval {interval!r} must be refused')
    for key, value in (('episode_length', None), ('episode_length', 0), ('n_rollout_threads', 2.0)):
        try:
            check_validation_interval({'episode_length': 8, 'n_rollout_threads': 1, 'eval_interval': 8, key: value})
        except ValueError as exc:
            assert key in str(exc), str(exc)
        else:
            raise AssertionError(f'{key} {value!r} must be refused')

    # The runner applies it before any environment is built: a multiple of the threads that is
    # not whole updates (8 steps with 2 threads of 8-step updates) was accepted before m3.
    import harl.runners.off_policy_base_runner as base_module
    from tests import test_off_policy_current_timing as timing
    for algo in ('hasac', 'had3qn'):
        for threads, interval in ((2, 8), (2, 24), (1, 12)):
            root = Path(tempfile.mkdtemp(prefix='off-policy-interval-'))
            try:
                algo_args = timing._algo_args(algo, root, False)
                algo_args['train'].update(n_rollout_threads=threads, eval_interval=interval)
                algo_args['eval']['fixed_month_validation'] = dict(enabled=True, cases=_CASES)
                with patch.object(base_module, 'make_train_env',
                                  side_effect=AssertionError('an environment was built')):
                    OffPolicyBaseRunner({'algo': algo, 'env': 'sustaindc', 'exp_name': 'interval'}, algo_args,
                                        timing._env_args('current'))
            except ValueError as exc:
                assert 'eval_interval' in str(exc) and str(8 * threads) in str(exc), (algo, threads, str(exc))
            else:
                raise AssertionError(f'{algo}: eval_interval {interval} with {threads} threads must be refused')
            finally:
                shutil.rmtree(root, ignore_errors=True)


# --- Budget mapping ------------------------------------------------------------

def test_off_policy_budget_mapping():
    from pipeline.config import load_pipeline_config, seed_config, stage_learners, stage_kind
    from harl.runners.off_policy_base_runner import off_policy_actor_warmup_steps
    from harl.utils.pretrained_actors import ENTRY_KEYS

    cfg = load_pipeline_config(_ROOT / 'harl/configs/pipeline/thesis.yaml')
    yaml_train = {algo: __import__('yaml').safe_load((_ROOT / f'harl/configs/algos_cfgs/{algo}.yaml').read_text())
                  for algo in ('hasac', 'had3qn')}
    for algo in ('hasac', 'had3qn'):
        for stage in ('prior-workload', 'prior-battery', 'pair-workload-battery', 'pair-cooling-battery', 'joint'):
            learners = list(stage_learners(cfg, stage))
            init = None if stage_kind(stage) == 'prior' else [
                dict(zip(ENTRY_KEYS, (f'actors/{index}.pt', 'a' * 64, 32))) for index in range(len(learners))]
            config = seed_config(cfg, algo=algo, stage=stage, seed=1, learners=learners, log_dir=Path('/tmp/x'),
                                 init_actors=init)
            train = config['algo_args']['train']
            prior = stage_kind(stage) == 'prior'
            assert train['num_env_steps'] == (1_638_400 if prior else 1_966_080), (algo, stage)
            assert train['eval_interval'] == 163_840, (algo, stage)
            assert train['n_rollout_threads'] == 16 and train['episode_length'] == 1024, (algo, stage)
            for key in ('warmup_steps', 'train_interval', 'update_per_train', 'use_linear_lr_decay',
                        'use_proper_time_limits', 'model_dir'):
                assert train[key] == yaml_train[algo]['train'][key], (algo, stage, key)
            assert config['algo_args']['algo']['batch_size'] == yaml_train[algo]['algo']['batch_size']
            assert config['algo_args']['algo']['buffer_size'] == yaml_train[algo]['algo']['buffer_size']
            if prior:
                assert 'actor_warmup_updates' not in train, (algo, stage)
                assert off_policy_actor_warmup_steps(config['algo_args'], algo=algo) == 0
            elif algo == 'hasac':
                assert train['actor_warmup_updates'] == 20, stage
                assert off_policy_actor_warmup_steps(config['algo_args'], algo=algo) == 327_680, stage
            else:
                assert train['actor_warmup_updates'] == 0, stage
                assert off_policy_actor_warmup_steps(config['algo_args'], algo=algo) == 0
            # Validations: 10 in a prior; in a pair or joint stage 12, of which hasac's first two are warm-up.
            events = train['num_env_steps'] // train['eval_interval']
            assert events == (10 if prior else 12), (algo, stage)
            assert train['eval_interval'] % train['n_rollout_threads'] == 0


# --- Hardening of the current-timing hold (ruling 2) ---------------------------

def _bare_runner(battery=2):
    from harl.runners.off_policy_base_runner import OffPolicyBaseRunner

    runner = object.__new__(OffPolicyBaseRunner)
    runner.sequential_battery_index = battery
    runner._held_transition = None
    return runner


def test_a_held_transition_is_never_overwritten():
    runner = _bare_runner()
    runner._store_transition(('first',))
    try:
        runner._store_transition(('second',))
    except RuntimeError as exc:
        assert 'held' in str(exc)
    else:
        raise AssertionError('storing over a held transition must raise')
    assert runner._held_transition == ('first',)


def test_the_held_transition_gets_its_battery_next_obs_in_the_next_obs_slot():
    from harl.runners.off_policy_base_runner import NEXT_OBS, TRANSITION_FIELDS

    assert TRANSITION_FIELDS[NEXT_OBS] == 'next_obs'
    assert len(TRANSITION_FIELDS) == 10
    runner = _bare_runner()
    inserted = []
    runner.insert = inserted.append
    data = tuple(np.full((1, 3, 6), float(index)) for index in range(len(TRANSITION_FIELDS)))
    runner._store_transition(data)
    decision = np.full((1, 3, 6), -1.0)
    runner._insert_held_transition(decision)
    assert inserted and runner._held_transition is None
    stored = inserted[0]
    for index, value in enumerate(stored):
        if index == NEXT_OBS:
            assert np.all(value[:, 2] == -1.0) and np.all(value[:, :2] == float(index))
        else:
            assert np.all(value == float(index)), TRANSITION_FIELDS[index]


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
