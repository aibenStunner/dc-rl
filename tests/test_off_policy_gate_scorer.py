"""The transfer gate and the month scorer drive hasac and had3qn actors by the runner's rule (Task 21c).

The off-policy runners validate with deterministic adapters: hasac's actor in deterministic
mode (``DeterministicPolicyActor``) and had3qn's argmax over its online Q-network
(``QNetActor``), each handed a zero recurrent state of shape ``OFF_POLICY_STATE_SHAPE``.
The pipeline's transfer gate (its frozen comparator and twin check) and ``pipeline.score_month``
(winner replay, baselines with learners, the final stage) must use exactly that rule, or the
$1 check between a run's warm-up record and the gate's frozen figures means nothing. So the
adapters, the warm-start builder and the state shape live in ``harl/utils/pretrained_actors.py``
and every one of the three builds its actors with ``build_validation_actor`` and
``validation_state_shape``. On-policy algorithms keep their path.

The fast tests drive the gate's frozen-month job, the whole transfer gate and the scorer with
a recording stand-in for the validator, on observations recorded from the real pair-stage
wrapper. One slow test scores a whole real February (training trace, scenario seed 102) for
both algorithms through the gate's own job, the runner's own training-and-validation run and
the production scorer children, and requires their bills to agree exactly.

Run standalone: ``python tests/test_off_policy_gate_scorer.py``.
"""
import contextlib
import csv
import io
import json
import multiprocessing
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from gymnasium import spaces

from tests._harness import run_module_tests
from harl.algorithms.actors import ALGO_REGISTRY
from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc.fixed_month_validation import ValidationResult, month_steps
from harl.utils.validation_scalars import SOURCE_GATE_KEYS
from pipeline.config import ROOT, THESIS_YAML, load_pipeline_config, pipeline_env_args, seed_config
from pipeline.records import read_record, sha256_file, write_record

CFG = load_pipeline_config(ROOT / THESIS_YAML)
_TRAINING_TRACE = 'Alibaba_CPU_Data_Hourly_1.csv'
_STAGE = 'pair-workload-battery'
_LEARNERS = ('agent_ls', 'agent_bat')
_NATIVE = {'agent_ls': 43, 'agent_dc': 29, 'agent_bat': 32}
_WIDTH = 43                                       # the pair's padded observation, agent_ls's native width
_OFF_POLICY = ('hasac', 'had3qn')
_PRIOR_OF = {'agent_ls': 'workload', 'agent_dc': 'cooling', 'agent_bat': 'battery'}
# Weight seeds whose deterministic actions vary over a February of the real wrapper (picked by probe).
_NET_SEEDS = {'hasac': {'agent_ls': 3, 'agent_bat': 6}, 'had3qn': {'agent_ls': 6, 'agent_bat': 6}}
_FEBRUARY = ('february', 31)
_SCENARIO_SEED = 102
_BILL_KEY = 'episode/tariff/cost/total_c'
_ACTION_COLUMNS = {'agent_ls': 'action/ls', 'agent_dc': 'action/dc', 'agent_bat': 'action/bat'}
_REAL_MONTH_TIMEOUT_S = 3600
_OBSERVATIONS = {}


# --- Helpers -----------------------------------------------------------------------

def _algo_args(algo, *, stage='prior-battery', learners=('agent_bat',), init_actors=None):
    """The pipeline seed config's algo_args for ``algo``, as a run trains and a request carries them."""
    return seed_config(CFG, algo=algo, stage=stage, seed=1, learners=learners,
                       log_dir=Path(tempfile.gettempdir()) / 'task21c-unused', init_actors=init_actors)['algo_args']


def _env_args(learners=_LEARNERS):
    """The pipeline environment on the training trace; any other trace is refused."""
    args = pipeline_env_args(CFG, learners=list(learners), workload_file=CFG.traces.train, smoke=False)
    if args['workload_file'] != _TRAINING_TRACE:
        raise RuntimeError(f'refusing workload_file {args["workload_file"]!r}')
    return args


def _box(width):
    return spaces.Box(-np.inf, np.inf, (width,), np.float32)


def _new_network(algo, agent_name, *, seed=None, scale=0.5):
    """A fresh ``algo`` agent at ``agent_name``'s native width with spread-out weights."""
    algo_args = _algo_args(algo)
    torch.manual_seed(_NET_SEEDS[algo][agent_name] if seed is None else seed)
    agent = ALGO_REGISTRY[algo]({**algo_args['model'], **algo_args['algo']}, _box(_NATIVE[agent_name]),
                                spaces.Discrete(3))
    with torch.no_grad():
        for parameter in agent.actor.parameters():
            parameter.normal_(0.0, scale)
    return agent


def _save(agent, agent_name, path):
    """``agent``'s network saved as the runners save ``actor_agent<i>.pt``; its init entry."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agent.actor.state_dict(), path)
    return {'path': str(path), 'sha256': sha256_file(path), 'obs_dim': _NATIVE[agent_name]}


def _saved_set(algo, directory, *, seeds=None):
    """One saved network per pair learner, in learner order: ``(entries, native agents)``."""
    entries, agents = [], []
    for index, agent_name in enumerate(_LEARNERS):
        agent = _new_network(algo, agent_name, seed=None if seeds is None else seeds[index])
        entries.append(_save(agent, agent_name, Path(directory) / f'actor_agent{index}.pt'))
        agents.append(agent)
    return entries, agents


def _scores(algo, agent, native_obs):
    """What the deterministic rule takes the argmax of: hasac's logits, had3qn's Q-values."""
    obs = torch.as_tensor(np.asarray(native_obs, dtype=np.float32))
    with torch.no_grad():
        return agent.actor.get_logits(obs) if algo == 'hasac' else agent.actor(obs)


def _choice(algo, agent, native_obs):
    return _scores(algo, agent, native_obs).argmax(dim=-1, keepdim=True)


def _equal_states(left, right):
    return list(left) == list(right) and all(torch.equal(left[key], right[key]) for key in left)


def _rng_states():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _same_rng(before, after):
    return (before[0] == after[0] and repr(before[1]) == repr(after[1]) and torch.equal(before[2], after[2]))


def _pair_observations(count=64):
    """``count`` intervals of the real pair wrapper in February at seed 102, learners acting at random.

    Returns ``{agent: (count, 43)}``: agent_ls's observation and the battery's ``begin_step``
    observation, the ones the validator hands each learner. Cached for the module.
    """
    if count not in _OBSERVATIONS:
        from harl.envs.sustaindc.pipeline_env import make_pipeline_env

        args = dict(_env_args(), episode_start_policy='calendar_month')
        rng = np.random.default_rng(5)
        rows = {'agent_ls': [], 'agent_bat': []}
        with contextlib.redirect_stdout(io.StringIO()):
            env = make_pipeline_env(args)
            try:
                obs, _, _ = env.reset(seed=_SCENARIO_SEED, options={'init_day': _FEBRUARY[1], 'init_hour': 0})
                for _ in range(count):
                    workload, battery = int(rng.integers(3)), int(rng.integers(3))
                    rows['agent_ls'].append(np.array(obs[0], dtype=np.float32))
                    rows['agent_bat'].append(np.array(env.begin_step(np.array([[workload]])), dtype=np.float32))
                    obs, *_ = env.step(np.array([[workload], [battery]]))
            finally:
                env.close()
        _OBSERVATIONS[count] = {name: np.stack(values) for name, values in rows.items()}
    observations = _OBSERVATIONS[count]
    assert all(value.shape == (count, _WIDTH) for value in observations.values())
    assert not observations['agent_bat'][:, _NATIVE['agent_bat']:].any(), 'the battery padding must be zero'
    return observations


def _probes(agent_name, count=200, seed=9):
    """Random observations at ``agent_name``'s native width, zero-padded to the pair's width."""
    native = np.random.default_rng(seed).normal(0.0, 3.0, size=(count, _NATIVE[agent_name])).astype(np.float32)
    padded = np.concatenate([native, np.zeros((count, _WIDTH - native.shape[1]), np.float32)], axis=1)
    return native, padded


def _summary(bill_c=9.0e6):
    """A month summary every gate passes, in the keys fmv and the scorer read."""
    summary = {_BILL_KEY: bill_c, 'episode/tariff/cost/demand_increment_c': 7.5e6, 'grid_peak_kw': 6000.0,
               'episode/terminal/soc_restore_grid_kwh': 0.0, 'episode/terminal/soc_restore_cost_c': 0.0,
               'episode/service/queue_overflow_forced_steps': 0.0, 'episode/service/overdue_steps': 0.0,
               'episode/thermal/clamp_steps': 0.0, 'episode/thermal/capacity_exceeded_steps': 0.0,
               'episode/service/terminal_backlog_tasks': 0.0}
    summary.update({key: 0.0 for key in SOURCE_GATE_KEYS})
    return summary


@contextlib.contextmanager
def _patched(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as error:
        return error
    raise AssertionError(f'expected {exc_type.__name__} from {getattr(fn, "__name__", fn)}')


def _check_acts(algo, actor, native_agent, agent_name, padded, native):
    """``actor`` acts by the runner's rule on ``padded``: the native argmax, no random draw, the state passed back."""
    count = padded.shape[0]
    expected = _choice(algo, native_agent, native)
    before = _rng_states()
    for _ in range(3):
        action, state = actor.act(padded, np.zeros((count, 1, 1), np.float32), np.ones((count, 1), np.float32),
                                  np.ones((count, 3), np.float32), deterministic=True)
        assert torch.equal(action.reshape(-1, 1).long(), expected), (algo, agent_name)
        assert isinstance(state, torch.Tensor) and tuple(state.shape) == (count, 1, 1), (algo, agent_name)
    assert _same_rng(before, _rng_states()), f'{algo} {agent_name}: a deterministic act drew random numbers'
    return expected


# --- The shared rule ----------------------------------------------------------------

def test_runner_takes_its_adapters_and_state_shape_from_pretrained_actors():
    """The runner validates with the shared adapters around its own networks, at the shared state shape."""
    import harl.runners.off_policy_base_runner as runner_module
    from harl.utils import pretrained_actors as shared
    from tests.test_off_policy_validation import _stand_in_runner

    for name in ('OffPolicyObservationSlice', 'build_initial_off_policy_agent', 'DeterministicPolicyActor',
                 'QNetActor'):
        assert getattr(shared, name).__module__ == 'harl.utils.pretrained_actors', name
        assert getattr(runner_module, name) is getattr(shared, name), name
    assert shared.OFF_POLICY_VALIDATED_ALGORITHMS == ('hasac', 'had3qn')
    # Task 23: the runner also validates the four continuous algorithms behind the adapter, from the shared names.
    assert runner_module.VALIDATED_ALGORITHMS == \
        shared.OFF_POLICY_VALIDATED_ALGORITHMS + shared.CONTINUOUS_ADAPTER_ALGORITHMS
    assert shared.OFF_POLICY_STATE_SHAPE == (1, 1)
    root = Path(tempfile.mkdtemp(prefix='task21c-runner-'))
    try:
        for algo in _OFF_POLICY:
            # init_device would set torch's thread count in this process after earlier tests ran
            # parallel work, which torch refuses with a warning; the device is all it is needed for.
            with _patched(runner_module, 'init_device', lambda args: torch.device('cpu')):
                runner = _stand_in_runner(algo, root / algo, ['agent_ls', 'agent_dc', 'agent_bat'])
            try:
                actors = runner._validation_actors()
                assert (runner.recurrent_n, runner.rnn_hidden_size) == shared.OFF_POLICY_STATE_SHAPE, algo
                for actor, agent in zip(actors, runner.actor, strict=True):
                    if algo == 'hasac':
                        assert type(actor) is shared.DeterministicPolicyActor and actor.agent is agent
                    else:
                        assert type(actor) is shared.QNetActor and actor.qnet is agent.actor
            finally:
                runner.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_validation_actor_and_state_shape_follow_the_algorithm():
    from harl.utils.pretrained_actors import (
        DeterministicPolicyActor, QNetActor, validation_actor, validation_network, validation_state_shape)

    hasac, had3qn = _new_network('hasac', 'agent_bat'), _new_network('had3qn', 'agent_bat')
    happo_args = _algo_args('happo')
    happo = ALGO_REGISTRY['happo']({**happo_args['model'], **happo_args['algo']}, _box(32), spaces.Discrete(3))
    actor = validation_actor(hasac, algo='hasac')
    assert type(actor) is DeterministicPolicyActor and actor.agent is hasac
    assert validation_network(actor) is hasac.actor
    actor = validation_actor(had3qn, algo='had3qn')
    assert type(actor) is QNetActor and actor.qnet is had3qn.actor
    assert validation_network(actor) is had3qn.actor
    # An on-policy agent acts through its own act; the scorer puts its actor network in eval mode.
    assert validation_actor(happo, algo='happo') is happo and validation_network(happo) is happo.actor
    # An agent with no deterministic act for the algorithm named is refused, never driven.
    for algo, agent in (('happo', hasac), ('mappo', had3qn), ('haddpg', SimpleNamespace(actor=None))):
        error = _assert_raises(ValueError, validation_actor, agent, algo=algo)
        assert algo in str(error), str(error)
    _assert_raises(ValueError, validation_actor, hasac, algo='had3qn')
    _assert_raises(ValueError, validation_actor, had3qn, algo='hasac')
    # The zero state: the model's for on-policy, the runner's (1, 1) for the off-policy algorithms,
    # whose models have no recurrent_n (and had3qn's no hidden_sizes).
    model = happo_args['model']
    assert validation_state_shape('happo', happo_args) == (model['recurrent_n'], model['hidden_sizes'][-1])
    for algo in _OFF_POLICY:
        algo_args = _algo_args(algo)
        assert 'recurrent_n' not in algo_args['model'], algo
        assert validation_state_shape(algo, algo_args) == (1, 1), algo


def test_build_validation_actor_slices_and_acts_by_the_runners_rule():
    """A 32-wide saved network inside the pair's 43-wide observation acts as its native self, deterministically."""
    from harl.utils.pretrained_actors import (
        DeterministicPolicyActor, ObservationSlice, OffPolicyObservationSlice, QNetActor, build_initial_actor,
        build_initial_off_policy_agent, build_validation_actor, validation_network)

    cpu = torch.device('cpu')
    observations = _pair_observations()
    root = Path(tempfile.mkdtemp(prefix='task21c-build-'))
    try:
        for algo in _OFF_POLICY:
            algo_args = _algo_args(algo)
            for index, agent_name in enumerate(_LEARNERS):
                native_agent = _new_network(algo, agent_name)
                entry = _save(native_agent, agent_name, root / algo / f'actor_agent{index}.pt')
                actor = build_validation_actor(entry, index=index, algo=algo, algo_args=algo_args,
                                               obs_space=_box(_WIDTH), act_space=spaces.Discrete(3), device=cpu)
                assert type(actor) is (DeterministicPolicyActor if algo == 'hasac' else QNetActor), algo
                network = validation_network(actor)
                sliced = _NATIVE[agent_name] < _WIDTH
                assert isinstance(network, OffPolicyObservationSlice) is sliced, (algo, agent_name)
                if sliced:
                    assert network.native_dim == _NATIVE[agent_name]
                assert _equal_states(network.state_dict(), torch.load(entry['path'], weights_only=True))
                native, padded = _probes(agent_name)
                expected = _check_acts(algo, actor, native_agent, agent_name, padded, native)
                assert len(set(expected.reshape(-1).tolist())) > 1, f'{algo} {agent_name}: the probe needs two modes'
                real = observations[agent_name]
                _check_acts(algo, actor, native_agent, agent_name, real, real[:, :_NATIVE[agent_name]])
                if sliced:
                    bad = padded.copy()
                    bad[0, -1] = 1.0
                    error = _assert_raises(ValueError, actor.act, bad, np.zeros((len(bad), 1, 1)),
                                           np.ones((len(bad), 1)), np.ones((len(bad), 3)), deterministic=True)
                    assert 'padding' in str(error), str(error)
                # had3qn's warm start refreshes the target network from the saved Q-network, sliced alike.
                if algo == 'had3qn':
                    agent = build_initial_off_policy_agent(entry, index=index, algo=algo, algo_args=algo_args,
                                                           obs_space=_box(_WIDTH), act_space=spaces.Discrete(3),
                                                           device=cpu)
                    assert _equal_states(agent.target_actor.state_dict(), torch.load(entry['path'], weights_only=True))
                    assert isinstance(agent.target_actor, OffPolicyObservationSlice) is sliced
                    assert torch.equal(agent.get_target_actions(padded), _choice(algo, native_agent, native))
        # An on-policy actor is built exactly as build_initial_actor builds it.
        happo_args = _algo_args('happo')
        torch.manual_seed(4)
        happo = ALGO_REGISTRY['happo']({**happo_args['model'], **happo_args['algo']}, _box(32), spaces.Discrete(3))
        entry = _save(happo, 'agent_bat', root / 'happo' / 'actor_agent1.pt')
        common = dict(index=1, algo='happo', algo_args=happo_args, obs_space=_box(_WIDTH),
                      act_space=spaces.Discrete(3), device=cpu)
        built, reference = build_validation_actor(entry, **common), build_initial_actor(entry, **common)
        assert type(built) is type(reference) and isinstance(built.actor, ObservationSlice)
        assert type(built.actor) is ObservationSlice
        assert _equal_states(built.actor.state_dict(), reference.actor.state_dict())
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --- The scorer --------------------------------------------------------------------------

def _request(algo, entries, *, event=3):
    return {'env_args': _env_args(), 'algo': algo, 'algo_args': _algo_args(algo), 'actors': entries,
            'case': list(_FEBRUARY), 'seed': _SCENARIO_SEED, 'event': event,
            'label': f'replay {_STAGE} s1 e{event} february', 'smoke': False}


def _recording_validate(calls):
    def validate(**kwargs):
        calls.append(kwargs)
        (case,) = kwargs['cases']
        month = {'name': case.name, 'init_day': case.init_day, 'steps': month_steps(case.init_day),
                 'summary': _summary()}
        return ValidationResult(event=kwargs['event'], cases=(month,), aggregate=fmv._aggregate_cases([month]))
    return validate


def test_scorer_scores_off_policy_actors_by_the_runners_rule():
    from pipeline import score_month
    from harl.utils.pretrained_actors import (
        DeterministicPolicyActor, OffPolicyObservationSlice, QNetActor, validation_network)

    observations = _pair_observations()
    root = Path(tempfile.mkdtemp(prefix='task21c-scorer-'))
    try:
        for algo in _OFF_POLICY:
            entries, agents = _saved_set(algo, root / algo / 'actors')
            request = _request(algo, entries)
            request_path = root / algo / 'request.json'
            request_sha = write_record(request_path, request, smoke=False)
            out, calls = root / algo / 'out.json', []
            assert score_month.main(['--request', str(request_path), '--out', str(out)],
                                    validate=_recording_validate(calls)) == 0
            (kwargs,) = calls
            assert (kwargs['recurrent_n'], kwargs['rnn_hidden_size']) == (1, 1), algo
            assert (kwargs['seed'], kwargs['event'], kwargs['output_dir']) == (_SCENARIO_SEED, 3, None)
            assert [(case.name, case.init_day) for case in kwargs['cases']] == [_FEBRUARY]
            assert kwargs['env_args'] == request['env_args']
            actors = kwargs['actors']
            assert [type(actor) for actor in actors] == \
                [DeterministicPolicyActor if algo == 'hasac' else QNetActor] * len(_LEARNERS), algo
            for actor, agent, entry, agent_name in zip(actors, agents, entries, _LEARNERS, strict=True):
                network = validation_network(actor)
                assert not network.training, (algo, agent_name)
                sliced = _NATIVE[agent_name] < _WIDTH
                assert isinstance(network, OffPolicyObservationSlice) is sliced, (algo, agent_name)
                assert _equal_states(network.state_dict(), torch.load(entry['path'], weights_only=True))
                real = observations[agent_name]
                _check_acts(algo, actor, agent, agent_name, real, real[:, :_NATIVE[agent_name]])
                native, padded = _probes(agent_name, seed=17)
                expected = _check_acts(algo, actor, agent, agent_name, padded, native)
                assert len(set(expected.reshape(-1).tolist())) > 1, (algo, agent_name)
            record = read_record(out, allow_smoke=False)
            assert record['request_sha256'] == request_sha and record['summary'] == _summary()
            assert record['strict_eligible'] is True and record['case'] == list(_FEBRUARY)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_scorer_checks_every_off_policy_hash_before_loading_any_actor():
    """Every load goes through pretrained_actors.build_initial_actor; none may start before every hash is checked."""
    from pipeline import score_month
    from harl.utils import pretrained_actors

    built = []

    def recorder(*args, **kwargs):
        built.append(kwargs)
        raise AssertionError('an actor was loaded before every SHA-256 was checked')

    root = Path(tempfile.mkdtemp(prefix='task21c-hash-'))
    try:
        for algo in _OFF_POLICY:
            entries, _ = _saved_set(algo, root / algo / 'actors')
            for bad in range(len(entries)):
                actors = [dict(entry, sha256='0' * 64) if index == bad else entry
                          for index, entry in enumerate(entries)]
                request_path = root / algo / f'request-{bad}.json'
                write_record(request_path, _request(algo, actors), smoke=False)
                out, calls = root / algo / f'out-{bad}.json', []
                with _patched(pretrained_actors, 'build_initial_actor', recorder):
                    error = _assert_raises(ValueError, score_month.main,
                                           ['--request', str(request_path), '--out', str(out)],
                                           validate=_recording_validate(calls))
                assert entries[bad]['path'] in str(error) and 'sha256' in str(error), str(error)
                assert built == [] and calls == [] and not os.path.lexists(out), (algo, bad)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --- The gate ----------------------------------------------------------------------------

def test_gate_twin_check_compares_off_policy_networks_with_their_native_twins():
    from pipeline import gates
    from harl.utils.pretrained_actors import DeterministicPolicyActor, OffPolicyObservationSlice, QNetActor, \
        validation_network

    observations = _pair_observations()
    root = Path(tempfile.mkdtemp(prefix='task21c-twin-'))
    try:
        for algo in _OFF_POLICY:
            algo_args = _algo_args(algo)
            entries, agents = _saved_set(algo, root / algo / 'actors')
            others, _ = _saved_set(algo, root / algo / 'others', seeds=(40, 41))
            for index, (entry, agent, agent_name) in enumerate(zip(entries, agents, _LEARNERS, strict=True)):
                padded, native = gates.build_twin(entry, index=index, algo=algo, algo_args=algo_args,
                                                  obs_space=_box(_WIDTH), act_space=spaces.Discrete(3))
                kind = DeterministicPolicyActor if algo == 'hasac' else QNetActor
                assert type(padded) is kind and type(native) is kind, (algo, agent_name)
                sliced = _NATIVE[agent_name] < _WIDTH
                assert isinstance(validation_network(padded), OffPolicyObservationSlice) is sliced
                assert not isinstance(validation_network(native), OffPolicyObservationSlice)
                real = observations[agent_name]
                wide, narrow = gates.twin_logits(padded, native, real, native_dim=_NATIVE[agent_name],
                                                 model=algo_args['model'])
                assert wide.shape == (len(real), 3) and torch.equal(wide, narrow), (algo, agent_name)
                assert torch.equal(wide, _scores(algo, agent, real[:, :_NATIVE[agent_name]]))
                assert not all(torch.equal(wide[0], row) for row in wide), 'the twin scores must vary'
                # A twin of other weights differs, so the check can fail.
                _, stranger = gates.build_twin(others[index], index=index, algo=algo, algo_args=algo_args,
                                               obs_space=_box(_WIDTH), act_space=spaces.Discrete(3))
                assert not torch.equal(*gates.twin_logits(padded, stranger, real, native_dim=_NATIVE[agent_name],
                                                          model=algo_args['model']))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _fake_month(observations, seen, *, bill_c=9.0e6):
    """A stand-in for fmv.validate_fixed_months that plays every learner through ``act`` on recorded observations.

    It acts each actor at every interval of the calendar month, cycling through the recorded
    observations, writes the trace ``_frozen_month`` reads and records what it was given.
    """
    def validate(*, env_args, actors, recurrent_n, rnn_hidden_size, seed, event, output_dir, cases):
        (case,) = cases
        steps = month_steps(case.init_day)
        states = [np.zeros((1, recurrent_n, rnn_hidden_size), np.float32) for _ in actors]
        learners = list(env_args['pipeline_lockstep']['learners'])
        rows = []
        for step in range(steps):
            actions = {'agent_ls': 1, 'agent_dc': 1, 'agent_bat': 2}
            for index, (actor, name) in enumerate(zip(actors, learners, strict=True)):
                obs = observations[name][step % len(observations[name])][None]
                action, state = actor.act(obs, states[index], np.ones((1, 1), np.float32), np.ones((1, 3), np.float32),
                                          deterministic=True)
                states[index] = state.cpu().numpy()
                actions[name] = int(action.cpu().numpy().reshape(-1)[0])
            rows.append(actions)
        seen.append({'recurrent_n': recurrent_n, 'rnn_hidden_size': rnn_hidden_size, 'seed': seed,
                     'case': (case.name, case.init_day), 'actors': list(actors), 'rows': rows,
                     'learners': learners})
        with (Path(output_dir) / f'event-{event}-{case.name}.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(_ACTION_COLUMNS.values()))
            writer.writeheader()
            for actions in rows:
                writer.writerow({column: actions[name] for name, column in _ACTION_COLUMNS.items()})
        month = {'name': case.name, 'init_day': case.init_day, 'steps': steps, 'summary': _summary(bill_c)}
        return SimpleNamespace(cases=(month,))
    return validate


def _fake_plain(bill_c=9.0e6):
    return lambda env_args, init_day, applied: {'bill_c': bill_c, 'steps': len(applied)}


def test_gate_frozen_month_plays_off_policy_actors_at_the_runners_state_shape():
    from pipeline import gates
    from harl.utils.pretrained_actors import DeterministicPolicyActor, QNetActor

    observations = _pair_observations()
    root = Path(tempfile.mkdtemp(prefix='task21c-frozen-'))
    try:
        for algo in (*_OFF_POLICY, 'happo'):
            if algo == 'happo':
                algo_args = _algo_args('happo')
                entries, agents = [], []
                for index, agent_name in enumerate(_LEARNERS):
                    torch.manual_seed(30 + index)
                    agent = ALGO_REGISTRY['happo']({**algo_args['model'], **algo_args['algo']},
                                                   _box(_NATIVE[agent_name]), spaces.Discrete(3))
                    entries.append(_save(agent, agent_name, root / 'happo' / f'actor_agent{index}.pt'))
                    agents.append(agent)
            else:
                algo_args = _algo_args(algo)
                entries, agents = _saved_set(algo, root / algo / 'actors')
            seen = []
            with _patched(gates.fmv, 'validate_fixed_months', _fake_month(observations, seen)), \
                    _patched(gates, '_drive_plain', _fake_plain()):
                result = gates._frozen_month(_env_args(), 'february', _FEBRUARY[1], learners=list(_LEARNERS),
                                             entries=entries, algo=algo, algo_args=algo_args)
            (call,) = seen
            model = algo_args['model']
            expected_shape = (model['recurrent_n'], model['hidden_sizes'][-1]) if algo == 'happo' else (1, 1)
            assert (call['recurrent_n'], call['rnn_hidden_size']) == expected_shape, algo
            assert call['seed'] == _SCENARIO_SEED and call['case'] == _FEBRUARY and call['learners'] == list(_LEARNERS)
            steps = month_steps(_FEBRUARY[1])
            assert result['month']['steps'] == steps and result['plain_steps'] == steps
            twins = {twin['agent']: twin for twin in result['twins']}
            for agent_name in _LEARNERS:
                twin = twins[agent_name]
                assert twin['calls'] == twin['observations'] == steps, (algo, twin)
                assert twin['logits_equal'] is True, (algo, twin)
                assert twin['sliced'] is (_NATIVE[agent_name] < _WIDTH) and twin['padded_width'] == _WIDTH
            if algo == 'happo':
                continue
            kind = DeterministicPolicyActor if algo == 'hasac' else QNetActor
            assert [type(recorder.padded) for recorder in call['actors']] == [kind, kind], algo
            for agent, agent_name in zip(agents, _LEARNERS, strict=True):
                recorded = observations[agent_name]
                cycle = np.resize(np.arange(len(recorded)), steps)
                expected = _choice(algo, agent, recorded[cycle][:, :_NATIVE[agent_name]]).reshape(-1).tolist()
                assert [row[agent_name] for row in call['rows']] == expected, (algo, agent_name)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_transfer_gate_scores_the_seed_configs_algorithm():
    """A whole transfer gate on hasac or had3qn actors passes, its frozen months played by that algorithm's rule."""
    from pipeline import gates
    from pipeline.lineage import ActorRef
    from harl.utils.pretrained_actors import DeterministicPolicyActor, QNetActor

    observations = _pair_observations()
    learners = list(_LEARNERS)
    for algo in _OFF_POLICY:
        with tempfile.TemporaryDirectory(prefix='task21c-gate-') as tmp:
            tmp = Path(tmp)
            refs = {}
            for number, agent_name in enumerate(learners):
                origin = f'prior-{_PRIOR_OF[agent_name]}'
                relative = f'{origin}/seed-1/actor_agent0.pt'
                entry = _save(_new_network(algo, agent_name), agent_name, tmp / relative)
                refs[agent_name] = ActorRef(agent=agent_name, path=relative, sha256=entry['sha256'],
                                            obs_dim=_NATIVE[agent_name], origin_stage=origin, seed=1, event=1)
            paths = {}
            for seed in CFG.seeds:
                config = seed_config(CFG, algo=algo, stage=_STAGE, seed=seed, learners=learners,
                                     log_dir=tmp / 'logs' / f'seed-{seed}',
                                     init_actors=[refs[name].init_entry() for name in learners])
                paths[seed] = tmp / f'seed-{seed}.json'
                paths[seed].write_text(json.dumps(config), encoding='utf-8')
            seen, frozen_jobs = [], []

            def pool(jobs, workers):
                results = {}
                for job in jobs:
                    name = job.fn.__name__
                    if name == '_frozen_month':
                        frozen_jobs.append(job.kwargs)
                        try:
                            results[job.key] = job.fn(**job.kwargs)
                        except Exception as error:      # noqa: BLE001 - recorded as the gate records a job
                            results[job.key] = gates._Failed(f'{type(error).__name__}: {error}')
                    elif name == 'reference_zero_month':
                        results[job.key] = {'steps': month_steps(job.kwargs['init_day']), 'nonzero_steps': 0,
                                            'max_abs_reward': 0.0}
                    elif name == '_env_spaces':
                        results[job.key] = gates._expected_spaces(learners)
                    else:
                        raise AssertionError(f'unexpected gate job {name}')
                return results

            with _patched(gates, '_run_jobs', pool), \
                    _patched(gates.fmv, 'validate_fixed_months', _fake_month(observations, seen)), \
                    _patched(gates, '_drive_plain', _fake_plain()):
                record = gates.run_transfer_gate(CFG, stage=_STAGE, incoming=refs, seed_configs=paths, workers=1,
                                                 out=tmp / 'gate.json', smoke=False, root=tmp)
            failing = [(check['name'], check['detail']) for check in record['checks'] if not check['passed']]
            assert record['passed'] is True, (algo, failing)
            assert record['algo'] == algo
            assert len(frozen_jobs) == len(CFG.months.validation) and all(job['algo'] == algo for job in frozen_jobs)
            first = json.loads(paths[min(CFG.seeds)].read_text(encoding='utf-8'))
            assert first['main_args']['algo'] == algo
            assert all(job['algo_args'] == first['algo_args'] for job in frozen_jobs)
            kind = DeterministicPolicyActor if algo == 'hasac' else QNetActor
            assert len(seen) == len(CFG.months.validation)
            for call in seen:
                assert [type(recorder.padded) for recorder in call['actors']] == [kind, kind], algo
                assert (call['recurrent_n'], call['rnn_hidden_size']) == (1, 1)
            frozen = record['frozen_incoming']
            assert sorted(frozen) == sorted(gates._gate_months(CFG)[0]), frozen
            assert all(month['bill_c'] == 9.0e6 and month['strict_eligible'] is True for month in frozen.values())


# --- A real February, three ways --------------------------------------------------------

def _gate_month(algo, entries, algo_args, env_args):
    """The gate's own frozen-month job for February, run as its pool worker runs it."""
    from pipeline import gates

    return gates._call(gates._frozen_month, {'env_args': env_args, 'name': _FEBRUARY[0], 'init_day': _FEBRUARY[1],
                                             'learners': list(_LEARNERS), 'entries': entries, 'algo': algo,
                                             'algo_args': algo_args})


def _trace_counts(path):
    with Path(path).open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    return {name: np.bincount([int(row[column]) for row in rows], minlength=3).tolist()
            for name, column in _ACTION_COLUMNS.items()}


def _runner_month(algo, algo_args, env_args):
    """The runner's own path: a warm-started run that trains and validates February; its reports and files."""
    from harl.runners import RUNNER_REGISTRY

    args = {'algo': algo, 'env': 'sustaindc', 'exp_name': f'task21c-{algo}'}
    with contextlib.redirect_stdout(io.StringIO()):
        runner = RUNNER_REGISTRY[algo](args, algo_args, env_args)
        try:
            runner.run()
        finally:
            runner.close()
    save_dir = Path(runner.save_dir)
    warmup_events = sorted(path.name for path in (save_dir / 'warmup').iterdir() if path.name.startswith('event-'))
    candidate_events = sorted(path.name for path in (save_dir / 'candidates').iterdir()
                              if path.name.startswith('event-'))
    candidate = save_dir / 'candidates' / 'event-1'
    return {
        'warmup': json.loads((save_dir / 'warmup' / 'event-1' / 'validation.json').read_text(encoding='utf-8')),
        'candidate': json.loads((candidate / 'validation.json').read_text(encoding='utf-8')),
        'warmup_events': warmup_events, 'candidate_events': candidate_events,
        'candidate_actors': [str(candidate / f'actor_agent{index}.pt') for index in range(len(_LEARNERS))],
        'warmup_actions': _trace_counts(save_dir / 'warmup' / 'traces' / 'event-1-february.csv'),
        'adapters': [type(actor).__name__ for actor in runner._validation_actors()],
        'total_it': int(runner.total_it), 'torch_threads': torch.get_num_threads(),
        'wandb_imported': 'wandb' in sys.modules,
    }


def _score_months(requests, outs):
    """The production scorer: one ``python -m pipeline.score_month`` child per request."""
    from pipeline.launcher import score_parallel

    score_parallel(requests, outs, workers=len(requests))
    return [read_record(out, allow_smoke=False) for out in outs]


def _real_inputs(root, algo):
    """The frozen pair, and the pipeline seed config cut to a one-thread run that validates February."""
    entries, _ = _saved_set(algo, root / algo / 'frozen')
    algo_args = _algo_args(algo, stage=_STAGE, learners=_LEARNERS, init_actors=entries)
    hasac = algo == 'hasac'
    # hasac: a 1-update warm-up, so the validation at 4 steps is its warm-up record and the one
    # at 8 its first candidate. had3qn: its pre-update record, then a candidate at 4 steps.
    algo_args['train'].update(n_rollout_threads=1, episode_length=4, warmup_steps=8, train_interval=4,
                              update_per_train=1, use_linear_lr_decay=False, eval_interval=4,
                              num_env_steps=8 if hasac else 4, actor_warmup_updates=1 if hasac else 0)
    algo_args['algo'].update(buffer_size=64, batch_size=8)
    algo_args['eval']['use_eval'] = False
    algo_args['eval']['fixed_month_validation']['cases'] = [list(_FEBRUARY)]
    logger = algo_args['logger']
    logger['log_dir'] = str(root / algo / 'runs')
    logger['wandb'] = dict(logger['wandb'], enabled=False, mode='disabled')
    return entries, json.loads(json.dumps(algo_args))


def _score_request(algo, algo_args, env_args, actors, event, label):
    return {'env_args': env_args, 'algo': algo, 'algo_args': algo_args, 'actors': actors, 'case': list(_FEBRUARY),
            'seed': _SCENARIO_SEED, 'event': event, 'label': label, 'smoke': False}


def test_a_real_february_agrees_across_the_gate_the_runner_and_the_scorer():
    """For hasac and had3qn: the gate's frozen month, the run's warm-up record and the scorer agree exactly.

    The frozen pair is scored three ways on the whole of February at seed 102 on the training
    trace: the gate's frozen-month job (one CPU thread, as its pool runs), the runner's own
    training run with validation (the yaml's four threads), whose warm-up record is the figure
    the pipeline's $1 check compares with the gate's, and the production scorer children (one
    thread). The run's first candidate, trained past its starting weights, is then replayed by
    the scorer from its exported files, as the stages replay every winner.
    """
    from pipeline import gates
    from pipeline.selection import _month_bill_c, load_validation_report, replay_mismatches, warmup_reproduces

    env_args = _env_args()
    tolerance_c = CFG.criteria.reconciliation_tolerance_c
    assert tolerance_c == 100.0
    root = Path(tempfile.mkdtemp(prefix='task21c-real-'))
    try:
        inputs = {algo: _real_inputs(root, algo) for algo in _OFF_POLICY}
        pool = multiprocessing.get_context('spawn').Pool(processes=5, maxtasksperchild=1)
        try:
            gate_jobs = {algo: pool.apply_async(_gate_month, (algo, inputs[algo][0], inputs[algo][1], env_args))
                         for algo in _OFF_POLICY}
            frozen_outs = [root / algo / 'score' / 'frozen.json' for algo in _OFF_POLICY]
            frozen_requests = [_score_request(algo, inputs[algo][1], env_args, inputs[algo][0], 0,
                                              f'frozen {_STAGE} {algo} february') for algo in _OFF_POLICY]
            frozen_job = pool.apply_async(_score_months, (frozen_requests, frozen_outs))
            runner_jobs = {algo: pool.apply_async(_runner_month, (algo, inputs[algo][1], env_args))
                           for algo in _OFF_POLICY}
            # The gate and the scorer are awaited first: when they fail they fail fast, and the
            # runners, which validate two months each, are then stopped.
            gate = {algo: job.get(_REAL_MONTH_TIMEOUT_S) for algo, job in gate_jobs.items()}
            scored = dict(zip(_OFF_POLICY, frozen_job.get(_REAL_MONTH_TIMEOUT_S), strict=True))
            runs = {algo: job.get(_REAL_MONTH_TIMEOUT_S) for algo, job in runner_jobs.items()}
            candidate_requests = [
                _score_request(algo, inputs[algo][1], env_args,
                               [{'path': path, 'sha256': sha256_file(path), 'obs_dim': _NATIVE[name]}
                                for path, name in zip(runs[algo]['candidate_actors'], _LEARNERS, strict=True)],
                               1, f'replay {_STAGE} {algo} e1 february') for algo in _OFF_POLICY]
            candidate_outs = [root / algo / 'score' / 'candidate.json' for algo in _OFF_POLICY]
            replayed = dict(zip(_OFF_POLICY, pool.apply_async(_score_months, (candidate_requests, candidate_outs))
                                .get(_REAL_MONTH_TIMEOUT_S), strict=True))
            pool.close()
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()
        evidence = {}
        steps = month_steps(_FEBRUARY[1])
        for algo in _OFF_POLICY:
            run = runs[algo]
            rules = inputs[algo][1]['eval']['fixed_month_validation']
            (reconciliation, twins), frozen = gates._frozen_checks({'frozen/february': gate[algo]},
                                                                  {'february': _FEBRUARY[1]}, tolerance_c, rules)
            assert reconciliation.passed and twins.passed, (algo, reconciliation.detail, twins.detail)
            figures = frozen['february']
            gate_summary = gate[algo]['month']['summary']
            assert gate[algo]['month']['steps'] == figures['steps'] == steps
            # The runner's own record, by its own rule, on its own threads.
            kind = 'DeterministicPolicyActor' if algo == 'hasac' else 'QNetActor'
            assert run['adapters'] == [kind, kind] and run['torch_threads'] == 4 and not run['wandb_imported'], run
            assert run['warmup_events'] == ['event-1'] and run['candidate_events'] == ['event-1'], run
            assert run['total_it'] > 0, 'the run must train before its candidate'
            for name, counts in run['warmup_actions'].items():
                if name in _LEARNERS:
                    assert sum(1 for count in counts if count) > 1, (algo, name, counts)
            report_path = root / algo / 'warmup.json'
            report_path.write_text(json.dumps(run['warmup']), encoding='utf-8')
            report = load_validation_report(report_path)
            (warmup_case,) = report.cases
            assert warmup_case['name'] == 'february' and warmup_case['steps'] == steps
            # Gate against runner: exact, then the pipeline's own $1 check and a one-cent one.
            assert replay_mismatches(warmup_case['summary'], gate_summary) == [], algo
            comparator = {'february': figures['adjusted_bill_c']}
            assert warmup_reproduces([report], comparator, tolerance_c=tolerance_c)
            gap_c = abs(_month_bill_c(warmup_case) - figures['adjusted_bill_c'])
            assert gap_c <= 1.0, (algo, gap_c)
            # Gate against scorer, on the frozen pair.
            frozen_record = scored[algo]
            assert replay_mismatches(gate_summary, frozen_record['summary']) == [], algo
            assert float(fmv.restoration_adjusted_bill_c(frozen_record['summary'])) == figures['adjusted_bill_c']
            assert float(frozen_record['summary'][_BILL_KEY]) == figures['bill_c']
            # The run's trained candidate, replayed by the scorer from its exported files.
            (candidate_case,) = run['candidate']['cases']
            assert replay_mismatches(candidate_case['summary'], replayed[algo]['summary']) == [], algo
            moved = any(sha256_file(path) != entry['sha256']
                        for path, entry in zip(run['candidate_actors'], inputs[algo][0], strict=True))
            assert moved, f'{algo}: the candidate must differ from the frozen pair'
            evidence[algo] = {
                'gate_bill_c': figures['bill_c'], 'gate_adjusted_bill_c': figures['adjusted_bill_c'],
                'gate_plain_bill_c': reconciliation.values['months']['february']['plain_bill_c'],
                'warmup_adjusted_bill_c': _month_bill_c(warmup_case), 'gap_c': gap_c,
                'scorer_adjusted_bill_c': float(fmv.restoration_adjusted_bill_c(frozen_record['summary'])),
                'candidate_adjusted_bill_c': _month_bill_c(candidate_case),
                'candidate_replay_adjusted_bill_c': float(fmv.restoration_adjusted_bill_c(replayed[algo]['summary'])),
                'warmup_actions': run['warmup_actions'], 'total_it': run['total_it'],
            }
        print(json.dumps({'real_february_evidence': evidence}, indent=2, sort_keys=True))
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
