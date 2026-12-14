"""Current battery timing in the off-policy runners, hasac and had3qn.

With ``battery.observation_timing: current`` the battery decides after the
agents ahead of it, on ``begin_step``'s observation of this interval's facility
load. The off-policy runner does what the on-policy collect does: the earlier
agents act, ``begin_step`` runs their actions once for the interval and returns
the battery's decision observation, and the battery acts on it. Warm-up samples
random actions, then begins the interval with the earlier agents' samples, and
evaluation acts the same way as collection, deterministically. A battery that
learns alone begins each interval with no actions.

The replay buffer stores that observation as the battery's observation, and as
the battery's next observation of the transition before it, so the TD target
bootstraps on the observation the battery really decides on. A transition
therefore enters the buffer one interval late, once the next interval's
``begin_step`` has run, and the last transition of a run never does. A thread
whose episode ended keeps its terminal observation, which the termination flag
masks. Previous timing is untouched: no ``begin_step``, and each transition is
stored as soon as it is stepped.

Most tests run a real hasac or had3qn runner (actors, critic, replay buffer,
logger and writer all real) on a strict stand-in for the pipeline environment:
three learners, or the battery alone, with the battery last, 8-step episodes,
every observation unique, and the ``PipelineLockstepEnv`` contract enforced, so
``step`` refuses a missing ``begin_step``, a second ``begin_step`` raises and
``step`` must repeat ``begin_step``'s actions. Each run is 8 warm-up intervals,
12 training intervals with an update every 4, and one 8-step evaluation
episode. One test runs hasac on the real pipeline environment from
``sustaindc_pipeline.yaml``, all three agents learning, which reads the
training trace only.

Each run trains in a fresh interpreter, so the runner's global seeding and
torch thread count stay out of the shared test process. The child inherits
this interpreter's ``-W`` options and its warning lines are printed here.

Run standalone: ``python3 tests/test_off_policy_current_timing.py``.
"""
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import yaml

from tests._harness import run_module_tests

_ROOT = Path(__file__).resolve().parent.parent
_TRAINING_TRACE = 'Alibaba_CPU_Data_Hourly_1.csv'
_DIM = 6
_SHARE_DIM = 5
_EPISODE = 8                     # stand-in episode length, and train.episode_length
_WARMUP = 8
_STEPS = 12                      # training intervals after warm-up
_REAL_STEPS = 4
_TRAIN_INTERVAL = 4
_BATCH = 8
_BUFFER = 64
_TERMINAL = [_EPISODE - 1, 2 * _EPISODE - 1]   # transitions that end an episode
_TIMEOUT_SECONDS = 900
_STDERR_TAIL_LINES = 40
_DRIVER = ('import sys; from tests.test_off_policy_current_timing import _drive; '
           '_drive(sys.argv[1], sys.argv[2])')
_TRIO = ['agent_ls', 'agent_dc', 'agent_bat']
# The two-thread run: thread i's stand-in episodes last _EPISODE - 3 i steps, so the
# threads end their episodes at different intervals.
_THREADS = 2
_THREAD_EPISODES = [_EPISODE - 3 * rank for rank in range(_THREADS)]
# case: (algorithm, timing, state_type, learners, training threads). 'real' is current
# timing on the real pipeline environment. A state_type of None keeps the configuration's,
# FP. Two runs take EP because FP fails at the first update in either timing, for reasons
# the battery timing does not touch: had3qn's DiscreteQCritic takes EP shapes only, and
# with one agent OffPolicyBufferFP.update_end_flag squeezes its done flags to one dimension.
_CASES = {
    'current-hasac': ('hasac', 'current', None, _TRIO, 1),
    'current-had3qn': ('had3qn', 'current', 'EP', _TRIO, 1),
    'battery-only-hasac': ('hasac', 'current', 'EP', ['agent_bat'], 1),
    'two-threads-hasac': ('hasac', 'current', None, _TRIO, _THREADS),
    'previous-hasac': ('hasac', 'previous', None, _TRIO, 1),
    'real-hasac': ('hasac', 'real', None, _TRIO, 1),
}
_CACHE = {}


# --- Driver: runs in a fresh interpreter ------------------------------------

class _StrictPipelineStandIn:
    """Learners with the battery last, short episodes, and the ``PipelineLockstepEnv`` contract.

    Every observation is unique. The n-th observation the stand-in of thread
    ``rank`` hands out, from reset, step or begin_step, holds
    ``1000 n + 100 rank + 10 a + column`` for agent ``a``; begin_step's battery
    observation is ``-(1000 n + 100 rank + column)``, so a stored value names
    the thread and call that produced it and never equals a step observation.
    In previous timing begin_step is an error.
    """

    def __init__(self, source, agents, current, log, phase, rank=0, episode=_EPISODE):
        from gymnasium import spaces
        self.source, self.current, self.log, self.phase = source, current, log, phase
        self.rank, self.episode = rank, episode
        self.n_agents = agents
        self.observation_space = [spaces.Box(-np.inf, np.inf, (_DIM,), np.float32)
                                  for _ in range(agents)]
        self.share_observation_space = [spaces.Box(-np.inf, np.inf, (_SHARE_DIM,), np.float32)
                                        for _ in range(agents)]
        self.action_space = [spaces.Discrete(3) for _ in range(agents)]
        self._count = 0
        self._t = 0
        self._pending = None

    def _next_count(self):
        self._count += 1
        return self._count

    def _observe(self):
        count = self._next_count()
        return (1000.0 * count + 100.0 * self.rank + 10.0 * np.arange(self.n_agents)[:, None]
                + np.arange(_DIM)[None, :]).astype(np.float32)

    def _share(self):
        return np.full((self.n_agents, _SHARE_DIM), float(self._t), dtype=np.float32)

    def _record(self, kind, **fields):
        self.log.append(dict(source=self.source, kind=kind, phase=self.phase['name'], **fields))

    def get_avail_actions(self):
        return [[1, 1, 1] for _ in range(self.n_agents)]

    def reset(self):
        self._t, self._pending = 0, None
        obs = self._observe()
        self._record('reset', obs=obs.copy())
        return obs, self._share(), self.get_avail_actions()

    def begin_step(self, actions):
        if not self.current:
            raise AssertionError('begin_step called in previous timing')
        if self._pending is not None:
            raise RuntimeError('begin_step already called for this interval; call step next')
        given = np.asarray(actions)
        flat = [int(action) for action in given.reshape(-1)]
        if len(flat) != self.n_agents - 1:
            raise ValueError(f'begin_step expects {self.n_agents - 1} actions, got {len(flat)}')
        self._pending = flat
        count = self._next_count()
        battery_obs = -(1000.0 * count + 100.0 * self.rank + np.arange(_DIM)).astype(np.float32)
        self._record('begin', actions=flat, shape=given.shape, obs=battery_obs.copy())
        return battery_obs

    def step(self, actions):
        flat = [int(action) for action in np.asarray(actions).reshape(-1)]
        if len(flat) != self.n_agents:
            raise ValueError(f'step expects {self.n_agents} actions, got {len(flat)}')
        if self.current:
            if self._pending is None:
                raise RuntimeError('begin_step must precede step')
            if flat[:-1] != self._pending:
                raise ValueError(f'earlier actions differ from begin_step: '
                                 f'{flat[:-1]} != {self._pending}')
            self._pending = None
        self._t += 1
        done = self._t >= self.episode
        obs = self._observe()
        self._record('step', actions=flat, obs=obs.copy(), done=done)
        rewards = [[-0.01 * self._t] for _ in range(self.n_agents)]
        infos = [{} for _ in range(self.n_agents)]
        return obs, self._share(), rewards, [done] * self.n_agents, infos, self.get_avail_actions()

    def seed(self, seed):
        pass

    def close(self):
        pass


def _env_args(timing, learners=_TRIO):
    """The pipeline configuration for current timing; sustaindc.yaml in previous timing."""
    if timing == 'previous':
        with open(_ROOT / 'harl/configs/envs_cfgs/sustaindc.yaml') as handle:
            args = yaml.safe_load(handle)
        args['battery'] = dict(args['battery'], observation_timing='previous')
        # legacy: the logger's targeted mode would demand facility info keys the stand-in lacks.
        args['reward'] = {'mode': 'legacy'}
        return args
    with open(_ROOT / 'harl/configs/envs_cfgs/sustaindc_pipeline.yaml') as handle:
        args = yaml.safe_load(handle)
    args['pipeline_lockstep'] = dict(
        args['pipeline_lockstep'], learners=list(learners),
        partners={name: 'rule' for name in _TRIO if name not in learners})
    return args


def _algo_args(algo, root, real, threads=1):
    """Budgets are totals over threads: each thread warms up _WARMUP // threads intervals."""
    with open(_ROOT / f'harl/configs/algos_cfgs/{algo}.yaml') as handle:
        args = yaml.safe_load(handle)
    steps = _REAL_STEPS if real else _STEPS
    args['seed'].update(seed_specify=True, seed=1)
    args['device'].update(cuda=False, torch_threads=1)
    args['train'].update(
        n_rollout_threads=threads, warmup_steps=_WARMUP, num_env_steps=steps,
        train_interval=_TRAIN_INTERVAL, update_per_train=1, eval_interval=steps // threads,
        episode_length=_EPISODE, use_linear_lr_decay=False, model_dir=None)
    args['eval'].update(use_eval=not real, n_eval_rollout_threads=1, eval_episodes=1)
    args['algo'].update(buffer_size=_BUFFER, batch_size=_BATCH)
    args['logger']['log_dir'] = str(Path(root) / 'results')
    return args


def _phased(phase, name, fn):
    """``fn`` with ``phase['name']`` set to ``name`` while it runs."""
    def wrapper(*args, **kwargs):
        previous = phase['name']
        phase['name'] = name
        try:
            return fn(*args, **kwargs)
        finally:
            phase['name'] = previous
    return wrapper


def _spy_actor(actor, agent_id, log, phase):
    """Record every ``get_actions`` input: hasac ``(obs, avail, stochastic)``, had3qn ``(obs, epsilon_greedy)``."""
    real = actor.get_actions

    def get_actions(*args, **kwargs):
        flag = kwargs['stochastic'] if 'stochastic' in kwargs else args[-1]
        log.append(dict(source='actor', agent=agent_id, phase=phase['name'],
                        obs=np.array(args[0], copy=True), random=bool(flag)))
        return real(*args, **kwargs)

    actor.get_actions = get_actions


def _spy_vec_env(envs, log, phase):
    """Record thread 0 of a real one-thread vector environment the way the stand-in records itself."""
    real_reset, real_begin, real_step = envs.reset, envs.begin_step, envs.step

    def record(kind, **fields):
        log.append(dict(source='train', kind=kind, phase=phase['name'], **fields))

    def reset():
        result = real_reset()
        record('reset', obs=np.array(result[0][0], copy=True))
        return result

    def begin_step(actions):
        result = real_begin(actions)
        given = np.asarray(actions)
        record('begin', actions=[int(a) for a in given[0].reshape(-1)], shape=given.shape,
               obs=np.array(result[0], copy=True))
        return result

    def step(actions):
        result = real_step(actions)
        record('step', actions=[int(a) for a in np.asarray(actions)[0].reshape(-1)],
               obs=np.array(result[0][0], copy=True), done=bool(np.all(result[3][0])))
        return result

    envs.reset, envs.begin_step, envs.step = reset, begin_step, step


def _drive(root, case):
    """Train one tiny run of ``case`` and pickle what it recorded to ``root/record.pkl``."""
    import harl.runners.off_policy_base_runner as base_module
    from harl.envs.env_wrappers import ShareDummyVecEnv
    from harl.runners import RUNNER_REGISTRY

    algo, timing, state_type, learners, threads = _CASES[case]
    root = Path(root)
    log, phase, record = [], {'name': 'init'}, {}
    env_args = _env_args(timing, learners)
    if state_type is not None:
        env_args['state_type'] = state_type
    if env_args.get('workload_file') != _TRAINING_TRACE:
        raise RuntimeError(f"refusing workload_file {env_args.get('workload_file')!r}")
    algo_args = _algo_args(algo, root, real=timing == 'real', threads=threads)
    args = {'algo': algo, 'env': 'sustaindc', 'exp_name': f'off-policy-{case}'}
    if timing == 'real':
        runner = RUNNER_REGISTRY[algo](args, algo_args, env_args)
        _spy_vec_env(runner.envs, log, phase)
    else:
        current = timing == 'current'

        def stand_in(source, count):
            """``count`` stand-ins; with more than one, thread i logs as source + str(i)."""
            def thread(rank):
                name = source if count == 1 else f'{source}{rank}'
                return lambda: _StrictPipelineStandIn(name, len(learners), current, log, phase,
                                                      rank=rank, episode=_EPISODE - 3 * rank)

            def make(*_args, **_kwargs):
                return ShareDummyVecEnv([thread(rank) for rank in range(count)])
            return make

        with patch.object(base_module, 'make_train_env', stand_in('train', threads)), \
             patch.object(base_module, 'make_eval_env', stand_in('eval', 1)):
            runner = RUNNER_REGISTRY[algo](args, algo_args, env_args)
    for agent_id, actor in enumerate(runner.actor):
        _spy_actor(actor, agent_id, log, phase)

    real_warmup = runner.warmup

    def warmup():
        result = real_warmup()
        record['cur_size_after_warmup'] = int(runner.buffer.cur_size)
        return result

    runner.warmup = _phased(phase, 'warmup', warmup)
    runner.train = _phased(phase, 'train', runner.train)
    runner.eval = _phased(phase, 'eval', runner.eval)
    phase['name'] = 'collect'
    try:
        runner.run()
    finally:
        runner.close()
    buffer = runner.buffer
    size = int(buffer.cur_size)
    record.update(
        agents=int(runner.num_agents),
        sequential_battery_index=getattr(runner, 'sequential_battery_index', None),
        cur_size=size,
        obs=[np.array(column[:size]) for column in buffer.obs],
        next_obs=[np.array(column[:size]) for column in buffer.next_obs],
        actions=[np.array(column[:size]) for column in buffer.actions],
        log=log,
        wandb_imported='wandb' in sys.modules,
    )
    with open(root / 'record.pkl', 'wb') as handle:
        pickle.dump(record, handle)


# --- Parent: launch once per case, then read what the run recorded ----------

def _run(case):
    """The record of one ``case`` run, launched once per module; a failed launch raises every time."""
    if case not in _CACHE:
        root = Path(tempfile.mkdtemp(prefix='off-policy-current-timing-'))
        try:
            command = [sys.executable, *[f'-W{option}' for option in sys.warnoptions],
                       '-c', _DRIVER, str(root), case]
            result = subprocess.run(command, cwd=_ROOT, capture_output=True, text=True,
                                    timeout=_TIMEOUT_SECONDS)
            warnings = sorted({line.strip() for line in result.stderr.splitlines()
                               if 'Warning' in line})
            for line in warnings:
                print(f'  [{case}] {line}')
            if result.returncode != 0:
                tail = '\n'.join(result.stderr.splitlines()[-_STDERR_TAIL_LINES:])
                _CACHE[case] = AssertionError(f'{case} run failed (exit {result.returncode}):\n{tail}')
            else:
                with open(root / 'record.pkl', 'rb') as handle:
                    _CACHE[case] = pickle.load(handle)
        finally:
            shutil.rmtree(root, ignore_errors=True)
    if isinstance(_CACHE[case], Exception):
        raise _CACHE[case]
    return _CACHE[case]


def _intervals(log, source):
    """Each interval of ``source``'s environment, in order: the observations the runner held, begin and step."""
    intervals, held, begin = [], None, None
    for event in log:
        if event['source'] != source:
            continue
        if event['kind'] == 'reset':
            held = event['obs']
        elif event['kind'] == 'begin':
            assert begin is None, 'second begin_step in one interval'
            begin = event
        else:
            intervals.append(dict(obs=held, begin=begin, step=event, phase=event['phase']))
            held, begin = event['obs'], None
    assert begin is None, 'begin_step without a step'
    return intervals


def _tokens(log, phase, source):
    """The order of actor calls and environment calls in ``phase``: act0, begin, step and so on."""
    tokens = []
    for event in log:
        if event['phase'] != phase:
            continue
        if event['source'] == 'actor':
            tokens.append(f"act{event['agent']}")
        elif event['source'] == source and event['kind'] != 'reset':
            tokens.append(event['kind'])
    return tokens


def _actor_inputs(log, phase, agent):
    return [event for event in log
            if event['source'] == 'actor' and event['phase'] == phase and event['agent'] == agent]


def _check_buffer_holds_decision_obs(record, intervals, terminal):
    """Battery obs and next obs are begin_step returns; the others are the environment's."""
    battery = record['agents'] - 1
    stored = record['cur_size']
    assert stored == len(intervals) - 1, (stored, len(intervals))
    assert [k for k in range(stored) if intervals[k]['step']['done']] == terminal
    for k in range(stored):
        interval = intervals[k]
        assert np.array_equal(record['obs'][battery][k], interval['begin']['obs']), k
        assert not np.array_equal(record['obs'][battery][k], interval['obs'][battery]), k
        if interval['step']['done']:
            # Terminal: the step's own observation, which the termination flag masks.
            expected_next = interval['step']['obs'][battery]
        else:
            expected_next = intervals[k + 1]['begin']['obs']
        assert np.array_equal(record['next_obs'][battery][k], expected_next), k
        for agent in range(battery):
            assert np.array_equal(record['obs'][agent][k], interval['obs'][agent]), (k, agent)
            assert np.array_equal(record['next_obs'][agent][k], interval['step']['obs'][agent]), (k, agent)
        stored_actions = [int(record['actions'][agent][k][0]) for agent in range(record['agents'])]
        assert stored_actions == interval['step']['actions'], (k, stored_actions)


def _check_begin_once_per_interval(intervals, thread_shape):
    """One begin_step per interval, before its step, with the earlier learners' actions in order."""
    for k, interval in enumerate(intervals):
        assert interval['begin'] is not None, f'interval {k} has no begin_step'
        assert interval['begin']['actions'] == interval['step']['actions'][:-1], k
        assert tuple(interval['begin']['shape']) == thread_shape, interval['begin']['shape']


def _check_acts_on_decision_obs(log, phase, source, intervals, *, agents, random):
    """Earlier agents act on the held observations, then begin_step, then the battery on its return."""
    battery = agents - 1
    order = [f'act{agent}' for agent in range(battery)] + ['begin', f'act{battery}', 'step']
    assert _tokens(log, phase, source) == order * len(intervals)
    for agent in range(agents):
        inputs = _actor_inputs(log, phase, agent)
        assert len(inputs) == len(intervals), (agent, len(inputs))
        for interval, call in zip(intervals, inputs):
            expected = interval['begin']['obs'] if agent == battery else interval['obs'][agent]
            assert call['obs'].shape == (1, _DIM), call['obs'].shape
            assert np.array_equal(call['obs'][0], expected), (phase, agent)
            assert call['random'] is random, (phase, agent, call['random'])


def _check_current_run(record):
    agents = record['agents']
    assert record['sequential_battery_index'] == agents - 1, record['sequential_battery_index']
    assert record['wandb_imported'] is False
    intervals = _intervals(record['log'], 'train')
    assert len(intervals) == _WARMUP + _STEPS, len(intervals)
    assert [interval['phase'] for interval in intervals] == ['warmup'] * _WARMUP + ['collect'] * _STEPS
    _check_begin_once_per_interval(intervals, (agents - 1, 1))
    # Warm-up samples every action at random, then begins the interval.
    assert _tokens(record['log'], 'warmup', 'train') == ['begin', 'step'] * _WARMUP
    # The last warm-up transition waits for the first training interval's begin_step.
    assert record['cur_size_after_warmup'] == _WARMUP - 1, record['cur_size_after_warmup']
    _check_acts_on_decision_obs(record['log'], 'collect', 'train', intervals[_WARMUP:],
                                agents=agents, random=True)
    _check_buffer_holds_decision_obs(record, intervals, terminal=_TERMINAL)


def _check_current_eval(record):
    agents = record['agents']
    intervals = _intervals(record['log'], 'eval')
    assert len(intervals) == _EPISODE, len(intervals)
    assert intervals[-1]['step']['done'] and not any(i['step']['done'] for i in intervals[:-1])
    _check_begin_once_per_interval(intervals, (agents - 1, 1))
    _check_acts_on_decision_obs(record['log'], 'eval', 'eval', intervals, agents=agents, random=False)


# --- Tests -------------------------------------------------------------------

def test_off_policy_buffer_holds_current_battery_obs():
    """hasac: begin_step once per interval with the earlier actions; the buffer holds its returns."""
    record = _run('current-hasac')
    assert record['agents'] == 3
    _check_current_run(record)


def test_off_policy_eval_battery_decides_on_begin_step_obs():
    """hasac evaluation begins every interval and acts the battery, deterministically, on the return."""
    _check_current_eval(_run('current-hasac'))


def test_had3qn_buffer_and_eval_use_current_battery_obs():
    """had3qn, whose actors take (obs, epsilon_greedy), goes through the same path."""
    record = _run('current-had3qn')
    assert record['agents'] == 3
    _check_current_run(record)
    _check_current_eval(record)


def test_battery_learning_alone_begins_each_interval_with_no_actions():
    """The battery prior: every thread begins with an empty action row, (0, 1), in collect, warm-up and eval."""
    record = _run('battery-only-hasac')
    assert record['agents'] == 1
    _check_current_run(record)
    _check_current_eval(record)


def test_two_threads_keep_their_own_decision_obs():
    """Two threads, episodes of 8 and 5 steps: each thread's rows hold that thread's begin_step returns."""
    record = _run('two-threads-hasac')
    battery = record['agents'] - 1
    assert battery == 2
    warmup, steps = _WARMUP // _THREADS, _STEPS // _THREADS
    stored = warmup + steps - 1               # intervals per thread that reached the buffer
    assert record['cur_size'] == stored * _THREADS, record['cur_size']
    assert record['cur_size_after_warmup'] == (warmup - 1) * _THREADS, record['cur_size_after_warmup']
    per_thread = [_intervals(record['log'], f'train{rank}') for rank in range(_THREADS)]
    for rank, intervals in enumerate(per_thread):
        assert len(intervals) == warmup + steps, (rank, len(intervals))
        _check_begin_once_per_interval(intervals, (battery, 1))
        terminal = [k for k in range(stored) if intervals[k]['step']['done']]
        assert terminal == [_THREAD_EPISODES[rank] - 1], (rank, terminal)
        for k in range(stored):
            row = k * _THREADS + rank             # each insert writes one row per thread
            interval = intervals[k]
            assert np.array_equal(record['obs'][battery][row], interval['begin']['obs']), (rank, k)
            expected_next = (interval['step']['obs'][battery] if interval['step']['done']
                             else intervals[k + 1]['begin']['obs'])
            assert np.array_equal(record['next_obs'][battery][row], expected_next), (rank, k)
            for agent in range(battery):
                assert np.array_equal(record['obs'][agent][row], interval['obs'][agent]), (rank, k, agent)
                assert np.array_equal(record['next_obs'][agent][row],
                                      interval['step']['obs'][agent]), (rank, k, agent)
    # Each collect call acts every thread: the battery's row i is thread i's begin_step return.
    inputs = _actor_inputs(record['log'], 'collect', battery)
    assert len(inputs) == steps, len(inputs)
    for j, call in enumerate(inputs):
        assert call['obs'].shape == (_THREADS, _DIM), call['obs'].shape
        for rank in range(_THREADS):
            assert np.array_equal(call['obs'][rank], per_thread[rank][warmup + j]['begin']['obs']), (rank, j)
    _check_current_eval(record)


def test_previous_timing_unchanged():
    """Previous timing: no begin_step, every transition stored at once, the environment's observations."""
    record = _run('previous-hasac')
    agents = record['agents']
    assert agents == 3
    assert record['sequential_battery_index'] is None
    assert record['wandb_imported'] is False
    log = record['log']
    assert not [event for event in log if event.get('kind') == 'begin']
    intervals = _intervals(log, 'train')
    assert len(intervals) == _WARMUP + _STEPS, len(intervals)
    assert record['cur_size_after_warmup'] == _WARMUP, record['cur_size_after_warmup']
    assert record['cur_size'] == len(intervals), record['cur_size']
    assert [k for k, interval in enumerate(intervals) if interval['step']['done']] == _TERMINAL
    for k, interval in enumerate(intervals):
        for agent in range(agents):
            assert np.array_equal(record['obs'][agent][k], interval['obs'][agent]), (k, agent)
            assert np.array_equal(record['next_obs'][agent][k], interval['step']['obs'][agent]), (k, agent)
        assert [int(record['actions'][agent][k][0]) for agent in range(agents)] == interval['step']['actions']
    assert _tokens(log, 'warmup', 'train') == ['step'] * _WARMUP
    for phase, source, random, expected in (('collect', 'train', True, intervals[_WARMUP:]),
                                            ('eval', 'eval', False, _intervals(log, 'eval'))):
        assert _tokens(log, phase, source) == ['act0', 'act1', 'act2', 'step'] * len(expected)
        for agent in range(agents):
            inputs = _actor_inputs(log, phase, agent)
            assert len(inputs) == len(expected)
            for interval, call in zip(expected, inputs):
                assert np.array_equal(call['obs'][0], interval['obs'][agent]), (phase, agent)
                assert call['random'] is random


def test_real_pipeline_env_buffer_holds_current_battery_obs():
    """hasac on the real pipeline environment, all three learning: the contract holds and the buffer agrees."""
    record = _run('real-hasac')
    battery = record['agents'] - 1
    assert battery == 2
    assert record['sequential_battery_index'] == battery
    assert record['wandb_imported'] is False
    intervals = _intervals(record['log'], 'train')
    assert len(intervals) == _WARMUP + _REAL_STEPS, len(intervals)
    assert not any(interval['step']['done'] for interval in intervals)
    # The vector environment receives every thread's earlier actions at once.
    _check_begin_once_per_interval(intervals, (1, battery, 1))
    stored = record['cur_size']
    assert stored == len(intervals) - 1, stored
    for k in range(stored):
        assert np.array_equal(record['obs'][battery][k], intervals[k]['begin']['obs']), k
        assert np.array_equal(record['next_obs'][battery][k], intervals[k + 1]['begin']['obs']), k
        for agent in range(battery):
            assert np.array_equal(record['obs'][agent][k], intervals[k]['obs'][agent]), (k, agent)
    # This interval's facility load moves the gross-load slot, so the test can tell the two apart.
    assert any(not np.array_equal(interval['begin']['obs'], interval['obs'][battery])
               for interval in intervals)
    battery_inputs = _actor_inputs(record['log'], 'collect', battery)
    assert len(battery_inputs) == _REAL_STEPS, len(battery_inputs)
    for interval, call in zip(intervals[_WARMUP:], battery_inputs):
        assert np.array_equal(call['obs'][0], interval['begin']['obs'])


def test_warmup_reset_discards_a_held_transition():
    """A transition held from before warm-up's reset has no next observation, so it never enters the buffer."""
    from harl.runners.off_policy_base_runner import OffPolicyBaseRunner

    runner = object.__new__(OffPolicyBaseRunner)
    runner.algo_args = {'train': {'warmup_steps': 0, 'n_rollout_threads': 1}}
    runner.sequential_battery_index = 2
    runner._held_transition = ('held before the reset',)
    runner.envs = SimpleNamespace(reset=lambda: (
        np.zeros((1, 3, _DIM), np.float32), np.zeros((1, 3, _SHARE_DIM), np.float32),
        np.ones((1, 3, 3), np.float32)))
    runner.warmup()
    assert runner._held_transition is None


def test_current_timing_has_no_off_policy_render_path():
    """Rendering is not ported: current timing with use_render is refused before anything is built."""
    from harl.runners.off_policy_base_runner import OffPolicyBaseRunner

    try:
        OffPolicyBaseRunner({'env': 'sustaindc', 'algo': 'hasac', 'exp_name': 'render'},
                            {'render': {'use_render': True}}, _env_args('current'))
    except NotImplementedError as exc:
        assert 'render' in str(exc), str(exc)
    else:
        raise AssertionError('expected NotImplementedError for current-timing render')


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
