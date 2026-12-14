"""Dispatch of the ``pipeline_lockstep`` block into the existing env builders.

``harl.envs.sustaindc.pipeline_env`` holds the two-simulator environment; this
module pins that every place that builds a SustainDC environment from
``env_args`` builds it for a pipeline block:

- ``sequential_battery_index`` gives the battery's place among the learners, or
  ``None`` when the battery does not learn;
- ``make_train_env`` and ``make_eval_env`` build the pipeline environment, seeded
  as they seed every other one, and refuse a ``lockstep`` block beside it;
- ``make_render_env`` refuses it as it refuses a ``lockstep`` block;
- ``validate_fixed_months`` builds it, hands ``begin_step`` the earlier learners'
  actions only, and scores a zero-learner block.

The last two tests run real simulators. The zero-learner month is the slowest
Mac test in the pipeline plan: 2,976 intervals on two simulators.
"""
import copy
import csv
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from tests._harness import run_module_tests
from tests.test_pipeline_env import _SEED, _args, _expect, _quiet
import harl.envs.sustaindc.fixed_month_validation as fixed_validation
from harl.envs.sustaindc import pipeline_env as pipeline_module
from harl.envs.sustaindc.fixed_month_validation import DEFAULT_CASES, validate_fixed_months
from harl.envs.sustaindc.pipeline_env import make_pipeline_env
from harl.envs.sustaindc.sequential import sequential_battery_index
from harl.utils.envs_tools import make_eval_env, make_render_env, make_train_env

_JANUARY_STEPS = 31 * 96
_CASE = DEFAULT_CASES[:1]               # winter: January, init day 0
_WIDEST = 43                            # the workload agent's native width, the padded width
_AGENTS = ('agent_ls', 'agent_dc', 'agent_bat')


class _FakeEnv:
    """What a vec env reads from an environment, so a recorder can stand in for the wrapper."""

    n_agents = 1
    observation_space = share_observation_space = action_space = [object()]

    def __init__(self):
        self.seeds = []

    def seed(self, seed):
        self.seeds.append(seed)

    def close(self):
        pass


def _refuse_to_build(env_args):
    raise AssertionError('the builder must refuse before it builds an environment')


def _both_blocks_args():
    args = _args(['agent_dc'])
    args['lockstep'] = {'learn_cooling': True}
    return args


def _trace(directory):
    with open(Path(directory) / 'event-1-winter.csv') as handle:
        return list(csv.DictReader(handle))


# --- Sequential battery index -------------------------------------------------

def test_sequential_index_for_pipeline():
    assert sequential_battery_index(_args(['agent_bat'])) == 0
    assert sequential_battery_index(_args(['agent_ls', 'agent_dc', 'agent_bat'])) == 2
    assert sequential_battery_index(_args(['agent_dc'])) is None
    assert sequential_battery_index(_args(['agent_ls', 'agent_bat'])) == 1
    assert sequential_battery_index(_args(['agent_dc', 'agent_bat'])) == 1
    assert sequential_battery_index(_args(['agent_ls', 'agent_dc'])) is None
    assert sequential_battery_index(_args([])) is None


# --- Builders ----------------------------------------------------------------

def test_train_and_eval_builders_dispatch_pipeline():
    calls = []

    def recorder(env_args):
        calls.append(env_args)
        return _FakeEnv()

    train_args, eval_args = _args(['agent_dc']), _args(['agent_dc'])
    with mock.patch.object(pipeline_module, 'make_pipeline_env', recorder):
        with _quiet():
            train = make_train_env('sustaindc', 3, 1, train_args)
            evaluation = make_eval_env('sustaindc', 3, 1, eval_args)
    try:
        assert len(calls) == 2
        assert calls[0] is train_args and calls[1] is eval_args
        assert train_args['pipeline_lockstep']['learners'] == ['agent_dc']
        # The vec envs seed the pipeline environment as they seed any other.
        assert train.envs[0].seeds == [3] and evaluation.envs[0].seeds == [150000]
        assert train.n_agents == 1
    finally:
        for vec in (train, evaluation):
            vec.close()


def test_both_blocks_refused():
    fragment = 'both a lockstep and a pipeline_lockstep block'
    with mock.patch.object(pipeline_module, 'make_pipeline_env', _refuse_to_build), \
            mock.patch.object(fixed_validation, 'make_pipeline_env', _refuse_to_build):
        for factory in (make_train_env, make_eval_env):
            _expect(ValueError, fragment, factory, 'sustaindc', 3, 1, _both_blocks_args())
        # The validator and the runners' battery index refuse before any build.
        _expect(ValueError, 'lockstep block', sequential_battery_index, _both_blocks_args())
        _expect(ValueError, 'lockstep block', validate_fixed_months, env_args=_both_blocks_args(),
                actors=[], recurrent_n=1, rnn_hidden_size=64, seed=_SEED, event=1, cases=_CASE)


def test_render_refuses_pipeline():
    _expect(NotImplementedError, 'pipeline_lockstep', make_render_env, 'sustaindc', 3,
            copy.deepcopy(_args(['agent_dc'])))
    # The pipeline block is refused first, whatever else the arguments hold.
    _expect(NotImplementedError, 'pipeline_lockstep', make_render_env, 'sustaindc', 3,
            _both_blocks_args())


# --- Fixed-month validator ---------------------------------------------------

class _RecordingActor:
    """A deterministic actor that always acts ``action`` and records what it saw."""

    def __init__(self, action):
        self.action = action
        self.shapes = []

    def act(self, observations, state, masks, available_actions, deterministic):
        assert deterministic is True
        self.shapes.append((np.asarray(observations).shape, np.asarray(available_actions).shape))
        return torch.tensor([[self.action]]), torch.from_numpy(state)


def test_fmv_hands_begin_step_the_earlier_learners_only():
    """The validator drives a learning battery: begin_step gets the workload action alone."""
    steps, begun, stepped, seen = 4, [], [], {}
    workload, battery = _RecordingActor(0), _RecordingActor(1)

    def builder(env_args):
        seen['args'] = env_args
        env = make_pipeline_env(env_args)
        begin_step, step = env.begin_step, env.step

        def spy_begin(actions):
            begun.append(np.asarray(actions).tolist())
            return begin_step(actions)

        def spy_step(actions):
            stepped.append(np.asarray(actions).tolist())
            return step(actions)

        env.begin_step, env.step = spy_begin, spy_step
        return env

    args = _args(['agent_ls', 'agent_bat'])
    untouched = copy.deepcopy(args)
    with tempfile.TemporaryDirectory() as directory, \
            mock.patch.object(fixed_validation, 'month_steps', lambda init_day: steps), \
            mock.patch.object(fixed_validation, 'make_pipeline_env', builder):
        with _quiet():
            result = validate_fixed_months(
                env_args=args, actors=[workload, battery], recurrent_n=1, rnn_hidden_size=64,
                seed=_SEED, event=1, output_dir=Path(directory), cases=_CASE)
        rows = _trace(directory)

    # The case builds from its own copy of the arguments, one whole calendar month.
    assert seen['args'] is not args and seen['args']['episode_start_policy'] == 'calendar_month'
    assert args == untouched
    assert begun == [[0]] * steps and stepped == [[0, 1]] * steps, (begun, stepped)
    # Both actors read the padded 43-wide observation and the three-action mask.
    assert workload.shapes == [((1, _WIDEST), (1, 3))] * steps, workload.shapes
    assert battery.shapes == [((1, _WIDEST), (1, 3))] * steps, battery.shapes
    assert result.cases[0]['steps'] == steps and len(rows) == steps
    # A trace row names the three actions M applied, learners' and partners' alike.
    assert [int(row['action/ls']) for row in rows] == [0] * steps
    assert [int(row['action/bat']) for row in rows] == [1] * steps
    assert [int(row['action/dc']) for row in rows][:4] == [0, 0, 0, 1]


def test_fmv_scores_zero_learner_pipeline_month():
    """One real January month with no learners, every partner a rule.

    The slowest Mac test in the pipeline plan: 2,976 intervals on two simulators,
    several minutes. A zero-learner environment pays one slot, M's, and the
    validator reads it as it reads a learner's.
    """
    with tempfile.TemporaryDirectory() as directory:
        with _quiet():
            result = validate_fixed_months(
                env_args=_args([]), actors=[], recurrent_n=1, rnn_hidden_size=64, seed=_SEED,
                event=1, output_dir=Path(directory), cases=_CASE)
        rows = _trace(directory)
    assert len(result.cases) == 1 and result.cases[0]['name'] == 'winter'
    assert result.cases[0]['steps'] == 2976 == _JANUARY_STEPS
    summary = result.cases[0]['summary']
    assert 'episode/tariff/cost/total_c' in summary
    assert summary['episode/tariff/cost/total_c'] > 0.0
    assert result.aggregate['episode/tariff/cost/total_c'] == summary['episode/tariff/cost/total_c']
    # The trace names all three agents' actions even though none of them learns.
    assert len(rows) == 2976
    actions = {name: [int(row[f"action/{name.removeprefix('agent_')}"]) for row in rows]
               for name in _AGENTS}
    # The cooling rule walks 18 -> 15 C one degree an interval, then holds.
    assert actions['agent_dc'][:4] == [0, 0, 0, 1] and set(actions['agent_dc'][3:]) == {1}
    assert all(set(values) <= {0, 1, 2} for values in actions.values())


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
