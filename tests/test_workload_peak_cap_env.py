"""Workload ``peak_limit`` mode and the in-environment peak-cap rule.

``workload.mode: peak_limit`` hands the workload sub-environment a peak context
each interval: a side-effect-free facility-power function (the cooling model's
dry run at the interval's own cooling action), this interval's PV output, the
import cap and the deferral block. ``workload.rule: peak_cap`` replaces the
workload agent with the no-training rule. These tests pin the configuration
contract, what the workload step receives, that the dry run agrees with the
metered power, that begin_step and step still run the workload once per
interval, and that the switch is off by default and bit-identical to the legacy
path when the workload action is the noop.
"""
import contextlib
import copy
import functools
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from tests._harness import run_module_tests
from tests.test_base_agent_fallback import _SCENARIO
from sustaindc_env import EnvConfig, SustainDC

_SEED = 102
_INIT_DAY = 14
_DAYS = 2
_STEPS = _DAYS * 96
_PEAK_CAP = {'mode': 'peak_limit', 'rule': 'peak_cap'}
_REWARD = {'mode': 'battery_tariff_delta', 'scale': 0.01, 'degradation_cost_weight': 1.0}


def quiet(test):
    """Silence the base-agent warnings the environment prints."""
    @functools.wraps(test)
    def wrapper():
        with contextlib.redirect_stdout(io.StringIO()):
            return test()
    return wrapper


def _config(agents=('agent_bat',), workload=None, timing='current', **overrides):
    config = copy.deepcopy(_SCENARIO)
    config['agents'] = list(agents)
    config['days_per_episode'] = _DAYS
    config['episode_start_policy'] = 'valid_midnight'
    config['battery']['observation_timing'] = timing
    if workload is not None:
        config['workload'] = copy.deepcopy(workload)
    config.update(overrides)
    return config


def _env(**kwargs):
    env = SustainDC(EnvConfig(_config(**kwargs)))
    env.reset(seed=_SEED, options={'init_day': _INIT_DAY, 'init_hour': 0})
    return env


def _advance(env, ls_dc_actions, bat_action, timing='current'):
    actions = dict(ls_dc_actions, agent_bat=bat_action)
    if timing == 'current':
        env.begin_step(ls_dc_actions)
    return env.step(actions)


class _Spy:
    """Record every workload step and rule call, and every dry-run power query."""

    def __init__(self, env):
        self.records = []
        self.step_calls = 0
        self._by_id = {}
        real_step = env.ls_env.step
        real_rule = env.ls_env.peak_cap_action

        def step(action, workload_rest_day=0, peak_context=None):
            self.step_calls += 1
            if peak_context is not None:
                self._record_for(peak_context)['step_action'] = action
            return real_step(action, workload_rest_day, peak_context=peak_context)

        def rule(peak_context):
            record = self._record_for(peak_context)
            record['rule_action'] = real_rule(peak_context)
            return record['rule_action']

        env.ls_env.step = step
        env.ls_env.peak_cap_action = rule

    def _record_for(self, ctx):
        record = self._by_id.get(id(ctx))
        if record is None:
            record = {'ctx': ctx, 'theta_kw': ctx['theta_kw'], 'pv_kw': ctx['pv_kw'],
                      'blocked': ctx['defer_blocked'], 'power_calls': [],
                      'rule_action': None, 'step_action': None}
            real_power = ctx['power_kw']

            def logged(utilization):
                power = real_power(utilization)
                record['power_calls'].append((utilization, power))
                return power

            ctx['power_kw'] = logged
            self._by_id[id(ctx)] = record
            self.records.append(record)
        return record


def _same(a, b):
    if isinstance(a, dict):
        return (isinstance(b, dict) and all(
            key in b and _same(a[key], b[key]) for key in a))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _rejects(raw_config, fragment):
    try:
        EnvConfig(raw_config)
    except ValueError as error:
        assert fragment in str(error), (fragment, str(error))
    else:
        raise AssertionError(f'{raw_config} must be rejected ({fragment})')


# ---------------------------------------------------------------------------
# Configuration contract
# ---------------------------------------------------------------------------

def test_workload_block_defaults_to_the_legacy_path():
    assert EnvConfig({})['workload'] == {
        'source': 'utilization', 'mode': 'legacy', 'rule': 'agent', 'peak_floor_kw': None,
        'observe_peak_context': False, 'peak_context_with_learned_cooling': False}


def test_workload_block_merges_onto_its_defaults_without_touching_them():
    block = EnvConfig({'workload': {'mode': 'peak_limit'}})['workload']
    assert block == {'source': 'utilization', 'mode': 'peak_limit', 'rule': 'agent', 'peak_floor_kw': None,
                     'observe_peak_context': False,
                     'peak_context_with_learned_cooling': False}
    assert EnvConfig({})['workload']['mode'] == 'legacy'


def test_invalid_workload_settings_are_rejected():
    _rejects({'workload': 'peak_limit'}, 'workload must be a mapping')
    _rejects({'workload': {'bogus': 1}}, 'workload.bogus is unknown')
    _rejects({'workload': {'mode': 'bogus'}}, 'workload.mode')
    _rejects({'workload': {'mode': 1}}, 'workload.mode')
    _rejects({'workload': {'rule': 'bogus'}}, 'workload.rule')
    _rejects({'workload': {'rule': 1}}, 'workload.rule')
    _rejects({'workload': {'rule': 'peak_cap'}, 'agents': ['agent_bat']},
             "rule 'peak_cap' requires workload.mode")
    _rejects({'workload': dict(_PEAK_CAP)}, 'agent_ls')
    _rejects({'workload': {'peak_floor_kw': 6000.0}}, 'peak_floor_kw requires workload.mode')
    for bad in (True, '6000', -1.0, float('nan'), float('inf'), [6000.0]):
        _rejects({'workload': {'mode': 'peak_limit', 'peak_floor_kw': bad}},
                 'workload.peak_floor_kw must be')


def test_valid_workload_settings_are_accepted():
    for floor in (None, 0, 5000, 6310.0, np.float64(7000.0)):
        EnvConfig({'workload': {'mode': 'peak_limit', 'peak_floor_kw': floor}})
    EnvConfig({'workload': dict(_PEAK_CAP), 'agents': ['agent_bat']})
    EnvConfig({'workload': dict(_PEAK_CAP), 'agents': ['agent_dc', 'agent_bat']})


# ---------------------------------------------------------------------------
# What the workload step receives
# ---------------------------------------------------------------------------

@quiet
def test_legacy_mode_calls_the_workload_step_without_a_peak_context():
    env = _env()
    spy = _Spy(env)
    _advance(env, {}, 2)
    assert spy.step_calls == 1 and spy.records == []
    assert not [key for key in env.ls_info if key.startswith('ls_peak_limit_')]


@quiet
def test_peak_limit_mode_logs_what_the_actuator_did():
    env = _env(workload=_PEAK_CAP)
    _advance(env, {}, 2)
    keys = {key for key in env.ls_info if key.startswith('ls_peak_limit_')}
    assert keys == {
        'ls_peak_limit_requested_action', 'ls_peak_limit_delivered_action',
        'ls_peak_limit_deferred', 'ls_peak_limit_drained', 'ls_peak_limit_swapped',
        'ls_peak_limit_guard_served', 'ls_peak_limit_guard_forced',
        'ls_peak_limit_blocked'}, sorted(keys)


@quiet
def test_peak_limit_hands_the_workload_step_the_cap_pv_and_block():
    env = _env(workload=dict(_PEAK_CAP, peak_floor_kw=7000.0))
    spy = _Spy(env)
    running_peak = env.price_m.state.running_peak_kw
    pv_kwh = env.pv_m.get_current_ac_kwh()
    _advance(env, {}, 2)
    first = spy.records[0]
    assert first['theta_kw'] == max(running_peak, 7000.0)
    assert first['pv_kw'] == pv_kwh / 0.25
    assert first['blocked'] is False

    env.price_m.state.running_peak_kw = 9000.0
    pv_kwh = env.pv_m.get_current_ac_kwh()
    _advance(env, {}, 2)
    second = spy.records[1]
    assert second['theta_kw'] == 9000.0
    assert second['pv_kw'] == pv_kwh / 0.25


@quiet
def test_without_a_floor_the_cap_is_the_running_peak_alone():
    env = _env(workload=_PEAK_CAP)
    spy = _Spy(env)
    env.price_m.state.running_peak_kw = 1234.5
    _advance(env, {}, 2)
    assert spy.records[0]['theta_kw'] == 1234.5


@quiet
def test_deferral_is_blocked_only_in_the_last_ninety_seven_intervals():
    env = _env(workload=_PEAK_CAP)
    spy = _Spy(env)
    steps, truncated = 0, False
    while not truncated:
        assert steps <= _STEPS, 'episode failed to truncate'
        _, _, _, truncations, _ = _advance(env, {}, 2)
        truncated = truncations['__all__']
        steps += 1
    assert steps == _STEPS
    assert [record['blocked'] for record in spy.records] == [
        index >= _STEPS - 97 for index in range(_STEPS)]


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

@quiet
def test_the_rule_defers_when_the_planned_load_is_over_the_cap():
    env = _env(workload=_PEAK_CAP)
    spy = _Spy(env)
    env.price_m.state.running_peak_kw = 0.0
    _advance(env, {}, 2)
    assert spy.records[0]['rule_action'] == 0
    assert env.ls_info['ls_peak_limit_requested_action'] == 0
    assert env.ls_info['ls_peak_limit_deferred'] >= 1
    assert env.ls_info['ls_peak_limit_delivered_action'] == 0


@quiet
def test_the_rule_runs_as_scheduled_within_the_cap_with_an_empty_queue():
    env = _env(workload=_PEAK_CAP)
    spy = _Spy(env)
    env.price_m.state.running_peak_kw = 1e9
    _advance(env, {}, 2)
    assert spy.records[0]['rule_action'] == 1
    assert env.ls_info['ls_peak_limit_delivered_action'] == 1


@quiet
def test_the_rule_serves_the_queue_within_the_cap():
    env = _env(workload=_PEAK_CAP)
    spy = _Spy(env)
    day, hour = env.ls_env.current_day, env.ls_env.current_hour
    env.ls_env.tasks_queue.extend([{'day': day, 'hour': hour, 'utilization': 1}] * 4)
    env.price_m.state.running_peak_kw = 1e9
    _advance(env, {}, 2)
    assert spy.records[0]['rule_action'] == 2
    assert env.ls_info['ls_peak_limit_drained'] >= 1
    assert env.ls_info['ls_peak_limit_delivered_action'] == 2


@quiet
def test_the_agent_rule_passes_the_agents_action_through():
    env = _env(agents=('agent_ls', 'agent_bat'), workload={'mode': 'peak_limit'},
               reward={'mode': 'legacy'})
    day, hour = env.ls_env.current_day, env.ls_env.current_hour
    env.ls_env.tasks_queue.extend([{'day': day, 'hour': hour, 'utilization': 1}] * 3)
    env.price_m.state.running_peak_kw = 1e9
    env.begin_step({'agent_ls': 2})
    env.step({'agent_ls': 2, 'agent_bat': 2})
    assert env.ls_info['ls_peak_limit_requested_action'] == 2
    assert env.ls_info['ls_peak_limit_drained'] >= 1


# ---------------------------------------------------------------------------
# The dry run against the metered power
# ---------------------------------------------------------------------------

@quiet
def test_the_dry_run_power_equals_the_metered_power_for_the_delivered_load():
    cooling_actions = (2, 2, 2, 2, 0, 1, 2, 0)
    for agents, with_cooling in ((('agent_bat',), False), (('agent_dc', 'agent_bat'), True)):
        env = _env(agents=agents, workload=_PEAK_CAP, reward={'mode': 'legacy'})
        spy = _Spy(env)
        delivered_actions = set()
        for index in range(24):
            # Alternate a zero cap (defer) and an unbounded cap (serve) so both
            # branches of the actuator run against a growing queue.
            env.price_m.state.running_peak_kw = 0.0 if index % 3 == 0 else 1e9
            ls_dc = {'agent_dc': cooling_actions[index % len(cooling_actions)]} \
                if with_cooling else {}
            _advance(env, ls_dc, 2)
            record = spy.records[-1]
            assert len(record['power_calls']) <= 91, len(record['power_calls'])
            delivered = env.ls_info['ls_shifted_workload']
            matches = [power for util, power in record['power_calls'] if util == delivered]
            assert matches, (agents, index, delivered)
            assert matches[-1] == env.dc_info['dc_total_power_kW'], (agents, index)
            delivered_actions.add(env.ls_info['ls_peak_limit_delivered_action'])
        assert {0, 2} <= delivered_actions, (agents, delivered_actions)


@quiet
def test_the_base_cooling_action_is_resolved_once_per_interval():
    for workload in (None, _PEAK_CAP):
        env = _env(workload=workload)
        agent = env.base_agents['agent_dc']
        calls = []
        real_act = agent.act

        def counting(*args, _real=real_act, **kwargs):
            calls.append(1)
            return _real(*args, **kwargs)

        agent.act = counting
        for _ in range(3):
            _advance(env, {}, 2)
        assert len(calls) == 3, (workload, len(calls))


# ---------------------------------------------------------------------------
# begin_step compatibility and timing
# ---------------------------------------------------------------------------

@quiet
def test_current_timing_runs_one_workload_step_per_interval():
    env = _env(workload=_PEAK_CAP)
    spy = _Spy(env)
    env.begin_step({})
    assert spy.step_calls == 1
    env.step({'agent_bat': 2})
    assert spy.step_calls == 1
    _advance(env, {}, 2)
    assert spy.step_calls == 2


@quiet
def test_previous_and_current_timing_make_the_same_workload_decisions():
    workload = dict(_PEAK_CAP, peak_floor_kw=0.0)
    rows = {}
    for timing in ('previous', 'current'):
        env = _env(workload=workload, timing=timing)
        rows[timing] = []
        for index in range(48):
            if index % 3 == 0:
                # A zero cap forces the defer branch so both timings are
                # compared on deferrals as well as on pass-through intervals.
                env.price_m.state.running_peak_kw = 0.0
            _advance(env, {}, 2, timing=timing)
            info = env.ls_info
            rows[timing].append((
                info['ls_peak_limit_requested_action'], info['ls_peak_limit_delivered_action'],
                info['ls_peak_limit_deferred'], info['ls_peak_limit_drained'],
                info['ls_shifted_workload'], env.dc_info['dc_total_power_kW']))
    assert rows['previous'] == rows['current']
    assert any(row[2] > 0 for row in rows['current']), 'the rule never deferred'


# ---------------------------------------------------------------------------
# Off by default, and neutral when the workload action is the noop
# ---------------------------------------------------------------------------

@quiet
def test_peak_limit_with_the_noop_workload_is_bit_identical_to_legacy():
    legacy = _env(reward=_REWARD)
    switched = _env(reward=_REWARD, workload={
        'mode': 'peak_limit', 'rule': 'agent', 'peak_floor_kw': 1e9})
    battery_cycle = (0, 1, 2, 2, 1, 0, 2)
    steps, truncated = 0, False
    while not truncated:
        assert steps <= _STEPS, 'episode failed to truncate'
        action = battery_cycle[steps % len(battery_cycle)]
        legacy_out = _advance(legacy, {}, action)
        switched_out = _advance(switched, {}, action)
        for name, a, b in zip(('obs', 'rew', 'terminated', 'truncated', 'info'),
                              legacy_out, switched_out):
            assert _same(a, b), (steps, name)
        assert _same(legacy.ls_info, switched.ls_info), steps
        assert _same(legacy.dc_info, switched.dc_info), steps
        assert _same(legacy.bat_info, switched.bat_info), steps
        assert switched.ls_info['ls_peak_limit_delivered_action'] == 1, steps
        truncated = legacy_out[3]['__all__']
        steps += 1
    assert steps == _STEPS


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
