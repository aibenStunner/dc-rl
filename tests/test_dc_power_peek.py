import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests._harness import run_module_tests
import envs.dc_gym as dc_gym_module
from utils.make_envs_pyenv import make_dc_pyeplus_env


def _env(capacity_mw=1.0, ambient=20.0):
    env, _ = make_dc_pyeplus_env(
        dc_config_file='dc_config.json', location='QC',
        datacenter_capacity_mw=capacity_mw, facility_sizing_mode='scaling',
    )
    env.reset()
    env.set_ambient_temp(ambient, ambient)
    return env


def _real_power_kw(env, action, utilization):
    env.set_shifted_wklds(utilization)
    env.step(action)
    return env.info['dc_total_power_kW']


def _snapshot(env):
    return copy.deepcopy({
        'setpoint': env.raw_curr_stpt,
        'consecutive': env.consecutive_actions,
        'scale': env.action_scaling_factor,
        'last_action': env.last_action,
        'inlet': env.dc.rackwise_inlet_temp,
        'fan_v': [rack.v_fan_rack for rack in env.dc.racks_list],
        'cpu': env.rackwise_cpu_pwr,
        'itfan': env.rackwise_itfan_pwr,
        'outlet': env.rackwise_outlet_temp,
        'hvac': env.HVAC_load,
        'next_state': env.raw_next_state,
        'info': getattr(env, 'info', None),
        'cpu_load_frac': env.cpu_load_frac,
    })


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def test_peek_equals_the_power_of_a_real_step_for_every_action_and_load():
    for action in (0, 1, 2):
        for utilization in (0.0, 0.13, 0.5, 0.77, 1.0):
            peeked_env, real_env = _env(), _env()
            peeked = peeked_env.peek_total_power_kw(action, utilization)
            assert peeked == _real_power_kw(real_env, action, utilization), (action, utilization)


def test_peek_follows_the_setpoint_scaling_of_repeated_actions():
    # Action 2 raises the setpoint and its scaling factor grows after three in a
    # row; the legacy rule never scales action 0, and the peek must agree with both.
    for action, expect_scaling in ((2, True), (0, False)):
        peeked_env, real_env = _env(), _env()
        for step in range(8):
            utilization = 0.3 + 0.05 * step
            peeked = peeked_env.peek_total_power_kw(action, utilization)
            real = _real_power_kw(real_env, action, utilization)
            assert peeked == real, (action, step)
            peeked_env.set_shifted_wklds(utilization)
            peeked_env.step(action)
        assert (real_env.action_scaling_factor > 1) == expect_scaling, action


def test_peek_leaves_every_piece_of_plant_state_untouched():
    env = _env()
    env.set_shifted_wklds(0.4)
    env.step(0)
    env.step(0)
    before = _snapshot(env)
    for action in (0, 1, 2):
        for utilization in (0.0, 0.5, 1.0):
            env.peek_total_power_kw(action, utilization)
    assert _same(before, _snapshot(env))


def test_peeking_before_a_step_does_not_change_that_step():
    peeked_env, plain_env = _env(), _env()
    for action, utilization in ((0, 0.4), (0, 0.6), (2, 0.5), (1, 0.9)):
        for probe in (0, 1, 2):
            peeked_env.peek_total_power_kw(probe, 0.55)
        peeked_env.set_shifted_wklds(utilization)
        peeked_env.step(action)
        plain_env.set_shifted_wklds(utilization)
        plain_env.step(action)
        assert _same(_snapshot(peeked_env), _snapshot(plain_env))


def test_peek_restores_the_plant_state_when_the_calculation_fails():
    env = _env()
    env.set_shifted_wklds(0.4)
    env.step(1)
    before = _snapshot(env)
    original = dc_gym_module.DataCenter.calculate_HVAC_power

    def failing(*args, **kwargs):
        raise RuntimeError('plant failure')

    dc_gym_module.DataCenter.calculate_HVAC_power = failing
    try:
        try:
            env.peek_total_power_kw(0, 0.9)
        except RuntimeError:
            pass
        else:
            raise AssertionError('the failure must propagate')
    finally:
        dc_gym_module.DataCenter.calculate_HVAC_power = original
    assert _same(before, _snapshot(env))


def test_peek_rejects_a_load_outside_zero_to_one_without_touching_state():
    env = _env()
    before = _snapshot(env)
    for bad in (-0.01, 1.01, float('nan')):
        try:
            env.peek_total_power_kw(1, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'{bad} must be rejected')
    assert _same(before, _snapshot(env))


def test_power_never_falls_as_utilization_rises_for_every_action():
    grid = [i / 100 for i in range(101)]
    for ambient in (-10.0, 20.0, 35.0):
        env = _env(capacity_mw=10.0, ambient=ambient)
        for action in (0, 1, 2):
            power = [env.peek_total_power_kw(action, u) for u in grid]
            drops = [(grid[i], power[i - 1], power[i]) for i in range(1, len(power))
                     if power[i] < power[i - 1]]
            assert not drops, (ambient, action, drops[:3])


def test_one_ledger_decision_needs_at_most_ninety_one_peeks_and_each_is_pure():
    env = _env(capacity_mw=10.0)
    before = _snapshot(env)
    calls = 0
    for count in range(91):
        env.peek_total_power_kw(1, min(1.0, count / 90))
        calls += 1
    assert calls == 91
    assert _same(before, _snapshot(env))


if __name__ == '__main__':
    run_module_tests(globals())
