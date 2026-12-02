"""Workload observation switch ``workload.observe_peak_context``.

When on, the workload agent's observation gains three values after its 40:

- the month fraction of the decision interval;
- the main battery's state of charge;
- the causal headroom ``θ − (P̂_noop − PV)``, as a fraction of the facility
  rating.

θ, P̂_noop and PV are the import cap, the planned noop facility power and this
interval's PV that the peak_limit actuator and the step-1 rule use for the same
interval. These tests pin:

- the configuration contract; the switch is off by default;
- that off is bit-identical to today's 40 values, and on only appends;
- that each value equals its source at the actuator;
- that inputs after the decision interval cannot move the headroom.
"""
import contextlib
import copy
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from tests._harness import run_module_tests
from tests.test_base_agent_fallback import _SCENARIO
from sustaindc_env import EnvConfig, SustainDC

_SEED = 102
_FEBRUARY_FIRST_DAY = 31        # zero-based day-of-year index of February 1
_DAYS = 3
_STEPS = 96
_IDLE = 2
_NOOP = 1
_BASE_LEN = 40
_UNSET = object()


def _config(observe=True, **overrides):
    config = copy.deepcopy(_SCENARIO)
    config['agents'] = ['agent_ls', 'agent_bat']
    config['battery']['discharge_peak_floor_kw'] = None
    config['workload'] = {'mode': 'peak_limit', 'rule': 'agent', 'peak_floor_kw': 5500.0}
    if observe is not _UNSET:
        config['workload']['observe_peak_context'] = observe
    config['reward'] = {'mode': 'workload_lockstep'}
    config['episode_start_policy'] = 'valid_midnight'
    config['days_per_episode'] = _DAYS
    config.update(overrides)
    return config


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _make(config):
    with contextlib.redirect_stdout(io.StringIO()):
        env = SustainDC(EnvConfig(config))
        obs = env.reset(seed=_SEED, options={'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0})
    return env, obs


def _workload(step):
    # Defer from 16:00 to 20:00, drain from 20:00 to midnight, otherwise noop.
    if 64 <= step < 80:
        return 0
    return 2 if 80 <= step < 96 else _NOOP


def _battery(step):
    return 1 if step < 16 else (0 if 40 <= step < 56 else _IDLE)


def _advance(env, step):
    ls_action = _workload(step)
    with contextlib.redirect_stdout(io.StringIO()):
        env.begin_step({'agent_ls': ls_action})
        return env.step({'agent_ls': ls_action, 'agent_bat': _battery(step)})


def _trajectory(config, steps=_STEPS):
    env, obs = _make(config)
    observations, rewards, bat_obs = [obs['agent_ls'].copy()], [], [obs['agent_bat'].copy()]
    for step in range(steps):
        obs, rew, _, _, _ = _advance(env, step)
        observations.append(obs['agent_ls'].copy())
        bat_obs.append(obs['agent_bat'].copy())
        rewards.append(rew)
    return env, observations, rewards, bat_obs


# --- Configuration -----------------------------------------------------------

def test_switch_defaults_off_and_is_validated():
    assert EnvConfig(_config(observe=_UNSET))['workload']['observe_peak_context'] is False
    for value in (1, 'true', None):
        _expect(ValueError, 'workload.observe_peak_context must be a boolean', EnvConfig,
                _config(observe=value))
    legacy = _config(reward={'mode': 'legacy'})
    legacy['workload'] = {'mode': 'legacy', 'rule': 'agent', 'peak_floor_kw': None,
                          'observe_peak_context': True}
    _expect(ValueError, "workload.observe_peak_context requires workload.mode 'peak_limit'",
            EnvConfig, legacy)
    _expect(ValueError, 'workload.observe_peak_context requires the cooling hold',
            EnvConfig, _config(agents=['agent_ls', 'agent_dc', 'agent_bat'],
                               reward={'mode': 'legacy'}))
    EnvConfig(_config())


# --- Layout ------------------------------------------------------------------

def test_off_is_unchanged_and_on_only_appends_three_values():
    off_env, off, off_rewards, off_bat = _trajectory(_config(observe=False))
    _, unset, unset_rewards, _ = _trajectory(_config(observe=_UNSET))
    on_env, on, on_rewards, on_bat = _trajectory(_config(observe=True))

    assert off_env.observation_space[0].shape == (_BASE_LEN,)
    space = on_env.observation_space[0]
    assert space.shape == (_BASE_LEN + 3,) and space.dtype == np.float32, space
    assert np.all(space.low == -2.0) and np.all(space.high == 2.0), space
    for a, b, c in zip(off, unset, on):
        assert a.shape == (_BASE_LEN,) and a.dtype == np.float32
        assert a.tobytes() == b.tobytes()
        assert c.shape == (_BASE_LEN + 3,) and c.dtype == np.float32
        assert c[:_BASE_LEN].tobytes() == a.tobytes()
    # Observation only: the physics, the battery's view and rewards do not change.
    assert off_rewards == unset_rewards == on_rewards
    assert all(a.tobytes() == b.tobytes() for a, b in zip(off_bat, on_bat))


# --- Contents ----------------------------------------------------------------

def test_values_are_month_fraction_soc_and_the_actuators_own_headroom():
    env, obs = _make(_config())
    ls_env = env.ls_env
    capacity_kw = env.datacenter_capacity_mw * 1000.0
    seen = []
    real_step = ls_env.step

    def spy(action, workload_rest_day=0, peak_context=None):
        # The rule's own noop plan, from the ledger before this interval runs.
        (non_shiftable, _, _, blocked, _, _, _, served_due, run, _) = \
            ls_env._peak_limit_plan(peak_context)
        planned_kw = peak_context['power_kw'](ls_env._utilization(non_shiftable, run, served_due))
        headroom_kw = peak_context['theta_kw'] - (planned_kw - peak_context['pv_kw'])
        seen.append((headroom_kw, blocked, ls_env.peak_cap_action(peak_context)))
        return real_step(action, workload_rest_day, peak_context=peak_context)

    ls_env.step = spy
    decision = obs['agent_ls'].copy()
    bat_decision = obs['agent_bat'].copy()
    fraction, soc = env._decision_month_fraction, env.bat_env.get_battery_soc()
    socs, headrooms = [], []
    for step in range(_STEPS):
        obs, _, _, _, _ = _advance(env, step)
        headroom_kw, blocked, rule_action = seen[step]
        assert decision[40] == np.float32(fraction), step
        assert decision[40] == bat_decision[env.BAT_IDX['month_fraction']], step
        assert decision[41] == np.float32(soc), step
        assert decision[42] == np.float32(headroom_kw / capacity_kw), step
        if not blocked:
            assert (rule_action == 0) == (headroom_kw < 0.0), (step, headroom_kw, rule_action)
        socs.append(soc)
        headrooms.append(headroom_kw)
        decision = obs['agent_ls'].copy()
        bat_decision = obs['agent_bat'].copy()
        fraction, soc = env._decision_month_fraction, env.bat_env.get_battery_soc()
    assert len(seen) == _STEPS
    # Meaningful only if the headroom takes both signs and the SOC moves.
    assert min(headrooms) < 0.0 < max(headrooms), (min(headrooms), max(headrooms))
    assert len(set(socs)) > 2


def test_headroom_ignores_inputs_after_the_decision_interval():
    horizon = 40
    base_env, _ = _make(_config())
    perturbed_env, _ = _make(_config())
    start = perturbed_env.workload_m.time_step
    cut = start + horizon + 1     # first interval after the last decision checked

    def perturb(owner, name, fn):
        values = np.array(getattr(owner, name), dtype=float, copy=True)
        values[cut:] = fn(values[cut:])
        setattr(owner, name, values)

    perturb(perturbed_env.workload_m, 'cpu_smooth', lambda x: 1.0 - x)
    for name in ('temperature_data', 'wet_bulb_data'):
        perturb(perturbed_env.weather_m, name, lambda x: x + 8.0)
    for name in ('norm_temp_data', 'norm_wet_bulb_data'):
        perturb(perturbed_env.weather_m, name, lambda x: x + 0.3)
    perturb(perturbed_env.pv_m, 'ac_kw', lambda x: 3.0 * x + 100.0)
    perturb(perturbed_env.ci_m, 'norm_carbon', lambda x: x + 0.5)
    perturb(perturbed_env.ci_m, 'carbon_smooth', lambda x: x + 100.0)

    base, perturbed = [], []
    for step in range(horizon + 1):
        base.append(_advance(base_env, step)[0]['agent_ls'].copy())
        perturbed.append(_advance(perturbed_env, step)[0]['agent_ls'].copy())
    # Decisions for intervals start+1 .. start+horizon: the headroom is identical.
    for step in range(horizon):
        assert base[step][42].tobytes() == perturbed[step][42].tobytes(), step
    # The perturbation is visible: forecasts at the last checked decision see it,
    # and the headroom moves once the perturbed interval is the decision interval.
    assert base[horizon - 1][:_BASE_LEN].tobytes() != perturbed[horizon - 1][:_BASE_LEN].tobytes()
    assert base[horizon][42] != perturbed[horizon][42]


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
