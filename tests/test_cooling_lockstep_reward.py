"""Cooling reward mode ``cooling_lockstep``.

One environment's half of the lockstep cooling reward. A training wrapper runs
two environments in step: M, where the cooling agent acts, and a reference R,
where cooling holds the setpoint. In both, the workload is the in-environment
peak-cap rule and the battery is the same frozen actor. Each environment
reports the same month-cost increment as ``workload_lockstep``

    J_t = c̃_t + w_t + ρ_t,   c̃_t = c_t + Π_t − Π_{t−1}

plus its overdue task count o_t, its setpoint clamp flag k_t and its cooling
capacity flag q_t. The cooling reward is

    −κ·J_t − λ_o·o_t − λ_k·k_t − λ_q·q_t

and the wrapper pays M's reward minus R's.

These tests pin:

- the configuration contract;
- the reward arithmetic, which reuses ``workload_lockstep`` for J and o;
- that the reward matches its components in the environment, including the
  pending-charge chain and the month-end refill;
- that two identical hold runs give bit-identical rewards;
- that other reward modes report none of the new keys.
"""
import contextlib
import copy
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests._harness import run_module_tests
from tests.test_base_agent_fallback import _SCENARIO
from sustaindc_env import EnvConfig, SustainDC
from utils import reward_creator

_SEED = 102
_FEBRUARY_FIRST_DAY = 31        # zero-based day-of-year index of February 1
_SCALE = 0.01
_OVERDUE_WEIGHT = 10000.0
_CLAMP_WEIGHT = 10.0
_CAPACITY_WEIGHT = 1000.0
_REWARD = {'mode': 'cooling_lockstep', 'scale': _SCALE, 'overdue_weight': _OVERDUE_WEIGHT,
           'clamp_weight': _CLAMP_WEIGHT, 'capacity_weight': _CAPACITY_WEIGHT}
_WORKLOAD = {'mode': 'peak_limit', 'rule': 'peak_cap', 'peak_floor_kw': 5500.0}
_DOWN = 0
_HOLD = 1
_IDLE = 2
_NEW_KEYS = ('lockstep_clamp_steps', 'lockstep_capacity_steps',
             'lockstep_clamp_penalty_component', 'lockstep_capacity_penalty_component')


def _config(**overrides):
    config = copy.deepcopy(_SCENARIO)
    config['agents'] = ['agent_dc', 'agent_bat']
    config['battery']['discharge_peak_floor_kw'] = None
    config['workload'] = dict(_WORKLOAD)
    config['reward'] = dict(_REWARD)
    config['episode_start_policy'] = 'valid_midnight'
    config['days_per_episode'] = 1
    config.update(overrides)
    return config


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _run(config, dc_policy, bat_policy):
    """Step one episode with stdout silenced; return per-step rewards and infos."""
    with contextlib.redirect_stdout(io.StringIO()):
        env = SustainDC(EnvConfig(config))
        env.reset(seed=_SEED, options={'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0})
        steps, truncated = [], {'__all__': False}
        while not truncated['__all__']:
            assert len(steps) < 3 * 96, 'episode failed to truncate'
            dc_action = dc_policy(len(steps))
            env.begin_step({'agent_dc': dc_action})
            _, rew, term, truncated, info = env.step(
                {'agent_dc': dc_action, 'agent_bat': bat_policy(len(steps))})
            assert not any(term.values()), term
            steps.append((rew, info['__common__']))
    return steps


def _scripted_battery(step):
    # Discharge for 4 h, then idle: wear during the day and a refill at the end.
    return 1 if step < 16 else _IDLE


def _scripted_cooling(step):
    # Lower the setpoint from 18 °C for 8 steps: 17, 16, 15, then five
    # requests below 15 °C that clamp. Hold afterwards.
    return _DOWN if step < 8 else _HOLD


# --- Configuration -----------------------------------------------------------

def test_reward_defaults_merge_and_reject_unknown_keys():
    config = EnvConfig(_config(reward={'mode': 'cooling_lockstep'}))
    assert config['reward'] == _REWARD, config['reward']
    partial = EnvConfig(_config(reward={'mode': 'cooling_lockstep', 'clamp_weight': 20.0}))
    assert partial['reward'] == dict(_REWARD, clamp_weight=20.0), partial['reward']
    _expect(ValueError, 'reward.degradation_cost_weight is unknown', EnvConfig,
            _config(reward={'mode': 'cooling_lockstep', 'degradation_cost_weight': 1.0}))


def test_validator_pins_agents_workload_timing_and_starts():
    _expect(ValueError, "cooling_lockstep requires agents == ['agent_dc', 'agent_bat']",
            EnvConfig, _config(agents=['agent_bat']))
    # Earlier checks reject the other wrong agent lists first.
    for agents in (['agent_dc'], ['agent_bat', 'agent_dc']):
        _expect(ValueError, "battery.observation_timing 'current' requires agent_bat as the last",
                EnvConfig, _config(agents=agents))
    _expect(ValueError, "workload.rule 'peak_cap' replaces the workload agent", EnvConfig,
            _config(agents=['agent_ls', 'agent_dc', 'agent_bat']))
    _expect(ValueError, 'cooling_lockstep requires valid_midnight or calendar_month',
            EnvConfig, _config(episode_start_policy='legacy_random'))
    _expect(ValueError, "cooling_lockstep requires workload.mode 'peak_limit'", EnvConfig,
            _config(workload={'mode': 'legacy', 'rule': 'agent', 'peak_floor_kw': None}))
    _expect(ValueError, "cooling_lockstep requires workload.rule 'peak_cap'", EnvConfig,
            _config(workload={'mode': 'peak_limit', 'rule': 'agent', 'peak_floor_kw': 5500.0}))
    timing = _config()
    timing['battery']['observation_timing'] = 'previous'
    _expect(ValueError, "cooling_lockstep requires battery.observation_timing 'current'",
            EnvConfig, timing)
    _expect(ValueError, 'reward.scale must be positive', EnvConfig,
            _config(reward=dict(_REWARD, scale=0.0)))
    for key in ('scale', 'overdue_weight', 'clamp_weight', 'capacity_weight'):
        for value in (-1.0, math.nan, math.inf, True):
            _expect(ValueError, f'reward.{key} must be finite and non-negative', EnvConfig,
                    _config(reward=dict(_REWARD, **{key: value})))
    EnvConfig(_config())


# --- Reward arithmetic -------------------------------------------------------

_PARAMS = {
    'total_price_cost_this_step_c': 100.0,
    'pending_additional_c': 30.0,
    'previous_pending_additional_c': 10.0,
    'bat_degradation_cost_c': 5.0,
    'bat_terminal_soc_restore_grid_kwh': 2.0,
    'bat_terminal_soc_reference_price_c_per_kwh': 4.0,
    'ls_overdue_penalty': 3,
    'dc_constraint_violation': 1.0,
    'dc_cooling_capacity_exceeded': 1.0,
}


def test_reward_adds_clamp_and_capacity_penalties_to_the_workload_terms():
    rewards, components = reward_creator.cooling_lockstep(_PARAMS, _REWARD)
    workload_rewards, workload_components = reward_creator.workload_lockstep(
        _PARAMS, {'scale': _SCALE, 'overdue_weight': _OVERDUE_WEIGHT})
    for key, value in workload_components.items():
        assert components[key] == value, key
    assert components['lockstep_clamp_steps'] == 1.0, components
    assert components['lockstep_capacity_steps'] == 1.0, components
    assert components['lockstep_clamp_penalty_component'] == 10.0, components
    assert components['lockstep_capacity_penalty_component'] == 1000.0, components
    assert set(components) == set(workload_components) | set(_NEW_KEYS), sorted(components)
    # −0.01·133 − 10000·3 − 10·1 − 1000·1
    expected = workload_rewards['agent_ls'] - 10.0 - 1000.0
    assert rewards['agent_dc'] == expected, rewards
    assert math.isclose(rewards['agent_dc'], -1.33 - 30000.0 - 10.0 - 1000.0,
                        rel_tol=0.0, abs_tol=1e-9), rewards
    assert rewards['agent_ls'] == 0.0 and rewards['agent_bat'] == 0.0, rewards


def test_clamp_and_capacity_weights_are_kept_apart():
    params = dict(_PARAMS, dc_cooling_capacity_exceeded=0.0)
    rewards, _ = reward_creator.cooling_lockstep(params, dict(_REWARD, clamp_weight=7.0))
    base, _ = reward_creator.workload_lockstep(
        params, {'scale': _SCALE, 'overdue_weight': _OVERDUE_WEIGHT})
    assert rewards['agent_dc'] == base['agent_ls'] - 7.0, rewards
    params = dict(_PARAMS, dc_constraint_violation=0.0)
    rewards, _ = reward_creator.cooling_lockstep(params, dict(_REWARD, capacity_weight=70.0))
    assert rewards['agent_dc'] == base['agent_ls'] - 70.0, rewards


def test_reward_rejects_invalid_inputs():
    for key in _PARAMS:
        for value in (-1.0, math.nan, math.inf, True):
            _expect(ValueError, f'{key} must be finite and non-negative',
                    reward_creator.cooling_lockstep, dict(_PARAMS, **{key: value}), _REWARD)
    _expect(ValueError, 'reward.scale must be positive', reward_creator.cooling_lockstep,
            _PARAMS, dict(_REWARD, scale=0.0))
    for key in ('overdue_weight', 'clamp_weight', 'capacity_weight'):
        _expect(ValueError, f'reward.{key} must be finite and non-negative',
                reward_creator.cooling_lockstep, _PARAMS, dict(_REWARD, **{key: -1.0}))


# --- In the environment ------------------------------------------------------

def test_reward_matches_its_components_in_the_environment():
    steps = _run(_config(), _scripted_cooling, _scripted_battery)
    assert len(steps) == 96, len(steps)
    previous = 0.0
    for index, (rew, info) in enumerate(steps):
        assert set(rew) == {'agent_dc', 'agent_bat'}, rew
        assert info['previous_pending_additional_c'] == previous, index
        shaped = (info['total_price_cost_this_step_c'] + info['pending_additional_c']
                  - info['previous_pending_additional_c'])
        assert info['lockstep_shaped_bill_c'] == shaped, index
        refill = (info['bat_terminal_soc_restore_grid_kwh']
                  * info['bat_terminal_soc_reference_price_c_per_kwh'])
        cost = shaped + info['bat_degradation_cost_c'] + refill
        assert info['lockstep_cost_c'] == cost, index
        assert info['lockstep_clamp_steps'] == info['dc_constraint_violation'], index
        assert info['lockstep_capacity_steps'] == info['dc_cooling_capacity_exceeded'], index
        expected = (-_SCALE * cost - _OVERDUE_WEIGHT * info['ls_overdue_penalty']
                    - _CLAMP_WEIGHT * info['dc_constraint_violation']
                    - _CAPACITY_WEIGHT * info['dc_cooling_capacity_exceeded'])
        assert rew['agent_dc'] == expected == info['agent_dc_reward'], index
        assert rew['agent_bat'] == 0.0 == info['agent_bat_reward'], index
        previous = info['pending_additional_c']
    # Meaningful only if a clamp occurred, wear accrued and a refill was due.
    assert sum(info['lockstep_clamp_steps'] for _, info in steps) == 5.0
    assert sum(info['bat_degradation_cost_c'] for _, info in steps) > 0.0
    assert steps[-1][1]['lockstep_refill_c'] > 0.0
    assert all(info['lockstep_refill_c'] == 0.0 for _, info in steps[:-1])


def test_reset_records_the_pending_charge_for_cooling_lockstep():
    with contextlib.redirect_stdout(io.StringIO()):
        env = SustainDC(EnvConfig(_config()))
        env.price_m.get_pending_additional_c = lambda: 7.0
        env.reset(seed=_SEED, options={'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0})
    assert env._previous_pending_additional_c == 7.0, env._previous_pending_additional_c


def test_identical_hold_runs_give_bit_identical_rewards():
    def hold(step):
        return _HOLD
    first = _run(_config(), hold, _scripted_battery)
    second = _run(_config(), hold, _scripted_battery)
    assert [rew for rew, _ in first] == [rew for rew, _ in second]
    assert [info['lockstep_cost_c'] for _, info in first] == \
        [info['lockstep_cost_c'] for _, info in second]
    assert all(info['lockstep_clamp_steps'] == 0.0 for _, info in first)


def test_other_reward_modes_report_no_cooling_keys():
    workload = _config(agents=['agent_ls', 'agent_bat'],
                       reward={'mode': 'workload_lockstep'},
                       workload={'mode': 'peak_limit', 'rule': 'agent', 'peak_floor_kw': 5500.0})
    battery = _config(agents=['agent_bat'], reward={'mode': 'battery_tariff_delta'})
    battery.pop('workload')
    for config, actions in ((workload, {'agent_ls': 1}), (battery, {})):
        with contextlib.redirect_stdout(io.StringIO()):
            env = SustainDC(EnvConfig(config))
            env.reset(seed=_SEED, options={'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0})
            for _ in range(4):
                env.begin_step(dict(actions))
                _, _, _, _, info = env.step(dict(actions, agent_bat=_IDLE))
        present = [key for key in _NEW_KEYS if key in info['__common__']]
        assert not present, (config['reward']['mode'], present)


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
