"""Workload reward mode ``workload_lockstep``.

One environment's half of the lockstep reward. A training wrapper runs two
environments in step: M, where the workload agent acts, and a reference R,
where the workload action is always the noop. Both run the same frozen battery
actor. Each environment reports its own month-cost increment

    J_t = c̃_t + w_t + ρ_t,   c̃_t = c_t + Π_t − Π_{t−1}

c is the step's bill cost and Π the pending winter overrun charge. w is battery
wear, and ρ is the refill cost, which is non-zero only at month end. The
environment also reports o_t, its overdue task count. The workload reward is
``−κ·J_t − λ_o·o_t``, and the wrapper pays M's reward minus R's.

These tests pin:

- the configuration contract;
- the reward arithmetic;
- that c̃ telescopes to the bill within one episode;
- that two identical noop runs give bit-identical rewards, so the lockstep
  difference is exactly zero;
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
_REWARD = {'mode': 'workload_lockstep', 'scale': _SCALE, 'overdue_weight': _OVERDUE_WEIGHT}
_WORKLOAD = {'mode': 'peak_limit', 'rule': 'agent', 'peak_floor_kw': 5500.0}
_NOOP = 1
_IDLE = 2
_NEW_KEYS = ('pending_additional_c', 'previous_pending_additional_c', 'lockstep_shaped_bill_c',
             'lockstep_wear_c', 'lockstep_refill_c', 'lockstep_cost_c',
             'lockstep_overdue_tasks', 'lockstep_cost_reward_component',
             'lockstep_overdue_penalty_component')


def _config(**overrides):
    config = copy.deepcopy(_SCENARIO)
    config['agents'] = ['agent_ls', 'agent_bat']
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


def _run(config, ls_policy, bat_policy):
    """Step one episode with stdout silenced; return per-step rewards and infos."""
    with contextlib.redirect_stdout(io.StringIO()):
        env = SustainDC(EnvConfig(config))
        env.reset(seed=_SEED, options={'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0})
        steps, truncated = [], {'__all__': False}
        while not truncated['__all__']:
            assert len(steps) < 3 * 96, 'episode failed to truncate'
            ls_action = ls_policy(len(steps))
            env.begin_step({'agent_ls': ls_action})
            _, rew, term, truncated, info = env.step(
                {'agent_ls': ls_action, 'agent_bat': bat_policy(len(steps))})
            assert not any(term.values()), term
            steps.append((rew, info['__common__']))
    return steps


def _scripted_battery(step):
    # Discharge for 4 h, then idle: wear during the day and a refill at the end.
    return 1 if step < 16 else _IDLE


def _scripted_workload(step):
    # Defer from 16:00, the evening peak, otherwise noop; serve nothing back.
    return 0 if 64 <= step < 80 else _NOOP


# --- Configuration -----------------------------------------------------------

def test_reward_defaults_merge_and_reject_unknown_keys():
    config = EnvConfig(_config(reward={'mode': 'workload_lockstep'}))
    assert config['reward'] == _REWARD, config['reward']
    partial = EnvConfig(_config(reward={'mode': 'workload_lockstep', 'scale': 0.02}))
    assert partial['reward'] == dict(_REWARD, scale=0.02), partial['reward']
    _expect(ValueError, 'reward.degradation_cost_weight is unknown', EnvConfig,
            _config(reward={'mode': 'workload_lockstep', 'degradation_cost_weight': 1.0}))


def test_validator_pins_agents_workload_timing_and_starts():
    _expect(ValueError, "workload_lockstep requires agents == ['agent_ls', 'agent_bat']",
            EnvConfig, _config(agents=['agent_ls', 'agent_dc', 'agent_bat']))
    _expect(ValueError, "workload_lockstep requires agents == ['agent_ls', 'agent_bat']",
            EnvConfig, _config(agents=['agent_bat']))
    _expect(ValueError, 'workload_lockstep requires valid_midnight or calendar_month',
            EnvConfig, _config(episode_start_policy='legacy_random'))
    _expect(ValueError, "workload_lockstep requires workload.mode 'peak_limit'", EnvConfig,
            _config(workload={'mode': 'legacy', 'rule': 'agent', 'peak_floor_kw': None}))
    timing = _config()
    timing['battery']['observation_timing'] = 'previous'
    _expect(ValueError, "workload_lockstep requires battery.observation_timing 'current'",
            EnvConfig, timing)
    _expect(ValueError, 'reward.scale must be positive', EnvConfig,
            _config(reward=dict(_REWARD, scale=0.0)))
    for key in ('scale', 'overdue_weight'):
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
}


def test_reward_is_minus_scaled_cost_minus_overdue_penalty():
    rewards, components = reward_creator.workload_lockstep(_PARAMS, _REWARD)
    # c̃ = 100 + 30 − 10 = 120; J = 120 + 5 + 2·4 = 133
    assert components['lockstep_shaped_bill_c'] == 120.0, components
    assert components['lockstep_wear_c'] == 5.0, components
    assert components['lockstep_refill_c'] == 8.0, components
    assert components['lockstep_cost_c'] == 133.0, components
    assert components['lockstep_overdue_tasks'] == 3.0, components
    assert math.isclose(components['lockstep_cost_reward_component'], -1.33,
                        rel_tol=0.0, abs_tol=1e-12), components
    assert components['lockstep_overdue_penalty_component'] == 30000.0, components
    assert math.isclose(rewards['agent_ls'], -1.33 - 30000.0, rel_tol=0.0, abs_tol=1e-9), rewards
    assert rewards['agent_dc'] == 0.0 and rewards['agent_bat'] == 0.0, rewards


def test_reward_rejects_invalid_inputs():
    for key in _PARAMS:
        for value in (-1.0, math.nan, math.inf, True):
            _expect(ValueError, f'{key} must be finite and non-negative',
                    reward_creator.workload_lockstep, dict(_PARAMS, **{key: value}), _REWARD)
    _expect(ValueError, 'reward.scale must be positive', reward_creator.workload_lockstep,
            _PARAMS, dict(_REWARD, scale=0.0))
    _expect(ValueError, 'reward.overdue_weight must be finite and non-negative',
            reward_creator.workload_lockstep, _PARAMS, dict(_REWARD, overdue_weight=-1.0))


# --- In the environment ------------------------------------------------------

def test_shaped_bill_telescopes_and_reward_matches_its_components():
    steps = _run(_config(), _scripted_workload, _scripted_battery)
    assert len(steps) == 96, len(steps)
    previous = 0.0
    for index, (rew, info) in enumerate(steps):
        assert set(rew) == {'agent_ls', 'agent_bat'}, rew
        assert info['previous_pending_additional_c'] == previous, index
        shaped = (info['total_price_cost_this_step_c'] + info['pending_additional_c']
                  - info['previous_pending_additional_c'])
        assert info['lockstep_shaped_bill_c'] == shaped, index
        refill = (info['bat_terminal_soc_restore_grid_kwh']
                  * info['bat_terminal_soc_reference_price_c_per_kwh'])
        cost = shaped + info['bat_degradation_cost_c'] + refill
        assert info['lockstep_cost_c'] == cost, index
        expected = -_SCALE * cost - _OVERDUE_WEIGHT * info['ls_overdue_penalty']
        assert rew['agent_ls'] == expected == info['agent_ls_reward'], index
        assert rew['agent_bat'] == 0.0 == info['agent_bat_reward'], index
        previous = info['pending_additional_c']
    # The test is only meaningful if the winter overrun accrued, wear occurred
    # and a refill was due.
    assert max(info['pending_additional_c'] for _, info in steps) > 0.0
    assert sum(info['bat_degradation_cost_c'] for _, info in steps) > 0.0
    assert steps[-1][1]['lockstep_refill_c'] > 0.0
    assert all(info['lockstep_refill_c'] == 0.0 for _, info in steps[:-1])
    assert steps[-1][1]['pending_additional_c'] == 0.0     # the day settled at the end
    bill = math.fsum(info['total_price_cost_this_step_c'] for _, info in steps)
    shaped_sum = math.fsum(info['lockstep_shaped_bill_c'] for _, info in steps)
    assert math.isclose(shaped_sum, bill, rel_tol=1e-12, abs_tol=1e-6), (shaped_sum, bill)


def test_identical_noop_runs_give_bit_identical_rewards():
    def noop(step):
        return _NOOP
    first = _run(_config(), noop, _scripted_battery)
    second = _run(_config(), noop, _scripted_battery)
    assert [rew for rew, _ in first] == [rew for rew, _ in second]
    assert [info['lockstep_cost_c'] for _, info in first] == \
        [info['lockstep_cost_c'] for _, info in second]
    assert all(info['lockstep_overdue_tasks'] == 0.0 for _, info in first)


def test_other_reward_modes_report_no_lockstep_keys():
    config = _config(agents=['agent_bat'],
                     reward={'mode': 'battery_tariff_delta'})
    config.pop('workload')
    with contextlib.redirect_stdout(io.StringIO()):
        env = SustainDC(EnvConfig(config))
        env.reset(seed=_SEED, options={'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0})
        for _ in range(4):
            env.begin_step({})
            _, _, _, _, info = env.step({'agent_bat': _IDLE})
    present = [key for key in _NEW_KEYS if key in info['__common__']]
    assert not present, present


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
