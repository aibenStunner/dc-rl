"""Joint reward mode ``trio_lockstep``.

One environment's half of the lockstep reward when the workload, cooling and
battery agents all learn. A training wrapper runs two environments in step: M,
where the three learners act, and a reference R, where the workload holds the
noop, cooling holds the setpoint and a frozen battery actor dispatches. Each
environment reports the ``cooling_lockstep`` terms

    −κ·J_t − λ_o·o_t − λ_k·k_t − λ_q·q_t

and pays that one value to all three agents, so they share one team reward. The
wrapper pays M's reward minus R's.

These tests pin:

- the configuration contract;
- the reward arithmetic, which reuses ``cooling_lockstep`` term for term;
- that the reward matches its components in the environment and reaches all
  three agents;
- that at the workload noop and the cooling hold the cost terms equal those of
  ``workload_lockstep`` with the cooling base agent, value for value.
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
_REWARD = {'mode': 'trio_lockstep', 'scale': _SCALE, 'overdue_weight': _OVERDUE_WEIGHT,
           'clamp_weight': _CLAMP_WEIGHT, 'capacity_weight': _CAPACITY_WEIGHT}
_WORKLOAD = {'mode': 'peak_limit', 'rule': 'agent', 'peak_floor_kw': 5500.0}
_TRIO = ['agent_ls', 'agent_dc', 'agent_bat']
_DOWN = 0
_NOOP = 1
_HOLD = 1
_IDLE = 2


def _config(**overrides):
    config = copy.deepcopy(_SCENARIO)
    config['agents'] = list(_TRIO)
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


def _run(config, ls_policy, dc_policy, bat_policy):
    """Step one episode with stdout silenced; return per-step rewards and infos."""
    agents = list(config['agents'])
    with contextlib.redirect_stdout(io.StringIO()):
        env = SustainDC(EnvConfig(config))
        env.reset(seed=_SEED, options={'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0})
        steps, truncated = [], {'__all__': False}
        while not truncated['__all__']:
            assert len(steps) < 3 * 96, 'episode failed to truncate'
            step = len(steps)
            early = {'agent_ls': ls_policy(step), 'agent_dc': dc_policy(step)}
            early = {key: value for key, value in early.items() if key in agents}
            env.begin_step(dict(early))
            _, rew, term, truncated, info = env.step(dict(early, agent_bat=bat_policy(step)))
            assert not any(term.values()), term
            steps.append((rew, info['__common__']))
    return steps


def _scripted_workload(step):
    # Defer for 4 h, then noop: the queue fills and drains within the day.
    return 0 if step < 16 else _NOOP


def _scripted_battery(step):
    # Discharge for 4 h, then idle: wear during the day and a refill at the end.
    return 1 if step < 16 else _IDLE


def _scripted_cooling(step):
    # Lower the setpoint from 18 °C for 8 steps: 17, 16, 15, then five
    # requests below 15 °C that clamp. Hold afterwards.
    return _DOWN if step < 8 else _HOLD


# --- Configuration -----------------------------------------------------------

def test_reward_defaults_merge_and_reject_unknown_keys():
    config = EnvConfig(_config(reward={'mode': 'trio_lockstep'}))
    assert config['reward'] == _REWARD, config['reward']
    partial = EnvConfig(_config(reward={'mode': 'trio_lockstep', 'clamp_weight': 20.0}))
    assert partial['reward'] == dict(_REWARD, clamp_weight=20.0), partial['reward']
    _expect(ValueError, 'reward.degradation_cost_weight is unknown', EnvConfig,
            _config(reward={'mode': 'trio_lockstep', 'degradation_cost_weight': 1.0}))


def test_validator_pins_agents_workload_timing_and_starts():
    for agents in (['agent_ls', 'agent_bat'], ['agent_dc', 'agent_ls', 'agent_bat']):
        _expect(ValueError,
                "trio_lockstep requires agents == ['agent_ls', 'agent_dc', 'agent_bat']",
                EnvConfig, _config(agents=agents))
    _expect(ValueError, 'trio_lockstep requires valid_midnight or calendar_month',
            EnvConfig, _config(episode_start_policy='legacy_random'))
    _expect(ValueError, "trio_lockstep requires workload.mode 'peak_limit'", EnvConfig,
            _config(workload={'mode': 'legacy', 'rule': 'agent', 'peak_floor_kw': None}))
    # The peak-cap rule replaces the workload agent, so an earlier check refuses it.
    _expect(ValueError, "workload.rule 'peak_cap' replaces the workload agent", EnvConfig,
            _config(workload={'mode': 'peak_limit', 'rule': 'peak_cap', 'peak_floor_kw': 5500.0}))
    timing = _config()
    timing['battery']['observation_timing'] = 'previous'
    _expect(ValueError, "trio_lockstep requires battery.observation_timing 'current'",
            EnvConfig, timing)
    _expect(ValueError, 'reward.scale must be positive', EnvConfig,
            _config(reward=dict(_REWARD, scale=0.0)))
    for key in ('scale', 'overdue_weight', 'clamp_weight', 'capacity_weight'):
        for value in (-1.0, math.nan, math.inf, True):
            _expect(ValueError, f'reward.{key} must be finite and non-negative', EnvConfig,
                    _config(reward=dict(_REWARD, **{key: value})))
    EnvConfig(_config())
    # The C2 workload block: peak context on, with the learned-cooling switch.
    context = _config()
    context['workload'].update(observe_peak_context=True, peak_context_with_learned_cooling=True)
    EnvConfig(context)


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


def test_reward_pays_the_cooling_terms_to_all_three_agents():
    rewards, components = reward_creator.trio_lockstep(_PARAMS, _REWARD)
    cooling_rewards, cooling_components = reward_creator.cooling_lockstep(_PARAMS, _REWARD)
    assert components == cooling_components, (components, cooling_components)
    # −0.01·133 − 10000·3 − 10·1 − 1000·1
    assert math.isclose(cooling_rewards['agent_dc'], -1.33 - 30000.0 - 10.0 - 1000.0,
                        rel_tol=0.0, abs_tol=1e-9), cooling_rewards
    assert rewards == {agent: cooling_rewards['agent_dc'] for agent in _TRIO}, rewards
    # Each weight still moves the shared value on its own.
    for key, flag in (('clamp_weight', 'dc_constraint_violation'),
                      ('capacity_weight', 'dc_cooling_capacity_exceeded'),
                      ('overdue_weight', 'ls_overdue_penalty')):
        heavier, _ = reward_creator.trio_lockstep(_PARAMS, dict(_REWARD, **{key: _REWARD[key] + 1.0}))
        for agent in _TRIO:
            assert math.isclose(heavier[agent], rewards[agent] - _PARAMS[flag],
                                rel_tol=0.0, abs_tol=1e-9), (key, agent, heavier)


def test_reward_rejects_invalid_inputs():
    for key in _PARAMS:
        for value in (-1.0, math.nan, math.inf, True):
            _expect(ValueError, f'{key} must be finite and non-negative',
                    reward_creator.trio_lockstep, dict(_PARAMS, **{key: value}), _REWARD)
    _expect(ValueError, 'reward.scale must be positive', reward_creator.trio_lockstep,
            _PARAMS, dict(_REWARD, scale=0.0))
    for key in ('overdue_weight', 'clamp_weight', 'capacity_weight'):
        _expect(ValueError, f'reward.{key} must be finite and non-negative',
                reward_creator.trio_lockstep, _PARAMS, dict(_REWARD, **{key: -1.0}))


# --- In the environment ------------------------------------------------------

def test_reward_matches_its_components_and_reaches_all_three_agents():
    # Two days: peak_limit blocks deferral in an episode's last 97 intervals,
    # so a one-day episode never defers.
    steps = _run(_config(days_per_episode=2), _scripted_workload, _scripted_cooling,
                 _scripted_battery)
    assert len(steps) == 192, len(steps)
    previous = 0.0
    for index, (rew, info) in enumerate(steps):
        assert set(rew) == set(_TRIO), rew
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
        for agent in _TRIO:
            assert rew[agent] == expected == info[f'{agent}_reward'], (index, agent)
        previous = info['pending_additional_c']
    # Meaningful only if a clamp occurred, work was deferred, wear accrued and
    # a refill was due.
    assert sum(info['lockstep_clamp_steps'] for _, info in steps) == 5.0
    assert sum(info['ls_peak_limit_deferred'] for _, info in steps) > 0
    assert sum(info['bat_degradation_cost_c'] for _, info in steps) > 0.0
    assert steps[-1][1]['lockstep_refill_c'] > 0.0


def test_reset_records_the_pending_charge_for_trio_lockstep():
    with contextlib.redirect_stdout(io.StringIO()):
        env = SustainDC(EnvConfig(_config()))
        env.price_m.get_pending_additional_c = lambda: 7.0
        env.reset(seed=_SEED, options={'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0})
    assert env._previous_pending_additional_c == 7.0, env._previous_pending_additional_c


def test_noop_and_hold_match_workload_lockstep_value_for_value():
    def noop(step):
        return _NOOP

    def hold(step):
        return _HOLD
    trio = _run(_config(), noop, hold, _scripted_battery)
    pair = _run(_config(agents=['agent_ls', 'agent_bat'], reward={'mode': 'workload_lockstep'}),
                noop, hold, _scripted_battery)
    assert len(trio) == len(pair) == 96
    for index, ((trio_rew, trio_info), (pair_rew, pair_info)) in enumerate(zip(trio, pair)):
        for key in ('total_price_cost_this_step_c', 'lockstep_shaped_bill_c', 'lockstep_cost_c',
                    'lockstep_refill_c', 'lockstep_overdue_tasks', 'dc_total_power_kW'):
            assert trio_info[key] == pair_info[key], (index, key)
        assert trio_info['lockstep_clamp_steps'] == 0.0, index
        expected = (pair_rew['agent_ls']
                    - _CAPACITY_WEIGHT * trio_info['dc_cooling_capacity_exceeded'])
        assert trio_rew['agent_dc'] == expected, index


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
