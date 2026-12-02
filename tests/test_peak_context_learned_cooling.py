"""Switch ``workload.peak_context_with_learned_cooling``.

The workload agent's peak context ends with a causal headroom built from a dry
run of this interval's facility power. That dry run needs a cooling action
before the cooling agent has acted, so it uses the setpoint hold. Without the
switch the hold comes from the cooling base agent, which exists only when
cooling does not learn, and the configuration refuses a learned cooling agent.
With the switch on, cooling may learn and the dry run reads the hold directly.

These tests pin:

- the configuration contract; the switch is off by default;
- that the headroom's dry run always uses the hold, whatever cooling does;
- that a learned cooling agent held at 1 sees what the cooling base agent
  gives today, value for value.
"""
import contextlib
import copy
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from tests._harness import run_module_tests
from tests.test_workload_peak_context_obs import _battery, _config, _expect, _workload
from sustaindc_env import EnvConfig, SustainDC
from utils.base_agents import BaseHVACAgent

_SEED = 102
_FEBRUARY_FIRST_DAY = 31
_STEPS = 96
_HOLD = 1
_TRIO = ['agent_ls', 'agent_dc', 'agent_bat']
_KEY = 'peak_context_with_learned_cooling'


def _trio_config(switch=True):
    config = _config(agents=list(_TRIO), reward={'mode': 'legacy'})
    if switch is not None:
        config['workload'][_KEY] = switch
    return config


def _make(config):
    with contextlib.redirect_stdout(io.StringIO()):
        env = SustainDC(EnvConfig(config))
        obs = env.reset(seed=_SEED, options={'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0})
    return env, obs


def _cooling(step):
    # Cycles through every cooling action, the hold included.
    return (0, 2, _HOLD)[step % 3]


def _advance(env, step, cooling):
    ls_action = _workload(step)
    with contextlib.redirect_stdout(io.StringIO()):
        if 'agent_dc' in env.agents:
            env.begin_step({'agent_ls': ls_action, 'agent_dc': cooling})
            return env.step({'agent_ls': ls_action, 'agent_dc': cooling,
                             'agent_bat': _battery(step)})
        env.begin_step({'agent_ls': ls_action})
        return env.step({'agent_ls': ls_action, 'agent_bat': _battery(step)})


# --- Configuration -----------------------------------------------------------

def test_switch_defaults_off_and_is_validated():
    assert EnvConfig(_config())['workload'][_KEY] is False
    for value in (1, 'true', None):
        bad = _trio_config()
        bad['workload'][_KEY] = value
        _expect(ValueError, f'workload.{_KEY} must be a boolean', EnvConfig, bad)
    no_context = _trio_config()
    no_context['workload']['observe_peak_context'] = False
    _expect(ValueError, f'workload.{_KEY} requires workload.observe_peak_context',
            EnvConfig, no_context)
    two_agents = _config(reward={'mode': 'legacy'})
    two_agents['workload'][_KEY] = True
    _expect(ValueError, f'workload.{_KEY} requires agent_dc in agents', EnvConfig, two_agents)
    # Off, a learned cooling agent is still refused exactly as before.
    _expect(ValueError, 'workload.observe_peak_context requires the cooling hold',
            EnvConfig, _trio_config(switch=False))
    _expect(ValueError, 'workload.observe_peak_context requires the cooling hold',
            EnvConfig, _trio_config(switch=None))
    config = EnvConfig(_trio_config())
    assert config['workload'][_KEY] is True and list(config['agents']) == _TRIO


# --- Behaviour ---------------------------------------------------------------

def test_headroom_dry_run_uses_the_hold_whatever_cooling_does():
    env, obs = _make(_trio_config())
    assert env.observation_space[0].shape == (43,)
    assert obs['agent_ls'].shape == (43,)
    calls = []
    inside = [False]
    real_features = env._ls_peak_context_features
    real_context = env._workload_peak_context

    def features():
        inside[0] = True
        try:
            return real_features()
        finally:
            inside[0] = False

    def context(dc_action):
        calls.append((inside[0], dc_action))
        return real_context(dc_action)

    env._ls_peak_context_features = features
    env._workload_peak_context = context
    hold = BaseHVACAgent.__new__(BaseHVACAgent)
    hold.do_nothing_action_value = np.int64(1)
    for step in range(_STEPS):
        _advance(env, step, _cooling(step))
    observed = [action for inside_features, action in calls if inside_features]
    stepped = [action for inside_features, action in calls if not inside_features]
    assert len(observed) == _STEPS and len(stepped) == _STEPS, (len(observed), len(stepped))
    for action in observed:
        assert type(action) is np.int64 and action == hold.act(), action
    # The step path still uses the cooling agent's own action, which is not always the hold.
    assert stepped == [_cooling(step) for step in range(_STEPS)]
    assert set(stepped) == {0, 1, 2}


def test_learned_cooling_at_hold_matches_the_cooling_base_agent():
    base_env, base_obs = _make(_config(reward={'mode': 'legacy'}))
    trio_env, trio_obs = _make(_trio_config())
    assert 'agent_dc' in base_env.base_agents and 'agent_dc' not in trio_env.base_agents
    assert base_obs['agent_ls'].tobytes() == trio_obs['agent_ls'].tobytes()
    assert base_obs['agent_bat'].tobytes() == trio_obs['agent_bat'].tobytes()
    contexts = []
    for step in range(_STEPS):
        base, _, _, _, base_info = _advance(base_env, step, _HOLD)
        trio, _, _, _, trio_info = _advance(trio_env, step, _HOLD)
        assert base['agent_ls'].tobytes() == trio['agent_ls'].tobytes(), step
        assert base['agent_bat'].tobytes() == trio['agent_bat'].tobytes(), step
        for key in ('dc_total_power_kW', 'total_price_cost_this_step_c', 'bat_SOC'):
            assert base_info['agent_bat'][key] == trio_info['agent_bat'][key], (step, key)
        contexts.append(float(trio['agent_ls'][42]))
    # Meaningful only if the headroom moves and takes both signs.
    assert min(contexts) < 0.0 < max(contexts), (min(contexts), max(contexts))


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
