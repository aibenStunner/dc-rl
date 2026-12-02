"""Locks the battery's optional weekly-phase features (battery.observe_week_phase).

The Alibaba training trace repeats every 168 hours, so where a decision sits
in that cycle predicts the load ahead. With the switch on, the battery
observation gains cos and sin of 2*pi*w, w = ((day mod 7) * 24 + hour) / 168,
scaled to [0, 1] like the hour and day features, right after month_fraction.
With the switch off -- the default, and what a checkpoint config without the
key gets -- the observation must stay exactly as it was, so saved 30-value
checkpoints still replay.

Run:  python3 tests/test_week_phase_observation.py
"""
import sys
import warnings
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

warnings.filterwarnings("ignore")

import numpy as np
import yaml

from tests._harness import run_module_tests
from sustaindc_env import EnvConfig, SustainDC

_BASE = {
    "agents": ["agent_ls", "agent_dc", "agent_bat"],
    "location": "ca",
    "cintensity_file": "CA_NG_&_avgCI.csv",
    "workload_file": "Alibaba_CPU_Data_Hourly_1.csv",
    "datacenter_capacity_mw": 5,
    "month": 6,
    "days_per_episode": 30,
    "bat_reward": "default_price_reward",
    "pricing": {
        "model": "hydro_quebec",
        "config_file": "data/Pricing/hydro_quebec_2026.yaml",
        "options": {"tariff": "auto", "demand_floor_kw": 0.0},
    },
}
_ACTIONS = {"agent_ls": 1, "agent_dc": 1, "agent_bat": 2}
_MONTH_FRACTION = SustainDC.BAT_IDX["month_fraction"]
_envs = {}


def _env(switch):
    """One env per switch setting; None leaves the key out of the config."""
    if switch not in _envs:
        config = dict(_BASE)
        if switch is not None:
            config["battery"] = {"observe_week_phase": switch}
        _envs[switch] = SustainDC(config)
    return _envs[switch]


def _rollout(env, day, hour, steps):
    """Observations at reset and after each of ``steps`` fixed-action steps."""
    observations = [env.reset(seed=102, options={"init_day": day, "init_hour": hour})]
    for _ in range(steps):
        observations.append(env.step(_ACTIONS)[0])
    return observations


def _week(obs):
    return obs["agent_bat"][_MONTH_FRACTION + 1:_MONTH_FRACTION + 3]


def test_switch_defaults_off():
    assert EnvConfig.DEFAULT_CONFIG["battery"]["observe_week_phase"] is False
    assert EnvConfig(dict(_BASE))["battery"]["observe_week_phase"] is False


def test_switch_rejects_non_boolean():
    for bad in (1, 0, "true", None):
        try:
            EnvConfig(dict(_BASE, battery={"observe_week_phase": bad}))
        except ValueError as error:
            assert "battery.observe_week_phase must be a boolean" in str(error), error
        else:
            raise AssertionError(f"observe_week_phase={bad!r} was accepted")


def test_switch_off_keeps_the_thirty_value_battery_observation():
    for switch in (None, False):
        env = _env(switch)
        assert env.observation_space[2].shape == (30,), (switch, env.observation_space[2].shape)
        assert env.reset(seed=102, options={"init_day": 14, "init_hour": 0})["agent_bat"].shape == (30,)


def test_switch_off_is_byte_identical_to_a_config_without_the_key():
    absent = _rollout(_env(None), 14, 0, 8)
    off = _rollout(_env(False), 14, 0, 8)
    for a, b in zip(absent, off):
        for agent in ("agent_ls", "agent_dc", "agent_bat"):
            assert a[agent].dtype == b[agent].dtype
            assert a[agent].tobytes() == b[agent].tobytes(), agent


def test_switch_on_inserts_exactly_two_values_after_month_fraction():
    """Every other value, of every agent, is byte-identical to the switch-off run."""
    env = _env(True)
    assert env.observation_space[2].shape == (32,), env.observation_space[2].shape
    on = _rollout(env, 14, 0, 8)
    off = _rollout(_env(False), 14, 0, 8)
    week = [SustainDC.BAT_WEEK_IDX["week_phase_cos"], SustainDC.BAT_WEEK_IDX["week_phase_sin"]]
    for a, b in zip(on, off):
        assert a["agent_bat"].shape == (32,) and a["agent_bat"].dtype == np.float32
        assert np.delete(a["agent_bat"], week).tobytes() == b["agent_bat"].tobytes()
        for agent in ("agent_ls", "agent_dc"):
            assert a[agent].tobytes() == b[agent].tobytes(), agent


def test_week_indices_follow_month_fraction_and_battery_indices_are_unchanged():
    assert SustainDC.BAT_WEEK_IDX == {
        "week_phase_cos": _MONTH_FRACTION + 1,
        "week_phase_sin": _MONTH_FRACTION + 2,
    }
    n = SustainDC.OBS_PREFIX_LEN
    assert SustainDC.BAT_IDX == {
        "current_workload": n + 0, "current_temperature": n + 1, "battery_soc": n + 2,
        "previous_facility_load_ratio": n + 3, "billing_peak_ratio": n + 4,
        "month_fraction": n + 5,
    }


def test_declared_box_bounds_cover_the_week_slots():
    box = _env(True).observation_space[2]
    for index in SustainDC.BAT_WEEK_IDX.values():
        assert box.low[index] <= 0.0 and box.high[index] >= 1.0, index
    off_box = _env(False).observation_space[2]
    assert np.array_equal(np.delete(box.low, list(SustainDC.BAT_WEEK_IDX.values())), off_box.low)
    assert np.array_equal(np.delete(box.high, list(SustainDC.BAT_WEEK_IDX.values())), off_box.high)


def test_week_phase_at_the_four_quarter_points():
    """Hand values: w = 0, 1/4, 1/2, 3/4 of the 168-hour cycle."""
    env = _env(True)
    cases = (
        (14, 0, (1.0, 0.5)),   # 14 mod 7 = 0, hour 0      -> w = 0
        (15, 18, (0.5, 1.0)),  # 1 * 24 + 18 = 42  hours   -> w = 1/4
        (17, 12, (0.0, 0.5)),  # 3 * 24 + 12 = 84  hours   -> w = 1/2
        (19, 6, (0.5, 0.0)),   # 5 * 24 + 6  = 126 hours   -> w = 3/4
        (21, 0, (1.0, 0.5)),   # one week after day 14
    )
    for day, hour, expected in cases:
        obs = env.reset(seed=102, options={"init_day": day, "init_hour": hour})
        assert np.allclose(_week(obs), expected, atol=1e-6), (day, hour, _week(obs))
        assert np.allclose(SustainDC._week_phase_of(day, hour), expected, atol=1e-12), (day, hour)


def test_week_phase_advances_with_the_clock_across_midnight():
    """Day 14, 23:00, then four 15-minute steps to day 15, 00:00 (w = 24/168)."""
    observations = _rollout(_env(True), 14, 23, 4)
    for k, obs in enumerate(observations):
        angle = 2.0 * np.pi * (23.0 + 0.25 * k) / 168.0
        expected = (np.cos(angle) * 0.5 + 0.5, np.sin(angle) * 0.5 + 0.5)
        assert np.allclose(_week(obs), expected, atol=1e-6), (k, _week(obs), expected)
    angle = 2.0 * np.pi / 7.0
    assert np.allclose(_week(observations[-1]), (np.cos(angle) * 0.5 + 0.5, np.sin(angle) * 0.5 + 0.5),
                       atol=1e-6)


def test_week_phase_wraps_with_the_year_like_the_trace_index():
    """The clock's day is not wrapped at 365; the trace index is. Day 365 is
    trace day 0, so its phase must be day 0's, not (365 mod 7)'s."""
    assert SustainDC._week_phase_of(365, 0) == SustainDC._week_phase_of(0, 0)
    assert SustainDC._week_phase_of(371, 6.5) == SustainDC._week_phase_of(6, 6.5)
    assert SustainDC._week_phase_of(364, 0) == SustainDC._week_phase_of(0, 0)


def test_current_timing_decision_observation_keeps_the_week_phase():
    env = SustainDC(dict(_BASE, battery={"observe_week_phase": True, "observation_timing": "current"}))
    obs = env.reset(seed=102, options={"init_day": 17, "init_hour": 12})
    decision = env.begin_step({"agent_ls": 1, "agent_dc": 1})
    assert decision.shape == (32,), decision.shape
    assert np.allclose(decision[_MONTH_FRACTION + 1:_MONTH_FRACTION + 3], (0.0, 0.5), atol=1e-6)
    assert np.array_equal(decision[_MONTH_FRACTION + 1:_MONTH_FRACTION + 3], _week(obs))


def _battery_only(state_type):
    return dict(_BASE, agents=["agent_bat"], state_type=state_type, partial_obs=True,
                nonoverlapping_shared_obs_space=True, battery={"observe_week_phase": True})


def test_battery_only_critic_follows_the_thirty_two_value_observation():
    from harl.envs.sustaindc.harlsustaindc_env import HARLSustainDCEnv

    for state_type, extra in (("FP", 1), ("EP", 0)):
        env = HARLSustainDCEnv(_battery_only(state_type))
        try:
            assert env.observation_space[0].shape == (32,), env.observation_space[0].shape
            assert env.share_observation_space[0].shape == (32 + extra,), state_type
            actor, shared, _ = env.reset(seed=102, options={"init_day": 17, "init_hour": 12})
            assert actor[0].shape == (32,) and shared[0].shape == (32 + extra,)
            assert np.allclose(shared[0][:32], actor[0]), state_type
            assert np.allclose(actor[0][_MONTH_FRACTION + 1:_MONTH_FRACTION + 3], (0.0, 0.5), atol=1e-6)
        finally:
            env.close()


def test_week_yaml_differs_from_battery_only_yaml_only_by_the_switch():
    configs = Path(_REPO_ROOT) / "harl" / "configs" / "envs_cfgs"
    base = yaml.safe_load((configs / "sustaindc_battery_only.yaml").read_text())
    week = yaml.safe_load((configs / "sustaindc_battery_only_week.yaml").read_text())
    assert "observe_week_phase" not in base["battery"]
    assert week["battery"].pop("observe_week_phase") is True
    assert week == base


if __name__ == "__main__":
    sys.exit(1 if run_module_tests(globals()) else 0)
