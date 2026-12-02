"""Carbon-intensity clock, selected with ``carbon.clock``.

The carbon-intensity files stamp each hourly average at the start of its hour
in UTC. The simulator clock is the EPW's local standard time. ``legacy``
keeps the original grid, which reads row i at step 4i as if row 0 were local
midnight. ``utc_hour_beginning`` reads step k (local clock time k/4 h) from
the row whose UTC hour contains local time minus ``utc_offset_hours``.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from utils.managers.carbon_intensity_manager import CI_CLOCKS, CI_Manager
from utils.managers.weather_manager import Weather_Manager
from sustaindc_env import EnvConfig, SustainDC

_CI_FILE = "QC_NG_&_avgCI.csv"
_WEATHER = "CAN_QC_Montreal-Trudeau.Intl.AP.716270_TMYx.2011-2025.epw"
_ENV_CONFIG = {
    "agents": ["agent_ls", "agent_dc", "agent_bat"],
    "location": "montreal",
    "cintensity_file": _CI_FILE,
    "workload_file": "Alibaba_CPU_Data_Hourly_1.csv",
    "datacenter_capacity_mw": 1,
    "month": 1,
    "days_per_episode": 30,
    "bat_reward": "default_price_reward",
    "weather": {"randomize": False},
    "pricing": {
        "model": "hydro_quebec",
        "config_file": "data/Pricing/hydro_quebec_2026.yaml",
        "options": {"tariff": "auto", "demand_floor_kw": 0.0},
    },
}
_UTC = {"clock": "utc_hour_beginning", "utc_offset_hours": -5.0}


def _source():
    frame = pd.read_csv(_REPO_ROOT / "data" / "CarbonIntensity" / _CI_FILE)
    return pd.to_datetime(frame["timestamp"], utc=True), frame["avg_CI"].to_numpy(dtype=float)


def _expected_from_timestamps(offset_hours, steps):
    """Row read at each local step, found by matching UTC timestamps."""
    stamps, values = _source()
    by_stamp = dict(zip(stamps, values))
    year = stamps.iloc[0].year
    local_start = pd.Timestamp(year=year, month=1, day=1)
    out = []
    for k in steps:
        utc = (local_start + pd.Timedelta(minutes=15 * k) - pd.Timedelta(hours=offset_hours)).floor("h")
        # Hours outside the file's year wrap to the same date and hour of it.
        utc = utc.replace(year=year).tz_localize("UTC")
        out.append(by_stamp[utc])
    return np.array(out)


def test_clock_names_and_defaults():
    assert CI_CLOCKS == ("legacy", "utc_hour_beginning")
    manager = CI_Manager(location="", filename=_CI_FILE)
    assert manager.clock == "legacy"
    assert EnvConfig({})["carbon"] == {"clock": "legacy", "utc_offset_hours": None}
    assert EnvConfig({"carbon": dict(_UTC)})["carbon"] == _UTC


def test_legacy_clock_keeps_the_linspace_grid():
    _, values = _source()
    grid = np.linspace(0, len(values), len(values) * 4)
    for manager in (CI_Manager(location="", filename=_CI_FILE),
                    CI_Manager(location="", filename=_CI_FILE, clock="legacy")):
        assert np.array_equal(manager.original_data, np.interp(grid, range(len(values)), values))


def test_utc_clock_reads_local_midnight_from_the_0500_utc_row():
    stamps, values = _source()
    manager = CI_Manager(location="", filename=_CI_FILE, **_UTC)
    assert len(manager.original_data) == len(values) * 4
    five = int(np.flatnonzero(stamps == pd.Timestamp("2025-01-01 05:00", tz="UTC"))[0])
    assert five == 5
    assert np.array_equal(manager.original_data[:4], np.full(4, values[5]))
    assert manager.original_data[4] == values[6]


def test_utc_clock_matches_timestamp_lookup_across_the_year():
    manager = CI_Manager(location="", filename=_CI_FILE, **_UTC)
    steps = [0, 1, 3, 4, 95, 96, 31 * 96 + 27, 4000, 20000, 35039 - 20, 35039 - 19, 35039]
    assert np.array_equal(manager.original_data[steps], _expected_from_timestamps(-5.0, steps))


def test_fractional_offset_uses_the_containing_utc_hour():
    manager = CI_Manager(location="", filename=_CI_FILE, clock="utc_hour_beginning", utc_offset_hours=5.5)
    steps = [0, 1, 2, 3, 4, 96, 35039]
    assert np.array_equal(manager.original_data[steps], _expected_from_timestamps(5.5, steps))


def test_timezone_shift_still_rolls_the_utc_trace():
    plain = CI_Manager(location="", filename=_CI_FILE, **_UTC)
    shifted = CI_Manager(location="", filename=_CI_FILE, timezone_shift=1, **_UTC)
    assert np.array_equal(shifted.original_data, np.roll(plain.original_data, -4))


def test_bad_clock_settings_are_rejected():
    bad = [
        {"clock": "utc"}, {"clock": ""}, {"clock": None}, {"clock": 1},
        {"clock": "utc_hour_beginning", "utc_offset_hours": None},
        {"clock": "utc_hour_beginning", "utc_offset_hours": True},
        {"clock": "utc_hour_beginning", "utc_offset_hours": "-5"},
        {"clock": "utc_hour_beginning", "utc_offset_hours": -5.1},
        {"clock": "utc_hour_beginning", "utc_offset_hours": float("nan")},
        {"clock": "utc_hour_beginning", "utc_offset_hours": -12.25},
        {"clock": "utc_hour_beginning", "utc_offset_hours": 14.25},
        {"clock": "legacy", "utc_offset_hours": -5.0},
    ]
    for settings in bad:
        try:
            CI_Manager(location="", filename=_CI_FILE, **settings)
        except ValueError:
            pass
        else:
            raise AssertionError(f"manager accepted carbon settings {settings!r}")
        try:
            EnvConfig({"carbon": settings})
        except ValueError:
            pass
        else:
            raise AssertionError(f"EnvConfig accepted carbon settings {settings!r}")


def test_utc_clock_needs_hourly_utc_stamps_from_new_year():
    # WAAT's first column has no 'timestamp' header, so the UTC clock cannot
    # check it; the legacy grid still loads it.
    CI_Manager(location="", filename="WAAT_NG_&_avgCI.csv")
    try:
        CI_Manager(location="", filename="WAAT_NG_&_avgCI.csv", **_UTC)
    except ValueError:
        pass
    else:
        raise AssertionError("UTC clock accepted a file without timestamps")


def test_epw_location_line_gives_the_utc_offset():
    assert Weather_Manager(location=_WEATHER, randomize=False).epw_utc_offset_hours == -5.0


def test_sustaindc_reads_the_utc_row_for_the_time_manager_clock():
    _, values = _source()
    env = SustainDC(dict(_ENV_CONFIG, carbon=dict(_UTC)))
    assert env.ci_m.clock == "utc_hour_beginning"
    env.reset(seed=0, options={"init_day": 31, "init_hour": 6})
    assert (env.t_m.day, env.t_m.hour) == (31, 6)
    assert env.ci_m._current_carbon_smooth == values[31 * 24 + 6 + 5]
    for _ in range(4):
        env.step({"agent_ls": 1, "agent_dc": 1, "agent_bat": 2})
    assert (env.t_m.day, env.t_m.hour) == (31, 7)
    assert env.ci_m._current_carbon_smooth == values[31 * 24 + 7 + 5]


def test_sustaindc_rejects_an_offset_that_disagrees_with_the_epw():
    try:
        SustainDC(dict(_ENV_CONFIG, carbon={"clock": "utc_hour_beginning", "utc_offset_hours": -4.0}))
    except ValueError as error:
        assert "utc_offset_hours" in str(error)
    else:
        raise AssertionError("SustainDC accepted a carbon offset that disagrees with the EPW")


def test_sustaindc_default_clock_is_legacy():
    env = SustainDC(dict(_ENV_CONFIG))
    assert env.ci_m.clock == "legacy"
    reference = CI_Manager(location="", filename=_CI_FILE)
    assert np.array_equal(env.ci_m.original_data, reference.original_data)


if __name__ == "__main__":
    sys.exit(1 if run_module_tests(globals()) else 0)
