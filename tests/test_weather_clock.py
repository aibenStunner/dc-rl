"""EPW clock for the weather trace, selected with ``weather.clock``.

An EPW dry-bulb row is the reading at the end of its hour: row i is the value
at clock time i + 1 h. ``legacy`` keeps the original grid, which reads row i
at step 4i, one hour early. ``hour_ending`` reads step k (clock time k/4 h)
at row position k/4 - 1, wrapping the first hour to the file's last row.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psychrolib as psy

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from utils.managers.weather_manager import WEATHER_CLOCKS, Weather_Manager
from sustaindc_env import EnvConfig, SustainDC

_WEATHER = "CAN_QC_Montreal-Trudeau.Intl.AP.716270_TMYx.2011-2025.epw"
_ENV_CONFIG = {
    "agents": ["agent_ls", "agent_dc", "agent_bat"],
    "location": "montreal",
    "cintensity_file": "QC_NG_&_avgCI.csv",
    "workload_file": "Alibaba_CPU_Data_Hourly_1.csv",
    "datacenter_capacity_mw": 1,
    "month": 1,
    "days_per_episode": 30,
    "bat_reward": "default_price_reward",
    "pricing": {
        "model": "hydro_quebec",
        "config_file": "data/Pricing/hydro_quebec_2026.yaml",
        "options": {"tariff": "auto", "demand_floor_kw": 0.0},
    },
}
_raw_cache = {}


def _raw():
    """Hourly dry bulb and wet bulb exactly as the manager derives them."""
    if not _raw_cache:
        source = pd.read_csv(_REPO_ROOT / "data" / "Weather" / _WEATHER, skiprows=8, header=None).values
        temp = source[:, 6].astype(float)
        rh = source[:, 8].astype(float)
        pressure = source[:, 9].astype(float)
        psy.SetUnitSystem(psy.SI)
        wet = np.array([psy.GetTWetBulbFromRelHum(t, r / 100, p) for t, r, p in zip(temp, rh, pressure)])
        _raw_cache["temp"], _raw_cache["wet"] = temp, wet
    return _raw_cache["temp"], _raw_cache["wet"]


def test_clock_names_and_defaults():
    assert WEATHER_CLOCKS == ("legacy", "hour_ending")
    assert Weather_Manager(location=_WEATHER, randomize=False).clock == "legacy"
    assert EnvConfig({})["weather"] == {"randomize": True, "clock": "legacy"}
    merged = EnvConfig({"weather": {"clock": "hour_ending"}})["weather"]
    assert merged == {"randomize": True, "clock": "hour_ending"}


def test_legacy_clock_keeps_the_linspace_grid():
    temp, wet = _raw()
    n = len(temp)
    grid = np.linspace(0, n, n * 4)
    for manager in (Weather_Manager(location=_WEATHER, randomize=False),
                    Weather_Manager(location=_WEATHER, randomize=False, clock="legacy")):
        assert np.array_equal(manager.original_temp_data, np.interp(grid, range(n), temp))
        assert np.array_equal(manager.original_wb_data, np.interp(grid, range(n), wet))


def test_hour_ending_clock_reads_row_i_at_the_end_of_hour_i_plus_1():
    temp, wet = _raw()
    manager = Weather_Manager(location=_WEATHER, randomize=False, clock="hour_ending")
    assert len(manager.temperature_data) == len(temp) * 4
    for row in (0, 1, 23, 100, 4000, len(temp) - 2, len(temp) - 1):
        step = 4 * (row + 1)
        if step == len(temp) * 4:
            continue  # the end of the year is the next file's first step
        assert manager.temperature_data[step] == temp[row]
        assert manager.wet_bulb_data[step] == wet[row]


def test_hour_ending_clock_wraps_the_first_hour_and_interpolates_between_rows():
    temp, wet = _raw()
    manager = Weather_Manager(location=_WEATHER, randomize=False, clock="hour_ending")
    data = manager.temperature_data
    assert data[0] == temp[-1]
    assert manager.wet_bulb_data[0] == wet[-1]
    assert np.isclose(data[2], 0.5 * (temp[-1] + temp[0]), rtol=0, atol=1e-12)
    assert np.isclose(data[1], 0.75 * temp[-1] + 0.25 * temp[0], rtol=0, atol=1e-12)
    assert np.isclose(data[4 * 101 + 3], 0.25 * temp[100] + 0.75 * temp[101], rtol=0, atol=1e-12)
    assert np.isclose(data[-1], 0.25 * temp[-2] + 0.75 * temp[-1], rtol=0, atol=1e-12)


def test_timezone_shift_still_rolls_the_hour_ending_trace():
    plain = Weather_Manager(location=_WEATHER, randomize=False, clock="hour_ending")
    shifted = Weather_Manager(location=_WEATHER, randomize=False, clock="hour_ending", timezone_shift=1)
    assert np.array_equal(shifted.original_temp_data, np.roll(plain.original_temp_data, -4))
    assert np.array_equal(shifted.original_wb_data, np.roll(plain.original_wb_data, -4))


def test_bad_clock_is_rejected():
    for bad in ("utc", "", "HOUR_ENDING", None, 1, True):
        try:
            Weather_Manager(location=_WEATHER, randomize=False, clock=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"manager accepted weather clock {bad!r}")
        try:
            EnvConfig({"weather": {"clock": bad}})
        except ValueError:
            pass
        else:
            raise AssertionError(f"EnvConfig accepted weather clock {bad!r}")


def test_sustaindc_reads_the_reading_for_the_time_manager_clock():
    temp, _ = _raw()
    config = dict(_ENV_CONFIG, weather={"randomize": False, "clock": "hour_ending"})
    env = SustainDC(config)
    assert env.weather_m.clock == "hour_ending"
    env.reset(seed=0, options={"init_day": 31, "init_hour": 6})
    assert (env.t_m.day, env.t_m.hour) == (31, 6)
    assert env.weather_m._current_temp == temp[31 * 24 + 6 - 1]
    for _ in range(4):
        env.step({"agent_ls": 1, "agent_dc": 1, "agent_bat": 2})
    assert (env.t_m.day, env.t_m.hour) == (31, 7)
    assert env.weather_m._current_temp == temp[31 * 24 + 7 - 1]


def test_sustaindc_default_clock_is_legacy():
    env = SustainDC(dict(_ENV_CONFIG, weather={"randomize": False}))
    assert env.weather_m.clock == "legacy"
    reference = Weather_Manager(location=_WEATHER, randomize=False)
    assert np.array_equal(env.weather_m.original_temp_data, reference.original_temp_data)


if __name__ == "__main__":
    sys.exit(1 if run_module_tests(globals()) else 0)
