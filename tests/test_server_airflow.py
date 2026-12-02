"""Sourced server airflow versus inlet temperature (cooling_plant.server_airflow).

Expected values come from ASHRAE TC 9.9, 2011 Thermal Guidelines for Data
Processing Environments white paper, Figure 4 "Server Air Flowrate Increase
vs Ambient Temperature Increase": the lower and upper edges of the band,
read from the figure's vector polylines at 1 C steps, plus the temperature
where each edge leaves 1.0. The figure gives a relative airflow increase
only, so the option keeps the legacy 16 C airflow-versus-utilization curve
as the reference and multiplies it by the figure's increase.
"""
import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests._harness import run_module_tests
import envs.datacenter as DataCenter
import envs.sourced_cooling_plant as scp
from utils.dc_config_reader import DC_Config
from utils.make_envs_pyenv import make_dc_pyeplus_env

_REPO_ROOT = Path(__file__).resolve().parent.parent
UPPER = {16: 1.0000, 17: 1.0000, 18: 1.0000, 19: 1.0084, 20: 1.0415,
         21: 1.0824, 22: 1.1311, 23: 1.1870, 24: 1.2516, 25: 1.3239,
         26: 1.4044, 27: 1.4936, 28: 1.5911, 29: 1.6973, 30: 1.8131,
         31: 1.9371, 32: 2.0706, 33: 2.2139, 34: 2.3667, 35: 2.5284}
LOWER = {16: 1.0000, 17: 1.0013, 18: 1.0045, 19: 1.0088, 20: 1.0136,
         21: 1.0198, 22: 1.0270, 23: 1.0350, 24: 1.0440, 25: 1.0545,
         26: 1.0660, 27: 1.0783, 28: 1.0920, 29: 1.1068, 30: 1.1231,
         31: 1.1404, 32: 1.1589, 33: 1.1790, 34: 1.2001, 35: 1.2226}
UPPER_KNEE_C = 18.710
LOWER_KNEE_C = 16.645
# Legacy dc_config fan fields, shared by all shipped dc_config*.json files.
RATIO_LB = (0.01, 0.225)
RATIO_UB = (0.225, 1.0)
FULL_LOAD_V = 0.051
REF_P = 10.0
INLET_RANGE = (16.0, 28.0)
LOADS = (0.0, 33.0, 60.0, 100.0)
# A 1e-4 multiplier tolerance at the full-load 16 C ratio.
V_ATOL = FULL_LOAD_V * RATIO_LB[1] * 2e-4
FAN_ATOL_PER_SERVER = REF_P * RATIO_LB[1] * 2e-4


def _flow(model, temp_c):
    from envs.server_airflow import flow_multiplier
    return flow_multiplier(model, temp_c)


def _utilization_fraction(load_pct):
    return min(max((load_pct - 25.0) / 75.0, 0.0), 1.0)


def _legacy_ratio(temp_c, load_pct):
    slope = (RATIO_UB[0] - RATIO_LB[0]) / (INLET_RANGE[1] - INLET_RANGE[0])
    low = slope * temp_c + RATIO_UB[0] - slope * INLET_RANGE[1]
    high = RATIO_LB[1] + (RATIO_UB[1] - RATIO_LB[1]) * (
        (temp_c - INLET_RANGE[0]) / (INLET_RANGE[1] - INLET_RANGE[0]))
    return min(max(low + (high - low) * _utilization_fraction(load_pct), 0.0), 1.0)


def _sourced_ratio(table, temp_c, load_pct):
    base = RATIO_LB[0] + (RATIO_LB[1] - RATIO_LB[0]) * _utilization_fraction(load_pct)
    return min(max(base * table(temp_c), 0.0), 1.0)


def _upper(temp_c):
    xs = [16.0, UPPER_KNEE_C] + [float(t) for t in range(19, 36)]
    ys = [1.0, 1.0] + [UPPER[t] for t in range(19, 36)]
    return float(np.interp(temp_c, xs, ys))


def _lower(temp_c):
    xs = [16.0, LOWER_KNEE_C] + [float(t) for t in range(17, 36)]
    ys = [1.0, 1.0] + [LOWER[t] for t in range(17, 36)]
    return float(np.interp(temp_c, xs, ys))


def _config(server_airflow=None):
    config = DC_Config(dc_config_file='dc_config.json')
    if server_airflow is not None:
        config.server_airflow = server_airflow
    return config


def _rack(config):
    return DataCenter.Rack(config.RACK_CPU_CONFIG[0], max_W_per_rack=config.MAX_W_PER_RACK,
                           rack_config=config)


def _raises(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


_ENV_CACHE = {}


def _env(plant):
    key = repr(sorted(plant.items()))
    if key not in _ENV_CACHE:
        _ENV_CACHE[key], _ = make_dc_pyeplus_env(
            dc_config_file='dc_config.json', location='QC', datacenter_capacity_mw=10.0,
            facility_sizing_mode='scaling', cooling_plant=plant)
    return _ENV_CACHE[key]


def test_shipped_fan_fields_match_the_test_constants():
    config = _config()
    assert tuple(config.IT_FAN_AIRFLOW_RATIO_LB) == RATIO_LB
    assert tuple(config.IT_FAN_AIRFLOW_RATIO_UB) == RATIO_UB
    assert config.IT_FAN_FULL_LOAD_V == FULL_LOAD_V
    assert config.ITFAN_REF_P == REF_P and config.ITFAN_REF_V_RATIO == 1.0
    assert tuple(config.INLET_TEMP_RANGE) == INLET_RANGE


def test_defaults_keep_the_legacy_server_airflow():
    from envs.server_airflow import SERVER_AIRFLOW_MODELS
    from sustaindc_env import EnvConfig
    assert SERVER_AIRFLOW_MODELS == ('legacy', 'ashrae_2011_upper', 'ashrae_2011_lower')
    assert scp.COOLING_PLANT_DEFAULTS['server_airflow'] == 'legacy'
    assert scp.resolve_cooling_plant(None)['server_airflow'] == 'legacy'
    assert EnvConfig({})['cooling_plant']['server_airflow'] == 'legacy'
    merged = scp.resolve_cooling_plant({'server_airflow': 'ashrae_2011_lower'})
    assert merged['server_airflow'] == 'ashrae_2011_lower' and merged['model'] == 'legacy'


def test_invalid_server_airflow_is_rejected():
    for bad in ('ashrae', 'ASHRAE_2011_UPPER', None, 1, True):
        assert _raises(scp.resolve_cooling_plant, {'server_airflow': bad}), bad


def test_multiplier_matches_figure_4_at_whole_degrees():
    for temp_c in range(16, 36):
        assert abs(_flow('ashrae_2011_upper', float(temp_c)) - UPPER[temp_c]) < 1e-4, temp_c
        assert abs(_flow('ashrae_2011_lower', float(temp_c)) - LOWER[temp_c]) < 1e-4, temp_c


def test_multiplier_is_flat_to_the_knee_and_linear_between_points():
    assert _flow('ashrae_2011_upper', 18.5) == 1.0
    assert _flow('ashrae_2011_upper', UPPER_KNEE_C) == 1.0
    assert _flow('ashrae_2011_lower', 16.3) == 1.0
    assert _flow('ashrae_2011_lower', LOWER_KNEE_C) == 1.0
    assert _flow('ashrae_2011_upper', 18.9) > 1.0
    assert _flow('ashrae_2011_lower', 16.8) > 1.0
    assert abs(_flow('ashrae_2011_upper', 22.5) - 1.15905) < 1e-4
    assert abs(_flow('ashrae_2011_lower', 22.5) - 1.0310) < 1e-4
    assert abs(_flow('ashrae_2011_upper', np.float64(24.25)) - _upper(24.25)) < 1e-4


def test_multiplier_rejects_out_of_domain_and_unknown_models():
    for temp_c in (15.99, 35.01, math.nan, math.inf, -math.inf):
        assert _raises(_flow, 'ashrae_2011_upper', temp_c), temp_c
    for model in ('legacy', 'ashrae', None):
        assert _raises(_flow, model, 22.0), model


def test_legacy_rack_matches_the_legacy_formula():
    for config in (_config(), _config('legacy')):
        rack = _rack(config)
        reference = _rack(_config())
        for temp_c in (18.8, 22.5, 26.9):
            for load in LOADS:
                cpu, fan = rack.compute_instantaneous_pwr_vecd(temp_c, load)
                ref_cpu, _ = reference.compute_instantaneous_pwr_vecd(temp_c, load)
                ratio = _legacy_ratio(temp_c, load)
                assert np.allclose(rack.v_fan_rack, FULL_LOAD_V * ratio, rtol=0, atol=1e-12)
                assert abs(fan - rack.num_CPUs * REF_P * ratio) < 1e-9
                assert cpu == ref_cpu


def test_upper_edge_rack_scales_the_16c_airflow_by_figure_4():
    rack = _rack(_config('ashrae_2011_upper'))
    legacy = _rack(_config())
    for temp_c in (16.0, 18.0, 19.0, 22.5, 26.0, 27.0):
        for load in LOADS:
            cpu, fan = rack.compute_instantaneous_pwr_vecd(temp_c, load)
            legacy_cpu, _ = legacy.compute_instantaneous_pwr_vecd(temp_c, load)
            ratio = _sourced_ratio(_upper, temp_c, load)
            assert np.allclose(rack.v_fan_rack, FULL_LOAD_V * ratio, rtol=0, atol=V_ATOL), (temp_c, load)
            assert abs(fan - rack.num_CPUs * REF_P * ratio) < rack.num_CPUs * FAN_ATOL_PER_SERVER, (temp_c, load)
            assert cpu == legacy_cpu


def test_lower_edge_rack_at_one_operating_point():
    rack = _rack(_config('ashrae_2011_lower'))
    rack.compute_instantaneous_pwr_vecd(22.5, 60.0)
    ratio = _sourced_ratio(_lower, 22.5, 60.0)
    assert np.allclose(rack.v_fan_rack, FULL_LOAD_V * ratio, rtol=0, atol=V_ATOL)
    assert not np.allclose(rack.v_fan_rack, FULL_LOAD_V * _sourced_ratio(_upper, 22.5, 60.0),
                           rtol=0, atol=V_ATOL)


def test_rack_rejects_a_reference_temperature_above_the_knee():
    config = _config('ashrae_2011_upper')
    config.INLET_TEMP_RANGE = [20.0, 28.0]
    assert _raises(_rack, config)
    config = _config('ashrae_2011_upper')
    config.server_airflow = 'bogus'
    assert _raises(_rack, config)


def test_factory_sizes_the_facility_with_the_sourced_airflow():
    legacy = _env({'model': 'sourced'})
    upper = _env({'model': 'sourced', 'server_airflow': 'ashrae_2011_upper'})
    assert getattr(legacy.DC_Config, 'server_airflow', 'legacy') == 'legacy'
    assert upper.DC_Config.server_airflow == 'ashrae_2011_upper'
    upper.dc.compute_datacenter_IT_load_outlet_temp([60.0] * upper.DC_Config.NUM_RACKS, 18.0)
    inlet = upper.dc.rackwise_inlet_temp[0]
    rack = upper.dc.racks_list[0]
    expected = FULL_LOAD_V * _sourced_ratio(_upper, inlet, 60.0)
    assert np.allclose(rack.v_fan_rack, expected, rtol=0, atol=V_ATOL)
    points = scp.sizing_points(upper.DC_Config, 15.0, 21.6)
    design = upper.DC_Config.cooling_plant_design
    assert math.isclose(design.design_server_airflow_m3s,
                        max(airflow for _, _, airflow in points), rel_tol=1e-12)
    servers = lambda env: sum(r.num_CPUs for r in env.dc.racks_list)
    assert servers(upper) > servers(legacy)


def test_legacy_plant_accepts_the_sourced_airflow():
    env = _env({'server_airflow': 'ashrae_2011_upper'})
    assert env.DC_Config.server_airflow == 'ashrae_2011_upper'
    assert env.DC_Config.cooling_plant_design is None


def test_sustaindc_passes_server_airflow_to_the_dc_env():
    from sustaindc_env import EnvConfig, SustainDC
    config = yaml.safe_load((_REPO_ROOT / 'harl/configs/envs_cfgs/sustaindc.yaml').read_text())
    config['cooling_plant'] = {'model': 'sourced', 'server_airflow': 'ashrae_2011_upper'}
    env = SustainDC(EnvConfig(config))
    assert env.dc_env.DC_Config.server_airflow == 'ashrae_2011_upper'


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
