"""Sourced air-cooled chilled-water plant (cooling_plant.model: sourced).

Expected values are recomputed here from the published coefficients so the
tests do not read the implementation's constants:
- chiller curves: openstudio-standards ashrae_90_1.curves.json,
  AirCooled_Chiller_2010_PathA_CAPFT / _EIRFT and
  AirCooled_Chiller_AllCapacities_2004_2010_EIRFPLR (Dick Lord, 2010);
- reference COP: 90.1-2019 Path A air-cooled minimum EER 10.1 Btu/Wh;
- part-load cycling and false loading: EnergyPlus Chiller:Electric:EIR with
  the IDD defaults minimum PLR 0.1 and minimum unloading ratio 0.2;
- CRAH fan: 20 F supply-air rise, W/cfm basis, Single Zone VAV fan curve;
- pump: Appendix G 22 W/gpm, 44/56 F chilled water, VSD with DP reset curve;
- dry cooler: 90.1-2019 dry-cooler minimum 4.5 gpm/hp, EnergyPlus
  single-speed fluid-cooler fan cycling.
"""
import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests._harness import run_module_tests
import envs.sourced_cooling_plant as scp
from envs.electrical_losses import electrical_loss
from utils.make_envs_pyenv import make_dc_pyeplus_env

_REPO_ROOT = Path(__file__).resolve().parent.parent
CAP = (1.0433825, 0.0407073, 0.0004506, -0.0041514, -8.86e-05, -0.0003467)
EIR = (0.5961915, -0.0099496, 0.0007888, 0.0004506, 0.0004875, -0.0007623)
COP_REF = 10.1 / 3.412141633
CHW_APPROACH_K = 11.0 * 5.0 / 9.0      # 55 F supply air minus 44 F chilled water
CHW_DELTA_K = 12.0 * 5.0 / 9.0         # 44/56 F chilled water
EFFECTIVENESS = (56.0 - 44.0) / (56.0 - 35.0)
CFM_PER_KW = 3412.14163 / (1.08 * 20.0)
GPM_PER_KW = 3412.14163 / (500.0 * 12.0)
TON_W = 3516.85284


def _bq(c, x, y):
    x = min(max(x, 5.0), 10.0)
    y = min(max(y, 12.7), 51.67)
    return c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y


def _eirfplr(p):
    p = min(max(p, 0.0), 1.0)
    return 0.141 + 0.655 * p + 0.203 * p * p


def _fan_curve(f):
    return 0.027827882 + 0.026583195 * f - 0.0870687 * f * f + 1.03091975 * f ** 3


def _pump_curve(f):
    return 0.0205 * f + 0.4101 * f * f + 0.5753 * f ** 3


def _close(a, b, rel=1e-9, abs_tol=1e-6):
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def _design(**overrides):
    values = dict(n_chillers=3, chiller_ref_cap_w=1_000_000.0, design_coil_w=2_500_000.0,
                  design_it_w=2_200_000.0, design_server_airflow_m3s=100.0,
                  crah_fan_w_per_cfm=0.75, dry_cooler_fan_full_w=235_000.0,
                  design_ambient_c=33.0)
    values.update(overrides)
    return scp.PlantDesign(**values)


def _crah_w(design, flow_fraction):
    f = min(max(flow_fraction, 0.1), 1.0)
    return design.crah_fan_w_per_cfm * CFM_PER_KW * design.design_it_w / 1e3 * _fan_curve(f)


# --- curves -----------------------------------------------------------------

def test_capacity_and_eir_curves_are_one_at_the_ahri_rating_point():
    assert abs(scp.capft(6.67, 35.0) - 1.000176) < 1e-6
    assert abs(scp.eirft(6.67, 35.0) - 0.99992) < 1e-6
    assert abs(scp.eirfplr(1.0) - 0.999) < 1e-12


def test_curves_match_hand_values_off_the_rating_point():
    assert abs(scp.capft(10.0, 12.7) - 1.384472) < 1e-6
    assert abs(scp.eirft(10.0, 12.7) - 0.563115) < 1e-6
    assert abs(scp.capft(5.0, 51.67) - 0.717568) < 1e-6
    assert abs(scp.eirft(5.0, 51.67) - 1.694028) < 1e-6
    assert abs(scp.eirfplr(0.5) - 0.51925) < 1e-12


def test_curve_inputs_are_clamped_to_their_published_bounds():
    assert scp.capft(3.0, 0.0) == scp.capft(5.0, 12.7)
    assert scp.eirft(15.0, 60.0) == scp.eirft(10.0, 51.67)
    assert scp.eirfplr(1.5) == scp.eirfplr(1.0)
    assert scp.eirfplr(-0.1) == scp.eirfplr(0.0)


def test_reference_cop_is_the_path_a_air_cooled_minimum():
    assert abs(scp.COP_REF - COP_REF) < 1e-9
    assert abs(scp.COP_REF - 2.96) < 1e-3


# --- one chiller ------------------------------------------------------------

def test_full_load_power_is_available_capacity_over_cop_times_curves():
    ref = 1_000_000.0
    avail = ref * _bq(CAP, 6.67, 35.0)
    assert _close(scp.chiller_available_w(ref, 6.67, 35.0), avail)
    expected = avail / COP_REF * _eirfplr(1.0) * _bq(EIR, 6.67, 35.0)
    assert _close(scp.eir_chiller_power_w(avail, ref, 6.67, 35.0), expected)


def test_load_above_capacity_is_capped_at_plr_one():
    ref = 1_000_000.0
    full = scp.eir_chiller_power_w(scp.chiller_available_w(ref, 8.0, 30.0), ref, 8.0, 30.0)
    assert _close(scp.eir_chiller_power_w(5e6, ref, 8.0, 30.0), full)


def test_low_load_cycles_below_min_plr_and_false_loads_below_min_unload():
    ref = 1_000_000.0
    avail = ref * _bq(CAP, 8.0, 30.0)
    eirft = _bq(EIR, 8.0, 30.0)
    cycling = scp.eir_chiller_power_w(0.05 * avail, ref, 8.0, 30.0)
    assert _close(cycling, avail / COP_REF * _eirfplr(0.2) * eirft * 0.5)
    false_loaded = scp.eir_chiller_power_w(0.15 * avail, ref, 8.0, 30.0)
    at_min_unload = scp.eir_chiller_power_w(0.20 * avail, ref, 8.0, 30.0)
    assert _close(false_loaded, at_min_unload)
    assert _close(at_min_unload, avail / COP_REF * _eirfplr(0.2) * eirft)


def test_zero_load_draws_no_chiller_power():
    assert scp.eir_chiller_power_w(0.0, 1_000_000.0, 8.0, 30.0) == 0.0


def test_prm_chiller_count_rule():
    cases = {250: 1, 299: 1, 301: 2, 450: 2, 599: 2, 601: 2, 1000: 2, 1599: 2,
             1601: 3, 2022: 3, 2399: 3, 2500: 4}
    for tons, count in cases.items():
        assert scp.prm_chiller_count(tons * TON_W) == count, (tons, count)


# --- fans and pumps -----------------------------------------------------------

def test_crah_fan_power_follows_the_vav_curve_on_a_w_per_cfm_basis():
    design_kw = 1000.0
    design_w = 0.75 * CFM_PER_KW * design_kw
    power, clamped = scp.crah_fan_power_w(1.0, design_kw * 1e3, 0.75)
    assert _close(power, design_w * _fan_curve(1.0)) and not clamped
    power, clamped = scp.crah_fan_power_w(0.5, design_kw * 1e3, 0.75)
    assert _close(power, design_w * _fan_curve(0.5)) and not clamped
    assert abs(_fan_curve(0.5) - 0.14821727325) < 1e-12


def test_crah_fan_flow_outside_the_curve_range_is_clamped_and_reported():
    low, low_clamped = scp.crah_fan_power_w(0.05, 1e6, 0.75)
    high, high_clamped = scp.crah_fan_power_w(1.2, 1e6, 0.75)
    assert low_clamped and high_clamped
    assert _close(low, scp.crah_fan_power_w(0.1, 1e6, 0.75)[0])
    assert _close(high, scp.crah_fan_power_w(1.0, 1e6, 0.75)[0])


def test_pump_power_uses_22_w_per_gpm_and_the_dp_reset_curve():
    design_w = 22.0 * GPM_PER_KW * 1000.0
    assert _close(scp.pump_power_w(1.0, 1e6), design_w * _pump_curve(1.0))
    assert _close(scp.pump_power_w(0.5, 1e6), design_w * _pump_curve(0.5))
    assert abs(_pump_curve(0.5) - 0.1846875) < 1e-12


def test_chilled_water_supply_tracks_the_crah_supply_setpoint():
    assert _close(scp.chw_supply_temp_c(18.0), 18.0 - CHW_APPROACH_K)


# --- plant ------------------------------------------------------------------

def test_crah_fan_heat_is_added_to_the_coil_load():
    design = _design()
    result = scp.evaluate_plant(design, 18.0, 30.0, 2_000_000.0, 50.0)
    assert _close(result.crah_fan_w, _crah_w(design, 0.5))
    assert _close(result.coil_load_w, 2_000_000.0 + result.crah_fan_w)
    assert _close(result.crah_flow_fraction, 0.5) and not result.crah_flow_clamped


def test_cold_outdoor_air_carries_the_whole_load_on_free_cooling():
    design = _design()
    result = scp.evaluate_plant(design, 18.0, 1.67, 2_000_000.0, 100.0)
    coil = result.coil_load_w
    t_chws = 18.0 - CHW_APPROACH_K
    t_chwr = t_chws + CHW_DELTA_K
    q_full = EFFECTIVENESS * coil / CHW_DELTA_K * (t_chwr - 1.67)
    assert q_full > coil
    assert result.economizer_on and result.chillers_running == 0
    assert result.chiller_power_w == 0.0 and result.unmet_cooling_w == 0.0
    assert result.free_cooling_fraction == 1.0
    assert _close(result.dry_cooler_fan_w, design.dry_cooler_fan_full_w * coil / q_full)
    assert _close(result.chw_supply_c, t_chws) and _close(result.chw_return_c, t_chwr)


def test_mild_outdoor_air_splits_the_load_and_auto_takes_the_cheaper_mode():
    design = _design()
    on = scp.evaluate_plant(design, 18.0, 12.0, 2_000_000.0, 100.0, economizer='on')
    off = scp.evaluate_plant(design, 18.0, 12.0, 2_000_000.0, 100.0, economizer='off')
    auto = scp.evaluate_plant(design, 18.0, 12.0, 2_000_000.0, 100.0)
    coil = on.coil_load_w
    t_chwr = 18.0 - CHW_APPROACH_K + CHW_DELTA_K
    q_full = EFFECTIVENESS * coil / CHW_DELTA_K * (t_chwr - 12.0)
    assert 0.0 < q_full < coil
    assert on.economizer_on and _close(on.free_cooling_w, q_full)
    assert _close(on.dry_cooler_fan_w, design.dry_cooler_fan_full_w)
    t_curve = min(18.0 - CHW_APPROACH_K, 10.0)
    avail = design.chiller_ref_cap_w * _bq(CAP, t_curve, 12.0)
    load = coil - q_full
    running = math.ceil(load / avail)
    expected_chiller = running * avail / COP_REF * _eirfplr(load / running / avail) \
        * _bq(EIR, t_curve, 12.0)
    assert on.chillers_running == running and _close(on.chiller_power_w, expected_chiller)
    assert not off.economizer_on and off.dry_cooler_fan_w == 0.0 and off.free_cooling_w == 0.0
    cheaper = on if on.chiller_power_w + on.dry_cooler_fan_w < \
        off.chiller_power_w + off.dry_cooler_fan_w else off
    assert auto == cheaper


def test_warm_outdoor_air_disables_the_economizer():
    result = scp.evaluate_plant(_design(), 18.0, 25.0, 2_000_000.0, 100.0)
    assert not result.economizer_on and result.free_cooling_w == 0.0
    assert result.dry_cooler_fan_w == 0.0 and result.chillers_running >= 1
    forced = scp.evaluate_plant(_design(), 18.0, 25.0, 2_000_000.0, 100.0, economizer='on')
    assert forced == result


def test_staging_runs_the_fewest_chillers_at_equal_plr():
    design = _design()
    avail = design.chiller_ref_cap_w * _bq(CAP, 10.0, 35.0)
    crah = _crah_w(design, 0.5)
    result = scp.evaluate_plant(design, 18.0, 35.0, 1.5 * avail - crah, 50.0)
    assert result.chillers_running == 2 and _close(result.chiller_plr, 0.75)
    expected = 2 * avail / COP_REF * _eirfplr(0.75) * _bq(EIR, 10.0, 35.0)
    assert _close(result.chiller_power_w, expected)
    assert result.unmet_cooling_w == 0.0
    assert _close(result.available_cooling_w, 3 * avail)


def test_overload_reports_unmet_cooling_and_caps_plr_at_one():
    design = _design()
    avail = design.chiller_ref_cap_w * _bq(CAP, 10.0, 35.0)
    crah = _crah_w(design, 1.0)
    result = scp.evaluate_plant(design, 18.0, 35.0, 3.5 * avail - crah, 100.0)
    assert result.chillers_running == 3 and result.chiller_plr == 1.0
    assert _close(result.unmet_cooling_w, 0.5 * avail, rel=1e-9, abs_tol=1e-3)
    expected = 3 * avail / COP_REF * _eirfplr(1.0) * _bq(EIR, 10.0, 35.0)
    assert _close(result.chiller_power_w, expected)


def test_low_load_holds_chilled_water_flow_at_25_percent():
    design = _design()
    result = scp.evaluate_plant(design, 18.0, 30.0, 200_000.0, 10.0)
    load_fraction = result.coil_load_w / design.design_coil_w
    assert load_fraction < 0.25
    assert _close(result.chw_flow_fraction, 0.25)
    assert _close(result.pump_w, 22.0 * GPM_PER_KW * design.design_coil_w / 1e3 * _pump_curve(0.25))
    assert _close(result.chw_return_c - result.chw_supply_c, CHW_DELTA_K * load_fraction / 0.25)


def test_hvac_tuple_maps_into_the_dc_gym_slots():
    result = scp.evaluate_plant(_design(), 18.0, 30.0, 2_000_000.0, 80.0)
    assert result.hvac_tuple() == (result.crah_fan_w, result.dry_cooler_fan_w, result.coil_load_w,
                                   result.chiller_power_w, result.pump_w, 0.0)


def test_warmer_chilled_water_lowers_chiller_power_until_the_curve_bound():
    design = _design()
    power = {sp: scp.evaluate_plant(design, sp, 30.0, 2_000_000.0, 100.0).chiller_power_w
             for sp in (15.0, 16.0, 20.0, 21.0)}
    assert power[15.0] > power[16.0]
    # Chilled water above 10 C is outside the published curve; benefit saturates.
    assert power[20.0] == power[21.0]


def test_hotter_outdoor_air_raises_chiller_power():
    design = _design()
    warm = scp.evaluate_plant(design, 18.0, 25.0, 2_000_000.0, 100.0).chiller_power_w
    hot = scp.evaluate_plant(design, 18.0, 35.0, 2_000_000.0, 100.0).chiller_power_w
    assert hot > warm


def test_invalid_economizer_mode_is_rejected():
    try:
        scp.evaluate_plant(_design(), 18.0, 30.0, 1e6, 50.0, economizer='maybe')
    except ValueError:
        return
    raise AssertionError('accepted an unknown economizer mode')


# --- factory and env --------------------------------------------------------

_ENVS = {}


def _env(plant, mw=10.0):
    key = (repr(plant), mw)
    if key not in _ENVS:
        kwargs = {} if plant is None else {'cooling_plant': plant}
        env, _ = make_dc_pyeplus_env(dc_config_file='dc_config.json', location='QC',
                                     datacenter_capacity_mw=mw, facility_sizing_mode='scaling',
                                     **kwargs)
        _ENVS[key] = env
    return _ENVS[key]


def test_sourced_design_meets_full_load_at_design_ambient_for_every_setpoint():
    env = _env({'model': 'sourced'})
    design = env.DC_Config.cooling_plant_design
    assert design.design_ambient_c == 33.0
    worst = 0.0
    for sp in sorted(set(np.round(np.arange(15.0, 21.6 + 1e-9, 0.1), 6)) | {21.6}):
        cpu, fan, _ = env.dc.compute_datacenter_IT_load_outlet_temp(
            ITE_load_pct_list=[100.0] * env.DC_Config.NUM_RACKS, CRAC_setpoint=float(sp))
        airflow = sum(rack.get_total_rack_fan_v() for rack in env.dc.racks_list)
        result = scp.evaluate_plant(design, float(sp), 33.0, sum(cpu) + sum(fan), airflow)
        assert result.unmet_cooling_w <= 1e-6 * result.coil_load_w, sp
        worst = max(worst, result.coil_load_w / result.available_cooling_w)
    assert worst > 0.999


def test_sourced_design_uses_the_prm_chiller_count():
    design = _env({'model': 'sourced'}).DC_Config.cooling_plant_design
    total = design.n_chillers * design.chiller_ref_cap_w
    assert design.n_chillers == scp.prm_chiller_count(total)
    assert design.n_chillers == 3


def test_sourced_ranges_and_power_bounds_equal_legacy():
    legacy, sourced = _env(None), _env({'model': 'sourced'})
    assert repr(legacy.ranges) == repr(sourced.ranges)
    assert (legacy.power_lb_kW, legacy.power_ub_kW) == (sourced.power_lb_kW, sourced.power_ub_kW)


_PLANT_SIZED = {'model': 'sourced', 'sizing_hvac': 'plant'}
_HVAC_RANGE = 'Facility Total HVAC Electricity Demand Rate(Whole Building)'
_TOTAL_RANGE = 'Facility Total Electricity Demand Rate(Whole Building)'


def _design_day(env):
    """{setpoint: (IT W, sourced HVAC W)} at full load and the 33 C design
    ambient over the sizing grid, under the env's own plant design."""
    design = env.DC_Config.cooling_plant_design
    rows = {}
    for sp, it_w, airflow in scp.sizing_points(env.DC_Config, 15.0, 21.6):
        r = scp.evaluate_plant(design, sp, 33.0, it_w, airflow)
        assert r.unmet_cooling_w <= 1e-6 * r.coil_load_w, sp
        rows[sp] = (it_w, r.crah_fan_w + r.dry_cooler_fan_w + r.chiller_power_w + r.pump_w)
    return rows


def _worst(rows):
    return max(rows, key=lambda sp: sum(rows[sp]))


def test_plant_sizing_meets_the_rating_with_the_runtime_plant():
    env = _env(_PLANT_SIZED)
    rows = _design_day(env)
    sp = _worst(rows)
    it_w, hvac_w = rows[sp]
    assert abs(it_w + hvac_w - 10e6) / 10e6 <= 0.02, it_w + hvac_w
    meta = env.sizing_metadata
    assert meta['sizing_hvac'] == 'plant'
    assert meta['crac_setpoint_c'] == sp
    assert _close(meta['achieved_mw'], (it_w + hvac_w) / 1e6)
    assert _close(meta['it_mw'], it_w / 1e6)
    assert _close(meta['hvac_mw'], hvac_w / 1e6)


def test_legacy_sizing_overshoots_the_rating_under_the_runtime_plant():
    # Characterizes why the option exists: legacy HVAC sizing leaves the
    # sourced facility more than 5% over its rating on the design day.
    rows = _design_day(_env({'model': 'sourced'}))
    assert sum(rows[_worst(rows)]) > 1.05 * 10e6


def test_plant_sizing_bounds_cover_the_runtime_plant():
    env = _env(_PLANT_SIZED)
    rows = _design_day(env)
    worst_hvac = max(hvac_w for _, hvac_w in rows.values())
    assert _close(env.ranges[_HVAC_RANGE][1], 1.1 * worst_hvac, rel=1e-12)
    worst_total = sum(rows[_worst(rows)])
    assert env.ranges[_TOTAL_RANGE][1] >= worst_total
    assert env.power_ub_kW * 1e3 >= worst_total


def test_sizing_hvac_legacy_is_the_default():
    default = _env({'model': 'sourced'})
    explicit = _env({'model': 'sourced', 'sizing_hvac': 'legacy'})
    assert repr(default.ranges) == repr(explicit.ranges)
    assert default.sizing_metadata == explicit.sizing_metadata
    assert 'sizing_hvac' not in default.sizing_metadata
    assert default.DC_Config.NUM_RACKS == explicit.DC_Config.NUM_RACKS


def test_plant_sizing_with_the_legacy_plant_changes_nothing():
    # Under the legacy model the runtime plant is the legacy HVAC, which
    # legacy sizing already uses.
    legacy, opted = _env(None), _env({'model': 'legacy', 'sizing_hvac': 'plant'})
    assert repr(legacy.ranges) == repr(opted.ranges)
    assert legacy.sizing_metadata == opted.sizing_metadata
    assert legacy.DC_Config.NUM_RACKS == opted.DC_Config.NUM_RACKS


def test_plant_sizing_counts_electrical_losses_on_the_full_stack():
    plant = {'model': 'sourced', 'sizing_hvac': 'plant', 'server_airflow': 'ashrae_2011_upper'}
    electrical = {'model': 'sourced', 'ups': 'double_conversion', 'capacity_factor': 1.0}
    env, _ = make_dc_pyeplus_env(dc_config_file='dc_config.json', location='QC',
                                 datacenter_capacity_mw=10.0, facility_sizing_mode='scaling',
                                 cooling_plant=plant, electrical=electrical)
    rows = _design_day(env)
    design = env.DC_Config.electrical_design
    totals = {sp: it_w + hvac_w + electrical_loss(design, it_w).total_w
              for sp, (it_w, hvac_w) in rows.items()}
    sp = max(totals, key=totals.get)
    assert abs(totals[sp] - 10e6) / 10e6 <= 0.02, totals[sp]
    meta = env.sizing_metadata
    assert meta['crac_setpoint_c'] == sp
    assert _close(meta['achieved_mw'], totals[sp] / 1e6)
    assert _close(meta['achieved_mw'],
                  meta['it_mw'] + meta['hvac_mw'] + meta['electrical_overhead_mw'])


def test_unknown_sizing_hvac_is_rejected():
    for bad in ('nameplate', None, 1):
        try:
            scp.resolve_cooling_plant({'model': 'sourced', 'sizing_hvac': bad})
        except ValueError:
            continue
        raise AssertionError(f'accepted sizing_hvac {bad!r}')


def _run(env, steps):
    env.reset()
    rows = []
    for action, load, ambient in steps:
        env.set_shifted_wklds(load)
        env.set_ambient_temp(ambient, ambient)
        peek = env.peek_total_power_kw(action, load)
        obs, *_ = env.step(action)
        rows.append((peek, np.asarray(obs).tolist(), dict(env.info)))
    return rows


_STEPS = [(0, 0.5, 20.0), (0, 1.0, 33.0), (2, 0.0, -10.0), (1, 0.3, 5.0), (2, 0.8, 25.0),
          (2, 0.8, 25.0), (2, 0.8, 25.0), (2, 1.0, 30.0), (2, 1.0, 30.0), (0, 0.2, 15.0)]


def test_explicit_legacy_cooling_plant_matches_the_default():
    default, explicit = _env(None, mw=1.0), _env({'model': 'legacy'}, mw=1.0)
    assert explicit.DC_Config.cooling_plant_design is None
    assert repr(_run(default, _STEPS)) == repr(_run(explicit, _STEPS))


def test_unknown_cooling_plant_settings_are_rejected():
    for plant in ({'model': 'magic'}, {'model': 'sourced', 'bogus': 1},
                  {'model': 'sourced', 'crah_fan_w_per_cfm': -1.0},
                  {'model': 'sourced', 'crah_fan_w_per_cfm': True},
                  {'model': 'sourced', 'dry_cooler_fan_basis': 'guess'}, 'sourced'):
        try:
            make_dc_pyeplus_env(dc_config_file='dc_config.json', location='QC',
                                datacenter_capacity_mw=1.0, facility_sizing_mode='scaling',
                                cooling_plant=plant)
        except ValueError:
            continue
        raise AssertionError(f'accepted {plant!r}')


_SOURCED_KEYS = {'dc_crah_fan_power_kW', 'dc_economizer_fan_power_kW', 'dc_economizer_on',
                 'dc_free_cooling_fraction', 'dc_crah_flow_fraction', 'dc_crah_flow_clamped',
                 'dc_chillers_running', 'dc_chiller_plr', 'dc_chw_supply_temp_c',
                 'dc_chw_return_temp_c', 'dc_chw_flow_fraction'}


def test_sourced_step_is_self_consistent_and_peek_matches_the_step():
    env = _env({'model': 'sourced'})
    design = env.DC_Config.cooling_plant_design
    for peek, _, info in _run(env, _STEPS):
        assert _close(peek, info['dc_total_power_kW'], rel=1e-12)
        hvac = (info['dc_crah_fan_power_kW'] + info['dc_CT_total_power_kW']
                + info['dc_Compressor_total_power_kW'] + info['dc_CW_pump_power_kW']
                + info['dc_CT_pump_power_kW'])
        assert _close(info['dc_HVAC_total_power_kW'], hvac, rel=1e-12)
        assert _close(info['dc_total_power_kW'],
                      info['dc_ITE_total_power_kW'] + info['dc_HVAC_total_power_kW'], rel=1e-12)
        assert info['dc_economizer_fan_power_kW'] == info['dc_CT_total_power_kW']
        # Every step is at or below the 33 C sizing ambient, so the plant keeps up.
        assert info['dc_cooling_capacity_exceeded'] == 0.0
        assert info['dc_steady_state_thermal_valid'] == 1.0
        assert 0 <= info['dc_chillers_running'] <= design.n_chillers


def test_sourced_info_keys_appear_only_in_sourced_mode():
    legacy_info = _run(_env(None), _STEPS[:1])[0][2]
    sourced_info = _run(_env({'model': 'sourced'}), _STEPS[:1])[0][2]
    assert not (_SOURCED_KEYS & set(legacy_info))
    assert _SOURCED_KEYS <= set(sourced_info)
    assert set(sourced_info) - _SOURCED_KEYS == set(legacy_info)


def test_sourced_cold_weather_runs_on_free_cooling():
    env = _env({'model': 'sourced'})
    info = _run(env, [(1, 0.5, -10.0)])[0][2]
    assert info['dc_free_cooling_fraction'] == 1.0
    assert info['dc_Compressor_total_power_kW'] == 0.0
    assert info['dc_chillers_running'] == 0


def test_env_config_merges_and_validates_cooling_plant():
    from sustaindc_env import EnvConfig
    assert EnvConfig({})['cooling_plant'] == {
        'model': 'legacy', 'crah_fan_w_per_cfm': 0.75, 'dry_cooler_fan_basis': 'code_minimum',
        'server_airflow': 'legacy', 'sizing_hvac': 'legacy',
        'heat_rejection': 'dry_cooler', 'cycles_of_concentration': 3.0,
        'setpoint_step': 'escalating'}
    merged = EnvConfig({'cooling_plant': {'model': 'sourced'}})['cooling_plant']
    assert merged['model'] == 'sourced' and merged['crah_fan_w_per_cfm'] == 0.75
    for bad in ({'bogus': 1}, {'model': 'magic'}, 'sourced',
                {'model': 'sourced', 'crah_fan_w_per_cfm': 0.0},
                {'model': 'sourced', 'crah_fan_w_per_cfm': float('nan')},
                {'model': 'sourced', 'dry_cooler_fan_basis': 'guess'}):
        try:
            EnvConfig({'cooling_plant': bad})
        except ValueError:
            continue
        raise AssertionError(f'accepted {bad!r}')


def test_sustaindc_passes_cooling_plant_to_the_dc_env():
    from sustaindc_env import EnvConfig, SustainDC
    config = yaml.safe_load((_REPO_ROOT / 'harl/configs/envs_cfgs/sustaindc.yaml').read_text())
    config['cooling_plant'] = {'model': 'sourced', 'crah_fan_w_per_cfm': 0.5}
    env = SustainDC(EnvConfig(config))
    design = env.dc_env.DC_Config.cooling_plant_design
    assert design is not None and design.crah_fan_w_per_cfm == 0.5
    default_env = SustainDC(EnvConfig(yaml.safe_load(
        (_REPO_ROOT / 'harl/configs/envs_cfgs/sustaindc.yaml').read_text())))
    assert default_env.dc_env.DC_Config.cooling_plant_design is None


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
