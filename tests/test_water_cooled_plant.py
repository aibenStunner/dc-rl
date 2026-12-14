"""Water-cooled plant switch (cooling_plant.heat_rejection: dry_cooler | cooling_tower).

Expected values are recomputed here from the sources table of
reports/2026-12-12-water-cooled-plant-sources.md (row numbers in the comments), so the tests
do not read the implementation's constants:
- row 3: 90.1-2019 Table 6.8.1-3 Path A water-cooled centrifugal >= 600 tons, 0.560 kW/ton;
- rows 5, 6, 9: Lord 2010 capacity, efficiency and bicubic part-load curves, all three on the
  leaving condenser water temperature (option d), openstudio-standards ashrae_90_1.curves.json;
- rows 14, 15, 16, 17: tower fan 38.2 gpm/hp at nameplate hp (745.7 W), 0.682428 gpm per kW
  rejected at a 10 F range, approach 25.72 - 0.24 WB (F);
- rows 18, 19, 20: Handbook 0.4% evaporation wet bulb 23.5 C, approach 4.382 K;
- rows 22, 25: tower leaving water max(70 F, WB + approach), no cap;
- rows 23, 24: PNNL-26917 tower fan curve on load over capacity, floored at 0.2;
- rows 26, 27, 50: one constant-volume condenser pump per chiller, interlocked with it, 19 W/gpm on
  that chiller's share of the design condenser flow (row 26); whenever the economizer runs, its
  exchanger, on the condenser loop, takes the rest of the design flow (row 50) at 19 + 3 = 22 W/gpm
  (row 27); so the circulating flow is the running chillers' share, or the full design flow while
  the economizer runs, and zero with the tower off;
- rows 30, 33, 34: Addendum bu economizer, effectiveness (56 - 44) / (56 - 35), runs when the
  tower water is colder than the chilled-water return; free cooling is capped at what the tower
  water can supply, capacity rate x (return - (WB + approach)) (fix round 1, I2);
- rows 37 to 46: makeup = evaporation + drift + blowdown, h_fg 2429.784 kJ/kg, density
  995.603 kg/m3, drift 0.005% of the circulating condenser flow, blowdown = evaporation /
  (cycles - 1) - drift.
"""
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests._harness import run_module_tests
from tests import _plant_month
import envs.sourced_cooling_plant as scp
from utils.make_envs_pyenv import make_dc_pyeplus_env

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'water_cooled_plant' / 'default_month_digests.json'


def _wcp():
    return importlib.import_module('envs.water_cooled_plant')


# --- sourced numbers, written out independently of the implementation ---------------------

TON_W = 3516.85284
COP_REF = TON_W / 1000.0 / 0.560                                   # row 3
CAP = (0.7600172, 0.0147432, 0.0002144, 0.0207218, -0.0006425, 0.0008007)    # row 5
EIR = (0.6772577, 0.0117857, -0.0001967, 0.0014414, 0.0003005, -0.0006807)   # row 6
PLR_CURVE = (-0.1360532, 0.008642703, 3.855583e-06, 1.024034, 0.06047444,    # row 9
             -0.00894786, 0.0, 0.05706602, 0.0, 0.0)
RATING_CHWS_C = (44.0 - 32.0) * 5.0 / 9.0                          # AHRI 550/590, 44 F
RATING_LCT_C = (94.3 - 32.0) * 5.0 / 9.0                           # 94.3 F leaving condenser water
APPROACH_K = (25.72 - 0.24 * (23.5 * 9.0 / 5.0 + 32.0)) * 5.0 / 9.0    # rows 17, 18: 4.3822 K
FLOOR_C = (70.0 - 32.0) * 5.0 / 9.0                                # row 22: 21.11 C
RANGE_K = 10.0 * 5.0 / 9.0                                         # row 17: 10 F
GPM_PER_KW_REJECTED = 3412.14163 / (500.0 * 10.0)                  # row 16: 0.682428
LITRES_PER_GALLON = 3.785412                                       # row 47
FAN_GPM_PER_HP = 38.2                                              # row 14
HP_W = 745.7                                                       # row 15
TWR_FAN = (0.33162901, -0.88567609, 0.60556507, 0.9484823)         # row 23
PUMP_W_PER_GPM, ECONOMIZER_PUMP_W_PER_GPM = 19.0, 22.0             # rows 26, 27
ECONOMIZER_EFFECTIVENESS = (56.0 - 44.0) / (56.0 - 35.0)           # row 33
CHW_DELTA_K = 12.0 * 5.0 / 9.0
CHW_APPROACH_K = 11.0 * 5.0 / 9.0
H_FG_KJ_PER_KG = 2429.784                                          # row 39
DENSITY_KG_PER_M3 = 995.603                                        # row 41
DRIFT_FRACTION = 0.005 / 100.0                                     # row 43
STEP_S = 900.0
CFM_PER_KW = 3412.14163 / (1.08 * 20.0)
SIZING_WET_BULB_C = 26.24                                          # question 2 ruling


def _clamp(v, lo, hi):
    return min(max(v, lo), hi)


def _bq(c, x, y):
    x = _clamp(x, 5.0, 10.0)
    y = _clamp(y, 17.78, 46.11)
    return c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y


def _plr_curve(lct, plr):
    x = _clamp(lct, 31.13, 36.52)
    y = _clamp(plr, 0.19, 1.03)
    c = PLR_CURVE
    return (c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y
            + c[6] * x ** 3 + c[7] * y ** 3 + c[8] * x * x * y + c[9] * x * y * y)


def _tower_fan_curve(ratio):
    c = TWR_FAN
    return c[0] + c[1] * ratio + c[2] * ratio ** 2 + c[3] * ratio ** 3


def _chiller_w(load, ref, chws, lct):
    """One chiller's electric power, written out from the EIR model."""
    if load <= 0.0:
        return 0.0
    avail = ref * _bq(CAP, chws, lct)
    plr = min(load / avail, 1.0)
    cycling = plr / 0.1 if plr < 0.1 else 1.0
    return avail / COP_REF * _plr_curve(lct, max(plr, 0.2)) * _bq(EIR, chws, lct) * cycling


def _close(a, b, rel=1e-9, abs_tol=1e-6):
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def _raises(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError as error:
        return str(error)
    return None


def _design(**overrides):
    wcp = _wcp()
    values = dict(n_chillers=3, chiller_ref_cap_w=2_000_000.0, design_coil_w=5_000_000.0,
                  design_it_w=4_500_000.0, design_server_airflow_m3s=100.0,
                  crah_fan_w_per_cfm=0.75, design_wet_bulb_c=SIZING_WET_BULB_C,
                  tower_approach_k=APPROACH_K, tower_design_heat_w=6_000_000.0,
                  cycles_of_concentration=3.0)
    values.update(overrides)
    return wcp.WaterCooledPlantDesign(**values)


def _evaluate(design, sp, wb, it_w, airflow, **kwargs):
    return _wcp().evaluate_water_cooled_plant(design, sp, wb, it_w, airflow, **kwargs)


# --- Review Focus 1: the default plant -----------------------------------------------------

def _recorded():
    return json.loads(_FIXTURE.read_text())


def _assert_equals_recorded(result, recorded, label):
    assert result['steps'] == recorded['steps'], (label, result['steps'])
    got, want = set(result['digests']), set(recorded['digests'])
    assert got == want, f'{label}: info keys added {sorted(got - want)} removed {sorted(want - got)}'
    bad = [key for key in sorted(want) if result['digests'][key] != recorded['digests'][key]]
    assert not bad, f'{label}: {len(bad)} info values differ from the recorded plant, first {bad[:8]}'


def test_default_plant_is_byte_identical():
    # Recorded from the unchanged code on the Mac (tests/fixtures/water_cooled_plant): every
    # key of every interval's info, one January and ten July days, all-noop arm, seed 102.
    recorded = _recorded()
    for label, extra in (('key absent', None), ('dry_cooler', {'heat_rejection': 'dry_cooler'})):
        args = _plant_month.pipeline_env_args(extra)
        _assert_equals_recorded(_plant_month.run_month(args), recorded['january'], f'January, {label}')
        _assert_equals_recorded(
            _plant_month.run_month(args, init_day=recorded['july_first_ten_days']['init_day'],
                                   steps=recorded['july_first_ten_days']['steps']),
            recorded['july_first_ten_days'], f'July, {label}')


# --- Review Focus 2: water mass balance ----------------------------------------------------

def _hand_flows(design, result):
    """Hand calculation of the circulating condenser flow and the pump power from the design flow.

    One pump per chiller, 19 W/gpm on that chiller's share of the design flow (row 26). While the
    economizer runs its exchanger takes the rest of the design flow at 22 W/gpm (rows 27, 50). With
    nothing to reject the tower is off and both are zero.
    """
    if result.heat_rejected_w <= 0.0:
        return 0.0, 0.0
    flow = design.tower_design_heat_w / 1e3 * GPM_PER_KW_REJECTED                     # row 16
    chillers_gpm = result.chillers_running * flow / design.n_chillers
    exchanger_gpm = (flow - chillers_gpm) if result.economizer_on else 0.0
    return chillers_gpm + exchanger_gpm, (PUMP_W_PER_GPM * chillers_gpm
                                          + ECONOMIZER_PUMP_W_PER_GPM * exchanger_gpm)


def _water_expected(result, design):
    """Hand calculation of one interval's water from the heat the tower rejected.

    Drift is 0.005% of the circulating flow (row 43), which is the running chillers' share, or the
    whole design flow while the economizer runs.
    """
    evaporation = result.heat_rejected_w * STEP_S / (H_FG_KJ_PER_KG * 1e3) / DENSITY_KG_PER_M3 * 1e3
    flow_gpm, _ = _hand_flows(design, result)
    drift = DRIFT_FRACTION * flow_gpm * LITRES_PER_GALLON / 60.0 * STEP_S
    blowdown = max(0.0, evaporation / (design.cycles_of_concentration - 1.0) - drift)
    return evaporation, drift, blowdown


def test_makeup_water_balance():
    for cycles in (2.0, 3.0, 6.0):
        design = _design(cycles_of_concentration=cycles)
        for sp, wb, it_w, airflow, mode in ((18.0, 22.0, 4_000_000.0, 90.0, 'off'),
                                            (18.0, 12.0, 4_000_000.0, 90.0, 'on'),
                                            (21.0, -5.0, 3_000_000.0, 70.0, 'on'),
                                            (16.0, 26.24, 4_500_000.0, 100.0, 'off')):
            r = _evaluate(design, sp, wb, it_w, airflow, economizer=mode)
            evaporation, drift, blowdown = _water_expected(r, design)
            w = r.water
            assert _close(w.evaporation_l, evaporation, rel=1e-9), (cycles, wb)
            assert _close(w.drift_l, drift, rel=1e-9), (cycles, wb)
            assert _close(w.blowdown_l, blowdown, rel=1e-9), (cycles, wb)
            # Makeup equals evaporation plus drift plus blowdown (row 37).
            assert _close(w.makeup_l, w.evaporation_l + w.drift_l + w.blowdown_l, rel=1e-12)
            assert w.blowdown_l > 0.0
            # With blowdown above zero, makeup is evaporation times C / (C - 1).
            assert _close(w.makeup_l, w.evaporation_l * cycles / (cycles - 1.0), rel=1e-9)
            # Evaporation is heat rejected over the latent heat (row 38).
            assert _close(w.evaporation_l,
                          r.heat_rejected_w * STEP_S / (H_FG_KJ_PER_KG * 1e3) * 1e3 / DENSITY_KG_PER_M3,
                          rel=1e-12)


def test_blowdown_is_floored_at_zero_when_drift_exceeds_the_cycle_limit():
    # A tiny heat load against a large circulating flow: evaporation / (C - 1) is below drift.
    design = _design(tower_design_heat_w=60_000_000.0, design_coil_w=5_000_000.0)
    r = _evaluate(design, 18.0, 5.0, 100_000.0, 5.0, economizer='off')
    assert r.water.blowdown_l == 0.0
    assert _close(r.water.makeup_l, r.water.evaporation_l + r.water.drift_l, rel=1e-12)


def test_evaporation_matches_the_epa_rule_of_thumb():
    # EPA WaterSense: about 1.8 US gal per ton-hour; cooling-tower tons are about 1.25 chiller
    # tons (sources table, "Water use"). One tower ton-hour here is 12,000 Btu of rejected heat.
    kg = TON_W * 3600.0 / (H_FG_KJ_PER_KG * 1e3)
    gallons_per_chiller_ton_hour = 1.25 * kg / DENSITY_KG_PER_M3 * 1e3 / LITRES_PER_GALLON
    assert abs(gallons_per_chiller_ton_hour / 1.8 - 1.0) < 0.05
    design = _design()
    r = _evaluate(design, 18.0, 22.0, 4_000_000.0, 90.0, economizer='off')
    ton_hours = r.heat_rejected_w / TON_W * (STEP_S / 3600.0)
    assert _close(r.water.evaporation_l / LITRES_PER_GALLON / ton_hours,
                  3600.0 * TON_W / (H_FG_KJ_PER_KG * 1e3) / DENSITY_KG_PER_M3 * 1e3 / LITRES_PER_GALLON,
                  rel=1e-9)


# --- Review Focus 3: economizer switching --------------------------------------------------

def test_economizer_only_below_its_wet_bulb_limit():
    design = _design()
    sp, it_w, airflow = 18.0, 4_000_000.0, 90.0
    ref = _evaluate(design, sp, 30.0, it_w, airflow, economizer='off')
    t_chwr = ref.chw_return_c
    limit = t_chwr - APPROACH_K         # tower water must be colder than the return
    assert 10.0 < limit < 20.0
    for wb in np.arange(-15.0, 30.0, 0.5):
        wb = float(wb)
        forced = _evaluate(design, sp, wb, it_w, airflow, economizer='on')
        auto = _evaluate(design, sp, wb, it_w, airflow)
        expected = wb + APPROACH_K < t_chwr
        assert forced.economizer_on == expected, wb
        assert (not auto.economizer_on) or expected, wb      # never above the limit
        assert not _evaluate(design, sp, wb, it_w, airflow, economizer='off').economizer_on
        if wb <= limit - 3.0:
            assert auto.economizer_on, wb                    # worthwhile well below it
        if not expected:
            assert forced.free_cooling_w == 0.0 and forced.tower_fan_w >= 0.0
    # Either side of the limit.
    assert _evaluate(design, sp, limit - 0.001, it_w, airflow, economizer='on').economizer_on
    assert not _evaluate(design, sp, limit + 0.001, it_w, airflow, economizer='on').economizer_on


def _free_cooling_terms(design, r, wb):
    """The two limits on free cooling, in K of chilled-water temperature drop (fix round 1, I2)."""
    rate = design.design_coil_w / CHW_DELTA_K * r.chw_flow_fraction
    effectiveness_k = ECONOMIZER_EFFECTIVENESS * (r.chw_return_c - wb)         # row 33, Addendum bu
    tower_water_k = r.chw_return_c - (wb + APPROACH_K)                         # ideal exchanger on tower water
    return rate, effectiveness_k, tower_water_k


def test_free_cooling_is_capacity_rate_times_the_smaller_of_effectiveness_and_tower_water_limits():
    design = _design()
    ret = _evaluate(design, 18.0, 30.0, 4_000_000.0, 90.0, economizer='off').chw_return_c
    # Cold: the effectiveness term is the smaller one. Mild: the tower-water term is.
    for wb, effectiveness_binds in ((ret - 14.0, True), (ret - 7.0, False)):
        r = _evaluate(design, 18.0, wb, 4_000_000.0, 90.0, economizer='on')
        rate, effectiveness_k, tower_water_k = _free_cooling_terms(design, r, wb)
        assert (effectiveness_k < tower_water_k) == effectiveness_binds, (wb, effectiveness_k, tower_water_k)
        expected = min(r.coil_load_w, rate * min(effectiveness_k, tower_water_k))
        assert r.economizer_on and _close(r.free_cooling_w, expected), wb
    # In the mild case the chillers carry the rest and free cooling is the capped value, not the
    # effectiveness value.
    r = _evaluate(design, 18.0, ret - 7.0, 4_000_000.0, 90.0, economizer='on')
    rate, effectiveness_k, tower_water_k = _free_cooling_terms(design, r, ret - 7.0)
    assert r.free_cooling_w < r.coil_load_w and r.chillers_running >= 1
    assert r.free_cooling_w < rate * effectiveness_k - 1.0
    # Very cold: the whole load is carried and the chillers stay off.
    cold = _evaluate(design, 18.0, -10.0, 4_000_000.0, 90.0, economizer='on')
    assert _close(cold.free_cooling_w, cold.coil_load_w) and cold.chillers_running == 0
    assert cold.free_cooling_fraction == 1.0 and cold.chiller_power_w == 0.0


def test_free_cooling_never_cools_the_chilled_water_below_the_tower_water():
    # Fix round 1, I2. The exchanger cannot hand back chilled water colder than the tower water that
    # cools it, wet bulb plus approach. With the effectiveness alone it did, for 5.8 K below the gate.
    design = _design()
    checked, worst_margin = 0, 0.0
    for sp in (15.0, 18.0, 21.6):
        for it_w, airflow in ((4_500_000.0, 100.0), (3_000_000.0, 70.0), (1_500_000.0, 40.0)):
            for wb in np.arange(-20.0, 24.0, 0.25):
                wb = float(wb)
                for mode in ('on', 'auto'):
                    r = _evaluate(design, sp, wb, it_w, airflow, economizer=mode)
                    if r.free_cooling_w <= 0.0:
                        continue
                    rate = design.design_coil_w / CHW_DELTA_K * r.chw_flow_fraction
                    leaving = r.chw_return_c - r.free_cooling_w / rate
                    worst_margin = min(worst_margin, leaving - (wb + APPROACH_K))
                    checked += 1
    assert checked > 500
    assert worst_margin >= -1e-9, worst_margin


def _hvac_w(r):
    return r.crah_fan_w + r.tower_fan_w + r.chiller_power_w + r.pump_w + r.condenser_pump_w


def test_hvac_power_is_continuous_across_the_economizer_gate():
    # Fix round 1, I2. The gate stays where it was, wet bulb plus approach below the chilled-water
    # return. Free cooling now reaches zero there, so HVAC power has no cliff: it used to drop
    # by hundreds of kW across 0.02 K of wet bulb at full load. Fix round 2: the exchanger's pump
    # (22 W/gpm on the rest of the design flow) is a real cost, so with the economizer forced on it
    # steps at the gate, and the automatic mode, which weighs it, does not.
    design = _design()
    for sp, it_w, airflow in ((18.0, 4_500_000.0, 100.0), (18.0, 2_500_000.0, 60.0),
                              (21.6, 4_000_000.0, 90.0), (15.0, 3_500_000.0, 80.0)):
        gate = _evaluate(design, sp, 30.0, it_w, airflow, economizer='off').chw_return_c - APPROACH_K
        for mode in ('auto', 'on'):
            below = _evaluate(design, sp, gate - 0.01, it_w, airflow, economizer=mode)
            above = _evaluate(design, sp, gate + 0.01, it_w, airflow, economizer=mode)
            assert not above.economizer_on                            # the gate is where it was
            if mode == 'on':
                assert below.economizer_on
            assert below.free_cooling_fraction < 0.01, (sp, mode)      # free cooling has faded to zero
            if mode == 'auto':
                # The mode the simulator runs: the economizer is only used when it saves power, so
                # HVAC power has no step.
                assert abs(_hvac_w(below) - _hvac_w(above)) < 5_000.0, (sp, it_w, mode,
                                                                        _hvac_w(below), _hvac_w(above))
            else:
                # Forced on, the exchanger's pump (rows 27, 50) starts at the gate and nothing else
                # steps: everything but the condenser pump is continuous.
                assert abs((_hvac_w(below) - below.condenser_pump_w)
                           - (_hvac_w(above) - above.condenser_pump_w)) < 5_000.0, (sp, it_w, mode)
                # (With all three chillers running the exchanger's share of the design flow is zero,
                # so the first case has no step at all.)
                assert below.condenser_pump_w >= above.condenser_pump_w


def test_the_tower_water_cap_does_not_bind_at_the_addendum_bu_design_point():
    # Fix round 1, I2. Addendum bu: 100% of the design load at 35 F wet bulb, with 44/56 F chilled
    # water. 0.5714 x (56 - 35 F) = 6.67 K is needed and (56 F - (35 F + 4.382 K)) = 7.28 K is
    # available, so the cap leaves the sizing point alone.
    design = _design()
    wb = (35.0 - 32.0) * 5.0 / 9.0
    setpoint = (44.0 - 32.0) * 5.0 / 9.0 + CHW_APPROACH_K            # supply 44 F
    crah_w = _evaluate(design, setpoint, wb, 0.0, 100.0, economizer='off').crah_fan_w
    r = _evaluate(design, setpoint, wb, design.design_coil_w - crah_w, 100.0, economizer='on')
    assert _close(r.coil_load_w, design.design_coil_w, rel=1e-12) and _close(r.chw_flow_fraction, 1.0)
    assert _close(r.chw_supply_c, (44.0 - 32.0) * 5.0 / 9.0)
    assert _close(r.chw_return_c, (56.0 - 32.0) * 5.0 / 9.0)
    rate, effectiveness_k, tower_water_k = _free_cooling_terms(design, r, wb)
    assert _close(effectiveness_k, 12.0 * 5.0 / 9.0, rel=1e-9)        # 12/21 x 21 F: the whole 12 F range
    assert abs(effectiveness_k - 6.667) < 1e-3 and abs(tower_water_k - 7.285) < 1e-3
    assert effectiveness_k < tower_water_k
    assert r.economizer_on and _close(r.free_cooling_w, design.design_coil_w, rel=1e-9)   # 100% of the load
    assert _close(r.free_cooling_fraction, 1.0, rel=1e-9) and r.chillers_running == 0


def test_tower_water_floor_applies_only_during_chiller_operation():
    design = _design()
    cold_econ = _evaluate(design, 18.0, 3.0, 4_000_000.0, 90.0, economizer='on')
    assert cold_econ.chillers_running == 0
    assert _close(cold_econ.tower_leaving_c, 3.0 + APPROACH_K)   # no 21.11 C floor here
    cold_chiller = _evaluate(design, 18.0, 3.0, 4_000_000.0, 90.0, economizer='off')
    assert _close(cold_chiller.tower_leaving_c, FLOOR_C)
    integrated = _evaluate(design, 18.0, 8.0, 4_000_000.0, 90.0, economizer='on')
    assert integrated.economizer_on and integrated.chillers_running >= 1
    assert _close(integrated.tower_leaving_c, FLOOR_C)           # chillers run, so the floor holds


# --- Review Focus 4: the legacy plant -------------------------------------------------------

def test_legacy_refuses_cooling_tower():
    for plant in ({'model': 'legacy', 'heat_rejection': 'cooling_tower'},
                  {'heat_rejection': 'cooling_tower'}):          # the default model is legacy
        message = _raises(scp.resolve_cooling_plant, plant)
        assert message and 'cooling_tower' in message and 'legacy' in message and 'sourced' in message, message
        assert _raises(make_dc_pyeplus_env, dc_config_file='dc_config.json', location='QC',
                       datacenter_capacity_mw=1.0, facility_sizing_mode='scaling', cooling_plant=plant)
        from sustaindc_env import EnvConfig
        assert _raises(EnvConfig, {'cooling_plant': plant})
    # The legacy plant, and dry_cooler beside it, still report no water.
    env, _ = make_dc_pyeplus_env(dc_config_file='dc_config.json', location='QC',
                                 datacenter_capacity_mw=1.0, facility_sizing_mode='scaling',
                                 cooling_plant={'model': 'legacy', 'heat_rejection': 'dry_cooler'})
    env.reset()
    env.set_shifted_wklds(0.8)
    env.set_ambient_temp(25.0, 20.0)
    env.step(1)
    assert env.info['dc_water_usage'] == 0.0
    assert 'dc_water_makeup_l' not in env.info and 'dc_water_evaporation_l' not in env.info


def test_cooling_tower_needs_a_sourced_design_wet_bulb_for_the_location():
    plant = {'model': 'sourced', 'heat_rejection': 'cooling_tower'}
    message = _raises(make_dc_pyeplus_env, dc_config_file='dc_config.json', location='NYIS',
                      datacenter_capacity_mw=1.0, facility_sizing_mode='scaling', cooling_plant=plant)
    assert message and 'wet bulb' in message and 'Montreal' in message, message


# --- Review Focus 5: sizing -----------------------------------------------------------------

_TOWER_PLANT = {'model': 'sourced', 'server_airflow': 'ashrae_2011_upper', 'sizing_hvac': 'plant',
                'heat_rejection': 'cooling_tower'}
_ENVS = {}


def _tower_env(plant=None):
    plant = _TOWER_PLANT if plant is None else plant
    key = repr(sorted(plant.items()))
    if key not in _ENVS:
        env, _ = make_dc_pyeplus_env(dc_config_file='dc_config.json', location='QC',
                                     datacenter_capacity_mw=10.0, facility_sizing_mode='scaling',
                                     cooling_plant=plant)
        _ENVS[key] = env
    return _ENVS[key]


def _tower_design_day(env, wb=SIZING_WET_BULB_C):
    """{setpoint: (IT W, HVAC W, result)} at full load and the design wet bulb."""
    design = env.DC_Config.cooling_plant_design
    rows = {}
    for sp, it_w, airflow in scp.sizing_points(env.DC_Config, 15.0, 21.6):
        r = _evaluate(design, sp, wb, it_w, airflow)
        rows[sp] = (it_w, r.crah_fan_w + r.tower_fan_w + r.chiller_power_w + r.pump_w
                    + r.condenser_pump_w, r)
    return rows


def test_cooling_tower_sizing_uses_design_wet_bulb():
    wcp = _wcp()
    env = _tower_env()
    design = env.DC_Config.cooling_plant_design
    assert isinstance(design, wcp.WaterCooledPlantDesign)
    # Capacity at the EPW maximum wet bulb, 26.24 C; the approach from the Handbook 0.4%
    # evaporation wet bulb, 23.5 C (4.382 K), not from the sizing wet bulb.
    assert design.design_wet_bulb_c == SIZING_WET_BULB_C
    assert _close(design.tower_approach_k, APPROACH_K, rel=1e-12)
    assert abs(design.tower_approach_k - 4.382) < 5e-4
    sizing_approach = (25.72 - 0.24 * (SIZING_WET_BULB_C * 9.0 / 5.0 + 32.0)) * 5.0 / 9.0
    assert abs(design.tower_approach_k - sizing_approach) > 0.5
    # Total chiller capacity covers every full-load setpoint at design wet bulb + approach + range.
    points = scp.sizing_points(env.DC_Config, 15.0, 21.6)
    airflow_d = max(a for _, _, a in points)
    it_d = max(w for _, w, _ in points)
    lct_d = max(FLOOR_C, SIZING_WET_BULB_C + APPROACH_K) + RANGE_K
    coils = [(sp, it + scp.crah_fan_power_w(a / airflow_d, it_d, 0.75)[0]) for sp, it, a in points]
    total = max(coil / _bq(CAP, sp - CHW_APPROACH_K, lct_d) for sp, coil in coils)
    assert _close(design.n_chillers * design.chiller_ref_cap_w, total, rel=1e-9)
    assert design.n_chillers == scp.prm_chiller_count(total) == 3
    assert _close(design.design_coil_w, max(coil for _, coil in coils), rel=1e-9)
    # The design wet bulb is the one the plant meets full load at; the 33 C dry bulb is not used.
    rows = _tower_design_day(env)
    worst = 0.0
    for sp, (it_w, hvac_w, r) in rows.items():
        assert r.unmet_cooling_w <= 1e-6 * r.coil_load_w, sp
        worst = max(worst, r.coil_load_w / r.available_cooling_w)
    assert worst > 0.99
    hot = _tower_design_day(env, wb=33.0)
    assert any(r.unmet_cooling_w > 1e-6 * r.coil_load_w for _, _, r in hot.values())
    # Facility sizing under sizing_hvac plant rates the facility with this plant at that wet bulb.
    sp = max(rows, key=lambda s: rows[s][0] + rows[s][1])
    it_w, hvac_w, _ = rows[sp]
    assert abs(it_w + hvac_w - 10e6) / 10e6 <= 0.02, it_w + hvac_w
    meta = env.sizing_metadata
    assert meta['sizing_hvac'] == 'plant' and meta['crac_setpoint_c'] == sp
    assert _close(meta['achieved_mw'], (it_w + hvac_w) / 1e6)
    assert _close(meta['hvac_mw'], hvac_w / 1e6)
    # The HVAC bound is the plant's largest full-load draw at the design wet bulb.
    hvac_range = env.ranges['Facility Total HVAC Electricity Demand Rate(Whole Building)']
    assert _close(hvac_range[1], 1.1 * max(h for _, h, _ in rows.values()), rel=1e-12)


def test_design_wet_bulbs_match_the_epw_it_is_sized_from():
    wcp = _wcp()
    from utils.managers import Weather_Manager
    from utils.utils_cf import obtain_paths
    epw_name = obtain_paths('montreal')[1]
    # The hour_ending clock the pipeline uses reads every hourly row once, so its maximum is
    # the EPW's maximum wet bulb, 26.24 C to two decimals; the legacy clock's 15-minute grid can
    # step over the peak hour. The sizing value covers both.
    hourly = Weather_Manager(location=epw_name, randomize=False, clock='hour_ending')
    assert round(float(np.max(hourly.wet_bulb_data)), 2) == wcp.MONTREAL_SIZING_WET_BULB_C == SIZING_WET_BULB_C
    for clock in ('legacy', 'hour_ending'):
        manager = Weather_Manager(location=epw_name, randomize=False, clock=clock)
        assert float(np.max(manager.wet_bulb_data)) <= wcp.MONTREAL_SIZING_WET_BULB_C
    # The 0.4% evaporation design wet bulb is the file's own DESIGN CONDITIONS value, the ninth
    # number after the "Cooling" label.
    epw = _REPO_ROOT / 'data' / 'Weather' / epw_name
    with open(epw, encoding='utf-8', errors='replace') as handle:
        handle.readline()
        fields = handle.readline().strip().split(',')
    after = fields[fields.index('Cooling') + 1:]
    assert float(after[8]) == wcp.MONTREAL_EVAPORATION_WET_BULB_C == 23.5
    assert _close(wcp.tower_design_approach_k(23.5), APPROACH_K, rel=1e-12)
    assert _raises(wcp.tower_design_approach_k, 10.0) and _raises(wcp.tower_design_approach_k, 40.0)


# --- Tower fan, condenser pump -------------------------------------------------------------

def test_tower_fan_and_pump_follow_appendix_g():
    wcp = _wcp()
    points = [(18.0, 4_500_000.0, 100.0)]
    design = wcp.build_water_cooled_design(points, SIZING_WET_BULB_C, 23.5)
    # Hand-built design values from the one full-load point.
    crah = 0.75 * CFM_PER_KW * 4_500_000.0 / 1e3 * (0.027827882 + 0.026583195 - 0.0870687 + 1.03091975)
    coil = 4_500_000.0 + crah
    chws = 18.0 - CHW_APPROACH_K
    lct_d = SIZING_WET_BULB_C + APPROACH_K + RANGE_K
    total = coil / _bq(CAP, chws, lct_d)
    n = scp.prm_chiller_count(total)
    ref = total / n
    q_design = coil + n * _chiller_w(coil / n, ref, chws, lct_d)
    assert design.n_chillers == n == 2
    assert _close(design.chiller_ref_cap_w, ref, rel=1e-9)
    assert _close(design.tower_design_heat_w, q_design, rel=1e-9)
    flow_design = q_design / 1e3 * GPM_PER_KW_REJECTED                 # row 16
    fan_design = flow_design / FAN_GPM_PER_HP * HP_W                   # rows 14, 15
    assert _close(design.condenser_flow_gpm, flow_design, rel=1e-9)
    assert _close(design.tower_fan_full_w, fan_design, rel=1e-6)
    assert abs(design.tower_fan_full_w / q_design - 0.013322) < 2e-6     # row 14: kW fan per kW rejected
    # Design point: all chillers at full load, heat rejected = design, fan and pumps at design.
    r = _evaluate(design, 18.0, SIZING_WET_BULB_C, 4_500_000.0, 100.0, economizer='off')
    assert r.chillers_running == n and _close(r.heat_rejected_w, q_design, rel=1e-9)
    assert _close(r.condenser_leaving_c, lct_d, abs_tol=1e-7)       # the design range, 10 F, at design
    assert _close(r.tower_fan_w, fan_design * _tower_fan_curve(1.0), rel=1e-9)
    assert _close(r.tower_fan_w, fan_design, rel=1e-6)
    assert _close(r.condenser_pump_w, PUMP_W_PER_GPM * flow_design, rel=1e-9)   # 19 W/gpm
    assert abs(r.condenser_pump_w / q_design - 0.012966) < 2e-6                  # row 26 per kW
    # Part load: one chiller, its own constant-volume pump (row 26), fan on load over capacity.
    part = _evaluate(design, 18.0, 15.0, 1_500_000.0, 50.0, economizer='off')
    assert part.chillers_running == 1
    assert _close(part.condenser_pump_w, PUMP_W_PER_GPM * flow_design / n, rel=1e-9)
    ratio = part.heat_rejected_w / q_design
    assert 0.2 < ratio < 1.0
    assert _close(part.tower_fan_w, fan_design * _tower_fan_curve(ratio), rel=1e-9)
    # Very light load: the fan ratio is floored at 0.2 (row 24).
    light = _evaluate(design, 18.0, 15.0, 150_000.0, 10.0, economizer='off')
    assert light.heat_rejected_w / q_design < 0.2
    assert _close(light.tower_fan_w, fan_design * _tower_fan_curve(0.2), rel=1e-9)
    # Economizer on: the exchanger takes the rest of the design flow at 22 W/gpm (rows 27, 50), beside the
    # running chillers' share at 19 W/gpm; the test after this one covers every mode.
    econ = _evaluate(design, 18.0, -5.0, 3_000_000.0, 70.0, economizer='on')
    assert econ.economizer_on and econ.chillers_running == 0
    assert _close(econ.condenser_pump_w, ECONOMIZER_PUMP_W_PER_GPM * flow_design, rel=1e-9)
    both = _evaluate(design, 18.0, 10.0, 4_500_000.0, 100.0, economizer='on')
    assert both.economizer_on and both.chillers_running >= 1
    share = both.chillers_running * flow_design / n
    assert _close(both.condenser_pump_w,
                  PUMP_W_PER_GPM * share + ECONOMIZER_PUMP_W_PER_GPM * (flow_design - share), rel=1e-9)


def test_condenser_pump_power_and_circulating_flow_in_every_mode():
    # Fix round 2. Row 26: one constant-volume pump per chiller, 19 W/gpm on that chiller's share of the
    # design flow. Rows 27, 50: while the economizer runs, its exchanger on the condenser loop takes the
    # rest of the design flow at 19 + 3 = 22 W/gpm. Expected values are hand calculations from the design
    # flow: 6,000 kW x 0.682428 gpm/kW = 4,094.57 gpm, a third of it 1,364.857 gpm per chiller.
    wcp = _wcp()
    design = _design()                                                # 3 chillers, 6,000 kW design heat
    flow, per = 4094.569956, 4094.569956 / 3.0
    assert _close(design.condenser_flow_gpm, flow, rel=1e-9) and design.n_chillers == 3
    assert not hasattr(design, 'economizer_flow_gpm')                 # the exchanger has no flow of its own
    # label: (wet bulb, IT W, airflow, mode), chillers, economizer, circulating gpm, pump W (hand values)
    table = {
        'chillers only, 1 running':    ((15.0, 1_600_000.0, 40.0, 'off'), 1, False, per,   25_932.28),
        'chillers only, 2 running':    ((15.0, 3_500_000.0, 70.0, 'off'), 2, False, 2 * per, 51_864.55),
        'chillers only, 3 running':    ((15.0, 4_500_000.0, 100.0, 'off'), 3, False, flow,  77_796.83),
        'economizer only':             ((5.0, 3_500_000.0, 70.0, 'on'),   0, True,  flow,  90_080.54),
        'integrated, 1 chiller':       ((10.0, 3_500_000.0, 70.0, 'on'),  1, True,  flow,  85_985.97),
        'integrated, 2 chillers':      ((12.0, 4_000_000.0, 80.0, 'on'),  2, True,  flow,  81_891.40),
    }
    for label, ((wb, it_w, airflow, mode), running, econ_on, circulating, pump_w) in table.items():
        r = _evaluate(design, 18.0, wb, it_w, airflow, economizer=mode)
        assert r.chillers_running == running and r.economizer_on == econ_on, (label, r.chillers_running)
        assert r.heat_rejected_w > 0.0 and r.unmet_cooling_w == 0.0, label
        assert _close(r.circulating_gpm, circulating, rel=1e-9), (label, r.circulating_gpm)
        assert _close(r.condenser_pump_w, pump_w, rel=1e-6), (label, r.condenser_pump_w, pump_w)
        # The same from the formula, so the hand values and the rule agree.
        assert _close(r.condenser_pump_w, _hand_flows(design, r)[1], rel=1e-9), label
        # Drift follows the circulating flow (row 43).
        drift_l = DRIFT_FRACTION * circulating * LITRES_PER_GALLON / 60.0 * STEP_S
        assert _close(r.water.drift_l, drift_l, rel=1e-9), label
    # Integrated is the chillers' share at 19 plus the rest of the design flow at 22.
    one = _evaluate(design, 18.0, 10.0, 3_500_000.0, 70.0, economizer='on')
    assert _close(one.condenser_pump_w, 19.0 * per + 22.0 * 2.0 * per, rel=1e-9)
    two = _evaluate(design, 18.0, 12.0, 4_000_000.0, 80.0, economizer='on')
    assert _close(two.condenser_pump_w, 19.0 * 2.0 * per + 22.0 * per, rel=1e-9)
    # The rule holds across the whole range of conditions and modes, and the circulating flow never
    # exceeds the design flow.
    for mode in ('auto', 'on', 'off'):
        for wb in np.arange(-15.0, 30.0, 1.5):
            for it_w, airflow in ((1_000_000.0, 30.0), (2_800_000.0, 60.0), (4_500_000.0, 100.0)):
                r = _evaluate(design, 18.0, float(wb), it_w, airflow, economizer=mode)
                circulating, pump_w = _hand_flows(design, r)
                assert _close(r.circulating_gpm, circulating, rel=1e-9), (mode, wb)
                assert _close(r.condenser_pump_w, pump_w, rel=1e-9), (mode, wb)
                assert r.circulating_gpm <= flow * (1.0 + 1e-12), (mode, wb)
    # Tower off: nothing to reject, so no pump, no flow, no drift and no fan.
    idle_design = _design(design_it_w=0.0)
    for mode in ('auto', 'on', 'off'):
        idle = _evaluate(idle_design, 18.0, 5.0, 0.0, 10.0, economizer=mode)
        assert idle.heat_rejected_w == 0.0 and idle.coil_load_w == 0.0, mode
        assert idle.condenser_pump_w == 0.0 and idle.circulating_gpm == 0.0, mode
        assert idle.tower_fan_w == 0.0 and idle.chiller_power_w == 0.0, mode
        assert idle.water.drift_l == 0.0 and idle.water.makeup_l == 0.0, mode


# --- Chillers -------------------------------------------------------------------------------

def test_chiller_power_uses_water_cooled_curves():
    wcp = _wcp()
    assert abs(wcp.COP_REF - COP_REF) < 1e-9 and abs(wcp.COP_REF - 6.280) < 1e-3
    ref = 1_000_000.0
    avail = ref * _bq(CAP, RATING_CHWS_C, RATING_LCT_C)
    assert _close(wcp.chiller_available_w(ref, RATING_CHWS_C, RATING_LCT_C), avail)
    power = wcp.eir_chiller_power_w(avail, ref, RATING_CHWS_C, RATING_LCT_C)
    # Option d: about 0.5597 kW/ton at the rating point, with no offset (report, row 9).
    kw_per_ton = power / 1e3 / (avail / TON_W)
    assert abs(kw_per_ton - 0.5597) < 5e-5, kw_per_ton
    assert abs(_bq(CAP, RATING_CHWS_C, RATING_LCT_C) - 1.0) < 5e-4
    assert abs(_bq(EIR, RATING_CHWS_C, RATING_LCT_C) - 1.0) < 5e-4
    assert abs(_plr_curve(RATING_LCT_C, 1.0) - 1.0) < 5e-4
    # Hand values off the rating point, all three curves on the leaving condenser temperature.
    for chws, lct, plr in ((8.0, 28.0, 0.5), (10.0, 33.0, 0.3), (6.0, 36.0, 0.9), (9.0, 30.0, 0.7)):
        available = ref * _bq(CAP, chws, lct)
        assert _close(wcp.capft(chws, lct), _bq(CAP, chws, lct))
        assert _close(wcp.eirft(chws, lct), _bq(EIR, chws, lct))
        assert _close(wcp.eirfplr(lct, plr), _plr_curve(lct, plr))
        assert _close(wcp.eir_chiller_power_w(plr * available, ref, chws, lct),
                      available / COP_REF * _plr_curve(lct, plr) * _bq(EIR, chws, lct))
    # Cycling below the minimum part-load ratio 0.1, false loading below 0.2 (row 10).
    chws, lct = 8.0, 33.0
    available = ref * _bq(CAP, chws, lct)
    cycling = wcp.eir_chiller_power_w(0.05 * available, ref, chws, lct)
    assert _close(cycling, available / COP_REF * _plr_curve(lct, 0.2) * _bq(EIR, chws, lct) * 0.5)
    assert _close(wcp.eir_chiller_power_w(0.15 * available, ref, chws, lct),
                  wcp.eir_chiller_power_w(0.20 * available, ref, chws, lct))
    # Load above capacity is held at a part-load ratio of 1.
    assert _close(wcp.eir_chiller_power_w(9e6, ref, chws, lct),
                  wcp.eir_chiller_power_w(available, ref, chws, lct))
    assert wcp.eir_chiller_power_w(0.0, ref, chws, lct) == 0.0


def test_curve_inputs_are_clamped_never_extrapolated():
    wcp = _wcp()
    assert wcp.capft(3.0, 30.0) == wcp.capft(5.0, 30.0)
    assert wcp.capft(14.0, 30.0) == wcp.capft(10.0, 30.0)
    assert wcp.capft(8.0, 10.0) == wcp.capft(8.0, 17.78)
    assert wcp.capft(8.0, 60.0) == wcp.capft(8.0, 46.11)
    assert wcp.eirft(15.0, 30.0) == wcp.eirft(10.0, 30.0)
    assert wcp.eirft(8.0, 60.0) == wcp.eirft(8.0, 46.11)
    assert wcp.eirfplr(40.0, 0.5) == wcp.eirfplr(36.52, 0.5)      # Tcws 31.13 to 36.52 (row 9)
    assert wcp.eirfplr(25.0, 0.5) == wcp.eirfplr(31.13, 0.5)
    assert wcp.eirfplr(34.0, 1.2) == wcp.eirfplr(34.0, 1.03)      # PLR 0.19 to 1.03
    assert wcp.eirfplr(34.0, 0.05) == wcp.eirfplr(34.0, 0.19)


def test_condenser_water_follows_rows_22_and_25_and_the_fixed_point_holds():
    design = _design()
    sp, it_w, airflow = 18.0, 4_000_000.0, 90.0
    powers = {}
    for wb in (-10.0, 5.0, 15.0, 20.0, 23.5, 26.24, 28.0):
        r = _evaluate(design, sp, wb, it_w, airflow, economizer='off')
        # Tower leaving water: the 70 F floor, then wet bulb plus the design approach, no cap.
        assert _close(r.tower_leaving_c, max(FLOOR_C, wb + APPROACH_K)), wb
        # Leaving condenser water is the tower water plus the condenser rise at that load.
        n_run = r.chillers_running
        chiller_heat = r.heat_rejected_w - r.free_cooling_w
        rise = RANGE_K * (chiller_heat / n_run) / (design.tower_design_heat_w / design.n_chillers)
        assert _close(r.condenser_leaving_c, r.tower_leaving_c + rise, abs_tol=1e-7), wb
        # The chillers' own power at that condenser temperature closes the loop.
        chws = scp.chw_supply_temp_c(sp)
        served = r.coil_load_w - r.unmet_cooling_w
        assert _close(r.chiller_power_w,
                      n_run * _chiller_w(served / n_run, design.chiller_ref_cap_w, chws, r.condenser_leaving_c),
                      rel=1e-7), wb
        assert _close(chiller_heat, served + r.chiller_power_w, rel=1e-12)
        powers[wb] = r.chiller_power_w
    assert _close(_evaluate(design, sp, 28.0, it_w, airflow, economizer='off').tower_leaving_c,
                  28.0 + APPROACH_K)                       # above design wet bulb: not capped
    assert powers[26.24] > powers[20.0] > powers[5.0]       # warmer wet bulb, more compressor power
    assert _close(powers[-10.0], powers[5.0], rel=1e-9)      # held at the floor: same condenser water


def _reference_stage(design, load, chws, t_tower):
    """The fewest chillers whose own condenser-water fixed point carries the load, written out here."""
    q_each = design.tower_design_heat_w / design.n_chillers
    ref = design.chiller_ref_cap_w
    for n in range(1, design.n_chillers + 1):
        lct = t_tower + RANGE_K
        for _ in range(500):
            avail = ref * _bq(CAP, chws, lct)
            served = min(load, n * avail)
            new = t_tower + RANGE_K * (served / n + _chiller_w(served / n, ref, chws, lct)) / q_each
            done = abs(new - lct) < 1e-12
            lct = new
            if done:
                break
        if load <= n * ref * _bq(CAP, chws, lct) * (1 + 1e-9) or n == design.n_chillers:
            return n, lct


def test_staging_picks_the_fewest_chillers_that_carry_the_load():
    design = _design()
    chws = scp.chw_supply_temp_c(18.0)
    seen = set()
    for it_w, airflow in ((300_000.0, 15.0), (1_400_000.0, 40.0), (1_800_000.0, 45.0),
                          (3_000_000.0, 70.0), (4_500_000.0, 100.0)):
        r = _evaluate(design, 18.0, 20.0, it_w, airflow, economizer='off')
        n, lct = _reference_stage(design, r.coil_load_w, chws, max(FLOOR_C, 20.0 + APPROACH_K))
        assert r.chillers_running == n, (it_w, r.chillers_running, n)
        assert abs(r.condenser_leaving_c - lct) < 1e-6
        assert r.unmet_cooling_w == 0.0
        assert 0.0 < r.chiller_plr <= 1.0 + 1e-12
        seen.add(n)
    assert seen == {1, 2, 3}                    # the loads above cover every stage
    # Past the plant's capacity the load is unmet and every chiller runs at full load.
    over = _evaluate(design, 18.0, 26.24, 9_000_000.0, 100.0, economizer='off')
    assert over.chillers_running == design.n_chillers and over.chiller_plr == 1.0
    assert over.unmet_cooling_w > 0.0
    assert _close(over.unmet_cooling_w + over.heat_rejected_w - over.chiller_power_w, over.coil_load_w, rel=1e-12)


# --- Loop shared with the air-cooled plant ---------------------------------------------------

def test_chilled_water_loop_matches_the_air_cooled_plant():
    # Question 6: only heat rejection differs, so CRAH fan, chilled-water loop and pump are equal.
    air = scp.PlantDesign(n_chillers=3, chiller_ref_cap_w=2_000_000.0, design_coil_w=5_000_000.0,
                          design_it_w=4_500_000.0, design_server_airflow_m3s=100.0,
                          crah_fan_w_per_cfm=0.75, dry_cooler_fan_full_w=235_000.0,
                          design_ambient_c=33.0)
    water = _design()
    for sp, it_w, airflow in ((18.0, 4_000_000.0, 90.0), (15.0, 1_000_000.0, 30.0),
                              (21.6, 4_500_000.0, 100.0), (17.0, 100_000.0, 3.0)):
        a = scp.evaluate_plant(air, sp, 33.0, it_w, airflow, economizer='off')
        w = _evaluate(water, sp, 15.0, it_w, airflow, economizer='off')
        for name in ('crah_fan_w', 'crah_flow_fraction', 'crah_flow_clamped', 'coil_load_w',
                     'chw_supply_c', 'chw_return_c', 'chw_flow_fraction', 'pump_w'):
            assert getattr(a, name) == getattr(w, name), (name, sp)


def test_hvac_tuple_fills_the_dc_gym_slots():
    r = _evaluate(_design(), 18.0, 15.0, 4_000_000.0, 90.0)
    assert r.hvac_tuple() == (r.crah_fan_w, r.tower_fan_w, r.coil_load_w, r.chiller_power_w,
                              r.pump_w, r.condenser_pump_w)
    assert _raises(_evaluate, _design(), 18.0, 15.0, 4e6, 90.0, economizer='maybe')


# --- Configuration ---------------------------------------------------------------------------

def test_resolver_validates_heat_rejection_and_cycles():
    assert scp.COOLING_PLANT_DEFAULTS['heat_rejection'] == 'dry_cooler'
    assert scp.COOLING_PLANT_DEFAULTS['cycles_of_concentration'] == 3.0
    default = scp.resolve_cooling_plant(None)
    assert default['heat_rejection'] == 'dry_cooler' and default['cycles_of_concentration'] == 3.0
    tower = scp.resolve_cooling_plant({'model': 'sourced', 'heat_rejection': 'cooling_tower',
                                       'cycles_of_concentration': 5})
    assert tower['heat_rejection'] == 'cooling_tower' and tower['cycles_of_concentration'] == 5
    assert scp.resolve_cooling_plant({'heat_rejection': 'dry_cooler'})['model'] == 'legacy'
    for bad in ('wet', None, 1, ['cooling_tower'], 'Cooling_Tower', ''):
        assert _raises(scp.resolve_cooling_plant, {'model': 'sourced', 'heat_rejection': bad}), bad
    for bad in (1.9, 1.0, 0.0, -3.0, True, '3', None, float('nan'), float('inf')):
        assert _raises(scp.resolve_cooling_plant,
                       {'model': 'sourced', 'heat_rejection': 'cooling_tower',
                        'cycles_of_concentration': bad}), bad
    assert scp.resolve_cooling_plant({'model': 'sourced', 'heat_rejection': 'cooling_tower',
                                      'cycles_of_concentration': 2.0})['cycles_of_concentration'] == 2.0
    from sustaindc_env import EnvConfig
    merged = EnvConfig({'cooling_plant': {'model': 'sourced', 'heat_rejection': 'cooling_tower'}})
    assert merged['cooling_plant']['heat_rejection'] == 'cooling_tower'
    assert merged['cooling_plant']['cycles_of_concentration'] == 3.0
    assert EnvConfig({})['cooling_plant']['heat_rejection'] == 'dry_cooler'
    assert _raises(EnvConfig, {'cooling_plant': {'model': 'sourced', 'heat_rejection': 'wet'}})


def test_build_refuses_a_nonpositive_or_empty_design():
    wcp = _wcp()
    assert _raises(wcp.build_water_cooled_design, [], SIZING_WET_BULB_C, 23.5)
    assert _raises(wcp.build_water_cooled_design, [(18.0, 1e6, 0.0)], SIZING_WET_BULB_C, 23.5)
    assert _raises(wcp.build_water_cooled_design, [(18.0, 1e6, 10.0)], SIZING_WET_BULB_C, 23.5,
                   cycles_of_concentration=1.0)


# --- The simulator with the tower plant ------------------------------------------------------

_TOWER_KEYS = {'dc_heat_rejected_kW', 'dc_wet_bulb_temp_c', 'dc_tower_leaving_water_temp_c',
               'dc_condenser_leaving_water_temp_c', 'dc_water_evaporation_l', 'dc_water_drift_l',
               'dc_water_blowdown_l'}
_SOURCED_KEYS = {'dc_crah_fan_power_kW', 'dc_economizer_fan_power_kW', 'dc_economizer_on',
                 'dc_free_cooling_fraction', 'dc_crah_flow_fraction', 'dc_crah_flow_clamped',
                 'dc_chillers_running', 'dc_chiller_plr', 'dc_chw_supply_temp_c',
                 'dc_chw_return_temp_c', 'dc_chw_flow_fraction'}
_STEPS = [(1, 0.5, 20.0, 12.0), (1, 1.0, 33.0, 26.0), (2, 0.0, -10.0, -11.0), (1, 0.3, 5.0, 2.0),
          (2, 0.8, 25.0, 21.0), (2, 0.8, 25.0, 25.0), (1, 1.0, 30.0, 22.0), (0, 0.2, 15.0, 9.0)]


def _run_steps(env, steps):
    env.reset()
    out = []
    for action, load, dry, wet in steps:
        env.set_shifted_wklds(load)
        env.set_ambient_temp(dry, wet)
        peek = env.peek_total_power_kw(action, load)
        env.step(action)
        out.append((peek, dict(env.info)))
    return out


def test_tower_step_reports_water_and_is_self_consistent():
    env = _tower_env()
    for (peek, info), (_, _, dry, wet) in zip(_run_steps(env, _STEPS), _STEPS):
        assert _close(peek, info['dc_total_power_kW'], rel=1e-12)
        assert _SOURCED_KEYS | _TOWER_KEYS <= set(info)
        hvac = (info['dc_crah_fan_power_kW'] + info['dc_CT_total_power_kW']
                + info['dc_Compressor_total_power_kW'] + info['dc_CW_pump_power_kW']
                + info['dc_CT_pump_power_kW'])
        assert _close(info['dc_HVAC_total_power_kW'], hvac, rel=1e-12)
        assert info['dc_economizer_fan_power_kW'] == info['dc_CT_total_power_kW']   # the tower fan
        assert info['dc_wet_bulb_temp_c'] == wet
        # dc_water_usage is the makeup water; the balance holds on the reported parts.
        assert _close(info['dc_water_usage'],
                      info['dc_water_evaporation_l'] + info['dc_water_drift_l']
                      + info['dc_water_blowdown_l'], rel=1e-12)
        assert info['dc_water_usage'] > 0.0 and info['dc_water_blowdown_l'] >= 0.0
        assert info['dc_CT_pump_power_kW'] > 0.0                  # the condenser pump slot
        assert _close(info['dc_heat_rejected_kW'] * 900.0 / H_FG_KJ_PER_KG / DENSITY_KG_PER_M3 * 1e3,
                      info['dc_water_evaporation_l'], rel=1e-9)
        assert info['dc_cooling_capacity_exceeded'] == 0.0
    # The wet bulb the weather manager hands over is what the plant reads: the same dry bulb
    # with a warmer wet bulb costs more water and more chiller power at a loaded warm hour.
    cool = _run_steps(env, [(1, 1.0, 30.0, 14.0)])[0][1]
    warm = _run_steps(env, [(1, 1.0, 30.0, 25.0)])[0][1]
    assert warm['dc_water_usage'] > 0.0 and warm['dc_Compressor_total_power_kW'] > cool['dc_Compressor_total_power_kW']
    # The tower plant needs the wet bulb: without it the step stops with a clear message.
    saved = env.wet_bulb
    env.wet_bulb = None
    try:
        env.set_shifted_wklds(0.5)
        try:
            env.step(1)
        except RuntimeError as error:
            assert 'wet' in str(error)
        else:
            raise AssertionError('step ran without a wet bulb')
    finally:
        env.wet_bulb = saved


def test_dry_cooler_env_keeps_reporting_no_water_and_adds_no_keys():
    env = _tower_env({'model': 'sourced', 'server_airflow': 'ashrae_2011_upper',
                      'sizing_hvac': 'plant', 'heat_rejection': 'dry_cooler'})
    for _, info in _run_steps(env, _STEPS[:3]):
        assert info['dc_water_usage'] == 0.0
        assert not (_TOWER_KEYS & set(info))


# --- Metrics ----------------------------------------------------------------------------------

def test_wue_is_litres_per_it_kwh():
    from harl.envs.sustaindc.metrics import (CONSOLE_SUMMARY_GROUPS, FacilityMetricAccumulator,
                                             build_trace_row, format_console_summary)
    acc = FacilityMetricAccumulator('eval/episode')
    acc.add({'dc_ITE_total_power_kW': 4000.0, 'dc_water_usage': 1000.0})
    acc.add({'dc_ITE_total_power_kW': 8000.0, 'dc_water_usage': 3000.0})
    snap = acc.snapshot()
    # 4,000 L over (4,000 + 8,000) kW x 0.25 h = 3,000 kWh of IT energy.
    assert _close(snap['eval/episode/water/wue_l_per_it_kwh'], 4000.0 / 3000.0, rel=1e-12)
    assert snap['eval/episode/water/liters'] == 4000.0
    assert 'WUE=1.33' in format_console_summary(snap, 'eval/episode', CONSOLE_SUMMARY_GROUPS)
    dry = FacilityMetricAccumulator('eval/episode')
    dry.add({'dc_ITE_total_power_kW': 4000.0, 'dc_water_usage': 0.0})
    assert dry.snapshot()['eval/episode/water/wue_l_per_it_kwh'] == 0.0     # an air-cooled plant: zero
    idle = FacilityMetricAccumulator('eval/episode')
    idle.add({'dc_ITE_total_power_kW': 0.0, 'dc_water_usage': 5.0})
    assert 'eval/episode/water/wue_l_per_it_kwh' not in idle.snapshot()    # no IT energy, no ratio
    row = build_trace_row(info={'dc_water_usage': 3.0, 'dc_water_evaporation_l': 2.0,
                                'dc_water_drift_l': 0.1, 'dc_water_blowdown_l': 0.9},
                          actions=[1, 1, 2], run_metadata={}, terminal=False, truncated=False)
    assert row['water/dc_water_evaporation_l'] == 2.0 and row['water/dc_water_blowdown_l'] == 0.9


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
