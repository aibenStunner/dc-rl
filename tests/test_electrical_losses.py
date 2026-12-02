"""Electrical distribution losses (electrical.model: sourced).

Expected values are recomputed here from the published coefficients so the
tests do not read the implementation's constants:
- UPS loss as a fraction of UPS rating, Schneider Electric White Paper 108
  Rev 3 appendix: double conversion 0.03455x^2 + 0.00959x + 0.03234, delta
  conversion 0.01081x^2 + 0.00640x + 0.01333, x the UPS load fraction;
- the other terms, Schneider Electric White Paper 113 Rev 2 Table 2, as
  fractions of the component rating: PDU 1.5% no-load and 1.5% square-law,
  wiring 1% square-law, switchgear 0.5% square-law, generator 0.3% no-load,
  lighting 1% fixed.
"""
import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests._harness import run_module_tests
import envs.datacenter as DataCenter
import envs.electrical_losses as el
from harl.envs.sustaindc.metrics import FacilityMetricAccumulator, build_trace_row
from utils.make_envs_pyenv import make_dc_pyeplus_env

_REPO_ROOT = Path(__file__).resolve().parent.parent
UPS = {'double_conversion': (0.03234, 0.00959, 0.03455),
       'delta_conversion': (0.01333, 0.00640, 0.01081)}
IT_RANGE = 'Facility Total Building Electricity Demand Rate(Whole Building)'
HVAC_RANGE = 'Facility Total HVAC Electricity Demand Rate(Whole Building)'
TOTAL_RANGE = 'Facility Total Electricity Demand Rate(Whole Building)'
OVERHEAD_RANGE = 'Facility Electrical Overhead Rate'
OVERHEAD_KEYS = {'dc_electrical_overhead_kW', 'dc_ups_loss_kW', 'dc_pdu_loss_kW',
                 'dc_wiring_loss_kW', 'dc_switchgear_loss_kW', 'dc_generator_loss_kW',
                 'dc_lighting_kW'}
BREAKDOWN = (('dc_ups_loss_kW', 'ups_w'), ('dc_pdu_loss_kW', 'pdu_w'),
             ('dc_wiring_loss_kW', 'wiring_w'), ('dc_switchgear_loss_kW', 'switchgear_w'),
             ('dc_generator_loss_kW', 'generator_w'), ('dc_lighting_kW', 'lighting_w'))


def _close(a, b, rel=1e-9, abs_tol=1e-9):
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def _expected(it_design_w, k, ups, p):
    c = k * it_design_w
    wiring = 0.01 * p * p / c
    pdu = 0.015 * c + 0.015 * p * p / c
    p_ups = p + pdu + wiring
    a, b, q = UPS[ups]
    x = p_ups / c
    ups_w = c * (a + b * x + q * x * x)
    p_sw = p_ups + ups_w
    switchgear = 0.005 * p_sw * p_sw / c
    generator = 0.003 * c
    lighting = 0.01 * it_design_w
    return {'ups_w': ups_w, 'pdu_w': pdu, 'wiring_w': wiring, 'switchgear_w': switchgear,
            'generator_w': generator, 'lighting_w': lighting,
            'total_w': ups_w + pdu + wiring + switchgear + generator + lighting}


def _design(it_design_w=8e6, k=1.0, ups='double_conversion'):
    return el.build_electrical_design(
        {'model': 'sourced', 'ups': ups, 'capacity_factor': k}, it_design_w)


# --- curves and resolver ----------------------------------------------------

def test_ups_loss_matches_the_wp108_curves_and_table_a1():
    loss = el.ups_loss_fraction('double_conversion', 0.3)
    assert _close(loss, 0.0383265, rel=1e-12)
    # WP108 Table A1 lists 88.7% for double conversion at 30% load.
    assert round(0.3 / (0.3 + loss), 3) == 0.887
    delta = el.ups_loss_fraction('delta_conversion', 0.75)
    assert _close(delta, 0.024210625, rel=1e-12)
    assert round(0.75 / (0.75 + delta), 3) == 0.969
    try:
        el.ups_loss_fraction('rotary', 0.5)
    except ValueError:
        return
    raise AssertionError('accepted an unknown UPS topology')


def test_resolver_returns_defaults_and_merges_settings():
    assert el.ELECTRICAL_DEFAULTS == {'model': 'none', 'ups': 'double_conversion',
                                      'capacity_factor': 1.0}
    assert el.resolve_electrical(None) == el.ELECTRICAL_DEFAULTS
    assert el.resolve_electrical(None) is not el.ELECTRICAL_DEFAULTS
    assert el.resolve_electrical({'model': 'sourced'}) == {
        'model': 'sourced', 'ups': 'double_conversion', 'capacity_factor': 1.0}
    merged = el.resolve_electrical({'model': 'sourced', 'ups': 'delta_conversion',
                                    'capacity_factor': 2})
    assert merged['ups'] == 'delta_conversion' and merged['capacity_factor'] == 2


def test_resolver_rejects_bad_settings():
    for bad in ({'bogus': 1}, {'model': 'magic'}, 'sourced', {'ups': 'rotary'},
                {'capacity_factor': 0.5}, {'capacity_factor': True},
                {'capacity_factor': float('nan')}, {'capacity_factor': float('inf')},
                {'capacity_factor': '2'}):
        try:
            el.resolve_electrical(bad)
        except ValueError:
            continue
        raise AssertionError(f'accepted {bad!r}')


def test_build_returns_none_when_off_and_rejects_a_bad_design_load():
    assert el.build_electrical_design(el.resolve_electrical(None), 8e6) is None
    for bad in (0.0, -1.0, float('nan'), float('inf')):
        try:
            _design(it_design_w=bad)
        except ValueError:
            continue
        raise AssertionError(f'accepted it_design_w={bad!r}')


# --- loss chain -------------------------------------------------------------

def test_loss_chain_matches_the_hand_computation():
    design = _design(it_design_w=8e6, k=2.0)
    assert design.it_design_w == 8e6 and design.capacity_w == 16e6
    assert design.ups == 'double_conversion'
    loss = el.electrical_loss(design, 5e6)
    assert _close(loss.wiring_w, 15_625.0, rel=1e-12)
    assert _close(loss.pdu_w, 263_437.5, rel=1e-12)
    assert _close(loss.generator_w, 48_000.0, rel=1e-12)
    assert _close(loss.lighting_w, 80_000.0, rel=1e-12)
    expected = _expected(8e6, 2.0, 'double_conversion', 5e6)
    for field, value in expected.items():
        assert _close(getattr(loss, field), value, rel=1e-12), field
    parts = (loss.ups_w + loss.pdu_w + loss.wiring_w + loss.switchgear_w
             + loss.generator_w + loss.lighting_w)
    assert _close(loss.total_w, parts, rel=1e-12)


def test_delta_conversion_chain_and_idle_losses():
    design = _design(it_design_w=3e6, k=1.0, ups='delta_conversion')
    for p in (0.0, 1.2e6, 3e6):
        loss = el.electrical_loss(design, p)
        for field, value in _expected(3e6, 1.0, 'delta_conversion', p).items():
            assert _close(getattr(loss, field), value, rel=1e-12), (p, field)
    idle = el.electrical_loss(design, 0.0)
    assert idle.wiring_w == 0.0 and idle.total_w > 0.0


def test_loss_rejects_a_negative_or_nonfinite_load():
    design = _design()
    for bad in (-1.0, float('nan'), float('inf')):
        try:
            el.electrical_loss(design, bad)
        except ValueError:
            continue
        raise AssertionError(f'accepted load {bad!r}')
    assert el.electrical_loss(design, np.float64(4e6)).total_w > 0.0


def test_lighting_is_fixed_and_generator_scales_with_capacity_factor():
    one, two = _design(k=1.0), _design(k=2.0)
    a, b = el.electrical_loss(one, 4e6), el.electrical_loss(two, 4e6)
    assert a.lighting_w == b.lighting_w == 0.01 * 8e6
    assert _close(b.generator_w, 2.0 * a.generator_w, rel=1e-12)


def test_extra_capacity_raises_part_load_loss_but_cuts_it_near_full_load():
    # d(loss)/dC is about 0.050 - 0.065 x^2, so k = 1 is the smallest loss only
    # below about 88% of the design load.
    half = 4e6
    assert el.electrical_loss(_design(k=2.0), half).total_w > el.electrical_loss(_design(k=1.0), half).total_w
    full = 8e6
    assert el.electrical_loss(_design(k=1.15), full).total_w < el.electrical_loss(_design(k=1.0), full).total_w


# --- factory and env --------------------------------------------------------

_ENVS = {}
_PLANT = {'model': 'sourced', 'server_airflow': 'ashrae_2011_upper'}
_ON = {'model': 'sourced'}


def _env(electrical, plant=None, mw=10.0, mode='scaling'):
    """(env, max_dc_pw) from the factory; None leaves the argument out."""
    key = (repr(electrical), repr(plant), mw, mode)
    if key not in _ENVS:
        kwargs = {}
        if plant is not None:
            kwargs['cooling_plant'] = plant
        if electrical is not None:
            kwargs['electrical'] = electrical
        _ENVS[key] = make_dc_pyeplus_env(dc_config_file='dc_config.json', location='QC',
                                         datacenter_capacity_mw=mw, facility_sizing_mode=mode,
                                         **kwargs)
    return _ENVS[key]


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
          (2, 0.8, 25.0), (2, 1.0, 30.0), (0, 0.2, 15.0)]


def test_explicit_none_matches_the_default_env():
    default, default_pw = _env(None, mw=1.0)
    explicit, explicit_pw = _env({'model': 'none'}, mw=1.0)
    assert default.DC_Config.electrical_design is None
    assert explicit.DC_Config.electrical_design is None
    assert repr(default.ranges) == repr(explicit.ranges)
    assert (default.power_lb_kW, default.power_ub_kW) == (explicit.power_lb_kW, explicit.power_ub_kW)
    assert default_pw == explicit_pw
    assert default.sizing_metadata == explicit.sizing_metadata
    rows = _run(default, _STEPS)
    assert repr(rows) == repr(_run(explicit, _STEPS))
    assert not any(OVERHEAD_KEYS & set(info) for _, _, info in rows)
    assert OVERHEAD_RANGE not in default.ranges


def test_meter_includes_the_overhead_and_peek_matches_the_step():
    env, _ = _env(_ON, _PLANT)
    design = env.DC_Config.electrical_design
    assert design is not None
    for peek, _, info in _run(env, _STEPS):
        loss = el.electrical_loss(design, info['dc_ITE_total_power_kW'] * 1e3)
        assert info['dc_electrical_overhead_kW'] > 0.0
        assert _close(info['dc_electrical_overhead_kW'], loss.total_w / 1e3, rel=1e-12)
        for key, field in BREAKDOWN:
            assert _close(info[key], getattr(loss, field) / 1e3, rel=1e-12), key
        assert _close(sum(info[key] for key, _ in BREAKDOWN),
                      info['dc_electrical_overhead_kW'], rel=1e-12)
        assert _close(info['dc_total_power_kW'],
                      info['dc_ITE_total_power_kW'] + info['dc_HVAC_total_power_kW']
                      + info['dc_electrical_overhead_kW'], rel=1e-12)
        assert _close(peek, info['dc_total_power_kW'], rel=1e-12)


def test_overhead_info_keys_appear_only_when_on():
    off_info = _run(_env(None, _PLANT)[0], _STEPS[:1])[0][2]
    on_info = _run(_env(_ON, _PLANT)[0], _STEPS[:1])[0][2]
    assert not (OVERHEAD_KEYS & set(off_info))
    assert OVERHEAD_KEYS <= set(on_info)
    assert set(on_info) - OVERHEAD_KEYS == set(off_info)


def test_ranges_bounds_and_battery_energy_include_the_overhead():
    env, max_dc_pw = _env(_ON, _PLANT)
    design, r = env.DC_Config.electrical_design, env.ranges
    min_ite, max_ite = r[IT_RANGE][0] / 0.9, r[IT_RANGE][1] / 1.1
    hvac_max = r[HVAC_RANGE][1] / 1.1
    lo = el.electrical_loss(design, min_ite).total_w
    hi = el.electrical_loss(design, max_ite).total_w
    assert _close(r[OVERHEAD_RANGE][0], 0.9 * lo)
    assert _close(r[OVERHEAD_RANGE][1], 1.1 * hi)
    assert _close(r[TOTAL_RANGE][0], 0.9 * (min_ite + lo))
    assert _close(r[TOTAL_RANGE][1], 1.1 * (max_ite + hvac_max + hi))
    assert _close(r['max_battery_energy_Mwh'], 1.1 * (max_ite + hvac_max + hi) / 1e6)
    assert _close(env.power_lb_kW,
                  (r[IT_RANGE][0] + r[HVAC_RANGE][0] + r[OVERHEAD_RANGE][0]) / 1e3)
    assert _close(env.power_ub_kW,
                  (r[IT_RANGE][1] + r[HVAC_RANGE][1] + r[OVERHEAD_RANGE][1]) / 1e3)
    assert _close(max_dc_pw, r[HVAC_RANGE][1] + r[IT_RANGE][1] + r[OVERHEAD_RANGE][1])
    assert OVERHEAD_RANGE not in env.observation_variables


def test_scaling_sizing_counts_the_overhead_in_the_rating():
    on, _ = _env(_ON, _PLANT)
    off, _ = _env(None, _PLANT)
    meta, design = on.sizing_metadata, on.DC_Config.electrical_design
    assert _close(design.it_design_w, meta['it_mw'] * 1e6, rel=1e-12)
    assert design.capacity_w == design.it_design_w
    assert abs(meta['achieved_mw'] - 10.0) / 10.0 <= 0.02
    assert _close(meta['achieved_mw'],
                  meta['it_mw'] + meta['hvac_mw'] + meta['electrical_overhead_mw'], rel=1e-12)
    assert _close(meta['electrical_overhead_mw'],
                  el.electrical_loss(design, design.it_design_w).total_w / 1e6, rel=1e-12)
    assert 'electrical_overhead_mw' not in off.sizing_metadata
    assert meta['server_count'] < off.sizing_metadata['server_count']


def test_capacity_factor_two_doubles_the_design_capacity():
    env, _ = _env({'model': 'sourced', 'capacity_factor': 2.0}, _PLANT, mw=1.0)
    design, meta = env.DC_Config.electrical_design, env.sizing_metadata
    assert _close(design.capacity_w, 2.0 * design.it_design_w, rel=1e-12)
    assert _close(design.it_design_w, meta['it_mw'] * 1e6, rel=1e-12)
    assert abs(meta['achieved_mw'] - 1.0) <= 0.02


def test_legacy_sizing_with_losses_keeps_the_it_and_hvac_ranges():
    on, on_pw = _env(_ON, mode='legacy')
    off, off_pw = _env(None, mode='legacy')
    cfg = on.DC_Config
    fresh = DataCenter.DataCenter_ITModel(
        num_racks=cfg.NUM_RACKS, rack_supply_approach_temp_list=cfg.RACK_SUPPLY_APPROACH_TEMP_LIST,
        rack_CPU_config=cfg.RACK_CPU_CONFIG, max_W_per_rack=cfg.MAX_W_PER_RACK,
        DC_ITModel_config=cfg)
    cpu, fan, _ = fresh.compute_datacenter_IT_load_outlet_temp([100.0] * cfg.NUM_RACKS, 21.6)
    assert _close(cfg.electrical_design.it_design_w, sum(cpu) + sum(fan), rel=1e-12)
    assert on.sizing_metadata == off.sizing_metadata == {'mode': 'legacy'}
    changed = {TOTAL_RANGE, OVERHEAD_RANGE, 'max_battery_energy_Mwh'}
    assert set(on.ranges) - set(off.ranges) == {OVERHEAD_RANGE}
    for key in set(off.ranges) - changed:
        assert repr(on.ranges[key]) == repr(off.ranges[key]), key
    assert on.ranges[TOTAL_RANGE][1] > off.ranges[TOTAL_RANGE][1]
    assert on_pw > off_pw
    _, _, info = _run(on, _STEPS[:2])[-1]
    assert _close(info['dc_total_power_kW'],
                  info['dc_ITE_total_power_kW'] + info['dc_HVAC_total_power_kW']
                  + info['dc_electrical_overhead_kW'], rel=1e-12)


def test_unknown_electrical_settings_are_rejected_by_the_factory():
    for bad in ({'model': 'magic'}, {'bogus': 1}, 'sourced', {'model': 'sourced', 'ups': 'rotary'}):
        try:
            make_dc_pyeplus_env(dc_config_file='dc_config.json', location='QC',
                                datacenter_capacity_mw=1.0, facility_sizing_mode='scaling',
                                electrical=bad)
        except ValueError:
            continue
        raise AssertionError(f'accepted {bad!r}')


# --- metrics ----------------------------------------------------------------

def test_pue_counts_the_electrical_overhead():
    base = {'dc_ITE_total_power_kW': 100.0, 'dc_HVAC_total_power_kW': 30.0}
    plain, with_loss = FacilityMetricAccumulator('episode'), FacilityMetricAccumulator('episode')
    plain.add(dict(base))
    with_loss.add({**base, 'dc_electrical_overhead_kW': 10.0})
    assert _close(plain.snapshot()['episode/efficiency/pue'], 1.3, rel=1e-12)
    assert _close(with_loss.snapshot()['episode/efficiency/pue'], 1.4, rel=1e-12)


def test_missing_key_count_ignores_the_overhead_keys():
    plain, with_keys = FacilityMetricAccumulator('episode'), FacilityMetricAccumulator('episode')
    info = {'bat_SOC': 0.5, 'total_price_cost_this_step_c': 3.0}
    plain.add(dict(info))
    with_keys.add({**info, **{key: 1.0 for key in OVERHEAD_KEYS - {'dc_electrical_overhead_kW'}}})
    assert plain.snapshot() == with_keys.snapshot()


def test_trace_rows_carry_the_overhead_only_when_present():
    info = {key: float(i) for i, key in enumerate(sorted(OVERHEAD_KEYS), start=1)}
    row = build_trace_row(info=info, actions=[1, 1, 1], run_metadata={},
                          terminal=False, truncated=False)
    for i, key in enumerate(sorted(OVERHEAD_KEYS), start=1):
        assert row[f'power/{key}'] == float(i), key
    plain = build_trace_row(info={'dc_total_power_kW': 1.0}, actions=[1, 1, 1],
                            run_metadata={}, terminal=False, truncated=False)
    assert not [key for key in plain if key.removeprefix('power/') in OVERHEAD_KEYS]


# --- EnvConfig and SustainDC -----------------------------------------------

def test_env_config_merges_and_validates_electrical():
    from sustaindc_env import EnvConfig
    assert EnvConfig({})['electrical'] == {'model': 'none', 'ups': 'double_conversion',
                                           'capacity_factor': 1.0}
    merged = EnvConfig({'electrical': {'model': 'sourced'}})['electrical']
    assert merged == {'model': 'sourced', 'ups': 'double_conversion', 'capacity_factor': 1.0}
    for bad in ({'bogus': 1}, {'model': 'magic'}, 'sourced', {'capacity_factor': 0.9},
                {'capacity_factor': float('nan')}, {'ups': 'rotary'}):
        try:
            EnvConfig({'electrical': bad})
        except ValueError:
            continue
        raise AssertionError(f'accepted {bad!r}')


def test_sustaindc_passes_electrical_to_the_dc_and_battery_envs():
    from sustaindc_env import EnvConfig, SustainDC
    config = yaml.safe_load((_REPO_ROOT / 'harl/configs/envs_cfgs/sustaindc.yaml').read_text())
    config['electrical'] = {'model': 'sourced', 'capacity_factor': 2.0}
    env = SustainDC(EnvConfig(config))
    design = env.dc_env.DC_Config.electrical_design
    assert design is not None and _close(design.capacity_w, 2.0 * design.it_design_w, rel=1e-12)
    r = env.dc_env.ranges
    assert _close(env.dc_env.power_ub_kW,
                  (r[IT_RANGE][1] + r[HVAC_RANGE][1] + r[OVERHEAD_RANGE][1]) / 1e3)
    assert env.bat_env.dcload_max == env.dc_env.power_ub_kW / 4
    default_env = SustainDC(EnvConfig(yaml.safe_load(
        (_REPO_ROOT / 'harl/configs/envs_cfgs/sustaindc.yaml').read_text())))
    assert default_env.dc_env.DC_Config.electrical_design is None


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
