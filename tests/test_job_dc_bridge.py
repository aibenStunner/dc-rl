"""The IT-watts entry point in ``dc_gym`` (job-level workload plan, Task 7).

Each test builds the pipeline's simulator (``harl/configs/envs_cfgs/sustaindc_pipeline.yaml``, through
``tests/_plant_month.pipeline_env_args``) and drives its ``dc_env`` directly at a fixed ambient.
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests._harness import run_module_tests
from tests import _plant_month
import envs.dc_gym as dc_gym_module
from sustaindc_env import EnvConfig, SustainDC

_IT_RANGE = 'Facility Total Building Electricity Demand Rate(Whole Building)'
_HEAT_REJECTIONS = ('dry_cooler', 'cooling_tower')
_AMBIENTS = ((-5.0, -6.0), (20.0, 15.0), (30.0, 24.0))     # (dry bulb, wet bulb), C


def _dc(heat_rejection='dry_cooler', ambient=(20.0, 15.0)):
    env = SustainDC(EnvConfig(_plant_month.pipeline_env_args({'heat_rejection': heat_rejection})))
    dc = env.dc_env
    dc.reset()
    dc.set_ambient_temp(*ambient)
    return dc


def _design_w(dc):
    return dc.ranges[_IT_RANGE][1]


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _snapshot(env):
    return copy.deepcopy({
        'setpoint': env.raw_curr_stpt,
        'consecutive': env.consecutive_actions,
        'scale': env.action_scaling_factor,
        'last_action': env.last_action,
        'inlet': env.dc.rackwise_inlet_temp,
        'fan_v': [rack.v_fan_rack for rack in env.dc.racks_list],
        'cpu': env.rackwise_cpu_pwr,
        'itfan': env.rackwise_itfan_pwr,
        'outlet': env.rackwise_outlet_temp,
        'hvac': env.HVAC_load,
        'next_state': env.raw_next_state,
        'info': getattr(env, 'info', None),
        'cpu_load_frac': env.cpu_load_frac,
        'job_it': getattr(env, '_job_it', None),
    })


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def _hvac_w(hvac_loads):
    crac_fan, ct_cooling, _, compressor, cw_pump, ct_pump = hvac_loads
    return crac_fan + ct_cooling + compressor + cw_pump + ct_pump


def test_peek_job_power_equals_the_power_of_a_real_step():
    for heat_rejection in _HEAT_REJECTIONS:
        dc = _dc(heat_rejection)
        design = _design_w(dc)
        for action in (0, 1, 2):
            for level in (0.0, 0.5, 1.0):
                it_w = level * design
                peeked = dc.peek_job_power_kw(action, it_w, level)
                dc.set_job_it_power(it_w, level)
                dc.step(action)
                assert peeked == dc.info['dc_total_power_kW'], (heat_rejection, action, level)


def test_peek_job_power_restores_every_piece_of_plant_state():
    dc = _dc()
    design = _design_w(dc)
    dc.set_job_it_power(0.4 * design, 0.4)
    dc.step(0)
    dc.step(0)
    before = _snapshot(dc)
    for action in (0, 1, 2):
        for level in (0.0, 0.5, 1.0):
            dc.peek_job_power_kw(action, level * design, level)
    assert _same(before, _snapshot(dc))
    dc.set_shifted_wklds(0.3)                                    # a peek never switches the utilization path over
    dc.step(1)
    before = _snapshot(dc)
    dc.peek_job_power_kw(2, 0.9 * design, 0.9)
    assert _same(before, _snapshot(dc))
    for it_w, u_air in ((-1.0, 0.5), (math.nan, 0.5), (math.inf, 0.5), (design, -0.01), (design, 1.01),
                        (design, math.nan)):
        _expect(ValueError, '', dc.peek_job_power_kw, 1, it_w, u_air)
    assert _same(before, _snapshot(dc))
    original = dc_gym_module.sourced_cooling_plant.evaluate_plant

    def failing(*args, **kwargs):
        raise RuntimeError('plant failure')

    dc_gym_module.sourced_cooling_plant.evaluate_plant = failing
    try:
        _expect(RuntimeError, 'plant failure', dc.peek_job_power_kw, 0, 0.8 * design, 0.8)
    finally:
        dc_gym_module.sourced_cooling_plant.evaluate_plant = original
    assert _same(before, _snapshot(dc))


def test_the_meter_carries_exactly_the_job_it_power():
    dc = _dc()
    design = _design_w(dc)
    n = dc.DC_Config.NUM_RACKS
    rho_c = dc.DC_Config.RHO_AIR * dc.DC_Config.C_AIR
    for level in (0.0, 0.37, 1.0):
        it_w = level * design
        dc.set_job_it_power(it_w, level)
        dc.step(1)
        info = dc.info
        assert info['dc_ITE_total_power_kW'] == it_w / 1e3, level
        assert info['dc_cpu_workload_fraction'] == level
        loss = dc._electrical_loss(it_w)
        assert info['dc_total_power_kW'] == (it_w + dc.HVAC_load + loss.total_w) / 1e3, level
        assert dc.rackwise_cpu_pwr == [it_w / n] * n and dc.rackwise_itfan_pwr == [0.0] * n
        assert dc.rackwise_outlet_temp == [inlet + (it_w / n) / (rho_c * rack.get_total_rack_fan_v())
                                           for inlet, rack in zip(dc.dc.rackwise_inlet_temp, dc.dc.racks_list)]


def _falls(values):
    return any(b < a for a, b in zip(values, values[1:]))


def test_hvac_power_never_falls_as_job_it_power_rises():
    """Wherever the plant itself is monotone. The cooling tower at -5 C is not: its HVAC dips between 20% and 30%
    load on the utilization path too, so there the test pins that the dip is the plant's own."""
    for heat_rejection in _HEAT_REJECTIONS:
        dc = _dc(heat_rejection)
        for ambient in _AMBIENTS:
            dc.set_ambient_temp(*ambient)
            design, setpoint = _design_w(dc), dc.raw_curr_stpt
            hvac = [_hvac_w(dc._evaluate_plant_job(setpoint, i / 10 * design, i / 10)[4]) for i in range(11)]
            assert hvac[-1] > hvac[0], (heat_rejection, ambient, hvac)
            if (heat_rejection, ambient) == ('cooling_tower', (-5.0, -6.0)):
                utilization = [_hvac_w(dc._evaluate_plant(setpoint, i / 10)[4]) for i in range(11)]
                assert _falls(utilization), utilization
            else:
                assert not _falls(hvac), (heat_rejection, ambient, hvac)


def test_the_job_path_meets_the_same_plant_as_the_utilization_path():
    """Given the utilization path's IT watts and the same fan utilization, the job path's sourced-plant HVAC and
    plant result are exactly the utilization path's: the bridge changes what the racks draw, never the plant."""
    for heat_rejection in _HEAT_REJECTIONS:
        dc = _dc(heat_rejection)
        for ambient in _AMBIENTS:
            dc.set_ambient_temp(*ambient)
            setpoint = dc.raw_curr_stpt
            for level in (0.0, 0.25, 0.6, 1.0):
                utilization = dc._evaluate_plant(setpoint, level)
                job = dc._evaluate_plant_job(setpoint, utilization[3], level)
                assert job[3] == utilization[3]
                assert job[4] == utilization[4] and job[5] == utilization[5], (heat_rejection, ambient, level)


def test_the_setpoint_changes_airflow_but_not_it_power():
    dc = _dc()
    it_w = 0.6 * _design_w(dc)
    results, flows = {}, {}
    for setpoint in (15.0, 21.6):
        results[setpoint] = dc._evaluate_plant_job(setpoint, it_w, 0.6)
        flows[setpoint] = sum(rack.get_total_rack_fan_v() for rack in dc.dc.racks_list)
    low, high = results[15.0], results[21.6]
    assert low[3] == high[3] == it_w and low[0] == high[0] and low[1] == high[1]
    assert flows[21.6] > flows[15.0]
    assert len(low) == 6 and len(low[2]) == dc.DC_Config.NUM_RACKS and low[2] != high[2]


def test_set_job_it_power_refuses_bad_input_and_set_shifted_wklds_clears_it():
    dc = _dc()
    design = _design_w(dc)
    dc.set_job_it_power(0.5 * design, 0.5)
    for it_w, u_air, fragment in ((-1.0, 0.5, 'watts'), (math.nan, 0.5, 'watts'), (design, -0.01, 'u_air'),
                                  (design, 1.01, 'u_air'), (design, math.nan, 'u_air')):
        _expect(ValueError, fragment, dc.set_job_it_power, it_w, u_air)
    assert dc._job_it == (0.5 * design, 0.5)                        # a refused call changes nothing
    dc.set_shifted_wklds(0.5)
    assert dc._job_it is None


_FACILITIES = ({'heat_rejection': 'dry_cooler'}, {'heat_rejection': 'cooling_tower'}, {'server_airflow': 'legacy'})
_SETPOINTS = (15.0, 16.1, 17.3, 18.0, 19.45, 20.7, 21.6)
_LOADS = ((0.0, 0.0), (0.05, 0.05), (0.2, 0.2), (0.25, 0.25), (0.5, 0.2), (0.62, 0.62), (0.9, 0.9), (1.0, 1.0))


def _dc_from(extra, ambient):
    env = SustainDC(EnvConfig(_plant_month.pipeline_env_args(extra)))
    dc = env.dc_env
    dc.reset()
    dc.set_ambient_temp(*ambient)
    return dc


def _one_rack_at_a_time(dc, setpoint, it_load_w, u_air):
    """The job plant before racks were grouped: the rack model runs on every rack."""
    n = dc.DC_Config.NUM_RACKS
    dc.dc.compute_datacenter_IT_load_outlet_temp(ITE_load_pct_list=[u_air * 100 for _ in range(n)],
                                                 CRAC_setpoint=setpoint)
    rack_w = it_load_w / n
    outlets = [inlet + rack_w / (dc.DC_Config.RHO_AIR * dc.DC_Config.C_AIR * rack.get_total_rack_fan_v())
               for inlet, rack in zip(dc.dc.rackwise_inlet_temp, dc.dc.racks_list)]
    return dc._plant_loads(setpoint, [rack_w] * n, [0.0] * n, outlets, it_load_w)


def _rack_state(dc):
    return list(dc.dc.rackwise_inlet_temp), [rack.v_fan_rack.copy() for rack in dc.dc.racks_list]


def _plant_values(result):
    *values, plant = result
    return values + [None if plant is None else vars(plant)]


def test_the_job_plant_matches_the_one_rack_at_a_time_model_bit_for_bit():
    for extra in _FACILITIES:
        dc = _dc_from(extra, _AMBIENTS[0])
        design = _design_w(dc)
        for ambient in _AMBIENTS:
            dc.set_ambient_temp(*ambient)
            for setpoint in _SETPOINTS:
                for level, u_air in _LOADS:
                    grouped = _plant_values(dc._evaluate_plant_job(setpoint, level * design, u_air))
                    grouped_state = _rack_state(dc)
                    reference = _plant_values(_one_rack_at_a_time(dc, setpoint, level * design, u_air))
                    assert _same(grouped, reference), (extra, ambient, setpoint, level, u_air)
                    assert _same(grouped_state, _rack_state(dc)), (extra, ambient, setpoint, level, u_air)


def _rack_params(rack):
    def param(name, value):
        if isinstance(value, np.ndarray):
            return value.tobytes()
        return id(value) if name == 'rack_config' else value

    return tuple(sorted((name, param(name, value))
                        for name, value in vars(rack).items() if name not in ('v_fan_rack', 'CPU_list')))


def test_a_job_plant_evaluation_runs_the_rack_model_once_per_distinct_rack_and_inlet():
    dc = _dc()
    design = _design_w(dc)
    racks = dc.dc.racks_list
    distinct = {(_rack_params(rack), rack.clamp_supply_approach_temp(approach))
                for rack, approach in zip(racks, dc.dc.rack_supply_approach_temp_list)}
    assert 1 < len(distinct) < len(racks)
    rack_class = dc_gym_module.DataCenter.Rack
    model, fan_total = rack_class.compute_instantaneous_pwr_vecd, rack_class.get_total_rack_fan_v
    calls, totals = [], []

    def counting(rack, inlet_temp, load_pct):
        calls.append(rack)
        return model(rack, inlet_temp, load_pct)

    def counting_totals(rack):
        totals.append(rack)
        return fan_total(rack)

    rack_class.compute_instantaneous_pwr_vecd, rack_class.get_total_rack_fan_v = counting, counting_totals
    try:
        dc.peek_job_power_kw(2, 0.6 * design, 0.6)
        assert (len(calls), len(totals)) == (len(distinct), len(distinct)), (len(calls), len(totals), len(distinct))
        del calls[:], totals[:]
        dc.set_job_it_power(0.6 * design, 0.6)
        dc.step(0)
        assert len(calls) == len(distinct), (len(calls), len(distinct))
    finally:
        rack_class.compute_instantaneous_pwr_vecd, rack_class.get_total_rack_fan_v = model, fan_total


def test_a_rack_without_airflow_is_refused_on_the_job_path_and_a_peek_restores_the_plant():
    dc = _dc()
    design = _design_w(dc)
    for rack in dc.dc.racks_list:
        rack.IT_FAN_FULL_LOAD_V = np.zeros_like(rack.IT_FAN_FULL_LOAD_V)
    before = _snapshot(dc)
    _expect(ValueError, 'rack airflow must be positive', dc.peek_job_power_kw, 1, 0.5 * design, 0.5)
    assert _same(before, _snapshot(dc))
    dc.set_job_it_power(0.5 * design, 0.5)
    _expect(ValueError, 'rack airflow must be positive', dc.step, 1)


def test_set_shifted_wklds_returns_to_the_utilization_path_bit_for_bit():
    job_dc, plain_dc = _dc(), _dc()
    job_dc.set_job_it_power(0.7 * _design_w(job_dc), 0.7)
    job_dc.step(2)
    plain_dc.set_shifted_wklds(0.2)
    plain_dc.step(2)
    assert not _same(_snapshot(job_dc), _snapshot(plain_dc))
    for action, utilization in ((0, 0.4), (1, 0.9), (2, 0.55)):
        for dc in (job_dc, plain_dc):
            dc.set_shifted_wklds(utilization)
            dc.step(action)
        assert _same(_snapshot(job_dc), _snapshot(plain_dc)), (action, utilization)


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
