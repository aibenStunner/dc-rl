"""Sourced air-cooled chilled-water plant with a dry-cooler water economizer.

Selected with ``cooling_plant: {model: sourced}``. The default ``legacy``
model keeps the original ``DataCenter.calculate_HVAC_power`` path unchanged.
``cooling_plant.heat_rejection`` (default ``dry_cooler``, this plant) can switch
a sourced plant to the water-cooled plant of ``envs/water_cooled_plant.py``,
which shares this module's CRAH fan, chilled-water loop, pump, chiller count
and constants; this module's own equations do not change with the key.

Plant boundary, per interval (steady state, 15-minute average):

    IT heat + CRAH fan heat -> CRAH coil -> chilled water
    chilled water -> dry-cooler economizer (series, upstream) -> chillers

Sources (every number below has one; nothing is fitted to this simulator):

- Chiller capacity and efficiency curves: openstudio-standards
  ``ashrae_90_1.curves.json``, AirCooled_Chiller_2010_PathA_CAPFT and
  AirCooled_Chiller_2010_PathA_EIRFT (biquadratic in leaving chilled-water
  temperature x and outdoor dry bulb y, x in [5, 10] C, y in [12.7, 51.67] C)
  and AirCooled_Chiller_AllCapacities_2004_2010_EIRFPLR (quadratic in PLR,
  [0, 1]). Curve inputs are clamped to those bounds, as EnergyPlus does.
- Reference COP: ASHRAE 90.1-2019 Table 6.8.1-3 Path A, air-cooled chiller
  >= 150 tons, minimum full-load EER 10.1 Btu/Wh = 2.960 W/W. The rating
  includes the condenser fans.
- Part-load semantics: EnergyPlus Chiller:Electric:EIR with the IDD defaults
  minimum part-load ratio 0.1 (cycling below it) and minimum unloading ratio
  0.2 (false loading below it).
- Chiller count: openstudio-standards PRM baseline rule (plantloop.rb):
  1 chiller up to 300 tons, 2 below 600 tons, otherwise floor(tons/800) + 1
  and at least 2. That rule is written for the water-cooled baseline; it is
  used here only to split capacity into units.
- Temperatures: 55 F supply air, 44/56 F chilled water. Chilled-water supply
  follows the CRAH supply setpoint with the same 11 F (6.11 K) approach.
- CRAH fan: W/cfm on a 20 F supply-air temperature rise at design IT load,
  0.75 W/cfm by default (sensitivity values 0.5 and 1.25), the Single Zone
  VAV fan curve in openstudio-standards ``hvac/components/fan.rb``, with a
  10% minimum flow fraction.
- Chilled-water pump: Appendix G 22 W/gpm at design flow, variable speed with
  differential-pressure reset curve, 25% minimum flow.
- Economizer: ASHRAE Addendum bu to 90.1-2007, water economizers for
  computer rooms with dry coolers sized for the full load at 35 F dry bulb
  (secondary sources place it in 90.1-2010 section 6.5.1.2.1). Effectiveness
  is fixed so the dry cooler carries the full design load at 35 F outdoor
  air: (56 - 44) / (56 - 35).
- Dry-cooler fan: either 90.1-2019 dry-cooler minimum 4.5 gpm/hp at design
  chilled-water flow (``code_minimum``, the default and the most power a
  compliant unit may draw), or the EnergyPlus fluid-cooler autosize value
  0.0105 W per W of design capacity (``energyplus_autosize``). The fan cycles
  in proportion when free cooling exceeds the load, as in EnergyPlus
  single-speed fluid coolers, and otherwise runs at full speed.

Known simplifications (reported, not hidden): economizer effectiveness is held
constant off-design; pump heat is not added to the coil; dry-cooler pressure
drop on the pump is ignored; chilled water above 10 C is outside the
published curves, so the chiller efficiency benefit stops at a 16.1 C CRAH
setpoint; CRAH airflow scales with server airflow relative to its design
value, not with absolute server airflow.
"""
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from envs.server_airflow import SERVER_AIRFLOW_MODELS

# --- published constants ------------------------------------------------------

CAPFT_COEFFS = (1.0433825, 0.0407073, 0.0004506, -0.0041514, -8.86e-05, -0.0003467)
EIRFT_COEFFS = (0.5961915, -0.0099496, 0.0007888, 0.0004506, 0.0004875, -0.0007623)
CURVE_CHWS_BOUNDS_C = (5.0, 10.0)
CURVE_OA_BOUNDS_C = (12.7, 51.67)
EIRFPLR_COEFFS = (0.141, 0.655, 0.203)

BTU_PER_WH = 3.412141633
COP_REF = 10.1 / BTU_PER_WH
CHILLER_MIN_PLR = 0.1
CHILLER_MIN_UNLOAD = 0.2
TON_W = 3516.85284

CHW_APPROACH_K = 11.0 * 5.0 / 9.0       # 55 F supply air minus 44 F chilled water
CHW_DELTA_K = 12.0 * 5.0 / 9.0          # 44/56 F chilled water
ECONOMIZER_EFFECTIVENESS = (56.0 - 44.0) / (56.0 - 35.0)

BTU_PER_H_PER_KW = 3412.14163
CFM_PER_KW = BTU_PER_H_PER_KW / (1.08 * 20.0)    # 20 F air-side rise
GPM_PER_KW = BTU_PER_H_PER_KW / (500.0 * 12.0)   # 12 F water-side rise

FAN_CURVE_COEFFS = (0.027827882, 0.026583195, -0.0870687, 1.03091975)
FAN_MIN_FLOW_FRACTION = 0.1
PUMP_W_PER_GPM = 22.0
PUMP_CURVE_COEFFS = (0.0, 0.0205, 0.4101, 0.5753)
MIN_CHW_FLOW_FRACTION = 0.25

DRY_COOLER_GPM_PER_HP = 4.5
HP_W = 745.699872
ENERGYPLUS_FLUID_COOLER_FAN_W_PER_W = 0.0105

ECONOMIZER_MODES = ('auto', 'on', 'off')
COOLING_PLANT_MODELS = ('legacy', 'sourced')
DRY_COOLER_FAN_BASES = ('code_minimum', 'energyplus_autosize')
# Heat rejection under model 'sourced': 'dry_cooler' is the air-cooled plant above,
# 'cooling_tower' the water-cooled plant in envs/water_cooled_plant.py.
HEAT_REJECTION_MODES = ('dry_cooler', 'cooling_tower')
# How a cooling action moves the CRAC setpoint, see dc_gym._next_setpoint.
SETPOINT_STEP_MODES = ('escalating', 'fixed')
# Cooling-tower blowdown: the tower's cycles of concentration, E+ IDD default 3.0, minimum
# 2.0 (sources table row 44, 45; report 2026-12-12-water-cooled-plant-sources.md).
MIN_CYCLES_OF_CONCENTRATION = 2.0
COOLING_PLANT_DEFAULTS = {
    'model': 'legacy',
    'crah_fan_w_per_cfm': 0.75,
    'dry_cooler_fan_basis': 'code_minimum',
    # Server airflow versus inlet temperature, see envs/server_airflow.py.
    # Independent of model; 'legacy' keeps the dc_config fan curve.
    'server_airflow': 'legacy',
    # HVAC model behind scaling sizing and the HVAC and power bounds.
    # 'legacy' keeps the original HVAC equations; 'plant' uses the runtime
    # plant, which differs only under model 'sourced'.
    'sizing_hvac': 'legacy',
    # 'dry_cooler' keeps the air-cooled plant exactly; 'cooling_tower' selects the
    # water-cooled plant and needs model 'sourced'.
    'heat_rejection': 'dry_cooler',
    # Used only by 'cooling_tower', where it sets blowdown.
    'cycles_of_concentration': 3.0,
    # 'escalating' keeps upstream's run-length scaling: a fourth same-direction up
    # press moves the setpoint by 2 degrees instead of 1. 'fixed' moves it by exactly
    # the action's delta every time. Independent of model.
    'setpoint_step': 'escalating',
}
SIZING_HVAC_MODES = ('legacy', 'plant')
_FLOW_CLAMP_TOL = 1e-9


def _clamp(value, low, high):
    return min(max(value, low), high)


def _biquadratic(coeffs, x, y):
    x = _clamp(x, *CURVE_CHWS_BOUNDS_C)
    y = _clamp(y, *CURVE_OA_BOUNDS_C)
    c = coeffs
    return c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y


def capft(t_chws_c, t_oa_c):
    """Available capacity over reference capacity."""
    return _biquadratic(CAPFT_COEFFS, t_chws_c, t_oa_c)


def eirft(t_chws_c, t_oa_c):
    """Full-load EIR over reference EIR."""
    return _biquadratic(EIRFT_COEFFS, t_chws_c, t_oa_c)


def eirfplr(plr):
    """Part-load EIR modifier; PLR is clamped to [0, 1]."""
    p = _clamp(plr, 0.0, 1.0)
    c = EIRFPLR_COEFFS
    return c[0] + c[1] * p + c[2] * p * p


def chw_supply_temp_c(setpoint_c):
    """Chilled-water supply temperature that holds the CRAH supply setpoint."""
    return setpoint_c - CHW_APPROACH_K


def chiller_available_w(ref_cap_w, t_chws_c, t_oa_c):
    """One chiller's available capacity at these temperatures."""
    return ref_cap_w * max(0.0, capft(t_chws_c, t_oa_c))


def eir_chiller_power_w(load_w, ref_cap_w, t_chws_c, t_oa_c):
    """Electric power of one chiller carrying load_w (EnergyPlus EIR model)."""
    if load_w <= 0.0:
        return 0.0
    available = chiller_available_w(ref_cap_w, t_chws_c, t_oa_c)
    if available <= 0.0:
        return 0.0
    plr = min(load_w / available, 1.0)
    cycling = plr / CHILLER_MIN_PLR if plr < CHILLER_MIN_PLR else 1.0
    plr_eval = max(plr, CHILLER_MIN_UNLOAD)
    return available / COP_REF * eirfplr(plr_eval) * eirft(t_chws_c, t_oa_c) * cycling


def prm_chiller_count(total_cap_w):
    """Number of chillers for a plant of total_cap_w (PRM baseline rule)."""
    tons = total_cap_w / TON_W
    if tons <= 300.0:
        return 1
    if tons < 600.0:
        return 2
    count = math.floor(tons / 800.0) + 1
    return count + 1 if count == 1 else count


def _fan_curve(flow_fraction):
    c = FAN_CURVE_COEFFS
    f = flow_fraction
    return c[0] + c[1] * f + c[2] * f * f + c[3] * f ** 3


def crah_fan_power_w(flow_fraction, design_it_w, w_per_cfm):
    """CRAH fan power and whether the flow fraction left [0.1, 1].

    Design airflow is the volume that carries design IT heat at a 20 F rise.
    """
    clamped = (flow_fraction < FAN_MIN_FLOW_FRACTION - _FLOW_CLAMP_TOL
               or flow_fraction > 1.0 + _FLOW_CLAMP_TOL)
    f = _clamp(flow_fraction, FAN_MIN_FLOW_FRACTION, 1.0)
    design_w = w_per_cfm * CFM_PER_KW * design_it_w / 1e3
    return design_w * _fan_curve(f), clamped


def pump_power_w(flow_fraction, design_coil_w):
    """Chilled-water pump power at a flow fraction of design flow."""
    c = PUMP_CURVE_COEFFS
    f = flow_fraction
    design_w = PUMP_W_PER_GPM * GPM_PER_KW * design_coil_w / 1e3
    return design_w * (c[0] + c[1] * f + c[2] * f * f + c[3] * f ** 3)


@dataclass(frozen=True)
class PlantDesign:
    n_chillers: int
    chiller_ref_cap_w: float
    design_coil_w: float
    design_it_w: float
    design_server_airflow_m3s: float
    crah_fan_w_per_cfm: float
    dry_cooler_fan_full_w: float
    design_ambient_c: float
    economizer_effectiveness: float = ECONOMIZER_EFFECTIVENESS
    dry_cooler_fan_basis: str = 'code_minimum'


@dataclass(frozen=True)
class PlantResult:
    crah_fan_w: float
    crah_flow_fraction: float
    crah_flow_clamped: bool
    coil_load_w: float
    chw_supply_c: float
    chw_return_c: float
    chw_flow_fraction: float
    pump_w: float
    economizer_on: bool
    free_cooling_w: float
    free_cooling_fraction: float
    dry_cooler_fan_w: float
    chillers_running: int
    chiller_plr: float
    chiller_power_w: float
    unmet_cooling_w: float
    available_cooling_w: float

    def hvac_tuple(self):
        """Values for the dc_gym HVAC slots, in W: (CRAC fan, CT fan, CRAC
        cooling load, compressor, chilled-water pump, CT pump)."""
        return (self.crah_fan_w, self.dry_cooler_fan_w, self.coil_load_w,
                self.chiller_power_w, self.pump_w, 0.0)


def _stage_chillers(design, load_w, t_chws_c, t_oa_c):
    avail_each = chiller_available_w(design.chiller_ref_cap_w, t_chws_c, t_oa_c)
    if load_w <= 0.0:
        return 0, 0.0, 0.0, 0.0, avail_each
    if avail_each <= 0.0:
        return 0, 0.0, 0.0, load_w, avail_each
    running = min(design.n_chillers, max(1, math.ceil(load_w / avail_each - 1e-9)))
    per_unit = load_w / running
    plr = min(1.0, per_unit / avail_each)
    power = running * eir_chiller_power_w(per_unit, design.chiller_ref_cap_w, t_chws_c, t_oa_c)
    unmet = max(0.0, load_w - design.n_chillers * avail_each)
    return running, plr, power, unmet, avail_each


def _plant_result(design, common, coil_w, t_chws_c, t_oa_c, q_fc_full, use_economizer):
    if use_economizer and q_fc_full > 0.0:
        economizer_on = True
        if q_fc_full >= coil_w:
            free_cooling_w = coil_w
            fan_w = design.dry_cooler_fan_full_w * coil_w / q_fc_full
            chiller_load_w = 0.0
        else:
            free_cooling_w = q_fc_full
            fan_w = design.dry_cooler_fan_full_w
            chiller_load_w = coil_w - q_fc_full
    else:
        economizer_on = False
        free_cooling_w = 0.0
        fan_w = 0.0
        chiller_load_w = coil_w
    running, plr, power_w, unmet_w, avail_each = _stage_chillers(
        design, chiller_load_w, t_chws_c, t_oa_c)
    available_w = (q_fc_full if economizer_on else 0.0) + design.n_chillers * avail_each
    return PlantResult(
        economizer_on=economizer_on,
        free_cooling_w=free_cooling_w,
        free_cooling_fraction=free_cooling_w / coil_w if coil_w > 0.0 else 0.0,
        dry_cooler_fan_w=fan_w,
        chillers_running=running,
        chiller_plr=plr,
        chiller_power_w=power_w,
        unmet_cooling_w=unmet_w,
        available_cooling_w=available_w,
        **common,
    )


def evaluate_plant(design, setpoint_c, ambient_c, it_load_w, server_airflow_m3s,
                   economizer='auto'):
    """Steady-state plant operation for one interval.

    ``economizer``: 'auto' meets the most load and, at equal unmet load, takes
    the mode with lower chiller plus dry-cooler fan power; 'on' and 'off' force
    the mode (for tests and diagnostics).
    """
    if economizer not in ECONOMIZER_MODES:
        raise ValueError(f'economizer must be one of {ECONOMIZER_MODES}, got {economizer!r}')
    setpoint_c = float(setpoint_c)
    ambient_c = float(ambient_c)
    it_load_w = float(it_load_w)
    flow_fraction = float(server_airflow_m3s) / design.design_server_airflow_m3s

    crah_w, clamped = crah_fan_power_w(flow_fraction, design.design_it_w,
                                       design.crah_fan_w_per_cfm)
    coil_w = it_load_w + crah_w
    t_chws = chw_supply_temp_c(setpoint_c)
    load_fraction = coil_w / design.design_coil_w
    chw_flow = _clamp(load_fraction, MIN_CHW_FLOW_FRACTION, 1.0)
    t_chwr = t_chws + CHW_DELTA_K * load_fraction / chw_flow
    capacity_rate_w_per_k = design.design_coil_w / CHW_DELTA_K * chw_flow
    if ambient_c < t_chwr:
        q_fc_full = design.economizer_effectiveness * capacity_rate_w_per_k * (t_chwr - ambient_c)
    else:
        q_fc_full = 0.0

    common = dict(
        crah_fan_w=crah_w,
        crah_flow_fraction=flow_fraction,
        crah_flow_clamped=clamped,
        coil_load_w=coil_w,
        chw_supply_c=t_chws,
        chw_return_c=t_chwr,
        chw_flow_fraction=chw_flow,
        pump_w=pump_power_w(chw_flow, design.design_coil_w),
    )
    args = (design, common, coil_w, t_chws, ambient_c, q_fc_full)
    if economizer == 'on':
        return _plant_result(*args, True)
    if economizer == 'off':
        return _plant_result(*args, False)
    on = _plant_result(*args, True)
    off = _plant_result(*args, False)
    if abs(on.unmet_cooling_w - off.unmet_cooling_w) > 1e-9 * max(coil_w, 1.0):
        return on if on.unmet_cooling_w < off.unmet_cooling_w else off
    on_w = on.chiller_power_w + on.dry_cooler_fan_w
    off_w = off.chiller_power_w + off.dry_cooler_fan_w
    return on if on_w < off_w else off


# --- design -------------------------------------------------------------------

def sizing_points(dc_config, min_setpoint_c, max_setpoint_c):
    """(setpoint, IT load W, server airflow m3/s) at full utilization over the
    setpoint range on a 0.1 C grid plus the maximum."""
    import envs.datacenter as DataCenter

    dc = DataCenter.DataCenter_ITModel(
        num_racks=dc_config.NUM_RACKS,
        rack_supply_approach_temp_list=dc_config.RACK_SUPPLY_APPROACH_TEMP_LIST,
        rack_CPU_config=dc_config.RACK_CPU_CONFIG,
        max_W_per_rack=dc_config.MAX_W_PER_RACK,
        DC_ITModel_config=dc_config)
    grid = np.round(np.arange(min_setpoint_c, max_setpoint_c + 1e-9, 0.1), 6)
    setpoints = sorted({float(sp) for sp in grid} | {float(max_setpoint_c)})
    points = []
    for sp in setpoints:
        cpu, fan, _ = dc.compute_datacenter_IT_load_outlet_temp(
            ITE_load_pct_list=[100.0] * dc_config.NUM_RACKS, CRAC_setpoint=sp)
        airflow = sum(rack.get_total_rack_fan_v() for rack in dc.racks_list)
        points.append((sp, float(sum(cpu) + sum(fan)), float(airflow)))
    return points


def build_plant_design(points, design_ambient_c, crah_fan_w_per_cfm=0.75,
                       dry_cooler_fan_basis='code_minimum'):
    """Size the plant so every full-load point is met at the design ambient."""
    if not points:
        raise ValueError('sizing needs at least one point')
    if dry_cooler_fan_basis not in DRY_COOLER_FAN_BASES:
        raise ValueError(f'dry_cooler_fan_basis must be one of {DRY_COOLER_FAN_BASES}')
    design_airflow = max(airflow for _, _, airflow in points)
    if not design_airflow > 0.0:
        raise ValueError('design server airflow must be positive')
    design_it = max(it_w for _, it_w, _ in points)
    coils = [(sp, it_w + crah_fan_power_w(airflow / design_airflow, design_it,
                                          crah_fan_w_per_cfm)[0])
             for sp, it_w, airflow in points]
    design_coil = max(coil for _, coil in coils)
    total_cap = max(coil / capft(chw_supply_temp_c(sp), design_ambient_c) for sp, coil in coils)
    n_chillers = prm_chiller_count(total_cap)
    if dry_cooler_fan_basis == 'code_minimum':
        fan_full_w = GPM_PER_KW * design_coil / 1e3 / DRY_COOLER_GPM_PER_HP * HP_W
    else:
        fan_full_w = ENERGYPLUS_FLUID_COOLER_FAN_W_PER_W * design_coil
    return PlantDesign(
        n_chillers=n_chillers,
        chiller_ref_cap_w=total_cap / n_chillers,
        design_coil_w=design_coil,
        design_it_w=design_it,
        design_server_airflow_m3s=design_airflow,
        crah_fan_w_per_cfm=float(crah_fan_w_per_cfm),
        dry_cooler_fan_full_w=fan_full_w,
        design_ambient_c=float(design_ambient_c),
        dry_cooler_fan_basis=dry_cooler_fan_basis,
    )


def resolve_cooling_plant(cfg):
    """Validated cooling_plant settings merged onto the defaults."""
    if cfg is None:
        return dict(COOLING_PLANT_DEFAULTS)
    if not isinstance(cfg, Mapping):
        raise ValueError('cooling_plant must be a mapping')
    unknown = set(cfg) - set(COOLING_PLANT_DEFAULTS)
    if unknown:
        raise ValueError(f'cooling_plant.{min(unknown, key=repr)} is unknown')
    merged = dict(COOLING_PLANT_DEFAULTS)
    merged.update(cfg)
    if merged['model'] not in COOLING_PLANT_MODELS:
        raise ValueError(f'cooling_plant.model must be one of {COOLING_PLANT_MODELS}')
    w_per_cfm = merged['crah_fan_w_per_cfm']
    if (isinstance(w_per_cfm, bool) or not isinstance(w_per_cfm, numbers.Real)
            or not math.isfinite(w_per_cfm) or w_per_cfm <= 0):
        raise ValueError('cooling_plant.crah_fan_w_per_cfm must be a positive finite number')
    if merged['dry_cooler_fan_basis'] not in DRY_COOLER_FAN_BASES:
        raise ValueError(f'cooling_plant.dry_cooler_fan_basis must be one of {DRY_COOLER_FAN_BASES}')
    airflow = merged['server_airflow']
    if not isinstance(airflow, str) or airflow not in SERVER_AIRFLOW_MODELS:
        raise ValueError(f'cooling_plant.server_airflow must be one of {SERVER_AIRFLOW_MODELS}')
    sizing = merged['sizing_hvac']
    if not isinstance(sizing, str) or sizing not in SIZING_HVAC_MODES:
        raise ValueError(f'cooling_plant.sizing_hvac must be one of {SIZING_HVAC_MODES}')
    heat_rejection = merged['heat_rejection']
    if not isinstance(heat_rejection, str) or heat_rejection not in HEAT_REJECTION_MODES:
        raise ValueError(f'cooling_plant.heat_rejection must be one of {HEAT_REJECTION_MODES}')
    cycles = merged['cycles_of_concentration']
    if (isinstance(cycles, bool) or not isinstance(cycles, numbers.Real)
            or not math.isfinite(cycles) or cycles < MIN_CYCLES_OF_CONCENTRATION):
        raise ValueError('cooling_plant.cycles_of_concentration must be a finite number of at least '
                         f'{MIN_CYCLES_OF_CONCENTRATION}')
    setpoint_step = merged['setpoint_step']
    if not isinstance(setpoint_step, str) or setpoint_step not in SETPOINT_STEP_MODES:
        raise ValueError(f'cooling_plant.setpoint_step must be one of {SETPOINT_STEP_MODES}')
    if heat_rejection == 'cooling_tower' and merged['model'] != 'sourced':
        raise ValueError("cooling_plant.heat_rejection 'cooling_tower' needs cooling_plant.model "
                         "'sourced': the legacy plant has no water-cooled variant and keeps "
                         'reporting 0 water')
    return merged
