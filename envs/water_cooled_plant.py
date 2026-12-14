"""Sourced water-cooled chilled-water plant with an open cooling tower.

Selected with ``cooling_plant: {model: sourced, heat_rejection: cooling_tower}``. The
default ``heat_rejection: dry_cooler`` is the air-cooled plant of
``envs/sourced_cooling_plant.py``, which this module does not change. Only heat rejection
differs between the two plants: the CRAH fan, the chilled-water loop and pump, the chiller
count rule, the part-load limits and the economizer effectiveness are the air-cooled
plant's own functions and constants.

Plant boundary, per interval (steady state, 15-minute average):

    IT heat + CRAH fan heat -> CRAH coil -> chilled water
    chilled water -> plate heat exchanger / tower economizer (series, upstream) -> chillers
    chillers' condensers -> constant-volume condenser pumps -> open cooling tower

Sources. Row numbers are the rows of ``reports/2026-12-12-water-cooled-plant-sources.md``
(Task 1), where each value has its URL, location and primary-or-secondary label. Nothing
below is fitted to this simulator.

- Chiller type and count (rows 1, 2): ASHRAE 90.1 Appendix G, G3.1.3.7, water-cooled
  centrifugal chillers, at least two, none over 800 tons, equal sizes; the air-cooled
  plant's ``prm_chiller_count`` already encodes that rule.
- Full-load efficiency (row 3): 90.1-2019 Table 6.8.1-3 Path A, water-cooled centrifugal
  600 tons or more, 0.560 kW/ton, COP 6.280. The rating covers the compressor only, so the
  tower fan and condenser pump are added separately.
- Chiller curves (rows 5, 6, 7, 9): the Lord 2010 curves that openstudio-standards
  (``ashrae_90_1.curves.json``) picks for a 90.1-2019 Path A centrifugal chiller:
  WaterCooled_Centrifugal_Chiller_2010_PathA_CAPFT and _EIRFT (biquadratic in leaving
  chilled-water temperature x and leaving condenser-water temperature y, x in [5, 10] C,
  y in [17.78, 46.11] C) and WaterCooled_Centrifugal_Chiller_GT600_2010_PathA_EIRFPLR
  (bicubic in leaving condenser water, [31.13, 36.52] C, and part-load ratio, [0.19, 1.03]).
  All three are evaluated on the leaving condenser water temperature, the form of the
  EnergyPlus Chiller:Electric:ReformulatedEIR model, which gives 0.5597 kW/ton at the AHRI
  rating point (44 F chilled water, 94.3 F leaving condenser water). Every curve input is
  clamped to its stated bounds, never extrapolated.
- Part-load semantics (row 10): minimum part-load ratio 0.1 (cycling below it) and minimum
  unloading ratio 0.2 (false loading below it), the same as the air-cooled plant.
- Chilled water (row 11): 44/56 F, supply following the CRAH setpoint, as the air-cooled
  plant. The chilled-water pump is the air-cooled plant's (question 6 of the sources report).
- Condenser water (rows 17, 20): 10 F (5.556 K) range at design flow; the design approach
  is 25.72 - 0.24 WB (F), valid for 55 to 90 F, at the Handbook 0.4% evaporation wet bulb
  (row 18, Montreal 23.5 C, from the EPW's own DESIGN CONDITIONS line, row 19), giving
  4.382 K. The approach is held at every wet bulb (row 25), so above the design wet bulb the
  tower leaving water rises with it and is not capped. While chillers run, tower leaving
  water is held at or above 70 F = 21.11 C (row 22, climate zone 6A). The floor does not
  apply to economizer-only operation.
- Condenser flow and condenser pumps (rows 16, 26, 27, 50): design condenser flow is design
  heat rejected times 0.682428 gpm per kW (Q = 500 gpm dT at 10 F). Chillers: one constant-volume
  pump per chiller, interlocked with it, at 19 W/gpm of that chiller's share of the design flow
  (design flow over the number of chillers), so the running chillers circulate their share and
  draw 19 W/gpm on it (row 26). Economizer: the exchanger's tower side is on the condenser loop,
  so whenever the economizer runs, economizer-only or integrated, it takes the rest of the loop's
  design flow, the design flow minus the running chillers' share (row 50, a CHOICE). That flow is
  pumped at 19 + 3 = 22 W/gpm (row 27, G3.1.3.11's adder for computer-room systems with an
  integrated water-side economizer), and the chillers' share stays at 19. The circulating flow
  while the economizer runs is therefore the full design flow, and never more. With the tower off
  there is no flow and no pump power. Leaving condenser water is the tower leaving water plus the
  condenser rise, which at constant flow per chiller is the design range times the heat each
  running chiller rejects over its design share; the chiller power and that rise are solved
  together.
- Tower fan (rows 14, 15, 23, 24): 38.2 gpm/hp at nameplate hp (745.7 W per hp) on the
  design condenser flow; part-load power follows the PNNL-26917 cubic on tower load over
  design capacity (eq. 59, Table 85), with the ratio floored at EnergyPlus's 0.2 minimum
  air-flow ratio and capped at 1.
- Economizer (rows 28 to 35, 50): Appendix G includes an integrated water-side economizer for
  computer rooms; sized as Addendum bu to 90.1-2007, 100% of the load at 35 F wet bulb, with
  the plate heat exchanger and tower lumped into one effectiveness against outdoor wet bulb,
  (56 - 44) / (56 - 35). It runs when tower water (wet bulb plus approach) is colder than the
  chilled-water return. Free cooling is the chilled-water capacity rate times the smaller of
  effectiveness x (return - wet bulb), the Addendum bu figure, and return - (wet bulb +
  approach), the most an exchanger can take from tower water. The second term never binds at
  the Addendum bu design point (6.67 K needed, 7.28 K available), is zero at the gate, and keeps
  the chilled water from leaving colder than the tower water. The heat-exchanger inlet limits
  of 35 F and 72 F are not applied. The exchanger's tower side is on the condenser loop, as
  openstudio-standards places it, so its flow is the rest of the loop's design flow, not a flow of
  its own, pumped at the 22 W/gpm of row 27 (row 50, see the pump bullet).
- Water (rows 37 to 46): makeup = evaporation + drift + blowdown. Evaporation is the heat
  the tower rejects over the latent heat of vaporization, 2429.784 kJ/kg (NIST, 30 C), in
  litres at 995.603 kg/m3 (30 C). Drift is 0.005% of the circulating condenser flow while
  the tower runs (EPA, drift eliminators): the running chillers' share, or the full design flow
  while the economizer runs. Blowdown is evaporation / (cycles - 1) - drift, at
  least zero, with cycles of concentration 3 by default (E+ default, inside FEMP's 2 to 4).
- Heat rejected: with chillers running, chiller load plus compressor power; with the
  economizer, the free-cooling load. Pump heat is ignored, as in the air-cooled plant.
- Sizing (question 2 of the sources report): chiller capacity, and the facility sizing under
  ``sizing_hvac: plant``, at the EPW maximum wet bulb, 26.24 C for Montreal, as the air-cooled
  plant is sized at the EPW maximum dry bulb.

Known simplifications (reported, not hidden): the economizer's effectiveness is held constant
off-design, as the air-cooled plant's is, and ignores how the tower approach varies; in
integrated operation the chillers see tower water held at the 21.11 C floor (row 22) while the
exchanger is credited with tower water at wet bulb plus approach; the condenser rise assumes
constant flow per running chiller; the exchanger's flow is the rest of the design flow whether the
economizer is carrying a sliver or the whole load, so its pump costs the same either way (the
automatic mode weighs that cost and does not run the economizer for a sliver); with every chiller
running the exchanger has no flow share, yet integrated free cooling is still credited, about 3 to 7
hours a year on the Montreal weather file and at most 0.33 MWh a year; pump heat is not
added to the coil; chilled water above 10 C is outside the published curves, so the chillers'
benefit from warmer chilled water stops at a 16.1 C CRAH setpoint; the Lord part-load curve's
condenser range, 31.13 to 36.52 C, is narrower than the temperatures this plant reaches, so
below it the part-load curve gives no credit for the lower lift, although the capacity and
efficiency curves still do.
"""
import math
import numbers
from dataclasses import dataclass

from envs.sourced_cooling_plant import (
    BTU_PER_H_PER_KW,
    CHILLER_MIN_PLR,
    CHILLER_MIN_UNLOAD,
    CHW_DELTA_K,
    ECONOMIZER_EFFECTIVENESS,
    ECONOMIZER_MODES,
    MIN_CHW_FLOW_FRACTION,
    MIN_CYCLES_OF_CONCENTRATION,
    TON_W,
    chw_supply_temp_c,
    crah_fan_power_w,
    prm_chiller_count,
    pump_power_w,
    _clamp,
)

# --- published constants (row numbers: sources report) ------------------------------------

KW_PER_TON_REF = 0.560                                    # row 3
COP_REF = TON_W / 1000.0 / KW_PER_TON_REF                 # 6.280

CAPFT_COEFFS = (0.7600172, 0.0147432, 0.0002144, 0.0207218, -0.0006425, 0.0008007)    # row 5
EIRFT_COEFFS = (0.6772577, 0.0117857, -0.0001967, 0.0014414, 0.0003005, -0.0006807)   # row 6
CURVE_CHWS_BOUNDS_C = (5.0, 10.0)                         # row 7
CURVE_LCT_BOUNDS_C = (17.78, 46.11)                       # row 7
# Row 9, E+ Curve:Bicubic order: 1, x, x2, y, y2, xy, x3, y3, x2y, xy2 with x the leaving
# condenser temperature and y the part-load ratio.
EIRFPLR_COEFFS = (-0.1360532, 0.008642703, 3.855583e-06, 1.024034, 0.06047444,
                  -0.00894786, 0.0, 0.05706602, 0.0, 0.0)
EIRFPLR_LCT_BOUNDS_C = (31.13, 36.52)                     # row 9
EIRFPLR_PLR_BOUNDS = (0.19, 1.03)                         # row 9

CONDENSER_RANGE_K = 10.0 * 5.0 / 9.0                      # row 17: 10 F design range
TOWER_APPROACH_F_INTERCEPT = 25.72                        # row 17: approach (F) = 25.72 - 0.24 WB (F)
TOWER_APPROACH_F_SLOPE = 0.24
TOWER_APPROACH_WB_RANGE_F = (55.0, 90.0)                  # row 17: valid range of the formula
TOWER_LEAVING_FLOOR_C = (70.0 - 32.0) * 5.0 / 9.0         # row 22: 70 F, climate zone 6A
GPM_PER_KW_REJECTED = BTU_PER_H_PER_KW / (500.0 * 10.0)   # row 16: Q = 500 gpm dT at 10 F
TOWER_FAN_GPM_PER_HP = 38.2                               # row 14
TOWER_FAN_W_PER_HP = 745.7                                # row 15: nameplate hp, as the dry cooler
TOWER_FAN_CURVE_COEFFS = (0.33162901, -0.88567609, 0.60556507, 0.9484823)   # row 23
TOWER_FAN_MIN_RATIO = 0.2                                 # row 24
CONDENSER_PUMP_W_PER_GPM = 19.0                           # row 26: per chiller, on its share of the design flow
ECONOMIZER_PUMP_W_PER_GPM = 19.0 + 3.0                    # row 27: the exchanger's flow, rest of the design flow (row 50)

LITRES_PER_US_GALLON = 3.785412                           # row 47
H_FG_KJ_PER_KG = 2429.784                                 # rows 39, 40: 30 C
WATER_DENSITY_KG_PER_M3 = 995.603                         # row 41: 30 C
DRIFT_FRACTION = 0.005 / 100.0                            # row 43
STEP_HOURS = 0.25                                         # SustainDC advances in 15-minute intervals

# Montreal-Trudeau TMYx: maximum wet bulb of the EPW, computed with psychrolib the way
# utils/managers/weather_manager.py does (hourly rows), 26.24 C; and the 0.4% evaporation
# design wet bulb of its DESIGN CONDITIONS line, 23.5 C (rows 18, 19). tests/test_water_cooled_plant.py
# recomputes both from the file.
MONTREAL_SIZING_WET_BULB_C = 26.24
MONTREAL_EVAPORATION_WET_BULB_C = 23.5

_LCT_TOLERANCE_K = 1e-10
_MAX_LCT_ITERATIONS = 100
_CAPACITY_TOLERANCE = 1e-9


# --- curves ---------------------------------------------------------------------------------

def _biquadratic(coeffs, t_chws_c, t_lct_c):
    x = _clamp(t_chws_c, *CURVE_CHWS_BOUNDS_C)
    y = _clamp(t_lct_c, *CURVE_LCT_BOUNDS_C)
    c = coeffs
    return c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y


def capft(t_chws_c, t_lct_c):
    """Available capacity over reference capacity."""
    return _biquadratic(CAPFT_COEFFS, t_chws_c, t_lct_c)


def eirft(t_chws_c, t_lct_c):
    """Full-load EIR over reference EIR."""
    return _biquadratic(EIRFT_COEFFS, t_chws_c, t_lct_c)


def eirfplr(t_lct_c, plr):
    """Part-load EIR modifier, bicubic in leaving condenser water and part-load ratio."""
    x = _clamp(t_lct_c, *EIRFPLR_LCT_BOUNDS_C)
    y = _clamp(plr, *EIRFPLR_PLR_BOUNDS)
    c = EIRFPLR_COEFFS
    return (c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y
            + c[6] * x ** 3 + c[7] * y ** 3 + c[8] * x * x * y + c[9] * x * y * y)


def chiller_available_w(ref_cap_w, t_chws_c, t_lct_c):
    """One chiller's available capacity at these temperatures."""
    return ref_cap_w * max(0.0, capft(t_chws_c, t_lct_c))


def eir_chiller_power_w(load_w, ref_cap_w, t_chws_c, t_lct_c):
    """Electric power of one chiller carrying load_w (EnergyPlus EIR model, row 9 option d)."""
    if load_w <= 0.0:
        return 0.0
    available = chiller_available_w(ref_cap_w, t_chws_c, t_lct_c)
    if available <= 0.0:
        return 0.0
    plr = min(load_w / available, 1.0)
    cycling = plr / CHILLER_MIN_PLR if plr < CHILLER_MIN_PLR else 1.0
    plr_eval = max(plr, CHILLER_MIN_UNLOAD)
    return available / COP_REF * eirfplr(t_lct_c, plr_eval) * eirft(t_chws_c, t_lct_c) * cycling


def tower_fan_curve(ratio):
    """Tower fan power over design fan power at a load ratio (PNNL-26917 eq. 59, Table 85)."""
    c = TOWER_FAN_CURVE_COEFFS
    return c[0] + c[1] * ratio + c[2] * ratio ** 2 + c[3] * ratio ** 3


def tower_design_approach_k(evaporation_wet_bulb_c):
    """Design approach in K from the 0.4% evaporation wet bulb in C (row 17)."""
    wet_bulb_f = evaporation_wet_bulb_c * 9.0 / 5.0 + 32.0
    low, high = TOWER_APPROACH_WB_RANGE_F
    if not low <= wet_bulb_f <= high:
        raise ValueError(f'the tower approach formula is valid for wet bulbs of {low:g} to {high:g} F, '
                         f'got {wet_bulb_f:.1f} F')
    return (TOWER_APPROACH_F_INTERCEPT - TOWER_APPROACH_F_SLOPE * wet_bulb_f) * 5.0 / 9.0


# --- design and result ----------------------------------------------------------------------

@dataclass(frozen=True)
class WaterCooledPlantDesign:
    n_chillers: int
    chiller_ref_cap_w: float
    design_coil_w: float
    design_it_w: float
    design_server_airflow_m3s: float
    crah_fan_w_per_cfm: float
    design_wet_bulb_c: float
    tower_approach_k: float
    tower_design_heat_w: float
    cycles_of_concentration: float = 3.0
    economizer_effectiveness: float = ECONOMIZER_EFFECTIVENESS
    heat_rejection: str = 'cooling_tower'

    @property
    def condenser_flow_gpm(self):
        """Total design condenser flow, row 16. The loop circulates this flow, no more."""
        return self.tower_design_heat_w / 1e3 * GPM_PER_KW_REJECTED

    @property
    def chiller_condenser_flow_gpm(self):
        """One chiller's constant-volume condenser flow, its share of the design flow (row 26)."""
        return self.condenser_flow_gpm / self.n_chillers

    @property
    def chiller_design_heat_w(self):
        """Heat one chiller rejects at design, its share of the tower's."""
        return self.tower_design_heat_w / self.n_chillers

    @property
    def tower_fan_full_w(self):
        """Design tower fan power, rows 14 and 15."""
        return self.condenser_flow_gpm / TOWER_FAN_GPM_PER_HP * TOWER_FAN_W_PER_HP


@dataclass(frozen=True)
class WaterUse:
    """One interval's tower water, in litres: makeup = evaporation + drift + blowdown."""
    evaporation_l: float
    drift_l: float
    blowdown_l: float
    makeup_l: float


@dataclass(frozen=True)
class WaterCooledPlantResult:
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
    tower_fan_w: float
    condenser_pump_w: float
    circulating_gpm: float
    chillers_running: int
    chiller_plr: float
    chiller_power_w: float
    unmet_cooling_w: float
    available_cooling_w: float
    heat_rejected_w: float
    wet_bulb_c: float
    tower_leaving_c: float
    condenser_leaving_c: float
    water: WaterUse

    def hvac_tuple(self):
        """Values for the dc_gym HVAC slots, in W: (CRAC fan, CT fan, CRAC cooling load,
        compressor, chilled-water pump, CT pump). The CT slots hold the tower fan and the
        condenser pump."""
        return (self.crah_fan_w, self.tower_fan_w, self.coil_load_w,
                self.chiller_power_w, self.pump_w, self.condenser_pump_w)


# --- chillers with their condenser water ------------------------------------------------------

@dataclass(frozen=True)
class _Stage:
    running: int
    plr: float
    power_w: float
    served_w: float
    unmet_w: float
    avail_each_w: float
    lct_c: float


def _solve_condenser(design, n_run, load_w, t_chws_c, t_tower_c):
    """Chillers' state with n_run of them sharing load_w, at their own leaving condenser water.

    The leaving condenser temperature is the tower water plus the condenser rise, the design
    range times the heat one running chiller rejects over its design share (constant flow per
    chiller). That heat includes the compressor power, which depends on the temperature, so
    the two are iterated; the map contracts, with slope near 0.04.
    """
    lct = t_tower_c + CONDENSER_RANGE_K
    for _ in range(_MAX_LCT_ITERATIONS):
        avail_each = chiller_available_w(design.chiller_ref_cap_w, t_chws_c, lct)
        if avail_each <= 0.0:
            return _Stage(n_run, 1.0, 0.0, 0.0, load_w, avail_each, lct)
        served = min(load_w, n_run * avail_each)
        per_unit = served / n_run
        power_each = eir_chiller_power_w(per_unit, design.chiller_ref_cap_w, t_chws_c, lct)
        new_lct = t_tower_c + CONDENSER_RANGE_K * (per_unit + power_each) / design.chiller_design_heat_w
        if abs(new_lct - lct) <= _LCT_TOLERANCE_K:
            plr = 1.0 if served >= n_run * avail_each else per_unit / avail_each
            return _Stage(n_run, plr, n_run * power_each, served, max(0.0, load_w - served),
                          avail_each, lct)
        lct = new_lct
    raise RuntimeError('the condenser water temperature did not converge')


def _stage_chillers(design, load_w, t_chws_c, t_tower_c):
    """The fewest chillers whose own condenser-water state carries the load, else all of them."""
    if load_w <= 0.0:
        avail_each = chiller_available_w(design.chiller_ref_cap_w, t_chws_c, t_tower_c)
        return _Stage(0, 0.0, 0.0, 0.0, 0.0, avail_each, t_tower_c)
    for n_run in range(1, design.n_chillers + 1):
        stage = _solve_condenser(design, n_run, load_w, t_chws_c, t_tower_c)
        if load_w <= n_run * stage.avail_each_w * (1.0 + _CAPACITY_TOLERANCE):
            return stage
    return stage


# --- the plant for one interval --------------------------------------------------------------

def _water_use(design, heat_rejected_w, circulating_gpm, step_hours):
    if heat_rejected_w <= 0.0:
        return WaterUse(0.0, 0.0, 0.0, 0.0)
    step_s = step_hours * 3600.0
    evaporation = heat_rejected_w * step_s / (H_FG_KJ_PER_KG * 1e3) / WATER_DENSITY_KG_PER_M3 * 1e3
    drift = DRIFT_FRACTION * circulating_gpm * LITRES_PER_US_GALLON / 60.0 * step_s
    blowdown = max(0.0, evaporation / (design.cycles_of_concentration - 1.0) - drift)
    return WaterUse(evaporation, drift, blowdown, evaporation + drift + blowdown)


def _plant_result(design, common, coil_w, t_chws_c, wet_bulb_c, q_fc_full, use_economizer, step_hours):
    t_tower_chillers = max(TOWER_LEAVING_FLOOR_C, wet_bulb_c + design.tower_approach_k)
    if use_economizer and q_fc_full > 0.0:
        economizer_on = True
        free_cooling_w = min(q_fc_full, coil_w)
        chiller_load_w = coil_w - free_cooling_w
    else:
        economizer_on = False
        free_cooling_w = 0.0
        chiller_load_w = coil_w
    stage = _stage_chillers(design, chiller_load_w, t_chws_c, t_tower_chillers)
    heat_rejected_w = stage.served_w + stage.power_w + free_cooling_w
    if heat_rejected_w > 0.0:
        ratio = _clamp(heat_rejected_w / design.tower_design_heat_w, TOWER_FAN_MIN_RATIO, 1.0)
        tower_fan_w = design.tower_fan_full_w * tower_fan_curve(ratio)
    else:
        tower_fan_w = 0.0
    # Row 26: one constant-volume pump per chiller, 19 W/gpm on that chiller's share of the design
    # flow. CHOICE, row 50: whenever the economizer runs, its exchanger takes the rest of the loop's
    # design flow, at 22 W/gpm (row 27). Tower off: no flow, no pump power.
    chillers_gpm = stage.running * design.chiller_condenser_flow_gpm
    exchanger_gpm = 0.0
    if economizer_on and heat_rejected_w > 0.0:
        exchanger_gpm = design.condenser_flow_gpm - chillers_gpm
    circulating_gpm = chillers_gpm + exchanger_gpm
    condenser_pump_w = CONDENSER_PUMP_W_PER_GPM * chillers_gpm + ECONOMIZER_PUMP_W_PER_GPM * exchanger_gpm
    available_w = (q_fc_full if economizer_on else 0.0) + design.n_chillers * stage.avail_each_w
    return WaterCooledPlantResult(
        economizer_on=economizer_on,
        free_cooling_w=free_cooling_w,
        free_cooling_fraction=free_cooling_w / coil_w if coil_w > 0.0 else 0.0,
        tower_fan_w=tower_fan_w,
        condenser_pump_w=condenser_pump_w,
        circulating_gpm=circulating_gpm,
        chillers_running=stage.running,
        chiller_plr=stage.plr,
        chiller_power_w=stage.power_w,
        unmet_cooling_w=stage.unmet_w,
        available_cooling_w=available_w,
        heat_rejected_w=heat_rejected_w,
        wet_bulb_c=wet_bulb_c,
        tower_leaving_c=t_tower_chillers if stage.running > 0 else wet_bulb_c + design.tower_approach_k,
        condenser_leaving_c=stage.lct_c,
        water=_water_use(design, heat_rejected_w, circulating_gpm, step_hours),
        **common,
    )


def evaluate_water_cooled_plant(design, setpoint_c, wet_bulb_c, it_load_w, server_airflow_m3s,
                                economizer='auto', step_hours=STEP_HOURS):
    """Steady-state plant operation for one interval.

    ``wet_bulb_c`` is the outdoor wet bulb. ``economizer``: 'auto' meets the most load and, at
    equal unmet load, takes the mode with lower chiller, tower fan and condenser pump power;
    'on' and 'off' force the mode (for tests and diagnostics). With ``on`` the economizer still
    runs only when tower water, wet bulb plus approach, is colder than the chilled-water return.
    """
    if economizer not in ECONOMIZER_MODES:
        raise ValueError(f'economizer must be one of {ECONOMIZER_MODES}, got {economizer!r}')
    setpoint_c = float(setpoint_c)
    wet_bulb_c = float(wet_bulb_c)
    it_load_w = float(it_load_w)
    flow_fraction = float(server_airflow_m3s) / design.design_server_airflow_m3s

    # The CRAH fan and the chilled-water loop are the air-cooled plant's, line for line.
    crah_w, clamped = crah_fan_power_w(flow_fraction, design.design_it_w, design.crah_fan_w_per_cfm)
    coil_w = it_load_w + crah_w
    t_chws = chw_supply_temp_c(setpoint_c)
    load_fraction = coil_w / design.design_coil_w
    chw_flow = _clamp(load_fraction, MIN_CHW_FLOW_FRACTION, 1.0)
    t_chwr = t_chws + CHW_DELTA_K * load_fraction / chw_flow
    capacity_rate_w_per_k = design.design_coil_w / CHW_DELTA_K * chw_flow
    t_tower_water_c = wet_bulb_c + design.tower_approach_k
    if t_tower_water_c < t_chwr:
        # Addendum bu effectiveness against wet bulb (rows 30, 33), capped at the most an exchanger
        # can take from tower water. The cap is zero at the gate and keeps the chilled water from
        # leaving colder than the tower water; it does not bind at the Addendum bu design point.
        q_fc_full = capacity_rate_w_per_k * min(design.economizer_effectiveness * (t_chwr - wet_bulb_c),
                                                t_chwr - t_tower_water_c)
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
    args = (design, common, coil_w, t_chws, wet_bulb_c, q_fc_full)
    if economizer == 'on':
        return _plant_result(*args, True, step_hours)
    if economizer == 'off':
        return _plant_result(*args, False, step_hours)
    on = _plant_result(*args, True, step_hours)
    off = _plant_result(*args, False, step_hours)
    if abs(on.unmet_cooling_w - off.unmet_cooling_w) > 1e-9 * max(coil_w, 1.0):
        return on if on.unmet_cooling_w < off.unmet_cooling_w else off
    on_w = on.chiller_power_w + on.tower_fan_w + on.condenser_pump_w
    off_w = off.chiller_power_w + off.tower_fan_w + off.condenser_pump_w
    return on if on_w < off_w else off


# --- design -----------------------------------------------------------------------------------

def build_water_cooled_design(points, sizing_wet_bulb_c, evaporation_wet_bulb_c,
                              crah_fan_w_per_cfm=0.75, cycles_of_concentration=3.0):
    """Size the plant so every full-load point is met at the sizing wet bulb.

    ``points`` are ``sourced_cooling_plant.sizing_points``. Chiller capacity is sized at the
    sizing wet bulb (the EPW maximum): tower leaving water there plus the design range is the
    leaving condenser water. The tower's approach comes from the 0.4% evaporation wet bulb,
    and its design heat rejection is the largest full-load heat rejected over the points, the
    coil load plus the compressor power of every chiller sharing it equally.
    """
    if not points:
        raise ValueError('sizing needs at least one point')
    if (isinstance(cycles_of_concentration, bool) or not isinstance(cycles_of_concentration, numbers.Real)
            or not math.isfinite(cycles_of_concentration)
            or cycles_of_concentration < MIN_CYCLES_OF_CONCENTRATION):
        raise ValueError('cycles_of_concentration must be a finite number of at least '
                         f'{MIN_CYCLES_OF_CONCENTRATION}')
    design_airflow = max(airflow for _, _, airflow in points)
    if not design_airflow > 0.0:
        raise ValueError('design server airflow must be positive')
    design_it = max(it_w for _, it_w, _ in points)
    coils = [(sp, it_w + crah_fan_power_w(airflow / design_airflow, design_it, crah_fan_w_per_cfm)[0])
             for sp, it_w, airflow in points]
    design_coil = max(coil for _, coil in coils)
    approach_k = tower_design_approach_k(evaporation_wet_bulb_c)
    t_tower_design = max(TOWER_LEAVING_FLOOR_C, sizing_wet_bulb_c + approach_k)
    lct_design = t_tower_design + CONDENSER_RANGE_K
    total_cap = max(coil / capft(chw_supply_temp_c(sp), lct_design) for sp, coil in coils)
    n_chillers = prm_chiller_count(total_cap)
    ref_cap = total_cap / n_chillers
    design_heat = max(
        coil + n_chillers * eir_chiller_power_w(coil / n_chillers, ref_cap,
                                                chw_supply_temp_c(sp), lct_design)
        for sp, coil in coils)
    return WaterCooledPlantDesign(
        n_chillers=n_chillers,
        chiller_ref_cap_w=ref_cap,
        design_coil_w=design_coil,
        design_it_w=design_it,
        design_server_airflow_m3s=design_airflow,
        crah_fan_w_per_cfm=float(crah_fan_w_per_cfm),
        design_wet_bulb_c=float(sizing_wet_bulb_c),
        tower_approach_k=approach_k,
        tower_design_heat_w=design_heat,
        cycles_of_concentration=float(cycles_of_concentration),
    )
