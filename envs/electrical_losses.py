"""Electrical distribution losses between the utility meter and the IT load.

Selected with ``electrical: {model: sourced}``. The default ``none`` leaves the
facility meter at IT plus cooling power, unchanged.

Loss chain for one interval, from the IT load outward. P is IT power and C is
the rated capacity of the UPS, PDU and switchgear path, C = capacity_factor x
IT design power:

    wiring      0.01 P^2 / C                        square-law
    PDU         0.015 C + 0.015 P^2 / C             no-load and square-law
    UPS         C (a + b x + c x^2), x = P_ups / C   P_ups = P + PDU + wiring
    switchgear  0.005 P_sw^2 / C                    P_sw = P_ups + UPS loss
    generator   0.003 C                             no-load
    lighting    0.01 x IT design power              fixed

Sources (every number has one; nothing is fitted to this simulator):

- UPS: Schneider Electric White Paper 108 Rev 3, R. L. Sawyer, "Making Large
  UPS Systems More Efficient", appendix loss curves as a fraction of UPS
  rating, x the UPS load fraction: double conversion 0.03455x^2 + 0.00959x +
  0.03234; delta conversion 0.01081x^2 + 0.00640x + 0.01333. Check: double
  conversion at 30% load is 88.7% efficient, as its Table A1 lists.
- Other terms: Schneider Electric White Paper 113 Rev 2, N. Rasmussen,
  "Electrical Efficiency Modeling for Data Centers", Table 2, as fractions of
  the component rating. A square-law term k x rating at full rating is
  k P^2 / C at load P.

Known simplifications (reported, not hidden):
- Capacity factor 1 sizes the path to the IT design load, so at full design
  load the UPS runs slightly above its rating and the WP108 curve is
  extrapolated by a few percent. White Paper 113 notes real paths are derated
  10 to 20% and that 2N paths run each side below half load; capacity_factor
  2 is the 2N sensitivity.
- More capacity lowers loss only near full load: d(loss)/dC is about
  0.050 - 0.065 x^2, zero near x = 0.88.
- The generator term scales with C, but a real generator serves the whole
  facility, so this is a lower bound. Cooling power does not pass through
  the switchgear term, also a lower bound.
- Medium-voltage transformers are not modeled.
- Loss heat is not added to the cooling load, which White Paper 113 says a
  full model should do; this is a lower bound on cooling power.
- The CRAC, humidifier and chiller rows of Table 2 are left out because the
  cooling plant already models that equipment.
- White Paper 113 dates from about 2007 and White Paper 108 from 2012; newer
  UPS units can be more efficient.
"""
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass

# --- published constants ------------------------------------------------------

# (no-load, proportional, square-law) loss as a fraction of UPS rating, WP108.
UPS_LOSS_COEFFS = {
    'double_conversion': (0.03234, 0.00959, 0.03455),
    'delta_conversion': (0.01333, 0.00640, 0.01081),
}
# Fractions of component rating, WP113 Table 2.
PDU_NO_LOAD = 0.015
PDU_SQUARE = 0.015
WIRING_SQUARE = 0.01
SWITCHGEAR_SQUARE = 0.005
GENERATOR_NO_LOAD = 0.003
LIGHTING = 0.01

ELECTRICAL_MODELS = ('none', 'sourced')
ELECTRICAL_DEFAULTS = {'model': 'none', 'ups': 'double_conversion', 'capacity_factor': 1.0}


@dataclass(frozen=True)
class ElectricalDesign:
    it_design_w: float
    capacity_w: float
    ups: str


@dataclass(frozen=True)
class ElectricalLoss:
    ups_w: float
    pdu_w: float
    wiring_w: float
    switchgear_w: float
    generator_w: float
    lighting_w: float
    total_w: float


def _finite_real(value):
    return (not isinstance(value, bool) and isinstance(value, numbers.Real)
            and math.isfinite(value))


def resolve_electrical(cfg):
    """Validated electrical settings merged onto the defaults."""
    if cfg is None:
        return dict(ELECTRICAL_DEFAULTS)
    if not isinstance(cfg, Mapping):
        raise ValueError('electrical must be a mapping')
    unknown = set(cfg) - set(ELECTRICAL_DEFAULTS)
    if unknown:
        raise ValueError(f'electrical.{min(unknown, key=repr)} is unknown')
    merged = dict(ELECTRICAL_DEFAULTS)
    merged.update(cfg)
    if not isinstance(merged['model'], str) or merged['model'] not in ELECTRICAL_MODELS:
        raise ValueError(f'electrical.model must be one of {ELECTRICAL_MODELS}')
    if not isinstance(merged['ups'], str) or merged['ups'] not in UPS_LOSS_COEFFS:
        raise ValueError(f'electrical.ups must be one of {tuple(UPS_LOSS_COEFFS)}')
    factor = merged['capacity_factor']
    if not _finite_real(factor) or factor < 1.0:
        raise ValueError('electrical.capacity_factor must be a finite number >= 1')
    return merged


def ups_loss_fraction(ups, load_fraction):
    """UPS loss as a fraction of its rating at the given load fraction (WP108)."""
    if not isinstance(ups, str) or ups not in UPS_LOSS_COEFFS:
        raise ValueError(f'ups must be one of {tuple(UPS_LOSS_COEFFS)}')
    a, b, c = UPS_LOSS_COEFFS[ups]
    x = load_fraction
    return a + b * x + c * x * x


def build_electrical_design(cfg, it_design_w):
    """Design for the given settings, or None when the model is off."""
    cfg = resolve_electrical(cfg)
    if cfg['model'] == 'none':
        return None
    if not _finite_real(it_design_w) or it_design_w <= 0:
        raise ValueError('it_design_w must be a positive finite number')
    it = float(it_design_w)
    return ElectricalDesign(it_design_w=it, capacity_w=float(cfg['capacity_factor']) * it,
                            ups=cfg['ups'])


def electrical_loss(design, it_load_w):
    """Loss breakdown in W for one interval at the given IT load."""
    if not _finite_real(it_load_w) or it_load_w < 0:
        raise ValueError('it_load_w must be a finite number >= 0')
    p = float(it_load_w)
    c = design.capacity_w
    wiring = WIRING_SQUARE * p * p / c
    pdu = PDU_NO_LOAD * c + PDU_SQUARE * p * p / c
    p_ups = p + pdu + wiring
    ups = c * ups_loss_fraction(design.ups, p_ups / c)
    p_sw = p_ups + ups
    switchgear = SWITCHGEAR_SQUARE * p_sw * p_sw / c
    generator = GENERATOR_NO_LOAD * c
    lighting = LIGHTING * design.it_design_w
    total = ups + pdu + wiring + switchgear + generator + lighting
    return ElectricalLoss(ups_w=ups, pdu_w=pdu, wiring_w=wiring, switchgear_w=switchgear,
                          generator_w=generator, lighting_w=lighting, total_w=total)
