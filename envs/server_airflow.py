"""Server airflow increase versus inlet temperature (cooling_plant.server_airflow).

Source: ASHRAE TC 9.9, 2011 Thermal Guidelines for Data Processing
Environments, white paper, Figure 4 "Server Air Flowrate Increase vs Ambient
Temperature Increase". The figure draws a band of relative airflow for
volume servers against inlet temperature. The breakpoints below are the
band's lower and upper edges read from the figure's vector polylines at
1 C steps, plus the temperature where each edge leaves 1.0. Linear
interpolation between the 1 C points stays within about 0.001 of the drawn
polylines.

The figure gives a relative increase only. It says nothing about
utilization. The option therefore keeps the legacy airflow at the bottom of
the inlet range, INLET_TEMP_RANGE[0] = 16 C, as a function of utilization,
and multiplies it by the figure's increase. The reference temperature must
lie on the flat part of the chosen edge, where the multiplier is 1.0.

Consistency with the same paper: the upper edge, together with the legacy
CPU leakage curve and the linear fan law, gives a full-load server power
rise from 16 to 28 C inside the paper's Figure 3 A2 band. The lower edge
gives a smaller rise, below that band, so it is a sensitivity case.

Domain: 16 to 35 C. The figure starts at 10 C, but its edges are not flat
between 10 and about 10.7 C, and nothing below the 16 C reference is
modeled here.
"""
import math

import numpy as np

SERVER_AIRFLOW_MODELS = ('legacy', 'ashrae_2011_upper', 'ashrae_2011_lower')
DOMAIN_C = (16.0, 35.0)

_UPPER = ((16.0, 1.0), (18.710, 1.0),
          (19.0, 1.0084), (20.0, 1.0415), (21.0, 1.0824), (22.0, 1.1311),
          (23.0, 1.1870), (24.0, 1.2516), (25.0, 1.3239), (26.0, 1.4044),
          (27.0, 1.4936), (28.0, 1.5911), (29.0, 1.6973), (30.0, 1.8131),
          (31.0, 1.9371), (32.0, 2.0706), (33.0, 2.2139), (34.0, 2.3667),
          (35.0, 2.5284))
_LOWER = ((16.0, 1.0), (16.645, 1.0),
          (17.0, 1.0013), (18.0, 1.0045), (19.0, 1.0088), (20.0, 1.0136),
          (21.0, 1.0198), (22.0, 1.0270), (23.0, 1.0350), (24.0, 1.0440),
          (25.0, 1.0545), (26.0, 1.0660), (27.0, 1.0783), (28.0, 1.0920),
          (29.0, 1.1068), (30.0, 1.1231), (31.0, 1.1404), (32.0, 1.1589),
          (33.0, 1.1790), (34.0, 1.2001), (35.0, 1.2226))
_CURVES = {
    'ashrae_2011_upper': (np.array([t for t, _ in _UPPER]), np.array([m for _, m in _UPPER])),
    'ashrae_2011_lower': (np.array([t for t, _ in _LOWER]), np.array([m for _, m in _LOWER])),
}


def flow_multiplier(model, inlet_temp_c):
    """Server airflow relative to its 16 C value at this inlet temperature."""
    if not isinstance(model, str) or model not in _CURVES:
        raise ValueError(f'server airflow model must be one of {tuple(_CURVES)}')
    temp = float(inlet_temp_c)
    if not math.isfinite(temp) or not DOMAIN_C[0] <= temp <= DOMAIN_C[1]:
        raise ValueError(f'inlet temperature {temp!r} C is outside the sourced airflow '
                         f'domain {DOMAIN_C[0]:g} to {DOMAIN_C[1]:g} C')
    temps, multipliers = _CURVES[model]
    return float(np.interp(temp, temps, multipliers))
