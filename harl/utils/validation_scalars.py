"""Strict eligibility and the chart scalars of a fixed-month validation report.

One home for the validation metric names, shared by the runners, the baseline
chart runs and checkpoint selection. Money is computed in cents; a chart scalar
shows dollars, cents divided by 100.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Mapping

from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc.fixed_month_validation import ValidationResult

# The month readings fmv copies into its four gate metrics with a 0.0 default,
# so a reading the environment never reported passes that gate in fmv.
SOURCE_GATE_KEYS = (
    "episode/workload/queue_overflow_forced_tasks",
    "episode/sla/overdue_task_steps",
    "episode/thermal/crac_clamp_steps",
    "episode/thermal/cooling_capacity_exceeded_steps",
)

_BILL_KEY = "episode/tariff/cost/total_c"
_DEMAND_KEY = "episode/tariff/cost/demand_increment_c"
_PEAK_KEY = "grid_peak_kw"
# The gate readings each month charts, as (chart label, summary key).
_CHARTED_GATES = (
    ("clamp_steps", "episode/thermal/crac_clamp_steps"),
    ("capacity_steps", "episode/thermal/cooling_capacity_exceeded_steps"),
)
# Second name segments the cross-month scalars use, so no month may take them.
_RESERVED_MONTH_NAMES = ("total", "max")


def _finite_number(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def strict_eligible(result: ValidationResult, rules: Mapping) -> bool:
    """fmv's eligibility, once every month has reported its four gate readings.

    The result must hold at least one month, and every month summary must hold
    each of ``SOURCE_GATE_KEYS`` as a finite number. Only then do fmv's own
    rules decide.
    """
    if not result.cases:
        return False
    for case in result.cases:
        summary = case["summary"]
        if not all(key in summary and _finite_number(summary[key]) for key in SOURCE_GATE_KEYS):
            return False
    return fmv.eligible(result, rules)


def _need(summary, key, month):
    if key not in summary:
        raise KeyError(f"the validator summary for {month} has no {key}")
    return float(summary[key])


def validation_scalars(result: ValidationResult, rules: Mapping) -> dict[str, float]:
    """Chart scalars of one validation report.

    Each month charts ``validation/<case>/bill_usd``, ``grid_peak_kw``,
    ``demand_usd``, ``clamp_steps`` and ``capacity_steps``. Across the months
    come ``validation/total/bill_usd``, ``validation/total/adjusted_bill_usd``,
    which sums fmv's ``restoration_adjusted_bill_c``, ``validation/max/grid_peak_kw``,
    ``validation/total/clamp_steps``, ``validation/total/capacity_steps`` and
    ``validation/eligible``, 1.0 or 0.0 from ``strict_eligible``. Dollars are
    cents divided by 100.

    A month without its bill, demand or peak raises ``KeyError``. A month
    without a charted gate reading charts no scalar for that reading, its total
    is left out because it would cover fewer months, and the report is not
    eligible.
    """
    names = [case["name"] for case in result.cases]
    if not names:
        raise ValueError("a validation report with no month has no chart scalars")
    if len(set(names)) != len(names) or any(name in _RESERVED_MONTH_NAMES for name in names):
        raise ValueError(f"each month name must be unique and none of {_RESERVED_MONTH_NAMES}, got {names}")
    scalars = {}
    bills_c, adjusted_c, peaks_kw = [], [], []
    gates = {label: [] for label, _ in _CHARTED_GATES}
    for case in result.cases:
        name, summary = case["name"], case["summary"]
        bill_c = _need(summary, _BILL_KEY, name)
        demand_c = _need(summary, _DEMAND_KEY, name)
        peak_kw = _need(summary, _PEAK_KEY, name)
        bills_c.append(bill_c)
        adjusted_c.append(float(fmv.restoration_adjusted_bill_c(summary)))
        peaks_kw.append(peak_kw)
        scalars[f"validation/{name}/bill_usd"] = bill_c / 100.0
        scalars[f"validation/{name}/grid_peak_kw"] = peak_kw
        scalars[f"validation/{name}/demand_usd"] = demand_c / 100.0
        for label, key in _CHARTED_GATES:
            value = float(summary[key]) if key in summary else None
            gates[label].append(value)
            if value is not None:
                scalars[f"validation/{name}/{label}"] = value
    scalars["validation/total/bill_usd"] = math.fsum(bills_c) / 100.0
    scalars["validation/total/adjusted_bill_usd"] = math.fsum(adjusted_c) / 100.0
    scalars["validation/max/grid_peak_kw"] = max(peaks_kw)
    for label, values in gates.items():
        if None not in values:
            scalars[f"validation/total/{label}"] = math.fsum(values)
    scalars["validation/eligible"] = 1.0 if strict_eligible(result, rules) else 0.0
    return scalars


def reference_scalars(lines: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Chart scalars of the reference lines, ``{arm: {month: bill in cents}}``.

    Each arm charts ``reference/<arm>/<case>/bill_usd`` per month and
    ``reference/<arm>/total/bill_usd`` over its months, in dollars.
    """
    scalars = {}
    for arm, months in lines.items():
        if not months or "total" in months:
            raise ValueError(f"reference arm {arm!r} needs at least one month and none named 'total', "
                             f"got {sorted(months)}")
        for name, bill_c in months.items():
            scalars[f"reference/{arm}/{name}/bill_usd"] = float(bill_c) / 100.0
        scalars[f"reference/{arm}/total/bill_usd"] = math.fsum(float(bill_c) for bill_c in months.values()) / 100.0
    return scalars
