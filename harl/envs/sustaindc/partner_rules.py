"""Partner rules for the training pipeline.

Pure functions and constants. Nothing here imports the simulator, so the
module loads anywhere and the pipeline's environment wrapper can call it
every step.

Three things live here:

* ``NOOP_ACTIONS``, the reference action of each agent that leaves its
  subsystem alone: load shifting 1 (no shift), cooling 1 (hold the setpoint),
  battery 2 (idle).
* The cooling rule that walks the supply setpoint one degree per interval
  toward a fixed target, ported from ``a10-physics-baseline.py``. Its hold,
  bounds and trajectories are frozen in
  ``tests/fixtures/pipeline/rule_cases.json``.
* The greedy battery rule, the matched no-floor causal rule of protocol
  section 4, ported from ``_no_floor_rule`` in
  ``tests/test_battery_only_reward.py``.
"""
from collections.abc import Mapping

# The action each agent takes to leave its subsystem unchanged.
NOOP_ACTIONS: Mapping[str, int] = {'agent_ls': 1, 'agent_dc': 1, 'agent_bat': 2}

# Cooling supply setpoint, degrees C: the value every episode starts from and
# the bounds the plant model accepts.
COOLING_START_C: float = 18.0
MIN_SETPOINT_C: float = 15.0
MAX_SETPOINT_C: float = 21.6

# The state of charge below which the greedy battery rule recharges: the
# starting charge.
RECHARGE_SOC: float = 0.5

# Cooling actions, one degree per interval.
_LOWER, _HOLD, _RAISE = 0, 1, 2
_TOLERANCE_C = 1e-9


def cooling_tracking_action(current_setpoint_c: float, target_c: float) -> int:
    """The cooling action that moves the setpoint one degree toward ``target_c``.

    0 lowers, 1 holds, 2 raises. A setpoint within 1e-9 of the target holds.
    """
    if current_setpoint_c > target_c + _TOLERANCE_C:
        return _LOWER
    if current_setpoint_c < target_c - _TOLERANCE_C:
        return _RAISE
    return _HOLD


def expected_cooling_trajectory(target_c: float, steps: int, *, start_c: float = COOLING_START_C) -> list[float]:
    """The post-step setpoints tracking ``target_c`` produces, one per interval."""
    values, current = [], start_c
    for _ in range(steps):
        action = cooling_tracking_action(current, target_c)
        if action == _LOWER:
            current -= 1.0
        elif action == _RAISE:
            current += 1.0
        values.append(current)
    return values


def validate_cooling_target(target_c: float) -> float:
    """``target_c`` as a float, or ``ValueError`` outside the plant's setpoint range."""
    target = float(target_c)
    if not MIN_SETPOINT_C <= target <= MAX_SETPOINT_C:
        raise ValueError(f'setpoint {target_c} is outside [{MIN_SETPOINT_C}, {MAX_SETPOINT_C}]')
    return target


def battery_greedy_action(*, running_peak_kw: float, soc: float, load_kw: float, pv_kw: float,
                          recharge_soc: float = RECHARGE_SOC) -> int:
    """The matched no-floor causal battery rule: 0 charges, 1 discharges, 2 idles.

    Discharge when this interval's net import, the facility load minus PV and
    never below zero, is strictly above the billing running peak and charge
    remains. Otherwise charge while below ``recharge_soc``. Otherwise idle.
    """
    if max(0.0, load_kw - pv_kw) > running_peak_kw and soc > 0:
        return 1
    if soc < recharge_soc:
        return 0
    return 2
