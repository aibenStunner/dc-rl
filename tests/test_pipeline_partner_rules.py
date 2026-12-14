"""Partner rules for the training pipeline: the no-op actions, the cooling
setpoint-tracking rule and the greedy battery rule.

``harl/envs/sustaindc/partner_rules.py`` ports two rules that earlier drivers
defined inline. The cooling rule comes from ``a10-physics-baseline.py``; its
hold, bounds, tracking rows and trajectories are frozen in
``tests/fixtures/pipeline/rule_cases.json`` and must be reproduced exactly. The
battery rule is the matched no-floor causal rule of protocol section 4,
``_no_floor_rule`` in ``test_battery_only_reward.py``; the port must agree with
it on every input, including the strict inequality at the running peak.
"""
import itertools
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from harl.envs.sustaindc.partner_rules import (
    COOLING_START_C,
    MAX_SETPOINT_C,
    MIN_SETPOINT_C,
    NOOP_ACTIONS,
    RECHARGE_SOC,
    battery_greedy_action,
    cooling_tracking_action,
    expected_cooling_trajectory,
    validate_cooling_target,
)

_FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'pipeline'


def assert_raises(exc_type, fn, *args, **kwargs):
    """Fail unless ``fn(*args, **kwargs)`` raises ``exc_type``."""
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f'expected {exc_type.__name__} from {fn.__name__}{args}')


class _StubPV:
    """The PV manager as the original rule reads it: kWh per interval."""

    def __init__(self, pv_kw, steps_per_hour):
        self._kwh = pv_kw / steps_per_hour

    def get_current_ac_kwh(self):
        return self._kwh


class _StubEnv:
    """The two attributes ``_no_floor_rule`` reads from the environment.

    The original multiplies the per-interval energy by ``_STEPS_PER_HOUR``, so
    the stub divides the requested power by it and the product returns
    ``pv_kw`` exactly.
    """

    def __init__(self, *, load_kw, pv_kw, steps_per_hour):
        self.dc_info = {'dc_total_power_kW': load_kw}
        self.pv_m = _StubPV(pv_kw, steps_per_hour)


def test_noop_actions_are_the_reference_actions():
    assert NOOP_ACTIONS == {'agent_ls': 1, 'agent_dc': 1, 'agent_bat': 2}


def test_cooling_rule_matches_original_cases():
    cases = json.loads((_FIXTURES / 'rule_cases.json').read_text())
    assert (cases['hold_c'], MIN_SETPOINT_C, MAX_SETPOINT_C) == \
        (COOLING_START_C, cases['min_setpoint_c'], cases['max_setpoint_c'])
    assert len(cases['tracking_action']) == 105
    assert len(cases['expected_trajectory']) == 7
    for current, target, action in cases['tracking_action']:
        assert cooling_tracking_action(current, target) == action
    for target, trajectory in cases['expected_trajectory'].items():
        assert expected_cooling_trajectory(float(target), 8) == trajectory
    # The rule answers with a plain int, and its tolerance is 1e-9 on either side.
    for current, action in ((19.0, 0), (18.0, 1), (17.0, 2)):
        assert cooling_tracking_action(current, 18.0) == action
        assert type(cooling_tracking_action(current, 18.0)) is int
    assert cooling_tracking_action(18.0 + 5e-10, 18.0) == 1
    assert cooling_tracking_action(18.0 - 5e-10, 18.0) == 1
    assert cooling_tracking_action(18.0 + 2e-9, 18.0) == 0
    assert cooling_tracking_action(18.0 - 2e-9, 18.0) == 2


def test_cooling_trajectory_from_18_to_15():
    assert expected_cooling_trajectory(15.0, 5) == [17.0, 16.0, 15.0, 15.0, 15.0]
    # The start is a keyword, and a start already at the target holds throughout.
    assert expected_cooling_trajectory(20.0, 4, start_c=19.0) == [20.0, 20.0, 20.0, 20.0]
    assert expected_cooling_trajectory(15.0, 0) == []


def test_cooling_target_out_of_range_refused():
    for bad in (MIN_SETPOINT_C - 1.0, MAX_SETPOINT_C + 1.0):
        assert_raises(ValueError, validate_cooling_target, bad)
    # Both bounds are inside the range, and the target comes back as a float,
    # also when it arrives as an int.
    for good in (MIN_SETPOINT_C, COOLING_START_C, MAX_SETPOINT_C):
        assert validate_cooling_target(good) == good
        assert type(validate_cooling_target(good)) is float
    assert validate_cooling_target(18) == 18.0
    assert type(validate_cooling_target(18)) is float


def test_battery_rule_matches_no_floor_rule():
    from tests.test_battery_only_reward import (
        _RECHARGE_TARGET_SOC,
        _STEPS_PER_HOUR,
        _no_floor_rule,
    )
    assert RECHARGE_SOC == _RECHARGE_TARGET_SOC
    for peak, soc, load, pv in itertools.product((0.0, 4000.0, 5000.0, 6310.0), (0.0, 0.25, 0.5, 0.75, 1.0),
                                                 (3000.0, 5000.0, 7000.0), (0.0, 500.0)):
        env = _StubEnv(load_kw=load, pv_kw=pv, steps_per_hour=_STEPS_PER_HOUR)
        assert battery_greedy_action(running_peak_kw=peak, soc=soc, load_kw=load, pv_kw=pv) == \
            _no_floor_rule(env, 0, peak, soc), (peak, soc, load, pv)
    # PV above the load meters as zero import, never as negative import. A
    # billing peak never goes below zero, so a peak of -1 only exists to make
    # the clamp observable: zero import then still exceeds it, as in the original.
    for soc in (0.0, 0.25, 0.75):
        env = _StubEnv(load_kw=300.0, pv_kw=500.0, steps_per_hour=_STEPS_PER_HOUR)
        assert battery_greedy_action(running_peak_kw=-1.0, soc=soc, load_kw=300.0, pv_kw=500.0) == \
            _no_floor_rule(env, 0, -1.0, soc), soc


def test_net_import_equal_to_peak_does_not_discharge():
    assert battery_greedy_action(running_peak_kw=5000.0, soc=0.9, load_kw=5000.0, pv_kw=0.0) == 2


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
