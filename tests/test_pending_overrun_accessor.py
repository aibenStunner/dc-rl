"""Read-only pending winter overrun: the charge the open billing day would settle now.

Winter Rate L bills a daily optimization charge when the day's peak passes 110 %
of contract power. The bill settles it at the day's last interval, up to 95
steps after the interval that caused it. ``pending_additional_c`` reports what
that settlement would charge if it happened now, without changing any state, so
a reward can book the charge when it is caused: ``c_t + Π_t − Π_{t−1}``. Π is
zero at every month start and after every settlement, so the shaped sum over a
month equals the bill.
"""
import copy
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from utils.managers.pricing.contracts import (
    MeterReading,
    PricingClock,
    PricingContext,
    PricingState,
)
from utils.managers.pricing.loader import create_pricing_model, load_pricing_config
from utils.managers.pricing.manager import PriceManager
from utils.managers.pricing.models.hydro_quebec import (
    HydroQuebecPricingModel,
    _MONTH_START_DAYS,
)


_HYDRO_CONFIG = _REPO_ROOT / "data" / "Pricing" / "hydro_quebec_2026.yaml"
_FLAT_CONFIG = _REPO_ROOT / "data" / "Pricing" / "flat_example.yaml"
_RATE_L_CAP_C = 2642.0 * 5000.0          # monthly cap at the 5,000 kW contract power
_RATE_L_DAILY_C_PER_KW = 880.8
_THRESHOLD_KW = 1.10 * 5000.0


def _pricing_config(tariff):
    return load_pricing_config(
        {"pricing": {"model": "hydro_quebec", "config_file": str(_HYDRO_CONFIG),
                     "options": {"tariff": tariff, "demand_floor_kw": 0.0}}},
        _REPO_ROOT,
    )


def _context():
    return PricingContext(datacenter_capacity_mw=10.0, timestep_minutes=15, future_steps=8)


def _model(tariff):
    return create_pricing_model(_pricing_config(tariff)), _context()


def _reset(model, context, tariff, day):
    state = PricingState()
    model.reset(context=context, state=state, clock=PricingClock(day, 0.0),
                carry_state=None, options={"tariff": tariff, "demand_floor_kw": 0.0})
    return state


def _feed(model, context, state, day, hour, kw):
    return model.step(context=context, state=state, clock=PricingClock(day, hour),
                      reading=MeterReading(energy_kwh=kw * 0.25, demand_kw=kw))


def _billing(state):
    return copy.deepcopy((state.billing_period_energy_kwh, state.running_peak_kw,
                          state.model_state))


def _pending(model, state):
    before = _billing(state)
    value = model.pending_additional_c(state=state)
    assert _billing(state) == before, "pending_additional_c mutated billing state"
    return value


def _settle_copy(model, state):
    """What settling the open day now would charge, computed on a copy."""
    probe = copy.deepcopy(state)
    return model.settle_pending_day(state=probe).additional_cost_increment_c


# --- Pricing model -----------------------------------------------------------

def test_pending_is_zero_at_reset():
    model, context = _model("rate_l")
    state = _reset(model, context, "rate_l", day=0)
    assert _pending(model, state) == 0.0


def test_pending_is_the_overrun_charge_while_a_winter_day_is_open():
    model, context = _model("rate_l")
    state = _reset(model, context, "rate_l", day=0)
    for quarter in range(48):
        _feed(model, context, state, 0, quarter * 0.25, 7000.0)
    expected = (7000.0 - _THRESHOLD_KW) * _RATE_L_DAILY_C_PER_KW
    assert math.isclose(_pending(model, state), expected)
    assert _pending(model, state) == _settle_copy(model, state)


def test_pending_is_zero_below_the_daily_threshold():
    model, context = _model("rate_l")
    state = _reset(model, context, "rate_l", day=0)
    for quarter in range(48):
        _feed(model, context, state, 0, quarter * 0.25, 5400.0)
    assert state.model_state["pending_day_key"] == 0
    assert _pending(model, state) == 0.0


def test_pending_is_zero_after_the_day_settles():
    model, context = _model("rate_l")
    state = _reset(model, context, "rate_l", day=0)
    charges = [_feed(model, context, state, 0, quarter * 0.25, 7000.0) for quarter in range(96)]
    assert charges[-1].additional_cost_increment_c > 0.0      # the day settled on its last step
    assert state.model_state["pending_day_key"] is None
    assert _pending(model, state) == 0.0


def test_pending_is_limited_to_the_room_left_under_the_monthly_cap():
    model, context = _model("rate_l")
    state = _reset(model, context, "rate_l", day=0)
    for quarter in range(96):
        _feed(model, context, state, 0, quarter * 0.25, 20000.0)
    settled = state.model_state["month_optimization_charge_c"]
    assert math.isclose(settled, (20000.0 - _THRESHOLD_KW) * _RATE_L_DAILY_C_PER_KW)
    _feed(model, context, state, 1, 0.0, 20000.0)
    assert math.isclose(_pending(model, state), _RATE_L_CAP_C - settled)
    assert _pending(model, state) == _settle_copy(model, state)


def test_pending_is_zero_outside_winter_and_on_rate_m():
    model, context = _model("rate_l")
    state = _reset(model, context, "rate_l", day=120)
    for quarter in range(48):
        _feed(model, context, state, 120, quarter * 0.25, 9000.0)
    assert state.model_state["pending_day_key"] == 120
    assert _pending(model, state) == 0.0
    model, context = _model("rate_m")
    state = _reset(model, context, "rate_m", day=0)
    for quarter in range(48):
        _feed(model, context, state, 0, quarter * 0.25, 9000.0)
    assert _pending(model, state) == 0.0


def test_pending_is_zero_when_no_day_is_open_whatever_the_other_fields_say():
    model, context = _model("rate_l")
    state = _reset(model, context, "rate_l", day=0)
    state.model_state.update(pending_day_key=None, pending_day_is_winter=True,
                             day_peak_kw=9000.0)
    assert _settle_copy(model, state) == 0.0
    assert _pending(model, state) == 0.0


def test_pending_requires_reset():
    model, _ = _model("rate_l")
    try:
        model.pending_additional_c(state=PricingState())
    except ValueError:
        return
    raise AssertionError("pending_additional_c accepted an unreset state")


def _month_load_kw(day, quarter):
    """A load that crosses the daily threshold on most days and the cap in winter."""
    base = 5000.0 + 250.0 * ((day * 7) % 11)
    bump = 4000.0 if 64 <= quarter < 76 and day % 3 != 2 else 0.0
    return base + bump + 10.0 * (quarter % 5)


def test_pending_mirrors_settlement_and_telescopes_over_every_month():
    model, context = _model("rate_l")
    ends = (*_MONTH_START_DAYS[1:], 365)
    for start, end in zip(_MONTH_START_DAYS, ends):
        state = _reset(model, context, "rate_l", day=start)
        previous = _pending(model, state)
        assert previous == 0.0
        bill = shaped = 0.0
        for day in range(start, end):
            for quarter in range(96):
                charges = _feed(model, context, state, day, quarter * 0.25,
                                _month_load_kw(day, quarter))
                step_c = (charges.energy_cost_c + charges.demand_cost_increment_c
                          + charges.additional_cost_increment_c)
                current = _pending(model, state)
                assert current == _settle_copy(model, state), (start, day, quarter)
                if charges.additional_cost_increment_c > 0.0:
                    assert current == 0.0, "Π must be zero once the day settles"
                bill += step_c
                shaped += step_c + current - previous
                previous = current
        assert previous == 0.0, f"Π is not zero at the end of month starting day {start}"
        assert math.isclose(shaped, bill, rel_tol=1e-12, abs_tol=1e-6), (start, shaped, bill)


def test_the_winter_cap_binds_in_the_telescoping_trace():
    """Guard the test above: its January trace must reach the monthly cap."""
    model, context = _model("rate_l")
    state = _reset(model, context, "rate_l", day=0)
    for day in range(31):
        for quarter in range(96):
            _feed(model, context, state, day, quarter * 0.25, _month_load_kw(day, quarter))
    assert math.isclose(state.model_state["month_optimization_charge_c"], _RATE_L_CAP_C)


# --- Price manager -----------------------------------------------------------

def _manager(model=None):
    config = _pricing_config("rate_l")
    if model is None:
        return PriceManager.from_config(config, datacenter_capacity_mw=10.0,
                                        future_steps=8, timestep_minutes=15)
    return PriceManager(pricing_config=config, model=model, context=_context())


def _run_half_day(manager, kw=7000.0):
    manager.reset(init_day=0, init_hour=0.0)
    for quarter in range(48):
        manager.step(metered_energy_kwh=kw * 0.25, day_of_year=0, hour=quarter * 0.25)
        manager.observe_decision_clock(day_of_year=0, hour=(quarter + 1) * 0.25)


def test_manager_reports_the_model_pending_charge():
    manager = _manager()
    _run_half_day(manager)
    before = _billing(manager.state)
    assert math.isclose(manager.get_pending_additional_c(),
                        (7000.0 - _THRESHOLD_KW) * _RATE_L_DAILY_C_PER_KW)
    assert _billing(manager.state) == before


def test_manager_pending_requires_reset():
    try:
        _manager().get_pending_additional_c()
    except RuntimeError:
        return
    raise AssertionError("pending charge available before reset")


class _NoPendingModel(HydroQuebecPricingModel):
    pending_additional_c = None


def test_manager_pending_is_zero_without_a_model_method():
    manager = _manager(model=_NoPendingModel(_pricing_config("rate_l").parameters))
    _run_half_day(manager)
    assert manager.get_pending_additional_c() == 0.0
    flat = PriceManager.from_config(
        load_pricing_config({"pricing": {"model": "flat",
                                         "config_file": str(_FLAT_CONFIG)}}, _REPO_ROOT),
        datacenter_capacity_mw=1.0, future_steps=8, timestep_minutes=15)
    flat.reset(init_day=0, init_hour=0.0)
    assert flat.get_pending_additional_c() == 0.0


def _pending_returning(value):
    class _FixedPending(HydroQuebecPricingModel):
        def pending_additional_c(self, *, state):
            return value
    return _FixedPending(_pricing_config("rate_l").parameters)


class _MutatingPendingModel(HydroQuebecPricingModel):
    def pending_additional_c(self, *, state):
        state.model_state["day_peak_kw"] = 1.0
        return 0.0


def test_manager_rejects_invalid_or_mutating_pending_models():
    for value in (-1.0, float("nan"), float("inf"), True, "0", None):
        manager = _manager(model=_pending_returning(value))
        manager.reset(init_day=0, init_hour=0.0)
        try:
            manager.get_pending_additional_c()
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted pending charge {value!r}")
    manager = _manager(model=_MutatingPendingModel(_pricing_config("rate_l").parameters))
    _run_half_day(manager)
    before = _billing(manager.state)
    try:
        manager.get_pending_additional_c()
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a pending-charge call that mutated billing state")
    assert _billing(manager.state) == before


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
