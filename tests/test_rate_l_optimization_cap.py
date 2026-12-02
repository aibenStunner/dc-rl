"""Rate L monthly limit on the winter daily optimization charge.

Hydro-Québec Rates 2026, Article 5.6: the daily optimization charges of a
consumption period are limited to the amount that a monthly optimization
charge of $26.420/kW would give on the portion of the billing demand above
110 % of contract power. ``pricing.options.optimization_cap_basis`` selects
the limit. ``billing_overrun`` follows the article. ``contract_power`` is the
earlier default, which multiplies the monthly rate by the whole contract
power, and stays the default so existing configurations bill as before.
"""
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
from utils.managers.pricing.loader import (
    PricingConfigError,
    create_pricing_model,
    load_pricing_config,
)


_CONFIG_FILE = _REPO_ROOT / "data" / "Pricing" / "hydro_quebec_2026.yaml"
_DAILY_C = 880.8
_MONTHLY_C = 2642.0
_CONTRACT_KW = 5000.0
_THRESHOLD_KW = 1.10 * _CONTRACT_KW


def _options(basis):
    options = {"tariff": "rate_l"}
    if basis is not None:
        options["optimization_cap_basis"] = basis
    return options


def _model(basis):
    config = load_pricing_config(
        {"pricing": {"model": "hydro_quebec", "config_file": str(_CONFIG_FILE),
                     "options": _options(basis)}},
        _REPO_ROOT,
    )
    return create_pricing_model(config), PricingContext(
        datacenter_capacity_mw=10.0, timestep_minutes=15, future_steps=8)


def _reset(model, context, basis, day=0):
    state = PricingState()
    model.reset(context=context, state=state, clock=PricingClock(day_of_year=day, hour=0.0),
                carry_state=None, options=_options(basis))
    return state


def _run_day(model, context, state, day, demand_kw):
    additional = 0.0
    for index in range(96):
        charges = model.step(
            context=context, state=state,
            clock=PricingClock(day_of_year=day, hour=index * 0.25),
            reading=MeterReading(energy_kwh=demand_kw * 0.25, demand_kw=demand_kw),
        )
        additional += charges.additional_cost_increment_c
    return additional


def _run_month(model, context, state, first_day, demands_kw):
    return sum(_run_day(model, context, state, first_day + offset, demand)
               for offset, demand in enumerate(demands_kw))


def test_cap_basis_option_is_validated_with_field_path():
    for basis in ("contract_power", "billing_overrun"):
        _model(basis)
    for bad in ("billing", "", 3, None):
        try:
            load_pricing_config(
                {"pricing": {"model": "hydro_quebec", "config_file": str(_CONFIG_FILE),
                             "options": {"tariff": "rate_l", "optimization_cap_basis": bad}}},
                _REPO_ROOT,
            )
        except PricingConfigError as exc:
            assert "pricing.options.optimization_cap_basis" in str(exc), str(exc)
        else:
            raise AssertionError(f"expected optimization_cap_basis={bad!r} to fail")


def test_default_basis_still_caps_at_monthly_rate_times_contract_power():
    for basis in (None, "contract_power"):
        model, context = _model(basis)
        state = _reset(model, context, basis)
        total = _run_month(model, context, state, 0, [7000.0] * 31)
        assert math.isclose(total, _MONTHLY_C * _CONTRACT_KW), (basis, total)


def test_billing_overrun_cap_is_monthly_rate_on_billing_demand_above_threshold():
    model, context = _model("billing_overrun")
    state = _reset(model, context, "billing_overrun")
    total = _run_month(model, context, state, 0, [7000.0] * 31)
    expected = _MONTHLY_C * (7000.0 - _THRESHOLD_KW)
    assert math.isclose(total, expected), total
    assert math.isclose(state.model_state["month_optimization_charge_c"], expected)


def test_billing_overrun_month_total_is_min_of_daily_sum_and_final_cap():
    # Ten small overrun days hit the cap of a 5,600 kW month early. A later
    # 6,500 kW day raises billing demand and with it the cap, so the month
    # owes the full daily sum, which is below the final cap.
    model, context = _model("billing_overrun")
    state = _reset(model, context, "billing_overrun")
    demands = [5600.0] * 10 + [6500.0] + [5000.0] * 20
    total = _run_month(model, context, state, 0, demands)
    daily_sum = (10 * 100.0 + 1000.0) * _DAILY_C
    final_cap = _MONTHLY_C * (6500.0 - _THRESHOLD_KW)
    assert daily_sum < final_cap
    assert math.isclose(total, daily_sum), total


def test_billing_overrun_cap_is_zero_without_overrun_and_resets_each_month():
    model, context = _model("billing_overrun")
    state = _reset(model, context, "billing_overrun")
    assert _run_month(model, context, state, 0, [5400.0] * 31) == 0.0
    february = _run_day(model, context, state, 31, 6000.0)
    assert math.isclose(february, 500.0 * _DAILY_C), february
    state = _reset(model, context, "billing_overrun")
    _run_month(model, context, state, 0, [7000.0] * 31)
    february = _run_day(model, context, state, 31, 6000.0)
    assert math.isclose(february, 500.0 * _DAILY_C), february


def test_billing_overrun_pending_amount_matches_settlement():
    model, context = _model("billing_overrun")
    state = _reset(model, context, "billing_overrun")
    _run_month(model, context, state, 0, [5600.0] * 10)
    for index in range(95):
        model.step(context=context, state=state,
                   clock=PricingClock(day_of_year=10, hour=index * 0.25),
                   reading=MeterReading(energy_kwh=6500.0 * 0.25, demand_kw=6500.0))
    pending = model.pending_additional_c(state=state)
    settled = model.settle_pending_day(state=state).additional_cost_increment_c
    expected = min((10 * 100.0 + 1000.0) * _DAILY_C, _MONTHLY_C * 1000.0) - _MONTHLY_C * 100.0
    assert math.isclose(pending, expected), (pending, expected)
    assert math.isclose(settled, expected), (settled, expected)
    assert model.pending_additional_c(state=state) == 0.0


def test_charge_import_limit_frees_overrun_once_daily_sum_reaches_billing_cap():
    clock = PricingClock(day_of_year=3, hour=0.0)
    legacy, context = _model("contract_power")
    legacy_state = _reset(legacy, context, "contract_power")
    _run_month(legacy, context, legacy_state, 0, [7000.0] * 3)
    assert legacy.charge_import_limit_kw(context=context, state=legacy_state,
                                         clock=clock) == _THRESHOLD_KW

    model, context = _model("billing_overrun")
    state = _reset(model, context, "billing_overrun")
    _run_month(model, context, state, 0, [7000.0])
    assert model.charge_import_limit_kw(
        context=context, state=state,
        clock=PricingClock(day_of_year=1, hour=0.0)) == _THRESHOLD_KW
    _run_month(model, context, state, 1, [7000.0] * 2)
    assert 3 * 1500.0 * _DAILY_C >= _MONTHLY_C * 1500.0
    assert model.charge_import_limit_kw(context=context, state=state, clock=clock) == 7000.0


def test_charge_import_limit_counts_uncapped_daily_sum_for_an_unsettled_earlier_day():
    # A whole day settles at its last interval, so an earlier day is still
    # pending at a later day's first interval only when that last interval is
    # never stepped. Four 7,000 kW days push the daily sum past that month's
    # cap. Day 4 opens low, reaches 8,000 kW and skips its last interval. At
    # the first interval of day 5 the daily sum (5,284,800 + 2,202,000 c) is
    # above the 8,000 kW cap (6,605,000 c), so overrun up to 8,000 kW is free.
    # The settled, capped amount (3,963,000 c) would understate it.
    model, context = _model("billing_overrun")
    state = _reset(model, context, "billing_overrun")
    _run_month(model, context, state, 0, [7000.0] * 4)
    for index in range(95):
        demand_kw = 5000.0 if index == 0 else 8000.0
        model.step(context=context, state=state,
                   clock=PricingClock(day_of_year=4, hour=index * 0.25),
                   reading=MeterReading(energy_kwh=demand_kw * 0.25, demand_kw=demand_kw))
    assert math.isclose(state.model_state["month_optimization_charge_c"], _MONTHLY_C * 1500.0)
    assert math.isclose(state.model_state["month_optimization_uncapped_c"],
                        4 * 1500.0 * _DAILY_C)
    limit = model.charge_import_limit_kw(context=context, state=state,
                                         clock=PricingClock(day_of_year=5, hour=0.0))
    assert limit == 8000.0, limit


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
