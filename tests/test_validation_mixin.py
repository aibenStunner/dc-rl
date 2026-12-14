"""The validation mixin: fixed-month validation shared by the runner families.

The first test characterizes the candidate and warm-up validation outputs. Its
golden, ``tests/fixtures/pipeline/validation_mixin_golden.json``, was recorded
on the runner code before the methods moved into ``ValidationMixin``, and the
moved code must reproduce it exactly. Record it again only on code that has not
moved, with ``PIPELINE_WRITE_GOLDEN=1``.

Run standalone: ``python3 tests/test_validation_mixin.py``.
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from harl.envs.sustaindc.fixed_month_validation import DEFAULT_CASES, ValidationResult
from harl.runners.on_policy_ha_runner import OnPolicyHARunner

_GOLDEN = _REPO_ROOT / "tests" / "fixtures" / "pipeline" / "validation_mixin_golden.json"

# The shipped happo gates, so fmv's eligibility reads every copied gate metric.
RULES = {
    "enabled": True,
    "seed": 102,
    "require_zero_queue_overflow": True,
    "require_zero_overdue_steps": True,
    "require_zero_thermal_clamp_steps": True,
    "require_zero_capacity_exceeded_steps": True,
    "max_terminal_soc_restore_grid_kwh": None,
    "retain_top_k": 5,
}

# The four readings fmv copies into its gate metrics, source key then copied key.
_GATE_COPIES = (
    ("episode/workload/queue_overflow_forced_tasks", "episode/service/queue_overflow_forced_steps"),
    ("episode/sla/overdue_task_steps", "episode/service/overdue_steps"),
    ("episode/thermal/crac_clamp_steps", "episode/thermal/clamp_steps"),
    ("episode/thermal/cooling_capacity_exceeded_steps", "episode/thermal/capacity_exceeded_steps"),
)

# Candidate events 1 to 7: the four months' bills in cents, the refill cost in
# cents charged to the summer month, and the month with one clamp step.
# Events 2 and 5 are ineligible by that one clamp step and have the lowest bills.
# The restoration-adjusted ranking then moves the winner 1, 3, 7: event 6 has
# the lowest modeled bill of the eligible events but its refill puts it last.
_CANDIDATES = {
    1: ((100_000.0, 95_000.0, 110_000.0, 95_000.0), 0.0, None),
    2: ((25_000.0, 25_000.0, 25_000.0, 25_000.0), 0.0, "spring"),
    3: ((97_500.0, 95_000.0, 102_500.0, 95_000.0), 0.0, None),
    4: ((98_750.0, 96_250.0, 103_750.0, 96_250.0), 0.0, None),
    5: ((12_500.0, 12_500.0, 12_500.0, 12_500.0), 0.0, "autumn"),
    6: ((95_000.0, 95_000.0, 95_000.0, 95_000.0), 20_000.0, None),
    7: ((96_250.0, 96_250.0, 96_250.0, 96_250.0), 0.0, None),
}
# Warm-up events 1 and 2: the starting policies, reported and never kept.
_WARMUPS = {
    1: ((101_000.0, 96_000.0, 111_000.0, 96_000.0), 0.0, None),
    2: ((101_000.0, 96_000.0, 111_000.0, 96_000.0), 0.0, "winter"),
}


def _summary(index, bill_c, *, refill_c=0.0, clamp=0.0):
    """One month summary with every key fmv's validator writes."""
    summary = {
        "episode/tariff/cost/total_c": bill_c,
        "episode/tariff/cost/demand_increment_c": round(bill_c * 0.25, 2),
        "grid_peak_kw": 6000.0 + 125.0 * index,
        "episode/workload/queue_overflow_forced_tasks": 0.0,
        "episode/sla/overdue_task_steps": 0.0,
        "episode/thermal/crac_clamp_steps": clamp,
        "episode/thermal/cooling_capacity_exceeded_steps": 0.0,
        "episode/terminal/soc_restore_grid_kwh": refill_c / 4.0,
        "episode/terminal/soc_restore_cost_c": refill_c,
    }
    for source, copy in _GATE_COPIES:
        summary[copy] = summary[source]
    return summary


def _aggregate(summaries):
    """fmv's aggregate of month summaries, rebuilt by hand so fmv changes cannot move it."""
    bill_key = "episode/tariff/cost/total_c"
    aggregate = {
        bill_key: sum(summary[bill_key] for summary in summaries),
        "grid_peak_kw": max(summary["grid_peak_kw"] for summary in summaries),
    }
    for key in ("episode/service/queue_overflow_forced_steps", "episode/service/overdue_steps",
                "episode/thermal/clamp_steps", "episode/thermal/capacity_exceeded_steps",
                "episode/terminal/soc_restore_grid_kwh", "episode/terminal/soc_restore_cost_c"):
        aggregate[key] = sum(summary[key] for summary in summaries)
    aggregate["restoration_adjusted_bill_c"] = (
        aggregate[bill_key] + aggregate["episode/terminal/soc_restore_cost_c"])
    return aggregate


def _report(event, spec):
    """A four-month ValidationResult from ``(bills_c, refill_c, clamped_month)``."""
    bills, refill_c, clamped = spec
    cases = []
    for index, (case, bill_c) in enumerate(zip(DEFAULT_CASES, bills)):
        summary = _summary(index, bill_c, refill_c=refill_c if case.name == "summer" else 0.0,
                           clamp=1.0 if case.name == clamped else 0.0)
        cases.append({"name": case.name, "init_day": case.init_day, "steps": 96, "summary": summary})
    return ValidationResult(event=event, cases=tuple(cases),
                            aggregate=_aggregate([case["summary"] for case in cases]))


def _layer(seed):
    """A tiny linear layer whose weights identify ``seed``; every value is exact in float32."""
    layer = torch.nn.Linear(2, 1)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[seed + 0.25, -seed - 0.5]]))
        layer.bias.fill_(seed * 0.125)
    return layer


def _set_weights(runner, event):
    """Give every saved network weights that name the event under validation."""
    for agent_id, agent in enumerate(runner.actor):
        agent.actor.load_state_dict(_layer(100 * event + agent_id).state_dict())
    runner.critic.critic.load_state_dict(_layer(100 * event + 50).state_dict())
    runner.value_normalizer.load_state_dict(_layer(100 * event + 75).state_dict())


def _runner(save_dir, **logger):
    """An HA runner built without __init__, holding what validation reads."""
    runner = OnPolicyHARunner.__new__(OnPolicyHARunner)
    runner.save_dir = str(save_dir)
    Path(save_dir).mkdir(parents=True)
    runner.env_args = {"location": "montreal"}
    # A real runner always has a logger block; pipeline_scalars absent means off.
    runner.algo_args = {"seed": {"seed": 1}, "logger": dict(logger),
                        "train": {"episode_length": 96, "n_rollout_threads": 3}}
    runner.fixed_validation = dict(RULES)
    runner.recurrent_n = 1
    runner.rnn_hidden_size = 64
    runner.num_agents = 2
    runner.actor = [SimpleNamespace(actor=_layer(agent_id)) for agent_id in range(2)]
    runner.critic = SimpleNamespace(critic=_layer(50))
    runner.value_normalizer = _layer(75)
    runner.validation_event = 0
    runner.warmup_event = 0
    runner.update_index = 0
    runner.actor_warmup_updates = 0
    return runner


def _validation_module():
    """The module whose ``validate_fixed_months`` the validation methods call, before or after the move."""
    module_name = OnPolicyHARunner._run_fixed_month_validation.__module__
    assert OnPolicyHARunner._run_warmup_validation.__module__ == module_name
    return sys.modules[module_name]


def _tree(root):
    """``{directories, files}`` under ``root``: JSON as parsed, checkpoints as tensor lists."""
    directories, files = [], {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_dir():
            directories.append(name)
        elif path.suffix == ".json":
            files[name] = json.loads(path.read_text())
        elif path.suffix == ".pt":
            state = torch.load(path, map_location="cpu", weights_only=True)
            files[name] = {key: value.tolist() for key, value in state.items()}
        else:
            raise AssertionError(f"unexpected file {name}")
    return {"directories": directories, "files": files}


def _first_difference(actual, expected, path="golden"):
    if type(actual) is not type(expected):
        return f"{path}: {type(actual).__name__} != {type(expected).__name__}"
    if isinstance(actual, dict):
        for key in sorted(set(actual) | set(expected)):
            if key not in actual or key not in expected:
                return f"{path}[{key!r}]: only in {'actual' if key in actual else 'golden'}"
            found = _first_difference(actual[key], expected[key], f"{path}[{key!r}]")
            if found:
                return found
        return None
    if isinstance(actual, list):
        if len(actual) != len(expected):
            return f"{path}: length {len(actual)} != {len(expected)}"
        for index, (left, right) in enumerate(zip(actual, expected)):
            found = _first_difference(left, right, f"{path}[{index}]")
            if found:
                return found
        return None
    return None if actual == expected else f"{path}: {actual!r} != {expected!r}"


def _characterize(root):
    """Two warm-up validations, then seven candidate validations, recording the run directory."""
    save_dir = root / "models"
    runner = _runner(save_dir)
    calls, trail = [], []

    def validate(**kwargs):
        assert kwargs["actors"] is runner.actor, "validation did not drive the runner's actors"
        output_dir = Path(kwargs["output_dir"])
        calls.append({"event": kwargs["event"], "seed": kwargs["seed"],
                      "output_dir": output_dir.relative_to(save_dir).as_posix(),
                      "recurrent_n": kwargs["recurrent_n"], "rnn_hidden_size": kwargs["rnn_hidden_size"]})
        specs = _WARMUPS if output_dir.parent.name == "warmup" else _CANDIDATES
        return _report(kwargs["event"], specs[kwargs["event"]])

    def record():
        exported = save_dir / "actor_agent0.pt"
        trail.append({
            "files": sorted(path.relative_to(save_dir).as_posix()
                            for path in save_dir.rglob("*") if path.is_file()),
            "exported_actor_agent0": (
                torch.load(exported, map_location="cpu", weights_only=True)["weight"].tolist()
                if exported.is_file() else None),
        })

    with patch.object(_validation_module(), "validate_fixed_months", validate):
        for event in sorted(_WARMUPS):
            _set_weights(runner, 900 + event)
            runner._run_warmup_validation()
            record()
        for event in sorted(_CANDIDATES):
            _set_weights(runner, event)
            runner._run_fixed_month_validation()
            record()
    return {"calls": calls, "trail": trail, "final": _tree(save_dir)}


def test_validation_outputs_unchanged_by_the_move():
    with tempfile.TemporaryDirectory() as directory:
        actual = _characterize(Path(directory))
    if os.environ.get("PIPELINE_WRITE_GOLDEN") == "1":
        _GOLDEN.write_text(json.dumps(actual, indent=1, sort_keys=True, allow_nan=False) + "\n")
        print(f"wrote {_GOLDEN.relative_to(_REPO_ROOT)}")
        return
    expected = json.loads(_GOLDEN.read_text())
    actual = json.loads(json.dumps(actual, allow_nan=False))  # tuples to lists, as the golden holds them
    assert actual == expected, _first_difference(actual, expected)


# --- Strict eligibility ------------------------------------------------------

_D4_KEYS = (
    "episode/workload/queue_overflow_forced_tasks",
    "episode/sla/overdue_task_steps",
    "episode/thermal/crac_clamp_steps",
    "episode/thermal/cooling_capacity_exceeded_steps",
)
_ELIGIBLE_BILLS = ((100_000.0, 95_000.0, 110_000.0, 95_000.0), 0.0, None)


def _result(*, drop=None, set=None, month="winter", event=1):  # noqa: A002 - the brief's keyword
    """An eligible four-month report, then one month changed after fmv's copies were taken.

    ``drop`` removes a source gate key from that month's summary while its copied
    gate key stays at 0.0, and ``set`` overrides values in that summary.
    """
    result = _report(event, _ELIGIBLE_BILLS)
    summary = next(case["summary"] for case in result.cases if case["name"] == month)
    if drop is not None:
        del summary[drop]
    summary.update(set or {})
    return result


def test_missing_or_nan_gate_metric_is_not_eligible():
    from harl.envs.sustaindc import fixed_month_validation as fmv
    from harl.utils.validation_scalars import SOURCE_GATE_KEYS, strict_eligible

    for key in SOURCE_GATE_KEYS:
        result = _result(drop=key)                       # copied gate key present at 0.0, source key absent
        assert fmv.eligible(result, RULES) is True       # today's behavior, kept for the record
        assert strict_eligible(result, RULES) is False
    assert strict_eligible(_result(set={'episode/thermal/crac_clamp_steps': float('nan')}), RULES) is False
    assert strict_eligible(_result(), RULES) is True


def test_source_gate_keys_are_the_four_of_d4():
    from harl.utils.validation_scalars import SOURCE_GATE_KEYS
    assert SOURCE_GATE_KEYS == _D4_KEYS


def test_strict_eligibility_checks_every_month_then_applies_fmv_rules():
    from harl.utils.validation_scalars import strict_eligible

    for month in ("winter", "spring", "summer", "autumn"):
        assert strict_eligible(_result(drop=_D4_KEYS[1], month=month), RULES) is False, month
    for bad in (float("inf"), float("-inf"), None, "0"):
        assert strict_eligible(_result(set={_D4_KEYS[3]: bad}, month="autumn"), RULES) is False, bad
    # Every key present and finite, so fmv's own gates decide: one clamp step fails them.
    assert strict_eligible(_report(1, (_ELIGIBLE_BILLS[0], 0.0, "summer")), RULES) is False
    assert strict_eligible(_report(1, (_ELIGIBLE_BILLS[0], 0.0, "summer")), {}) is True
    # A report with no month carries no evidence.
    assert strict_eligible(ValidationResult(event=1, cases=(), aggregate=_report(1, _ELIGIBLE_BILLS).aggregate),
                           RULES) is False


# --- Chart scalars -----------------------------------------------------------

# Bills that read as exact cents: 433,333 c in all, plus a 2,500 c refill.
_SCALAR_BILLS = ((123_456.0, 98_765.0, 111_111.0, 100_001.0), 2_500.0, None)
_MONTH_SCALARS = ("bill_usd", "grid_peak_kw", "demand_usd", "clamp_steps", "capacity_steps")
_TOTAL_SCALARS = ("validation/total/bill_usd", "validation/total/adjusted_bill_usd",
                  "validation/max/grid_peak_kw", "validation/total/clamp_steps",
                  "validation/total/capacity_steps", "validation/eligible")
_STEP = 7 * 96 * 3  # update 7 of 96-step rollouts on 3 threads


def _expected_names(cases=DEFAULT_CASES):
    return {f"validation/{case.name}/{label}" for case in cases for label in _MONTH_SCALARS} | set(_TOTAL_SCALARS)


def test_validation_scalars_names_and_dollars():
    from harl.utils.validation_scalars import validation_scalars

    scalars = validation_scalars(_report(1, _SCALAR_BILLS), RULES)
    assert set(scalars) == _expected_names()
    assert scalars["validation/winter/bill_usd"] == 1234.56
    assert scalars["validation/spring/bill_usd"] == 987.65
    assert scalars["validation/winter/demand_usd"] == 308.64          # 30,864 c
    assert scalars["validation/summer/grid_peak_kw"] == 6250.0
    assert scalars["validation/total/bill_usd"] == 4333.33
    assert scalars["validation/total/adjusted_bill_usd"] == 4358.33   # 433,333 c plus the 2,500 c refill
    assert scalars["validation/max/grid_peak_kw"] == 6375.0
    assert scalars["validation/autumn/clamp_steps"] == 0.0
    assert scalars["validation/total/capacity_steps"] == 0.0
    assert scalars["validation/eligible"] == 1.0
    assert all(type(value) is float for value in scalars.values())

    clamped = validation_scalars(_report(1, (_SCALAR_BILLS[0], 0.0, "summer")), RULES)
    assert clamped["validation/summer/clamp_steps"] == 1.0
    assert clamped["validation/total/clamp_steps"] == 1.0
    assert clamped["validation/eligible"] == 0.0


def test_validation_scalars_raise_on_a_missing_bill_demand_or_peak():
    from harl.utils.validation_scalars import validation_scalars

    for key in ("episode/tariff/cost/total_c", "episode/tariff/cost/demand_increment_c", "grid_peak_kw"):
        try:
            validation_scalars(_result(drop=key, month="spring"), RULES)
        except KeyError as exc:
            assert key in str(exc) and "spring" in str(exc), exc  # names the key and the month
        else:
            raise AssertionError(f"a summary without {key} was charted")


def test_missing_gate_key_omits_that_month_scalar_and_is_not_eligible():
    from harl.utils.validation_scalars import validation_scalars

    scalars = validation_scalars(_result(drop="episode/thermal/crac_clamp_steps", month="spring"), RULES)
    assert "validation/spring/clamp_steps" not in scalars
    assert scalars["validation/winter/clamp_steps"] == 0.0
    assert "validation/total/clamp_steps" not in scalars, "a total over three of four months was charted"
    assert scalars["validation/total/capacity_steps"] == 0.0
    assert scalars["validation/eligible"] == 0.0

    capacity = validation_scalars(_result(drop="episode/thermal/cooling_capacity_exceeded_steps"), RULES)
    assert "validation/winter/capacity_steps" not in capacity and "validation/total/capacity_steps" not in capacity
    assert capacity["validation/total/clamp_steps"] == 0.0
    assert capacity["validation/eligible"] == 0.0

    # A missing service gate has no chart scalar of its own, but it still fails eligibility.
    service = validation_scalars(_result(drop="episode/sla/overdue_task_steps"), RULES)
    assert set(service) == _expected_names() and service["validation/eligible"] == 0.0


def test_validation_scalars_refuse_month_names_that_clash():
    from harl.utils.validation_scalars import validation_scalars

    for names in (("total", "spring"), ("max", "spring"), ("winter", "winter")):
        report = _report(1, _ELIGIBLE_BILLS)
        cases = tuple(dict(case, name=name) for case, name in zip(report.cases, names))
        try:
            validation_scalars(ValidationResult(event=1, cases=cases, aggregate=report.aggregate), RULES)
        except ValueError as exc:
            assert "month name" in str(exc), exc
        else:
            raise AssertionError(f"month names {names} were charted")
    try:
        validation_scalars(ValidationResult(event=1, cases=(), aggregate={}), RULES)
    except ValueError as exc:
        assert "no month" in str(exc), exc
    else:
        raise AssertionError("a report with no month was charted")


def test_reference_scalars_names_and_totals():
    from harl.utils.validation_scalars import reference_scalars

    lines = {"all-noop": {"winter": 123_456.0, "spring": 100_001.0},
             "frozen-pair": {"winter": 98_765.0}}
    assert reference_scalars(lines) == {
        "reference/all-noop/winter/bill_usd": 1234.56,
        "reference/all-noop/spring/bill_usd": 1000.01,
        "reference/all-noop/total/bill_usd": 2234.57,
        "reference/frozen-pair/winter/bill_usd": 987.65,
        "reference/frozen-pair/total/bill_usd": 987.65,
    }
    assert reference_scalars({}) == {}
    for bad in ({"all-noop": {}}, {"all-noop": {"total": 1.0}}):
        try:
            reference_scalars(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} was charted")


# --- Scalars through the runner's writer -------------------------------------

class _FakeWriter:
    """Records ``(name, value, step)`` for every scalar, as the runner's writer receives them."""

    def __init__(self):
        self.scalars = []

    def add_scalar(self, tag, scalar_value, global_step=None):
        self.scalars.append((tag, scalar_value, global_step))


_LINES = {"all-noop": {case.name: 150_000.0 + 1_000.0 * index for index, case in enumerate(DEFAULT_CASES)},
          "all-rule": {case.name: 99_999.0 for case in DEFAULT_CASES}}


def _logged(phase, **logger):
    """Run one candidate or warm-up validation on a scalar-ready runner; return its writer."""
    with tempfile.TemporaryDirectory() as directory:
        runner = _runner(Path(directory) / "models", **logger)
        runner.writter = _FakeWriter()
        runner.update_index = 7
        report = _report(1, _SCALAR_BILLS)
        with patch.object(_validation_module(), "validate_fixed_months", lambda **kwargs: report):
            getattr(runner, phase)()
        return runner.writter


def test_scalars_logged_when_switch_on():
    for phase in ("_run_fixed_month_validation", "_run_warmup_validation"):
        writer = _logged(phase, pipeline_scalars=True)
        names = [name for name, _, _ in writer.scalars]
        assert len(names) == len(set(names)), f"{phase} logged a name twice"
        assert set(names) == _expected_names(), phase
        assert "validation/winter/bill_usd" in names and "validation/eligible" in names
        assert {step for _, _, step in writer.scalars} == {_STEP}, phase
        logged = {name: value for name, value, _ in writer.scalars}
        assert logged["validation/winter/bill_usd"] == 123_456.0 / 100 == 1234.56
        assert logged["validation/total/bill_usd"] == 433_333.0 / 100
        assert logged["validation/eligible"] == 1.0


def test_no_scalars_when_switch_off():
    for logger in ({}, {"pipeline_scalars": False, "pipeline_reference_lines": _LINES}):
        for phase in ("_run_fixed_month_validation", "_run_warmup_validation"):
            writer = _logged(phase, **logger)
            assert writer.scalars == [], (logger, phase, writer.scalars[:3])


def test_reference_lines_logged_at_the_same_step():
    for phase in ("_run_fixed_month_validation", "_run_warmup_validation"):
        writer = _logged(phase, pipeline_scalars=True, pipeline_reference_lines=_LINES)
        logged = {name: (value, step) for name, value, step in writer.scalars}
        references = {name for name in logged if name.startswith("reference/")}
        assert references == {f"reference/{arm}/{month}/bill_usd" for arm in _LINES
                              for month in (*(case.name for case in DEFAULT_CASES), "total")}, phase
        assert logged["reference/all-noop/winter/bill_usd"] == (1500.0, _STEP)
        assert logged["reference/all-noop/total/bill_usd"] == (6060.0, _STEP)   # 606,000 c
        assert logged["reference/all-rule/total/bill_usd"] == (3999.96, _STEP)  # 399,996 c
        assert {step for _, step in logged.values()} == {_STEP}
        assert _expected_names() <= set(logged), phase


# --- The cases key -----------------------------------------------------------

_ABSENT = object()


def _validated_cases(fixed_validation_cases):
    """The months each phase hands the validator under ``eval.fixed_month_validation.cases``."""
    seen = {}
    with tempfile.TemporaryDirectory() as directory:
        runner = _runner(Path(directory) / "models")
        if fixed_validation_cases is not _ABSENT:
            runner.fixed_validation["cases"] = fixed_validation_cases

        def validate(**kwargs):
            seen[Path(kwargs["output_dir"]).parent.name] = tuple(kwargs.get("cases", DEFAULT_CASES))
            return _report(kwargs["event"], _ELIGIBLE_BILLS)

        with patch.object(_validation_module(), "validate_fixed_months", validate):
            runner._run_warmup_validation()
            runner._run_fixed_month_validation()
    return seen


def test_cases_key_limits_validation_months():
    from harl.envs.sustaindc.fixed_month_validation import ValidationCase

    one = (ValidationCase("winter", 0),)
    assert _validated_cases([["winter", 0]]) == {"warmup": one, "candidates": one}
    two = (ValidationCase("winter", 0), ValidationCase("february", 31))
    assert _validated_cases([["winter", 0], ["february", 31]]) == {"warmup": two, "candidates": two}
    for absent in (_ABSENT, None):
        assert _validated_cases(absent) == {"warmup": DEFAULT_CASES, "candidates": DEFAULT_CASES}


def test_cases_key_refuses_malformed_values():
    from harl.runners.validation_mixin import validation_cases

    # A set has no month order; False equals day 0 but is not a day.
    for bad in ([], "winter", {"winter": 0}, {("winter", 0)}, [["winter"]], [["winter", 0, 1]], [[0, 0]],
                [["", 0]], [["winter", "0"]], [["winter", True]], [["winter", False]], [["winter", 0.0]],
                [["winter", 5]], [["winter", 0], ["winter", 31]], ["winter"]):
        try:
            validation_cases({"cases": bad})
        except ValueError as exc:
            assert "fixed_month_validation.cases" in str(exc), (bad, exc)
        else:
            raise AssertionError(f"cases {bad!r} were accepted")
    assert validation_cases({"cases": (("winter", 0),)})[0].name == "winter"


def test_runner_refuses_malformed_cases_before_training():
    algo_args = {
        "model": {"hidden_sizes": [8], "recurrent_n": 1},
        "algo": {"action_aggregation": "prod", "share_param": False, "fixed_order": True},
        "eval": {"fixed_month_validation": {"enabled": True, "cases": [["winter", 5]]}},
        "render": {},
    }
    try:
        OnPolicyHARunner({"algo": "happo", "env": "none", "exp_name": "refuse"}, algo_args, {})
    except ValueError as exc:
        assert "fixed_month_validation.cases" in str(exc), exc
    else:
        raise AssertionError("a runner with a malformed cases key was built")


# --- MAPPO critic-only warm-up -----------------------------------------------

def test_mappo_runner_skips_actor_updates_during_warmup():
    import numpy as np
    from harl.runners.on_policy_ma_runner import OnPolicyMARunner

    assert OnPolicyMARunner.supports_actor_warmup is True
    for share_param in (False, True):
        calls = []

        class Actor:
            def __init__(self, index):
                self.index = index

            def train(self, buffer, advantages, state_type):
                calls.append(("actor", self.index))
                return {"policy_loss": float(self.index)}

            def share_param_train(self, buffers, advantages, num_agents, state_type):
                calls.append(("shared actor", self.index))
                return {"policy_loss": 9.0}

        class Critic:
            def train(self, buffer, value_normalizer):
                calls.append(("critic",))
                return {"value_loss": 0.5}

        runner = OnPolicyMARunner.__new__(OnPolicyMARunner)
        runner.num_agents = 2
        runner.actor = [Actor(0)] * 2 if share_param else [Actor(0), Actor(1)]
        runner.actor_buffer = [None, None]
        runner.critic = Critic()
        runner.critic_buffer = SimpleNamespace(returns=np.ones((5, 2, 1), np.float32),
                                               value_preds=np.zeros((5, 2, 1), np.float32))
        runner.value_normalizer = None
        runner.state_type = "EP"
        runner.share_param = share_param
        runner.actor_warmup_updates = 2
        for update in (1, 2, 3):
            runner.update_index = update
            calls.clear()
            actor_infos, critic_info = runner.train()
            assert critic_info == {"value_loss": 0.5}
            if runner.in_actor_warmup():
                assert calls == [("critic",)], (share_param, update, calls)
                assert actor_infos == [{}, {}], (share_param, update, actor_infos)
            elif share_param:
                assert calls == [("shared actor", 0), ("critic",)], (update, calls)
                assert actor_infos == [{"policy_loss": 9.0}] * 2
            else:
                assert calls == [("actor", 0), ("actor", 1), ("critic",)], (update, calls)
                assert actor_infos == [{"policy_loss": 0.0}, {"policy_loss": 1.0}]
        assert update == 3 and not runner.in_actor_warmup()


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
