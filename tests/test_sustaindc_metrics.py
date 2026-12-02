"""Tests for cadence-aware SustainDC facility metric aggregation."""
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from harl.envs.sustaindc.metrics import (
    FacilityMetricAccumulator,
    aggregate_metric_snapshots,
    build_trace_row,
    write_trace_csv,
)
from harl.envs.sustaindc.sustaindc_logger import SustainDCLogger


def _info(**overrides):
    info = {
        "total_price_cost_this_step_c": 0.0,
        "energy_cost_this_step_c": 0.0,
        "demand_charge_increment_c": 0.0,
        "additional_charge_increment_c": 0.0,
        "bat_grid_import_kwh": 0.0,
        "bat_total_energy_without_battery_KWh": 0.0,
        "bat_SOC": 0.5,
        "pv_ac_kwh": 0.0,
        "pv_self_consumed_kwh": 0.0,
        "pv_curtailed_kwh": 0.0,
        "bat_avg_CI": 0.0,
        "bat_CO2_footprint": 0.0,
        "bat_charge_bus_KWh": 0.0,
        "bat_discharge_bus_KWh": 0.0,
        "bat_charge_cell_KWh": 0.0,
        "bat_discharge_cell_KWh": 0.0,
        "bat_cell_throughput_KWh": 0.0,
        "bat_degradation_cost_c": 0.0,
        "bat_a_t": "idle",
        "ls_original_workload": 0.0,
        "ls_shifted_workload": 0.0,
        "ls_computed_tasks": 0.0,
        "ls_tasks_processed": 0.0,
        "ls_tasks_in_queue": 0.0,
        "ls_norm_tasks_in_queue": 0.0,
        "ls_tasks_dropped": 0.0,
        "ls_overdue_penalty": 0.0,
        "ls_oldest_task_age": 0.0,
        "ls_average_task_age": 0.0,
        "ls_enforced": 0.0,
        "dc_ITE_total_power_kW": 1.0,
        "dc_HVAC_total_power_kW": 1.0,
        "dc_CT_total_power_kW": 0.0,
        "dc_Compressor_total_power_kW": 0.0,
        "dc_total_power_kW": 2.0,
        "dc_crac_setpoint": 22.0,
        "dc_int_temperature": 22.0,
        "dc_exterior_ambient_temp": 10.0,
        "dc_thermal_limit_c": 23.0,
        "dc_constraint_violation": 0.0,
        "dc_water_usage": 0.0,
        "shared_tariff_cost_reward": 0.0,
        "agent_ls_reward": 0.0,
        "agent_dc_reward": 0.0,
        "agent_bat_reward": 0.0,
        "ls_overdue_penalty_component": 0.0,
        "ls_dropped_penalty_component": 0.0,
        "ls_backlog_penalty_component": 0.0,
        "dc_thermal_penalty_component": 0.0,
        "dc_constraint_penalty_component": 0.0,
        "bat_terminal_soc_penalty_component": 0.0,
        "bat_degradation_penalty_component": 0.0,
    }
    info.update(overrides)
    return info


def test_facility_cost_is_counted_once_per_environment_step():
    accumulator = FacilityMetricAccumulator("train/rollout")
    accumulator.add(_info(total_price_cost_this_step_c=10.0, bat_grid_import_kwh=2.0))
    accumulator.add(_info(total_price_cost_this_step_c=15.0, bat_grid_import_kwh=3.0))
    snapshot = accumulator.snapshot()
    assert snapshot["train/rollout/tariff/cost/total_c"] == 25.0
    assert snapshot["train/rollout/energy/grid_import_kwh"] == 5.0


def test_accumulator_preserves_targeted_rewards_and_penalties():
    accumulator = FacilityMetricAccumulator("eval/episode", targeted_mode=True)
    accumulator.add(_info(
        agent_ls_reward=-4.0,
        agent_dc_reward=-3.0,
        agent_bat_reward=-2.0,
        shared_tariff_cost_reward=-2.0,
        ls_overdue_penalty_component=1.0,
        dc_thermal_penalty_component=1.0,
    ))
    snapshot = accumulator.snapshot()
    assert snapshot["eval/episode/reward/agent_ls/sum"] == -4.0
    assert snapshot["eval/episode/reward/agent_dc/sum"] == -3.0
    assert snapshot["eval/episode/reward/agent_bat/sum"] == -2.0
    assert snapshot["eval/episode/reward/mean_across_agents/sum"] == -3.0
    assert snapshot["eval/episode/reward/penalty/ls_overdue/sum"] == 1.0


def test_accumulator_tracks_state_queue_actions_and_thermal_exceedance():
    accumulator = FacilityMetricAccumulator("train/rollout")
    accumulator.add(_info(
        bat_SOC=0.8, bat_a_t="charge", ls_tasks_in_queue=2.0,
        dc_int_temperature=25.0, dc_thermal_limit_c=23.0,
        dc_constraint_violation=1.0,
    ))
    accumulator.add(_info(
        bat_SOC=0.4, bat_a_t="discharge", ls_tasks_in_queue=4.0,
        dc_int_temperature=22.0, dc_thermal_limit_c=23.0,
    ))
    snapshot = accumulator.snapshot()
    assert "train/rollout/battery/soc/first_post_step" not in snapshot
    assert "train/rollout/battery/soc/last_post_step" not in snapshot
    assert snapshot["train/rollout/battery/soc/min"] == 0.4
    assert snapshot["train/rollout/battery/soc/max"] == 0.8
    assert abs(snapshot["train/rollout/battery/soc/mean"] - 0.6) < 1e-12
    assert snapshot["train/rollout/sla/queue_depth/mean"] == 3.0
    assert snapshot["train/rollout/sla/queue_depth/max"] == 4.0
    assert "train/rollout/sla/queue_depth/last_sample" not in snapshot
    assert snapshot["train/rollout/sla/queue_task_steps"] == 6.0
    assert snapshot["train/rollout/battery/action/charge_steps"] == 1.0
    assert snapshot["train/rollout/battery/action/discharge_steps"] == 1.0
    assert snapshot["train/rollout/thermal/outlet_minus_crac_upper_bound_c/max"] == 2.0
    assert snapshot["train/rollout/thermal/crac_clamp_steps"] == 1.0


def test_zero_denominator_ratios_are_omitted_and_nonfinite_is_diagnostic():
    accumulator = FacilityMetricAccumulator("train/rollout")
    accumulator.add(_info(
        dc_ITE_total_power_kW=0.0,
        dc_HVAC_total_power_kW=0.0,
        bat_grid_import_kwh=0.0,
    ))
    accumulator.add(_info(
        pv_ac_kwh=float("nan"),
        dc_ITE_total_power_kW=0.0,
        dc_HVAC_total_power_kW=0.0,
        bat_grid_import_kwh=0.0,
    ))
    snapshot = accumulator.snapshot()
    assert "train/rollout/pv/self_consumption_fraction" not in snapshot
    assert "train/rollout/efficiency/pue" not in snapshot
    assert snapshot["train/rollout/diagnostic/nonfinite_metric_count"] == 1.0


class FakeMetricWriter:
    def __init__(self):
        self.scalars = []
        self.metric_rows = []

    def add_scalar(self, tag, value, global_step=None):
        self.scalars.append((tag, value, global_step))

    def log_metrics(self, metrics, global_step=None):
        self.metric_rows.append((dict(metrics), global_step))


def _logger_with_fake_writer(env_args=None, num_agents=3):
    if env_args is None:
        env_args = {"location": "ca", "reward": {"mode": "team_tariff_targeted_safeguards"}}
    return SustainDCLogger(
        {"env": "sustaindc", "algo": "happo", "exp_name": "test"},
        {
            "train": {
                "n_rollout_threads": 1,
                "episode_length": 1,
                "num_env_steps": 1,
            },
            "eval": {"n_eval_rollout_threads": 1},
        },
        env_args,
        num_agents,
        FakeMetricWriter(),
        ".",
    )


def _training_data(rewards, infos, dones):
    return (None, None, rewards, dones, infos, None, None, None, None, None, None)


class FakeCriticBuffer:
    def get_mean_rewards(self):
        return 0.0


def test_rollout_logging_keeps_targeted_returns_separate():
    logger = _logger_with_fake_writer()
    logger.init(episodes=1)
    logger.episode_init(1)
    logger.per_step(_training_data(
        rewards=np.array([[[-4.0], [-3.0], [-2.0]]], dtype=np.float32),
        infos=[[_info(agent_ls_reward=-4.0, agent_dc_reward=-3.0, agent_bat_reward=-2.0)] * 3],
        dones=np.zeros((1, 3, 1), dtype=bool),
    ))
    logger.episode_metrics_log()
    logger.episode_log([{}, {}, {}], {}, None, FakeCriticBuffer())

    episode_rows = [
        row for row, _ in logger.writter.metric_rows
        if "train/rollout/reward/agent_ls/sum" in row
    ]
    assert len(episode_rows) == 1
    logged = episode_rows[0]
    assert logged["train/rollout/reward/agent_ls/sum"] == -4.0
    assert logged["train/rollout/reward/agent_dc/sum"] == -3.0
    assert logged["train/rollout/reward/agent_bat/sum"] == -2.0

    logger.flush_interval_metrics()
    # The interval namespace carries the same per-agent separation.
    interval_rows = [
        row for row, _ in logger.writter.metric_rows
        if "train/interval/reward/agent_ls/sum" in row
    ]
    assert len(interval_rows) == 1
    assert interval_rows[0]["train/interval/reward/agent_ls/sum"] == -4.0
    assert interval_rows[0]["train/interval/reward/agent_dc/sum"] == -3.0
    assert interval_rows[0]["train/interval/reward/agent_bat/sum"] == -2.0


def _complete_one_episode(logger, rewards, infos, actor_infos):
    """Run one finished episode through the logger and return its scalars by tag."""
    logger.init(episodes=1)
    logger.episode_init(1)
    logger.per_step(_training_data(
        rewards=np.array(rewards, dtype=np.float32),
        infos=infos,
        dones=np.ones((1, len(actor_infos), 1), dtype=bool),
    ))
    logger.episode_log(actor_infos, {}, None, FakeCriticBuffer())
    return {tag: value for tag, value, _ in logger.writter.scalars}


def test_battery_only_run_labels_its_logged_series_with_the_battery():
    logger = _logger_with_fake_writer(
        {"location": "ca", "agents": ["agent_bat"], "reward": {"mode": "battery_tariff_delta"}},
        num_agents=1,
    )
    logged = _complete_one_episode(
        logger, [[[-2.0]]], [[_info(agent_bat_reward=-2.0)]], [{"policy_loss": 0.5}])

    assert logged.get("train/update/actor/bat/policy_loss") == 0.5, sorted(logged)
    assert logged.get("train/episode/reward/agent_bat/return") == -2.0, sorted(logged)
    wrong = [tag for tag in logged if "/ls/" in tag or "/dc/" in tag
             or "agent_ls" in tag or "agent_dc" in tag]
    assert not wrong, wrong


def test_three_agent_logged_series_keep_their_labels_with_or_without_an_agents_setting():
    mode = {"mode": "team_tariff_targeted_safeguards"}
    for env_args in ({"location": "ca", "reward": mode},
                     {"location": "ca", "agents": ["agent_ls", "agent_dc", "agent_bat"], "reward": mode}):
        logger = _logger_with_fake_writer(env_args)
        logged = _complete_one_episode(
            logger, [[[-4.0], [-3.0], [-2.0]]], [[_info()] * 3],
            [{"policy_loss": 1.0}, {"policy_loss": 2.0}, {"policy_loss": 3.0}])

        assert [logged[f"train/update/actor/{name}/policy_loss"] for name in ("ls", "dc", "bat")] == [1.0, 2.0, 3.0]
        assert [logged[f"train/episode/reward/{name}/return"]
                for name in ("agent_ls", "agent_dc", "agent_bat")] == [-4.0, -3.0, -2.0]
        assert logged["train/episode/reward/mean_across_agents/return"] == -3.0


def test_episode_metrics_are_retained_for_every_episode_not_only_logged_ones():
    """episode_log runs only every log_interval episodes; facility metrics
    must still be captured for the episodes in between."""
    logger = _logger_with_fake_writer()
    logger.init(episodes=3)
    for episode in (1, 2, 3):
        logger.episode_init(episode)
        logger.per_step(_training_data(
            rewards=np.array([[[-4.0], [-3.0], [-2.0]]], dtype=np.float32),
            infos=[[_info(total_price_cost_this_step_c=10.0 * episode)] * 3],
            dones=np.zeros((1, 3, 1), dtype=bool),
        ))
        logger.episode_metrics_log()

    episode_rows = [
        row for row, _ in logger.writter.metric_rows
        if "train/rollout/tariff/cost/total_c" in row
    ]
    assert len(episode_rows) == 3
    assert [r["train/rollout/tariff/cost/total_c"] for r in episode_rows] == [10.0, 20.0, 30.0]


def test_interval_metrics_accumulate_and_reset_on_demand():
    logger = _logger_with_fake_writer()
    logger.init(episodes=3)
    for episode in (1, 2, 3):
        logger.episode_init(episode)
        logger.per_step(_training_data(
            rewards=np.array([[[-4.0], [-3.0], [-2.0]]], dtype=np.float32),
            infos=[[_info(total_price_cost_this_step_c=10.0)] * 3],
            dones=np.zeros((1, 3, 1), dtype=bool),
        ))
        logger.episode_metrics_log()

    logger.flush_interval_metrics()
    interval_rows = [
        row for row, _ in logger.writter.metric_rows
        if "train/interval/tariff/cost/total_c" in row
    ]
    assert [r["train/interval/tariff/cost/total_c"] for r in interval_rows] == [30.0]

    logger.reset_interval_metrics()
    logger.episode_init(4)
    logger.per_step(_training_data(
        rewards=np.array([[[-4.0], [-3.0], [-2.0]]], dtype=np.float32),
        infos=[[_info(total_price_cost_this_step_c=5.0)] * 3],
        dones=np.zeros((1, 3, 1), dtype=bool),
    ))
    logger.episode_metrics_log()
    logger.flush_interval_metrics()
    interval_rows = [
        row for row, _ in logger.writter.metric_rows
        if "train/interval/tariff/cost/total_c" in row
    ]
    assert interval_rows[-1]["train/interval/tariff/cost/total_c"] == 5.0


def test_console_summary_reports_curated_headline_metrics():
    logger = _logger_with_fake_writer()
    logger.init(episodes=1)
    logger.episode_init(1)
    logger.per_step(_training_data(
        rewards=np.array([[[-4.0], [-3.0], [-2.0]]], dtype=np.float32),
        infos=[[_info(
            total_price_cost_this_step_c=250.0,
            billing_running_peak_kw=890.0,
            bat_grid_import_kwh=12.0,
            ls_tasks_in_queue=4.0,
            dc_int_temperature=21.5,
            dc_exterior_ambient_temp=18.0,
            agent_ls_reward=-4.0,
        )] * 3],
        dones=np.zeros((1, 3, 1), dtype=bool),
    ))
    text = logger.console_summary_text()
    assert "Tariff" in text
    assert "890" not in text  # A pooled worker's last billing peak is not an endpoint.
    assert "queue-max" in text
    assert "21.50C" in text
    assert "18.00C" in text


def test_trace_row_retains_billing_and_next_state_clocks():
    row = build_trace_row(
        info=_info(
            billed_day=333,
            billed_hour=23.75,
            next_state_day=334,
            next_state_hour=0.0,
            total_price_cost_this_step_c=7.5,
            shared_tariff_cost_reward=-0.075,
        ),
        actions=np.array([[1], [2], [0]]),
        run_metadata={
            "seed": 1,
            "phase": "eval",
            "physical_episode_id": 2,
            "env_thread": 0,
            "step_in_episode": 95,
        },
        terminal=True,
        truncated=True,
    )
    assert row["billed_day"] == 333
    assert row["billed_hour"] == 23.75
    assert row["next_state_day"] == 334
    assert row["next_state_hour"] == 0.0
    assert row["reward/shared_tariff_cost_reward"] == -0.075
    assert row["action/ls"] == 1
    assert row["action/dc"] == 2
    assert row["action/bat"] == 0
    assert row["terminal"] is True


def test_trace_row_for_a_battery_only_run_carries_only_the_battery_action():
    row = build_trace_row(
        info=_info(),
        actions=[2],
        run_metadata={},
        terminal=False,
        truncated=False,
        agents=["agent_bat"],
    )
    assert row["action/bat"] == 2
    assert [key for key in row if key.startswith("action/")] == ["action/bat"]


def test_trace_row_agents_default_to_the_three_shipped_agents():
    arguments = dict(
        info=_info(),
        actions=np.array([[1], [2], [0]]),
        run_metadata={"step": 4},
        terminal=False,
        truncated=False,
    )
    default = build_trace_row(**arguments)
    explicit = build_trace_row(**arguments, agents=("agent_ls", "agent_dc", "agent_bat"))
    assert list(default.items()) == list(explicit.items())
    assert [key for key in default if key.startswith("action/")] == [
        "action/ls", "action/dc", "action/bat",
    ]
    assert (default["action/ls"], default["action/dc"], default["action/bat"]) == (1, 2, 0)


def test_trace_row_rejects_actions_that_do_not_match_the_agents():
    for agents, actions in (
        (["agent_bat"], [1, 1, 2]),
        (["agent_ls", "agent_dc", "agent_bat"], [2]),
    ):
        try:
            build_trace_row(
                info=_info(), actions=actions, run_metadata={},
                terminal=False, truncated=False, agents=agents,
            )
        except ValueError as exc:
            assert all(name in str(exc) for name in agents), str(exc)
        else:
            raise AssertionError(f"{len(actions)} actions for {agents} must fail")


def test_trace_csv_retains_optional_columns_and_float_precision():
    rows = [
        {"env_thread": 0, "physical_episode_id": 1, "tariff/cost": 1.123456789},
        {"env_thread": 1, "physical_episode_id": 2, "optional": "value"},
    ]
    with tempfile.TemporaryDirectory() as directory:
        path = write_trace_csv(rows, Path(directory) / "trace.csv")
        with path.open(newline="", encoding="utf-8") as handle:
            result = list(csv.DictReader(handle))
    assert result[0]["tariff/cost"] == "1.123456789"
    assert result[1]["optional"] == "value"
    assert result[0]["env_thread"] == "0"
    assert result[1]["physical_episode_id"] == "2"


def test_evaluation_logs_completed_episode_and_aggregate_metrics():
    logger = _logger_with_fake_writer()
    logger.episode = 1
    logger.eval_init()
    logger.eval_per_step((
        None, None, np.array([[[-4.0], [-3.0], [-2.0]]]), None,
        [[_info(total_price_cost_this_step_c=10.0)] * 3], None,
    ))
    logger.one_episode_rewards[0].append(np.array([[-4.0], [-3.0], [-2.0]]))
    logger.eval_thread_done(0)
    logger.eval_log(1)
    episode_rows = [
        row for row, _ in logger.writter.metric_rows
        if "eval/episode/tariff/cost/total_c" in row
    ]
    aggregate_rows = [
        row for row, _ in logger.writter.metric_rows
        if "eval/aggregate/tariff/cost/total_c/mean" in row
    ]
    assert len(episode_rows) == 1
    assert episode_rows[0]["eval/episode/tariff/cost/total_c"] == 10.0
    assert len(aggregate_rows) == 1
    assert aggregate_rows[0]["eval/aggregate/tariff/cost/total_c/mean"] == 10.0


def test_aggregate_snapshots_reports_mean_standard_deviation_minimum_and_maximum():
    aggregates = aggregate_metric_snapshots(
        [
            {"eval/episode/tariff/cost/total_c": 10.0},
            {"eval/episode/tariff/cost/total_c": 30.0},
        ],
        "eval/aggregate",
    )
    prefix = "eval/aggregate/tariff/cost/total_c"
    assert aggregates[f"{prefix}/mean"] == 20.0
    assert aggregates[f"{prefix}/std"] == 10.0
    assert aggregates[f"{prefix}/min"] == 10.0
    assert aggregates[f"{prefix}/max"] == 30.0



def test_cooling_capacity_invalid_steps_are_counted_in_episode_summary():
    acc = FacilityMetricAccumulator("episode")
    acc.add({"dc_cooling_capacity_exceeded": 0.0, "dc_unmet_cooling_kW": 0.0})
    acc.add({"dc_cooling_capacity_exceeded": 1.0, "dc_unmet_cooling_kW": 12.5})
    result = acc.snapshot()
    assert result["episode/thermal/cooling_capacity_exceeded_steps"] == 1.0
    assert result["episode/thermal/unmet_cooling_kw/max"] == 12.5


def test_units_pairs_and_bounded_memory():
    acc = FacilityMetricAccumulator("test")
    acc.add({"bat_CO2_footprint": 1500, "bat_grid_import_kwh": 2,
             "ls_tasks_dropped": 3, "ls_overdue_penalty": 4,
             "dc_int_temperature": 30, "dc_thermal_limit_c": float("nan")})
    acc.add({"bat_grid_import_kwh": 10, "dc_thermal_limit_c": 20,
             "dc_ITE_total_power_kW": 5})
    result = acc.snapshot()
    assert result["test/carbon/emissions_kg"] == 1.5
    assert result["test/carbon/emissions_g_per_grid_import_kwh"] == 750
    assert result["test/workload/queue_overflow_forced_tasks"] == 3
    assert result["test/sla/overdue_task_steps"] == 4
    assert "test/energy/grid_minus_gross_load_kwh" not in result
    assert "test/thermal/outlet_minus_crac_upper_bound_c/max" not in result
    assert "test/efficiency/pue" not in result
    size = len(acc._stats)
    for _ in range(10000): acc.add({"bat_grid_import_kwh": 1})
    assert len(acc._stats) == size



def test_missing_actions_rewards_and_pooled_endpoints_are_not_invented():
    acc = FacilityMetricAccumulator("train/rollout")
    acc.add({"bat_SOC": 0.2, "ls_tasks_in_queue": 2, "agent_ls_reward": 1})
    acc.add({"bat_SOC": 0.9, "ls_tasks_in_queue": 3, "agent_dc_reward": 2, "agent_bat_reward": 3})
    result = acc.snapshot()
    assert "train/rollout/battery/action/idle_steps" not in result
    assert "train/rollout/reward/mean_across_agents/sum" not in result
    assert "train/rollout/battery/soc/last_post_step" not in result
    assert "train/rollout/sla/queue_depth/last_sample" not in result


def test_interval_flush_once_and_final_partial_flush():
    logger = _logger_with_fake_writer()
    logger.init(episodes=3)
    for episode in (1, 2, 3):
        logger.episode_init(episode)
        logger.per_step(_training_data(
            rewards=np.zeros((1, 3, 1)), infos=[[_info(total_price_cost_this_step_c=episode)] * 3],
            dones=np.zeros((1, 3, 1), dtype=bool)))
        if episode == 2:
            logger.flush_interval_metrics()
            logger.flush_interval_metrics()
    logger.flush_interval_metrics()
    rows = [row["train/interval/tariff/cost/total_c"] for row, _ in logger.writter.metric_rows
            if "train/interval/tariff/cost/total_c" in row]
    assert rows == [3, 3]


def test_trace_row_retains_terminal_backlog_and_requested_dispatch():
    info = {
        "ls_terminal_backlog_tasks": 7.0,
        "ls_terminal_backlog_penalty_component": 3.5,
        "bat_requested_action": "discharge",
        "bat_requested_power_mw": 0.4,
        "bat_delivered_bus_power_mw": -0.1,
    }
    row = build_trace_row(info=info, actions=[1, 1, 1], run_metadata={},
                          terminal=False, truncated=True)
    assert row["reward/ls_terminal_backlog_penalty_component"] == 3.5
    assert row["sla/ls_terminal_backlog_tasks"] == 7.0
    assert row["battery/bat_requested_action"] == "discharge"
    assert row["battery/bat_requested_power_mw"] == 0.4
    assert row["battery/bat_delivered_bus_power_mw"] == -0.1


_PEAK_LIMIT_KEYS = (
    "ls_peak_limit_requested_action", "ls_peak_limit_delivered_action",
    "ls_peak_limit_deferred", "ls_peak_limit_drained", "ls_peak_limit_swapped",
    "ls_peak_limit_guard_served", "ls_peak_limit_guard_forced", "ls_peak_limit_blocked",
)


def test_trace_row_retains_every_peak_limit_workload_decision():
    info = {key: float(index) for index, key in enumerate(_PEAK_LIMIT_KEYS, start=1)}
    row = build_trace_row(info=info, actions=[1, 1, 1], run_metadata={},
                          terminal=False, truncated=False)
    for index, key in enumerate(_PEAK_LIMIT_KEYS, start=1):
        assert row[f"workload/{key}"] == float(index), key


def test_trace_row_has_no_peak_limit_columns_for_a_legacy_workload():
    row = build_trace_row(info={"ls_action": 1, "ls_tasks_in_queue": 2}, actions=[1, 1, 1],
                          run_metadata={}, terminal=False, truncated=False)
    assert not [key for key in row if "peak_limit" in key]


def test_metric_snapshot_is_unchanged_by_peak_limit_info_keys():
    # The accumulator ignores the peak-limit decision keys, so legacy snapshots and the
    # missing-key diagnostic stay exactly as they were.
    plain, with_keys = FacilityMetricAccumulator("episode"), FacilityMetricAccumulator("episode")
    info = {"bat_SOC": 0.5, "ls_tasks_in_queue": 2, "total_price_cost_this_step_c": 3.0}
    plain.add(dict(info))
    with_keys.add({**info, **{key: 1.0 for key in _PEAK_LIMIT_KEYS}})
    assert plain.snapshot() == with_keys.snapshot()


if __name__ == "__main__":
    sys.exit(1 if run_module_tests(globals()) else 0)
