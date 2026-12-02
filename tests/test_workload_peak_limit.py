"""Queue-ledger regressions for the workload ``peak_limit`` actuator.

The actuator is a separate path inside ``CarbonLoadEnv.step`` that runs only
when the caller passes a ``peak_context``. Without one the legacy path must be
byte-identical. Facility power is a callable so these tests pin the queue
arithmetic without the cooling model: ``_power`` charges 200 kW per percent of
utilization, which makes every threshold an exact integer.
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from envs.carbon_ls import CarbonLoadEnv
from tests._harness import run_module_tests


def _power(util):
    return 200.0 * round(util * 100)


def _ctx(theta_kw=1e9, pv_kw=0.0, blocked=False, power=_power):
    return {'power_kw': power, 'pv_kw': pv_kw, 'theta_kw': theta_kw,
            'defer_blocked': blocked}


def _env(queue_max_len=100):
    return CarbonLoadEnv(flexible_workload_ratio=0.6, queue_max_len=queue_max_len)


def _fill(env, count, day, hour):
    env.tasks_queue.extend([{'day': day, 'hour': hour, 'utilization': 1}] * count)


def _step(env, action, ctx, day=2, hour=0.0, workload=0.5):
    env.update_current_date(day, hour)
    env.update_workload(workload)
    return env.step(action, 0, peak_context=ctx)[4]


def test_no_context_is_the_legacy_step_bit_for_bit():
    plain, passed = _env(35), _env(35)
    for step in range(144):
        for env in (plain, passed):
            env.update_current_date(1 + step // 96, (step % 96) / 4)
            env.update_workload((0.0, 0.23, 0.5, 0.83, 1.0)[step % 5])
        action = (0, 1, 2, 0, 2, 1, 2)[step % 7]
        a = plain.step(action)
        b = passed.step(action, 0, peak_context=None)
        assert np.array_equal(a[0], b[0]), step
        assert a[4].keys() == b[4].keys()
        for key in a[4]:
            assert np.array_equal(a[4][key], b[4][key]), (step, key)
        assert list(plain.tasks_queue) == list(passed.tasks_queue)


def test_action_one_every_step_matches_legacy_when_nothing_is_ever_queued():
    legacy, new = _env(), _env()
    for step in range(96):
        for env in (legacy, new):
            env.update_current_date(1, step / 4)
            env.update_workload((0.0, 0.23, 0.5, 0.83, 1.0)[step % 5])
        a = legacy.step(1)
        b = new.step(1, 0, peak_context=_ctx())
        assert a[4]['ls_shifted_workload'] == b[4]['ls_shifted_workload'], step
        assert np.array_equal(a[0], b[0]), step
        assert b[4]['ls_tasks_in_queue'] == 0


def test_capped_defer_defers_the_smallest_count_that_meets_the_cap():
    env = _env()
    # 20 non-shiftable + 30 shiftable = 50 tasks = 10,000 kW. A 9,000 kW cap
    # needs 45 tasks, so exactly 5 shiftable tasks are deferred.
    info = _step(env, 0, _ctx(theta_kw=9000.0))
    assert info['ls_computed_tasks'] == 45
    assert info['ls_tasks_in_queue'] == 5
    assert info['ls_tasks_dropped'] == 0
    assert info['ls_peak_limit_deferred'] == 5


def test_capped_defer_subtracts_pv_before_comparing_with_the_cap():
    env = _env()
    # 800 kW of PV lifts the 9,000 kW cap to 9,800 kW of facility load.
    info = _step(env, 0, _ctx(theta_kw=9000.0, pv_kw=800.0))
    assert info['ls_computed_tasks'] == 49
    assert info['ls_tasks_in_queue'] == 1


def test_capped_defer_that_cannot_meet_the_cap_defers_everything_it_may():
    env = _env()
    info = _step(env, 0, _ctx(theta_kw=100.0))
    assert info['ls_computed_tasks'] == 20
    assert info['ls_tasks_in_queue'] == 30
    assert info['ls_tasks_dropped'] == 0


def test_capped_defer_never_overflows_a_nearly_full_queue():
    env = _env(queue_max_len=12)
    info = _step(env, 0, _ctx(theta_kw=100.0))
    assert info['ls_tasks_in_queue'] == 12
    assert info['ls_tasks_dropped'] == 0
    assert info['ls_computed_tasks'] == 20 + 18


def test_capped_defer_with_a_full_queue_defers_nothing_and_drops_nothing():
    env = _env(queue_max_len=5)
    _fill(env, 5, 2, 0.0)
    info = _step(env, 0, _ctx(theta_kw=100.0), hour=1.0)
    assert info['ls_tasks_in_queue'] == 5
    assert info['ls_tasks_dropped'] == 0
    assert info['ls_computed_tasks'] == 50


def test_capped_defer_needs_no_deferral_when_the_cap_is_already_met():
    env = _env()
    info = _step(env, 0, _ctx(theta_kw=1e6))
    assert info['ls_computed_tasks'] == 50
    assert info['ls_tasks_in_queue'] == 0


def test_capped_drain_serves_the_largest_count_that_meets_the_cap():
    env = _env()
    _fill(env, 50, 2, 0.0)
    # 50 scheduled tasks already draw 10,000 kW. A 12,000 kW cap allows 10 more.
    info = _step(env, 2, _ctx(theta_kw=12000.0), hour=1.0)
    assert info['ls_computed_tasks'] == 60
    assert info['ls_tasks_in_queue'] == 40
    assert info['ls_tasks_processed'] == 10
    assert info['ls_peak_limit_drained'] == 10


def test_capped_drain_is_limited_by_spare_capacity_and_queue_length():
    env = _env()
    _fill(env, 50, 2, 0.0)
    info = _step(env, 2, _ctx(), hour=1.0)
    assert info['ls_computed_tasks'] == 90
    assert info['ls_tasks_in_queue'] == 10
    env = _env()
    _fill(env, 7, 2, 0.0)
    info = _step(env, 2, _ctx(), hour=1.0)
    assert info['ls_computed_tasks'] == 57
    assert info['ls_tasks_in_queue'] == 0


def test_capped_drain_serves_nothing_when_the_cap_is_already_broken():
    env = _env()
    _fill(env, 50, 2, 0.0)
    info = _step(env, 2, _ctx(theta_kw=1000.0), hour=1.0)
    assert info['ls_computed_tasks'] == 50
    assert info['ls_tasks_in_queue'] == 50
    assert info['ls_tasks_processed'] == 0


def test_drain_serves_the_oldest_tasks_first():
    env = _env()
    _fill(env, 10, 2, 0.0)
    _fill(env, 10, 2, 0.5)
    # 11,000 kW allows 55 tasks, so 5 of the 20 queued tasks are drained.
    _step(env, 2, _ctx(theta_kw=11000.0), hour=1.0)
    hours = [task['hour'] for task in env.tasks_queue]
    assert hours == [0.0] * 5 + [0.5] * 10


def test_guard_serves_a_task_the_moment_it_is_24_hours_old():
    env = _env()
    _fill(env, 6, 1, 0.0)
    info = _step(env, 1, _ctx(theta_kw=1.0), day=2, hour=0.0)
    assert info['ls_tasks_in_queue'] == 0
    assert info['ls_computed_tasks'] == 56
    assert info['ls_overdue_penalty'] == 0
    assert info['ls_peak_limit_guard_served'] == 6


def test_guard_leaves_a_task_one_step_short_of_24_hours_alone():
    env = _env()
    _fill(env, 6, 1, 0.25)
    info = _step(env, 1, _ctx(theta_kw=1.0), day=2, hour=0.0)
    assert info['ls_tasks_in_queue'] == 6
    assert info['ls_computed_tasks'] == 50
    assert info['ls_peak_limit_guard_served'] == 0


def test_guard_runs_before_and_ignores_the_peak_cap():
    env = _env()
    _fill(env, 6, 1, 0.0)
    _fill(env, 8, 2, 0.0)
    info = _step(env, 2, _ctx(theta_kw=1.0), day=2, hour=0.0)
    assert info['ls_computed_tasks'] == 56
    assert info['ls_tasks_in_queue'] == 8
    assert info['ls_peak_limit_drained'] == 0


def test_guard_counts_one_forced_step_only_when_it_serves_something():
    env = _env()
    assert _step(env, 1, _ctx())['ls_peak_limit_guard_forced'] == 0
    _fill(env, 3, 1, 0.0)
    assert _step(env, 1, _ctx())['ls_peak_limit_guard_forced'] == 1


def test_swap_serves_due_tasks_by_deferring_current_shiftable_ones():
    env = _env()
    _fill(env, 50, 1, 0.0)
    # Spare capacity is 40, 50 tasks are due: ten shiftable tasks are deferred
    # one for one and ten more due tasks are served.
    info = _step(env, 1, _ctx(), day=2, hour=0.0)
    assert info['ls_peak_limit_swapped'] == 10
    assert info['ls_peak_limit_guard_served'] == 50
    assert info['ls_computed_tasks'] == 90
    assert info['ls_tasks_in_queue'] == 10
    assert info['ls_oldest_task_age'] == 0.0
    # Aged exactly 24.0 h: due for the guard, not yet overdue.
    assert info['ls_overdue_penalty'] == 0


def test_swap_does_not_change_the_load_it_replaces():
    swapped, plain = _env(), _env()
    _fill(swapped, 50, 1, 0.0)
    _fill(plain, 40, 1, 0.0)
    a = _step(swapped, 1, _ctx(), day=2, hour=0.0)
    b = _step(plain, 1, _ctx(), day=2, hour=0.0)
    assert a['ls_shifted_workload'] == b['ls_shifted_workload']


def test_swap_is_limited_by_the_shiftable_tasks_of_the_interval():
    env = _env()
    _fill(env, 100, 1, 0.0)
    info = _step(env, 1, _ctx(), day=2, hour=0.0)
    assert info['ls_peak_limit_swapped'] == 30
    assert info['ls_peak_limit_guard_served'] == 70
    assert info['ls_tasks_in_queue'] == 30 + 30


def test_swap_removes_before_it_appends_so_a_full_queue_never_overflows():
    env = _env(queue_max_len=5)
    _fill(env, 5, 1, 0.0)
    # 40 + 60 = 100 tasks leave no spare capacity, so the five due tasks can
    # only be served by deferring five current shiftable tasks.
    info = _step(env, 1, _ctx(), day=2, hour=0.0, workload=1.0)
    assert info['ls_peak_limit_swapped'] == 5
    assert info['ls_tasks_in_queue'] == 5
    assert info['ls_tasks_dropped'] == 0


def test_defer_block_stops_deferrals_and_swaps_but_not_drains_or_the_guard():
    env = _env()
    info = _step(env, 0, _ctx(theta_kw=100.0, blocked=True))
    assert info['ls_tasks_in_queue'] == 0
    assert info['ls_computed_tasks'] == 50
    assert info['ls_peak_limit_deferred'] == 0

    env = _env()
    _fill(env, 50, 1, 0.0)
    info = _step(env, 1, _ctx(blocked=True), day=2, hour=0.0)
    assert info['ls_peak_limit_swapped'] == 0
    assert info['ls_peak_limit_guard_served'] == 40
    assert info['ls_tasks_in_queue'] == 10
    assert info['ls_oldest_task_age'] == 1.0

    env = _env()
    _fill(env, 20, 2, 0.0)
    info = _step(env, 2, _ctx(blocked=True), hour=1.0)
    assert info['ls_peak_limit_drained'] == 20
    assert info['ls_tasks_in_queue'] == 0


def test_tasks_the_block_leaves_waiting_become_overdue_and_are_then_served():
    env = _env()
    _fill(env, 50, 1, 0.0)
    _step(env, 1, _ctx(blocked=True), day=2, hour=0.0)
    info = _step(env, 1, _ctx(blocked=True), day=2, hour=0.25)
    assert info['ls_overdue_penalty'] == 10
    assert info['ls_tasks_in_queue'] == 0
    assert info['ls_peak_limit_guard_served'] == 10


def test_requested_and_delivered_actions_are_both_logged():
    env = _env()
    info = _step(env, 0, _ctx(theta_kw=1e6))
    assert info['ls_action'] == 0
    assert info['ls_peak_limit_requested_action'] == 0
    assert info['ls_peak_limit_delivered_action'] == 1
    env = _env()
    info = _step(env, 0, _ctx(theta_kw=9000.0))
    assert info['ls_peak_limit_delivered_action'] == 0
    env = _env()
    _fill(env, 20, 2, 0.0)
    info = _step(env, 2, _ctx(), hour=1.0)
    assert info['ls_peak_limit_delivered_action'] == 2


def test_ledger_conserves_work_across_every_action_and_context():
    env = _env(queue_max_len=40)
    expected_queue = 0
    for step in range(288):
        day, hour = 1 + step // 96, (step % 96) / 4
        workload = (0.0, 0.23, 0.5, 0.83, 1.0)[step % 5]
        action = (0, 1, 2, 0, 2, 1, 2)[step % 7]
        ctx = _ctx(theta_kw=(2000.0, 9000.0, 1e9)[step % 3],
                   blocked=bool(step % 11 == 0))
        info = _step(env, action, ctx, day=day, hour=hour, workload=workload)
        arrivals = int(np.ceil(workload * 0.4 * 100)) + int(np.floor(workload * 0.6 * 100))
        expected_queue += arrivals - info['ls_computed_tasks']
        assert info['ls_tasks_in_queue'] == expected_queue, (step, info)
        assert info['ls_tasks_dropped'] == 0
        assert 0 <= info['ls_tasks_in_queue'] <= 40
        assert 0.0 <= info['ls_shifted_workload'] <= 1.0


def test_the_actuator_does_not_mutate_the_peak_context():
    ctx = _ctx(theta_kw=9000.0)
    before = copy.copy(ctx)
    _step(_env(), 0, ctx)
    assert ctx == before


def _prep(env, day=2, hour=0.0, workload=0.5):
    env.update_current_date(day, hour)
    env.update_workload(workload)
    return env


def test_rule_defers_when_the_planned_load_is_over_the_cap():
    # Workload 0.5 plans 20 + 30 percent, which _power prices at 10,000 kW.
    env = _prep(_env())
    assert env.peak_cap_action(_ctx(theta_kw=9999.0)) == 0
    assert env.peak_cap_action(_ctx(theta_kw=0.0)) == 0


def test_rule_serves_the_queue_when_the_planned_load_is_within_the_cap():
    env = _prep(_env())
    _fill(env, 3, day=2, hour=0.0)
    assert env.peak_cap_action(_ctx(theta_kw=10000.0)) == 2
    assert env.peak_cap_action(_ctx(theta_kw=1e9)) == 2


def test_rule_runs_as_scheduled_when_within_the_cap_and_the_queue_is_empty():
    env = _prep(_env())
    assert env.peak_cap_action(_ctx(theta_kw=10000.0)) == 1
    assert env.peak_cap_action(_ctx(theta_kw=1e9)) == 1


def test_rule_nets_pv_off_the_planned_load():
    env = _prep(_env())
    assert env.peak_cap_action(_ctx(theta_kw=8000.0, pv_kw=1999.0)) == 0
    assert env.peak_cap_action(_ctx(theta_kw=8000.0, pv_kw=2000.0)) == 1


def test_rule_cannot_defer_when_deferral_is_blocked():
    env = _prep(_env())
    assert env.peak_cap_action(_ctx(theta_kw=0.0, blocked=True)) == 1
    _fill(env, 2, day=2, hour=0.0)
    assert env.peak_cap_action(_ctx(theta_kw=0.0, blocked=True)) == 2


def test_rule_judges_the_plan_after_the_deadline_guard():
    # Five tasks are due. The guard serves them within spare capacity, so the
    # planned load is 55 percent (11,000 kW), not the bare 50 percent.
    env = _prep(_env())
    _fill(env, 5, day=1, hour=0.0)
    assert env.peak_cap_action(_ctx(theta_kw=10500.0)) == 0
    assert env.peak_cap_action(_ctx(theta_kw=11000.0)) == 2


def test_rule_is_a_pure_function_of_the_ledger():
    env = _prep(_env(40))
    _fill(env, 4, day=1, hour=0.0)
    _fill(env, 3, day=2, hour=0.0)
    queue = list(env.tasks_queue)
    steps = env.global_total_steps
    ctx = _ctx(theta_kw=10500.0)
    before = copy.copy(ctx)
    first = env.peak_cap_action(ctx)
    assert env.peak_cap_action(ctx) == first
    assert isinstance(first, int) and first in (0, 1, 2)
    assert list(env.tasks_queue) == queue
    assert env.global_total_steps == steps
    assert ctx == before


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
