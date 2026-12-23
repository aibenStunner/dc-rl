"""``JobLoadEnv``, the workload agent's job actions (job-level workload plan, Task 8).

A real manager on a synthetic dataset: one pool of 100 GPUs at 1,000 W each, idle 0 W, with a 50-GPU non-deferrable
job submitted every hour for an hour, so 50 GPUs run throughout. The peak context reads IT watts as kW
(``power_kw = w / 1000``). Episodes start at day 10, 00:00 (an hour boundary) with no warm-up.
"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests._harness import run_module_tests
from tests._job_fixtures import dataset, model, periodic_rows, row
from envs.carbon_ls import CarbonLoadEnv
from envs.job_engine import Decision, EngineState, Job
from utils.jobs.config import JobsConfig
import utils.managers.job_manager as job_manager
from utils.managers.job_manager import JobWorkloadManager
from envs.job_ls import JobLoadEnv

DAY, HOUR, INTERVAL = 86_400, 3_600, 900
S0 = 10 * DAY
END = S0 + 31 * DAY
JOB_KEYS = ('started', 'held', 'released', 'completed', 'overdue', 'capacity_waiting_units',
            'longest_capacity_wait_s', 'it_energy_kwh', 'it_avg_kw', 'it_max_kw', 'busy_units', 'wraps')


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _manager(rows=(), *, day=10, hour=0.0):
    base = periodic_rows(6, every_s=HOUR, units=50.0, runtime_s=HOUR)
    with tempfile.TemporaryDirectory() as tmp:
        names = dataset(tmp, base + list(rows), trace_units={'gpu': 100.0})
        saved, job_manager.JOB_DATA_DIR = job_manager.JOB_DATA_DIR, Path(tmp)
        try:
            manager = JobWorkloadManager(JobsConfig(dataset=names[0], portion_file=names[1], pools={'gpu': 100.0},
                                                    power_table='unused.yaml', warmup_days=0),
                                         model(units=100.0), source='job_trace')
        finally:
            job_manager.JOB_DATA_DIR = saved
    manager.reset(day, hour)
    return manager


def _env(rows=(), *, mode='peak_limit', day=10, hour=0.0, end=END):
    manager = _manager(rows, day=day, hour=hour)
    env = JobLoadEnv(manager, mode=mode)
    env.set_episode_bounds(manager.interval[0], end)
    env.update_current_date(day, hour)
    env.update_workload(manager.get_current_workload())
    env.reset()
    return env


def _ctx(theta, pv=0.0, blocked=False):
    return {'power_kw': lambda w: w / 1000, 'pv_kw': pv, 'theta_kw': theta, 'defer_blocked': blocked}


def _next(env):
    """Move the manager and the env's clock to the next interval, as SustainDC does after a step."""
    env.manager.step()
    day, second = divmod(env.manager.interval[0], DAY)
    env.update_current_date(day, second / HOUR)
    env.update_workload(env.manager.get_current_workload())


def _held(env):
    return {job.job_id.split('@')[0] for job in env.manager.state.held}


def _deferrable(job_id, cls, *, submit=S0, units=10.0, runtime=HOUR, delay=6 * HOUR):
    return row(job_id=job_id, submit_s=submit, units=units, runtime_s=runtime, priority_class=cls, deferrable=True,
               max_delay_s=delay)


def _four():
    return [_deferrable('c4a', 4), _deferrable('c4b', 4), _deferrable('c3', 3), _deferrable('c2', 2)]


def _job(job_id, *, submit, units, cls=0, deferrable=False, latest=None, runtime=HOUR):
    return Job(job_id=job_id, submit_s=submit, runtime_s=runtime, pool='gpu', units_milli=round(units * 1000),
               priority_class=cls, deferrable=deferrable, latest_start_s=submit if latest is None else latest,
               power_w=units * 1000.0)


def _inject(env, *, held=(), waiting=(), full=True):
    """Replace the manager's state at the interval start: two 50-GPU jobs running past the interval when ``full``."""
    start = env.manager.interval[0]
    running = ()
    if full:
        running = tuple((start + 2 * HOUR, _job(name, submit=start - HOUR, units=50.0, runtime=3 * HOUR))
                        for name in ('r1@0', 'r2@0'))
    busy = sum(job.units_milli for _, job in running)
    env.manager.state = EngineState(now_s=start, busy_milli=(('gpu', busy),), running=running, held=tuple(held),
                                    waiting=tuple(waiting))


# --- spaces and keys ----------------------------------------------------------------------------------------------

def test_spaces_equal_carbon_load_env():
    env = _env()
    assert (env.observation_space, env.action_space) == (CarbonLoadEnv().observation_space,
                                                         CarbonLoadEnv().action_space)


def _carbon_keys():
    carbon = CarbonLoadEnv()
    carbon.update_workload(0.5)
    carbon.update_current_date(0, 0.0)
    reset_keys = set(carbon.reset()[1])
    legacy_keys = set(carbon.step(1)[4])
    peak = {'power_kw': lambda u: 100.0 * u, 'pv_kw': 0.0, 'theta_kw': 1e9, 'defer_blocked': False}
    peak_keys = set(carbon.step(1, 0, peak_context=peak)[4])
    return reset_keys, legacy_keys, peak_keys


def test_info_has_every_key_of_carbon_load_env_in_each_mode():
    reset_keys, legacy_keys, peak_keys = _carbon_keys()
    assert any(key.startswith('ls_peak_limit_') for key in peak_keys - legacy_keys)
    job_keys = {f'ls_job_{key}' for key in JOB_KEYS}
    for mode, context, carbon_keys in (('legacy', None, legacy_keys), ('peak_limit', _ctx(1e9), peak_keys)):
        env = _env(_four(), mode=mode)
        assert reset_keys | job_keys <= set(env.reset()[1]), mode
        info = env.step(1, peak_context=context)[4]
        assert carbon_keys | job_keys <= set(info), (mode, sorted((carbon_keys | job_keys) - set(info)))
        assert mode == 'peak_limit' or not any(key.startswith('ls_peak_limit_') for key in info)


def test_mode_and_context_must_agree():
    _expect(ValueError, 'mode', JobLoadEnv, _manager(), mode='capped')
    _expect(ValueError, 'peak_context', _env(mode='legacy').step, 1, peak_context=_ctx(1e9))
    _expect(ValueError, 'peak_context', _env(mode='peak_limit').step, 1)
    unbounded = JobLoadEnv(_manager(), mode='legacy')
    _expect(ValueError, 'set_episode_bounds', unbounded.step, 1)
    _expect(ValueError, 'action', _env(mode='legacy').step, 3)


# --- the capped actuator ------------------------------------------------------------------------------------------

def test_capped_hold_holds_the_fewest_candidates_that_meet_the_cap():
    env = _env(_four())
    assert env.planned_noop_kw(_ctx(75.0)) == 90.0
    env.step(0, peak_context=_ctx(theta=75.0))
    assert _held(env) == {'c4a', 'c4b'}
    env = _env(_four())
    env.step(0, peak_context=_ctx(theta=65.0, pv=10.0))                 # the cap is on import: facility - PV
    assert _held(env) == {'c4a', 'c4b'}


def test_capped_hold_that_cannot_meet_the_cap_holds_every_holdable_candidate():
    env = _env(_four())
    env.step(0, peak_context=_ctx(theta=40.0))
    assert _held(env) == {'c4a', 'c4b', 'c3', 'c2'}


def _three_held():
    env = _env([_deferrable('d0', 0), _deferrable('d1', 1), _deferrable('d2', 2)])
    env.step(0, peak_context=_ctx(theta=0.0))
    assert _held(env) == {'d0', 'd1', 'd2'}
    _next(env)
    return env


def test_capped_drain_releases_the_longest_prefix_that_meets_the_cap():
    env = _three_held()
    info = env.step(2, peak_context=_ctx(theta=75.0))[4]
    assert _held(env) == {'d2'} and info['ls_job_released'] == 2 and info['ls_peak_limit_drained'] == 20.0


def test_capped_drain_releases_nothing_when_the_cap_is_already_broken():
    env = _three_held()
    info = env.step(2, peak_context=_ctx(theta=45.0))[4]
    assert _held(env) == {'d0', 'd1', 'd2'} and info['ls_job_released'] == 0


def _forty():
    return [_deferrable(f'j{i:02d}', 2, units=1.0) for i in range(40)]      # 50 kW base + 40 kW: IT = 90 - k kW


def _counting(env):
    calls = []
    original = env._within_cap

    def counted(decision, ctx, end):
        calls.append(decision)
        return original(decision, ctx, end)

    env._within_cap = counted
    return calls


def _linear(env, action, ctx):
    """The capped search as a linear scan, the reference the bisection must agree with when power rises with IT."""
    end = env._episode_end()
    if action == 0:
        order = [job.job_id for job in env.manager.candidates(end)]
        return next((Decision(hold=frozenset(order[:k])) for k in range(len(order) + 1)
                     if env._within_cap(Decision(hold=frozenset(order[:k])), ctx, end)), Decision(hold=frozenset(order)))
    order = [job.job_id for job in env.manager.state.held]
    return next((Decision(release=tuple(order[:k])) for k in range(len(order), -1, -1)
                 if env._within_cap(Decision(release=tuple(order[:k])), ctx, end)), Decision())


def test_capped_searches_bisect_to_the_linear_answer_in_logarithmic_dry_runs():
    env = _env(_forty())
    expected = _linear(env, 0, _ctx(theta=75.0))
    calls = _counting(env)
    decision = env.decision_for(0, _ctx(theta=75.0))
    assert decision == expected and len(decision.hold) == 15
    assert len(calls) <= 2 + math.ceil(math.log2(40)), len(calls)
    env.step(0, peak_context=_ctx(theta=0.0))                               # hold all 40
    _next(env)
    del env._within_cap
    expected = _linear(env, 2, _ctx(theta=75.0))
    calls = _counting(env)
    decision = env.decision_for(2, _ctx(theta=75.0))
    assert decision == expected and len(decision.release) == 25
    assert len(calls) <= 2 + math.ceil(math.log2(40)), len(calls)


def test_a_capped_search_returns_a_boundary_when_power_does_not_rise_with_it():
    # Counts 15-19 and 30-40 meet the cap; 20-29 do not. The linear scan would hold 15. The bisection holds 30: it
    # meets the cap and 29 does not. With hold-all over the cap it holds every candidate, as when none suffices.
    def bumpy(theta):
        return {**_ctx(theta), 'power_kw': lambda w: 1000.0 if 60.0 < round(w / 1000, 6) < 71.0 else w / 1000}

    env = _env(_forty())
    decision = env.decision_for(0, bumpy(75.0))
    assert len(decision.hold) == 30
    end = env._episode_end()
    order = [job.job_id for job in env.manager.candidates(end)]
    assert decision.hold == frozenset(order[:30])
    assert not env._within_cap(Decision(hold=frozenset(order[:29])), bumpy(75.0), end)
    env = _env(_forty())
    over_at_all = {**_ctx(75.0), 'power_kw': lambda w: 1000.0 if round(w / 1000, 6) < 71.0 else w / 1000}
    calls = _counting(env)
    assert env.decision_for(0, over_at_all).hold == frozenset(order)
    assert len(calls) == 2                                                  # none and all; the linear scan held 15


def test_a_capped_search_with_no_candidates_makes_no_change_and_no_dry_run():
    env = _env()
    calls = _counting(env)
    assert env.decision_for(0, _ctx(theta=0.0)) == Decision()
    assert env.decision_for(2, _ctx(theta=0.0)) == Decision()
    assert calls == []


def test_hold_order_is_lowest_priority_then_newest_and_release_order_the_reverse():
    rows = [_deferrable('a4', 4), _deferrable('b4', 4, submit=S0 + 300), _deferrable('c3', 3)]
    env = _env(rows)
    assert [job.job_id for job in env.manager.candidates(END)] == ['b4@0', 'a4@0', 'c3@0']
    info = env.step(0, peak_context=_ctx(theta=70.0))[4]               # holding b4 alone gives exactly 70 kW
    assert _held(env) == {'b4'}
    assert info['ls_oldest_task_age'] == 0.0 and info['ls_average_task_age'] == 0.0   # held inside the interval
    env = _env(rows)
    env.step(0, peak_context=_ctx(theta=0.0))
    _next(env)
    env.step(2, peak_context=_ctx(theta=60.0))                         # one release: the highest priority
    assert _held(env) == {'a4', 'b4'}
    _next(env)
    env.step(2, peak_context=_ctx(theta=70.0))                         # one more: the oldest of class 4
    assert _held(env) == {'b4'}


def test_legacy_defer_holds_every_holdable_candidate_and_legacy_drain_releases_all():
    rows = _four()[:3] + [_deferrable('long', 2, runtime=40 * DAY)]
    env = _env(rows, mode='legacy')
    env.step(0)
    assert _held(env) == {'c4a', 'c4b', 'c3'}
    assert 'long@0' in {job.job_id for _, job in env.manager.state.running}
    _next(env)
    info = env.step(2)[4]
    assert _held(env) == set() and info['ls_job_released'] == 3 and info['ls_action'] == 2


def test_a_job_that_could_not_finish_by_the_episode_end_is_never_held():
    rows = [_deferrable('late', 4, runtime=HOUR)]
    end = S0 + 6 * HOUR + HOUR - 1                                        # latest start 6 h + 1 h runtime > end
    for mode, context in (('legacy', None), ('peak_limit', _ctx(0.0))):
        env = _env(rows, mode=mode, end=end)
        assert env.manager.candidates(end) == () and env.holds_blocked()
        env.step(0, peak_context=context)
        assert _held(env) == set(), mode
    assert not _env(rows, end=end + 1).holds_blocked()


def test_no_held_job_energy_crosses_the_episode_end():
    rows = [_deferrable(f'q{i}', i % 5, submit=S0 + i * INTERVAL, units=5.0, delay=3 * HOUR) for i in range(24)]
    end = S0 + 6 * HOUR
    env = _env(rows, mode='legacy', end=end)
    ever_held = set()
    for _ in range(24):
        env.step(0)
        ever_held |= {job.job_id for job in env.manager.state.held}
        for job_end, job in env.manager.state.running:
            assert job.job_id not in ever_held or job_end <= end, (job.job_id, job_end, end)
        _next(env)
    assert ever_held and all(int(job_id[1:].split('@')[0]) <= 8 for job_id in ever_held)
    assert env.manager.state.held == ()


# --- slots and info -----------------------------------------------------------------------------------------------

def test_capacity_waiting_jobs_never_enter_the_slots_the_overdue_count_or_the_backlog():
    env = _env(mode='legacy', hour=0.25)
    start = env.manager.interval[0]
    _inject(env, waiting=[_job('W@0', submit=start - 2 * DAY, units=5.0)])
    info = env.step(1)[4]
    assert (info['ls_tasks_in_queue'], info['ls_overdue_penalty'], info['ls_job_capacity_waiting_units']) == \
        (0.0, 0.0, 5.0)
    assert info['ls_norm_tasks_in_queue'] == 0.0 and list(info['ls_task_age_histogram']) == [0.0] * 5
    assert info['ls_job_longest_capacity_wait_s'] == 2 * DAY + INTERVAL


def test_slots_report_held_shares_by_class_and_age_ratios():
    env = _env(mode='legacy', hour=0.25)
    start = env.manager.interval[0]
    j10 = _job('J10@0', submit=start - 6 * HOUR, units=10.0, cls=2, deferrable=True, latest=start + 18 * HOUR)
    j5 = _job('J5@0', submit=start - 30 * HOUR, units=5.0, cls=4, deferrable=True, latest=start - 6 * HOUR)
    _inject(env, held=[j10, j5])
    state, _, _, _, info = env.step(1)
    hist, queue = list(info['ls_task_age_histogram']), info['ls_norm_tasks_in_queue']
    oldest, average = info['ls_oldest_task_age'], info['ls_average_task_age']
    assert _held(env) == {'J10', 'J5'}
    assert hist == [0.0, 0.0, 0.10, 0.0, 0.05] and queue == 0.15 and oldest == 1.25
    assert abs(average - 8.75 / 15) < 1e-12 and info['ls_overdue_penalty'] == 5.0
    assert info['ls_tasks_in_queue'] == 15.0 and info['ls_queue_max_len'] == 100 and info['ls_job_overdue'] == 1
    assert state.dtype == np.float32 and len(state) == 9
    assert list(state[1:]) == list(np.float32([queue, oldest, average, *hist]))


def test_slots_clip_at_two():
    env = _env(mode='legacy', hour=0.25)
    start = env.manager.interval[0]
    held = [_job(f'B{i}@0', submit=start - 60 * HOUR, units=80.0, cls=1, deferrable=True, latest=start - 36 * HOUR)
            for i in range(3)]                                           # 240 of 100 GPUs held, waited 60 h of 24 h
    _inject(env, held=held)
    info = env.step(1)[4]
    assert (info['ls_norm_tasks_in_queue'], info['ls_oldest_task_age']) == (2.0, 2.0)
    assert abs(info['ls_average_task_age'] - 2.0) < 1e-12
    assert list(info['ls_task_age_histogram']) == [0.0, 2.0, 0.0, 0.0, 0.0] and info['ls_tasks_in_queue'] == 240.0


def test_a_swap_and_the_guard_are_logged_apart_from_the_agents_holds():
    rows = [_deferrable('sw', 3, submit=S0 + INTERVAL + 60)]
    env = _env(rows, hour=0.25)
    start = env.manager.interval[0]
    j5 = _job('J5@0', submit=start - 30 * HOUR, units=5.0, cls=4, deferrable=True, latest=start - 6 * HOUR)
    _inject(env, held=[j5])                                              # J5 is due but the pool is full: a claim
    info = env.step(1, peak_context=_ctx(1e9))[4]
    assert _held(env) == {'J5', 'sw'} and info['ls_job_held'] == 1
    assert (info['ls_peak_limit_swapped'], info['ls_peak_limit_deferred'], info['ls_peak_limit_guard_served'],
            info['ls_peak_limit_guard_forced'], info['ls_peak_limit_delivered_action']) == (10.0, 0.0, 0.0, 0, 1)
    env = _env(hour=0.25)
    _inject(env, held=[j5], full=False)
    info = env.step(1, peak_context=_ctx(1e9))[4]
    assert (info['ls_peak_limit_guard_served'], info['ls_peak_limit_guard_forced']) == (5.0, 1)


def test_overdue_counts_the_held_jobs_past_their_latest_start_at_decision_time():
    env = _env(mode='legacy', hour=0.25)
    start = env.manager.interval[0]
    j7 = _job('J7@0', submit=start - HOUR, units=7.0, cls=3, deferrable=True, latest=start + 300)
    _inject(env, held=[j7])
    info = env.step(1)[4]
    assert _held(env) == {'J7'} and info['ls_overdue_penalty'] == 0.0     # due only inside the interval
    env = _env(mode='legacy', hour=0.25)
    j5 = _job('J5@0', submit=start - 30 * HOUR, units=5.0, cls=4, deferrable=True, latest=start - 6 * HOUR)
    _inject(env, held=[j5], full=False)
    info = env.step(1)[4]
    assert _held(env) == set() and info['ls_overdue_penalty'] == 5.0     # the guard starts it, but it was overdue
    assert info['ls_enforced'] is True and info['ls_tasks_processed'] == 5.0


def test_requested_and_delivered_actions_are_both_logged():
    env = _env(_four())
    info = env.step(0, peak_context=_ctx(theta=1000.0))[4]               # the cap is met holding nothing
    assert (info['ls_peak_limit_requested_action'], info['ls_peak_limit_delivered_action']) == (0, 1)
    _next(env)
    info = env.step(2, peak_context=_ctx(theta=1000.0))[4]               # nothing held, nothing to drain
    assert (info['ls_peak_limit_requested_action'], info['ls_peak_limit_delivered_action']) == (2, 1)
    env = _env(_four())
    info = env.step(0, peak_context=_ctx(theta=75.0))[4]
    assert (info['ls_peak_limit_requested_action'], info['ls_peak_limit_delivered_action']) == (0, 0)
    assert info['ls_peak_limit_deferred'] == 20.0 and info['ls_action'] == 0
    _next(env)
    info = env.step(2, peak_context=_ctx(theta=1000.0))[4]
    assert (info['ls_peak_limit_requested_action'], info['ls_peak_limit_delivered_action']) == (2, 2)


def test_the_actuator_does_not_mutate_the_peak_context():
    env = _env(_four())
    context = _ctx(theta=75.0, pv=3.0)
    before = dict(context)
    env.peak_cap_action(context)
    env.planned_noop_kw(context)
    env.step(0, peak_context=context)
    assert context == before and context.keys() == before.keys()


# --- the rule -----------------------------------------------------------------------------------------------------

def test_rule_defers_over_the_cap_drains_within_it_and_runs_when_nothing_is_held():
    env = _env(_four())
    assert env.peak_cap_action(_ctx(75.0)) == 0
    assert env.peak_cap_action(_ctx(90.0)) == 1                         # 90 kW meets a 90 kW cap; nothing held
    env.step(0, peak_context=_ctx(75.0))
    _next(env)
    assert env.planned_noop_kw(_ctx(75.0)) == 70.0
    assert env.peak_cap_action(_ctx(75.0)) == 2
    assert env.peak_cap_action(_ctx(65.0, pv=10.0)) == 2 and env.peak_cap_action(_ctx(65.0)) == 0


def test_rule_cannot_defer_when_holds_are_blocked():
    rows = _four()
    end = S0 + 6 * HOUR + HOUR - 1
    env = _env(rows, end=end)
    assert env.holds_blocked() and env.planned_noop_kw(_ctx(75.0)) == 90.0
    context = _ctx(75.0, blocked=env.holds_blocked())
    assert env.peak_cap_action(context) == 1
    assert env.decision_for(0, context) == Decision()
    env = _env(rows)
    assert not env.holds_blocked()
    assert env.decision_for(0, _ctx(75.0, blocked=True)) == Decision()   # the actuator honours the context too
    info = env.step(0, peak_context=_ctx(75.0, blocked=True))[4]
    assert _held(env) == set() and info['ls_peak_limit_blocked'] == 1


def test_rule_is_a_pure_function_of_the_state():
    env = _env(_four())
    manager = env.manager
    before = (manager.state, manager.interval, manager.wraps, manager.get_current_workload())

    def calls():
        return [env.peak_cap_action(_ctx(75.0)), env.planned_noop_kw(_ctx(75.0)), env.holds_blocked(),
                env.decision_for(0, _ctx(75.0)), env.decision_for(1, _ctx(75.0)), env.decision_for(2, _ctx(75.0))]

    first, second = calls(), calls()
    assert first == second
    assert (manager.state, manager.interval, manager.wraps, manager.get_current_workload()) == before
    assert first[3] == Decision(hold=frozenset({'c4a@0', 'c4b@0'})) and first[4] == Decision()


def test_a_step_keeps_the_delivered_it_watts_exactly():
    """SustainDC meters these watts, so they are the engine's own figure, not the info's kW times 1,000."""
    env = _env(mode='legacy')
    assert env.delivered_it_w is None
    for action in (1, 0, 2):
        expected = env.manager.plan(env.decision_for(action, None), episode_end_s=END)[0].avg_w
        _, _, _, _, info = env.step(action)
        assert env.delivered_it_w == expected and info['ls_job_it_avg_kw'] == expected / 1e3, action
        _next(env)
    env.reset()
    assert env.delivered_it_w is None


def test_an_empty_queue_reads_zero_in_every_slot_and_info_key():   # Review Focus 1
    env = _env(mode='legacy', hour=0.25)
    for state, info in (env.reset(), env.step(1)[::4]):
        assert list(state[1:]) == [0.0] * 8, state
        assert (info['ls_tasks_in_queue'], info['ls_norm_tasks_in_queue'], info['ls_oldest_task_age'],
                info['ls_average_task_age'], info['ls_overdue_penalty']) == (0.0, 0.0, 0.0, 0.0, 0.0)
        assert list(info['ls_task_age_histogram']) == [0.0] * 5
        assert not np.isnan(state).any()
        for key, value in info.items():
            values = value.values() if isinstance(value, dict) else np.ravel(value)
            assert not any(isinstance(v, float) and math.isnan(v) for v in values), key


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
