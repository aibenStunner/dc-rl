"""The job workload manager (job-level workload plan, Task 6): loading, calendar, scaling, warm-up and dry runs.

Every dataset here is synthetic and written to a temporary folder; ``JOB_DATA_DIR`` is patched to it.
"""
import hashlib
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests._harness import run_module_tests
from tests._job_fixtures import dataset, frame, model, periodic_rows, row
from envs.job_engine import Decision, advance, empty_state
from utils.jobs.config import JobsConfig
from utils.jobs.schema import write_portion
import utils.managers.job_manager as job_manager
from utils.managers.job_manager import JobWorkloadManager

DAY, WEEK, INTERVAL = 86_400, 604_800, 900
L6 = 6 * WEEK


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


@contextmanager
def _data_dir(tmp):
    saved = job_manager.JOB_DATA_DIR
    job_manager.JOB_DATA_DIR = Path(tmp)
    try:
        yield
    finally:
        job_manager.JOB_DATA_DIR = saved


def _jobs(names, pools, *, portion=None, warmup_days=7):
    return JobsConfig(dataset=names[0], portion_file=portion or names[1], pools=pools, power_table='unused.yaml',
                      warmup_days=warmup_days)


def _manager(rows=None, *, pools=None, weeks=(6, 7), trace_units=None, kind='trace', source='job_trace',
             portion='train', warmup_days=7, heldout_rows=(), edit=None, power=None, lengths_s=None):
    """A manager on a fresh ``dataset`` of ``rows`` (one 8-unit job at second 0 by default). The held-out portion is
    a week longer than the training one, so a mix-up of the two lengths shows. ``edit`` changes the raw manifest
    before loading. ``power`` defaults to the one-pool fixture model. The files are gone once it returns, so the
    manager reads its portion once."""
    pools = pools or {'gpu': 8.0}
    rows = [row()] if rows is None else rows
    with tempfile.TemporaryDirectory() as tmp:
        names = dataset(tmp, rows, heldout_rows, weeks=weeks, trace_units=trace_units, kind=kind, lengths_s=lengths_s)
        if edit is not None:
            path = Path(tmp) / names[0]
            raw = yaml.safe_load(path.read_text(encoding='utf-8'))
            edit(raw)
            path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
        portion_file = {'train': names[1], 'heldout': names[2]}[portion]
        with _data_dir(tmp):
            return JobWorkloadManager(_jobs(names, pools, portion=portion_file, warmup_days=warmup_days),
                                      power or model(units=pools['gpu']), source=source)


def _ids(jobs):
    return [job.job_id for job in jobs]


def _kept(job_ids, copy, fraction_of_2_64):
    return {job_id for job_id in job_ids
            if int.from_bytes(hashlib.sha256(f'{job_id}#{copy}'.encode()).digest()[:8], 'big') < fraction_of_2_64}


# --- load-time refusals -------------------------------------------------------------------------------------------

def test_the_training_portion_must_match_the_manifest_sha256():
    with tempfile.TemporaryDirectory() as tmp:
        names = dataset(tmp, [row()])
        write_portion(frame([row(runtime_s=7200)]), Path(tmp) / names[1])      # a valid portion, not the manifest's
        with _data_dir(tmp):
            _expect(ValueError, 'SHA-256', JobWorkloadManager, _jobs(names, {'gpu': 8.0}), model(), source='job_trace')


def test_the_source_must_match_the_manifest_kind():
    message = _expect(ValueError, 'kind', _manager, source='job_generator')
    assert "'job_generator'" in message and "'trace'" in message, message
    message = _expect(ValueError, 'kind', _manager, kind='generator', source='job_trace')
    assert "'job_trace'" in message and "'generator'" in message, message
    _expect(ValueError, 'workload.source', _manager, source='utilization')
    assert _ids(_manager(kind='generator', source='job_generator').arrivals(0, INTERVAL)) == ['j0@0']


def test_a_portion_shorter_than_six_weeks_is_refused():
    _expect(ValueError, '6 whole weeks', _manager, weeks=(5, 6))
    _expect(ValueError, '6 whole weeks', _manager, weeks=(6, 5), portion='heldout')


def test_a_portion_that_is_not_whole_weeks_is_refused():
    def a_day_more(raw):
        raw['training']['length_s'] = L6 + DAY
    _expect(ValueError, 'whole weeks', _manager, edit=a_day_more)


def test_a_365_day_portion_loads_and_maps_by_second_of_the_year():
    """Spec 9.10: a portion of at least 365 days, as the generator writes, maps by identity, so its length need not
    be whole weeks. It must still be whole days, so the time of day holds across laps."""
    year = 365 * DAY
    rows = [row(job_id=f'd{day}', submit_s=day * DAY) for day in range(365)]
    kwargs = dict(kind='generator', source='job_generator', lengths_s=(year, year))
    manager = _manager(rows, warmup_days=0, **kwargs)
    for day in (0, 1, 180, 364):
        assert _ids(manager.arrivals(day * DAY, day * DAY + INTERVAL)) == [f'd{day}@0'], day
    assert _ids(manager.arrivals(year, year + INTERVAL)) == ['d0@1']
    assert _ids(manager.arrivals(-DAY, -DAY + INTERVAL)) == ['d364@-1']       # a January warm-up reads the year's end
    manager.reset(0, 0)
    assert manager.wraps == 0

    def a_second_more(raw):
        raw['training']['length_s'] = year + 1
    _expect(ValueError, 'whole days', _manager, rows, edit=a_second_more, **kwargs)


def test_a_portion_shorter_than_a_month_plus_the_warm_up_is_refused():
    _expect(ValueError, '31 days', _manager, warmup_days=12)          # 42 days < 31 + 12
    _manager(warmup_days=11)                                            # 42 days = 31 + 11


def test_a_job_submitted_after_the_portion_length_is_refused():
    def six_weeks(raw):
        raw['training']['length_s'] = L6
    _expect(ValueError, 'outside', _manager, [row(), row(job_id='late', submit_s=L6)], weeks=(7, 7), edit=six_weeks)


def test_a_job_larger_than_its_pool_is_refused_naming_size_and_pool():
    _expect(ValueError, "8 units in pool 'gpu'", _manager, pools={'gpu': 4.0})


def test_a_job_in_a_pool_the_facility_lacks_is_refused():
    _expect(ValueError, "pool 'cpu', which the facility does not have", _manager, [row(pool='cpu')])


def test_a_job_whose_type_belongs_to_another_pool_is_refused():
    from utils.jobs.power import PowerModel
    two = PowerModel(units_milli={'gpu': 8000, 'cpu': 8000}, idle_w={'gpu': 0.0, 'cpu': 0.0},
                     peak_w={'gpu': 1000.0, 'cpu': 100.0}, active_w={'gpu_job': 1000.0, 'cpu_job': 100.0},
                     type_pool={'gpu_job': 'gpu', 'cpu_job': 'cpu'}, overhead_w=0.0)
    pools, units = {'gpu': 8.0, 'cpu': 8.0}, {'gpu': 8.0, 'cpu': 8.0}
    message = _expect(ValueError, "type 'cpu_job' is in pool 'gpu'", _manager, [row(type='cpu_job')], pools=pools,
                      trace_units=units, power=two)
    assert "pool 'cpu'" in message, message
    manager = _manager([row(), row(job_id='c', pool='cpu', type='cpu_job', units=2.0)], pools=pools,
                       trace_units=units, power=two)
    assert [(job.job_id, job.pool, job.power_w) for job in manager.arrivals(0, INTERVAL)] == \
        [('c@0', 'cpu', 200.0), ('j0@0', 'gpu', 8000.0)]


def test_a_type_without_a_power_figure_is_refused_naming_it():
    _expect(ValueError, "'cpu_job'", _manager, [row(type='cpu_job')])


def test_job_ids_may_not_hold_the_lap_or_copy_marks():
    _expect(ValueError, "'a@1'", _manager, [row(job_id='a@1')])
    _expect(ValueError, "'a#1'", _manager, [row(job_id='a#1')])


def test_the_pools_must_match_the_power_model():
    with tempfile.TemporaryDirectory() as tmp:
        names = dataset(tmp, [row()])
        with _data_dir(tmp):
            _expect(ValueError, 'power model', JobWorkloadManager, _jobs(names, {'gpu': 8.0}), model(units=16.0),
                    source='job_trace')


def test_the_trace_units_must_cover_every_pool_with_a_positive_count():
    _expect(ValueError, "trace_units has no pool 'gpu'", _manager, trace_units={'cpu': 8.0})

    def zero(raw):
        raw['trace_units']['gpu'] = 0.0
    _expect(ValueError, 'trace_units', _manager, edit=zero)


def test_a_held_out_portion_is_read_only_under_its_own_name_and_hash():
    with tempfile.TemporaryDirectory() as tmp:
        names = dataset(tmp, [row()], [row(job_id='h0'), row(job_id='h1', submit_s=60)], weeks=(6, 7))
        assert names[2].startswith('jt-h-') and names[2].endswith('.csv.gz')
        with _data_dir(tmp):
            manager = JobWorkloadManager(_jobs(names, {'gpu': 8.0}, portion=names[2]), model(), source='job_trace')
            assert _ids(manager.arrivals(0, INTERVAL)) == ['h0@0', 'h1@0']
            assert manager.arrivals(L6, L6 + INTERVAL) == ()                          # its length is heldout_length_s
            assert _ids(manager.arrivals(7 * WEEK, 7 * WEEK + INTERVAL)) == ['h0@1', 'h1@1']
            mistyped = 'jt-h-000000000000.csv.gz'
            (Path(tmp) / mistyped).write_bytes((Path(tmp) / names[2]).read_bytes())
            message = _expect(ValueError, 'SHA-256', JobWorkloadManager,
                              _jobs(names, {'gpu': 8.0}, portion=mistyped), model(), source='job_trace')
            assert mistyped not in message and names[2] not in message, message
            for other in ('other.csv.gz', 'jt-h-12.csv.gz', 'xx-h-000000000000.csv.gz'):
                message = _expect(ValueError, 'held-out', JobWorkloadManager,
                                  _jobs(names, {'gpu': 8.0}, portion=other), model(), source='job_trace')
                assert other not in message, message


# --- calendar and scaling -----------------------------------------------------------------------------------------

def test_the_calendar_keeps_hour_of_day_and_day_of_week():
    first = 2 * DAY + 9 * 3600                                          # portion Wednesday 09:00
    manager = _manager([row(job_id='x', submit_s=first)])
    assert [(job.job_id, job.submit_s) for job in manager.arrivals(first, first + INTERVAL)] == [('x@0', first)]
    second = 44 * DAY + 9 * 3600                                        # six weeks later: Wednesday 09:00 again
    assert [(job.job_id, job.submit_s) for job in manager.arrivals(second, second + INTERVAL)] == [('x@1', second)]
    assert manager.arrivals(first + INTERVAL, second) == ()
    assert manager.arrivals(5, 5) == ()
    _expect(ValueError, 'end', manager.arrivals, 5, 4)


def test_arrivals_carry_simulator_seconds_and_the_job_fields():
    manager = _manager([row(job_id='d', submit_s=500, units=2.5, runtime_s=1234, priority_class=3, deferrable=True,
                            max_delay_s=7200, power_scale=0.5)])
    (job,) = manager.arrivals(L6, L6 + INTERVAL)
    assert (job.job_id, job.submit_s, job.runtime_s, job.pool, job.units_milli, job.priority_class, job.deferrable,
            job.latest_start_s, job.power_w) == ('d@1', L6 + 500, 1234, 'gpu', 2500, 3, True, L6 + 500 + 7200, 1250.0)
    assert all(type(value) is int for value in (job.submit_s, job.runtime_s, job.units_milli, job.priority_class,
                                                job.latest_start_s))
    assert type(job.deferrable) is bool and type(job.power_w) is float and type(job.job_id) is str


def test_scaling_overlays_whole_week_copies_and_thins_the_fraction():
    # 10-week portion of 100 jobs, trace_units 64, facility 160 -> r 2.5: copies at 0, 3 and 6 weeks, the third thinned
    rows = periodic_rows(10, every_s=60_480, units=8.0)
    assert len(rows) == 100
    manager = _manager(rows, pools={'gpu': 160.0}, weeks=(10, 6), trace_units={'gpu': 64.0})
    length = 10 * WEEK
    by_copy = {}
    for job in manager.arrivals(0, length):
        name, lap = job.job_id.rsplit('@', 1)
        base, _, copy = name.partition('#')
        assert lap == '0'
        by_copy.setdefault(int(copy or 0), []).append((base, job))
    kept = _kept([r['job_id'] for r in rows], 2, 2 ** 63)
    assert {copy: len(jobs) for copy, jobs in by_copy.items()} == {0: 100, 1: 100, 2: len(kept)}
    assert 30 <= len(kept) <= 70 and {base for base, _ in by_copy[2]} == kept
    original = {r['job_id']: r for r in rows}
    for copy, jobs in by_copy.items():
        for base, job in jobs:
            assert job.submit_s == (original[base]['submit_s'] + copy * 3 * WEEK) % length
            assert (job.runtime_s, job.units_milli, job.priority_class, job.deferrable, job.power_w) == \
                (3600, 8000, 0, False, 8000.0)


def test_a_fraction_below_one_thins_the_only_copy():
    rows = periodic_rows(6, every_s=WEEK // 20, units=1.0)             # 120 jobs
    manager = _manager(rows, pools={'gpu': 16.0}, trace_units={'gpu': 64.0})          # r 0.25
    kept = _kept([r['job_id'] for r in rows], 0, 2 ** 62)
    assert {job.job_id.rsplit('@', 1)[0] for job in manager.arrivals(0, L6)} == kept and 10 <= len(kept) <= 50


def test_scaling_that_needs_more_copies_than_weeks_is_refused():
    _expect(ValueError, 'copies', _manager, periodic_rows(10, every_s=WEEK), pools={'gpu': 704.0}, weeks=(10, 6),
            trace_units={'gpu': 64.0})                                  # r 11 > 10 weeks
    manager = _manager(pools={'gpu': 48.0})                             # r 6 = 6 weeks: one copy a week, allowed
    assert [(job.job_id, job.submit_s) for job in manager.arrivals(0, L6)] == \
        [('j0@0', 0)] + [(f'j0#{k}@0', k * WEEK) for k in range(1, 6)]


def test_a_generated_dataset_is_never_scaled():
    _expect(ValueError, 'pools gpu: 16', _manager, pools={'gpu': 16.0}, kind='generator', source='job_generator')


# --- reset, warm-up, dry runs -------------------------------------------------------------------------------------

def test_the_warm_up_replays_the_preceding_days_under_action_one():
    manager = _manager(periodic_rows(6, every_s=7200, units=2.0, runtime_s=10_800))
    start = 10 * DAY + 6 * 3600
    fraction = manager.reset(10, 6.0)
    state = empty_state(start - 7 * DAY, ['gpu'])
    for i in range(672):
        at = start - 7 * DAY + i * INTERVAL
        _, state = advance(state, manager.arrivals(at, at + INTERVAL), Decision(), at + INTERVAL, manager.power,
                           episode_end_s=None)
    assert manager.state == state and manager.interval == (start, start + INTERVAL) and state.running
    result, _ = advance(state, manager.arrivals(start, start + INTERVAL), Decision(), start + INTERVAL, manager.power,
                        episode_end_s=None)
    assert fraction == result.avg_w / manager.power.design_w == manager.get_current_workload()
    assert 0.0 < fraction < 1.0
    manager.commit(Decision(), episode_end_s=start + 7 * DAY)
    manager.step()
    assert manager.reset(10, 6.0) == fraction and manager.state == state                 # a second reset, same state


def test_no_warm_up_starts_empty():
    manager = _manager(warmup_days=0)
    manager.reset(3, 0.0)
    assert manager.state == empty_state(3 * DAY, ['gpu'])


def test_two_managers_give_identical_states_and_dry_runs():
    rows = periodic_rows(6, every_s=5400, units=4.0, runtime_s=7200, deferrable=True, max_delay_s=3600,
                         priority_class=3)
    a, b = _manager(rows), _manager(rows)
    assert a.reset(3, 0.0) == b.reset(3, 0.0) and a.state == b.state
    end = 3 * DAY + 7 * DAY
    held = 0
    for _ in range(12):
        hold = Decision(hold=frozenset(job.job_id for job in a.candidates(end)))
        for decision in (Decision(), hold):
            assert a.plan(decision, episode_end_s=end) == b.plan(decision, episode_end_s=end)
        assert a.get_next_workload() == b.get_next_workload()
        result = a.commit(hold, episode_end_s=end)
        assert result == b.commit(hold, episode_end_s=end)
        held += len(result.held)
        assert a.step() == b.step() and a.state == b.state
    assert held > 0


def test_get_next_workload_is_a_two_interval_dry_run_that_changes_nothing():
    manager = _manager(periodic_rows(6, every_s=1800, units=3.0, runtime_s=2700))
    manager.reset(5, 0.0)
    state, interval = manager.state, manager.interval
    start, end = interval
    _, middle = advance(state, manager.arrivals(start, end), Decision(), end, manager.power, episode_end_s=None)
    second, _ = advance(middle, manager.arrivals(end, end + INTERVAL), Decision(), end + INTERVAL, manager.power,
                        episode_end_s=None)
    assert manager.get_next_workload() == second.avg_w / manager.power.design_w
    assert (manager.state, manager.interval) == (state, interval)
    manager.commit(Decision(), episode_end_s=start + 7 * DAY)       # after the commit the dry run starts from it
    after, _ = advance(manager.state, manager.arrivals(end, end + INTERVAL), Decision(), end + INTERVAL,
                       manager.power, episode_end_s=None)
    assert manager.get_next_workload() == after.avg_w / manager.power.design_w


def test_get_next_workload_after_a_hold_starts_from_the_committed_state():
    rows = [row(job_id='h', submit_s=100, units=8.0, deferrable=True, max_delay_s=3 * 3600)]
    manager = _manager(rows, warmup_days=0)
    manager.reset(0, 0.0)
    manager.commit(Decision(hold=frozenset({'h@0'})), episode_end_s=7 * DAY)
    assert _ids(manager.state.held) == ['h@0']
    assert manager.get_next_workload() == 0.0                         # held, so nothing runs in the next interval
    unheld = _manager(rows, warmup_days=0)
    unheld.reset(0, 0.0)
    assert unheld.get_next_workload() == 1.0                          # as scheduled, it runs the whole next interval


def test_commit_runs_the_interval_once_and_step_moves_on():
    manager = _manager(periodic_rows(6, every_s=1800, units=3.0, runtime_s=2700))
    fraction = manager.reset(0, 0.0)
    _expect(ValueError, 'commit', manager.step)
    planned = manager.plan(Decision(), episode_end_s=7 * DAY)
    assert manager.commit(Decision(), episode_end_s=7 * DAY) == planned[0] and manager.state == planned[1]
    assert manager.get_current_workload() == fraction                 # still this interval's as-scheduled fraction
    _expect(ValueError, 'committed', manager.commit, Decision(), episode_end_s=7 * DAY)
    _expect(ValueError, 'committed', manager.plan, Decision(), episode_end_s=7 * DAY)
    _expect(ValueError, 'committed', manager.candidates, 7 * DAY)
    nxt = manager.get_next_workload()
    assert manager.step() == nxt == manager.get_current_workload() and manager.interval == (INTERVAL, 2 * INTERVAL)


def test_nothing_runs_before_reset():
    manager = _manager()
    for call in (manager.step, manager.get_current_workload, manager.get_next_workload):
        _expect(ValueError, 'reset', call)
    _expect(ValueError, 'reset', manager.plan, Decision(), episode_end_s=None)
    _expect(ValueError, 'reset', manager.commit, Decision(), episode_end_s=7 * DAY)
    _expect(ValueError, 'reset', manager.candidates, 7 * DAY)


def test_candidates_are_the_holdable_deferrable_arrivals_and_waiting_jobs_in_hold_order():
    end = 7 * DAY
    manager = _manager([
        row(job_id='n', submit_s=0, units=8.0, runtime_s=7200),                                   # fills the pool
        row(job_id='w', submit_s=100, units=4.0, deferrable=True, max_delay_s=600, priority_class=4),   # latest 700
        row(job_id='v', submit_s=200, units=4.0, deferrable=True, max_delay_s=DAY, priority_class=3),
        row(job_id='late', submit_s=1000, units=2.0, deferrable=True, max_delay_s=DAY, runtime_s=10 * DAY),
        row(job_id='x', submit_s=1000, units=2.0, deferrable=True, max_delay_s=3600, priority_class=2),
        row(job_id='f', submit_s=1100, units=2.0)], warmup_days=0)
    manager.reset(0, 0.0)
    manager.commit(Decision(), episode_end_s=end)
    manager.step()                                                      # [900, 1800): w and v wait for capacity
    assert _ids(manager.state.waiting) == ['v@0', 'w@0']
    # w's latest start (700) is before 900; 'late' could not finish by the episode end; f is not deferrable.
    assert _ids(manager.candidates(end)) == ['v@0', 'x@0']           # hold order: lowest priority first
    assert manager.candidates(None) == ()


def test_the_wrap_count_is_reported():
    manager = _manager(periodic_rows(6, every_s=3600, units=1.0, runtime_s=1800))
    manager.reset(41, 23.0)                                             # one hour before the seam
    assert manager.wraps == 0
    seen = []
    for _ in range(8):
        manager.commit(Decision(), episode_end_s=manager.interval[0] + 7 * DAY)
        manager.step()
        seen.append(manager.wraps)
    assert seen == [0, 0, 0, 1, 1, 1, 1, 1]
    manager.reset(41, 23.0)
    assert manager.wraps == 0


def test_arrivals_across_the_portion_seam_are_each_served_once_per_lap():   # Review Focus 3
    manager = _manager([row(job_id='a', submit_s=L6 - 300), row(job_id='b', submit_s=120)])
    assert _ids(manager.arrivals(L6 - INTERVAL, L6 + INTERVAL)) == ['a@0', 'b@1']
    assert _ids(manager.arrivals(-7 * DAY, 0)) == ['a@-1']
    assert _ids(manager.arrivals(-L6 - INTERVAL, 2 * L6 + INTERVAL)) == ['a@-2', 'b@-1', 'a@-1', 'b@0', 'a@0', 'b@1',
                                                                          'a@1', 'b@2']
    manager.reset(0, 0.0)                                               # the warm-up reads the end of the portion
    assert [job.job_id for _, job in manager.state.running] == ['a@-1']


def test_the_manager_exposes_its_power_and_pools():
    manager = _manager(pools={'gpu': 8.0})
    assert manager.n_intervals == 35_040 and dict(manager.pool_units) == {'gpu': 8.0}
    assert manager.power.units_milli == {'gpu': 8000}
    assert job_manager.JOB_DATA_DIR == ROOT / 'data' / 'Workload'


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
