"""The job event engine (job-level workload plan, Task 5).

``tick_reference`` is a second, independent implementation of the engine's five rules, applied at every second with
energy summed one second at a time. The event engine must match it exactly on random tables with integer watts.
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from envs.job_engine import (INTERVAL_S, Decision, EngineState, IntervalResult, Job, advance, empty_state,
                             holdable)
from tests._harness import run_module_tests
from tests._job_fixtures import job, model
from utils.jobs.power import PowerModel

POOLS = {'gpu': 16_000, 'cpu': 4_000}


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _key(j):
    return j.priority_class, j.submit_s, j.job_id


def _state(*, now_s=0, running=(), held=(), waiting=(), pools=('gpu',)):
    busy = {pool: 0 for pool in pools}
    for _, j in running:
        busy[j.pool] += j.units_milli
    return EngineState(now_s=now_s, busy_milli=tuple(sorted(busy.items())),
                       running=tuple(sorted(running, key=lambda pair: (pair[0], pair[1].job_id))),
                       held=tuple(sorted(held, key=_key)), waiting=tuple(sorted(waiting, key=_key)))


def tick_reference(state, arrivals, decision, end_s, power, *, episode_end_s):
    """The five rules at every second from ``state.now_s`` to ``end_s - 1``; energy summed one second at a time."""
    now, cap = state.now_s, dict(power.units_milli)
    busy, running = dict(state.busy_milli), list(state.running)
    held, waiting = list(state.held), list(state.waiting)
    started, guard, released, newly_held, completed = [], [], [], [], []
    longest, energy, max_w = 0, 0.0, None

    def can_hold(j):
        return j.deferrable and episode_end_s is not None and j.latest_start_s + j.runtime_s <= episode_end_s

    def fits(j):
        return busy[j.pool] + j.units_milli <= cap[j.pool]

    def begin(j, s):
        busy[j.pool] += j.units_milli
        running.append((s + j.runtime_s, j))
        started.append(j.job_id)

    for s in range(now, end_s):
        for end, j in sorted(running, key=lambda pair: (pair[0], pair[1].job_id)):       # rule 1
            if end <= s:
                running.remove((end, j))
                busy[j.pool] -= j.units_milli
                completed.append(j.job_id)
        claimed = set()
        for j in sorted((h for h in held if h.latest_start_s <= s), key=_key):          # rule 2
            if j.pool not in claimed and fits(j):
                held.remove(j)
                begin(j, s)
                guard.append(j.job_id)
            else:
                claimed.add(j.pool)
        if s == now:                                                                      # rule 3
            by_id = {h.job_id: h for h in held}
            for job_id in decision.release:
                if job_id in guard:
                    continue
                j = by_id[job_id]
                if j.pool in claimed or not fits(j):
                    break
                held.remove(j)
                begin(j, s)
                released.append(job_id)
            for j in sorted(waiting, key=_key):
                if j.job_id in decision.hold and can_hold(j) and j.latest_start_s > s:
                    waiting.remove(j)
                    held.append(j)
                    newly_held.append(j.job_id)
        for j in sorted((a for a in arrivals if a.submit_s == s), key=_key):              # rule 4
            if can_hold(j) and j.latest_start_s > s and (j.job_id in decision.hold or j.pool in claimed):
                held.append(j)
                newly_held.append(j.job_id)
            else:
                waiting.append(j)
        for j in sorted(waiting, key=_key):                                               # rule 5
            if j.pool not in claimed and fits(j):
                waiting.remove(j)
                begin(j, s)
                longest = max(longest, s - j.submit_s)
        p = power.it_w(busy, float(sum(j.power_w for _, j in running)))
        energy += p
        max_w = p if max_w is None else max(max_w, p)
    for j in waiting:
        longest = max(longest, end_s - j.submit_s)
    result = IntervalResult(energy_j=energy, avg_w=energy / (end_s - now), max_w=max_w, started=tuple(started),
                            guard_started=tuple(guard), held=tuple(newly_held), released=tuple(released),
                            completed=tuple(completed), longest_capacity_wait_s=longest)
    nxt = EngineState(now_s=end_s, busy_milli=tuple(sorted(busy.items())),
                      running=tuple(sorted(running, key=lambda pair: (pair[0], pair[1].job_id))),
                      held=tuple(sorted(held, key=_key)), waiting=tuple(sorted(waiting, key=_key)))
    return result, nxt


def _power():
    return PowerModel(units_milli=dict(POOLS), idle_w={'gpu': 100.0, 'cpu': 40.0},
                      peak_w={'gpu': 1275.0, 'cpu': 500.0}, active_w={}, type_pool={}, overhead_w=50.0)


def _random_job(rng, job_id, submit_s, *, deferrable=None):
    pool = 'gpu' if rng.random() < 0.75 else 'cpu'
    sizes = [500, 1000, 2000, 4000, 8000, 16_000] if pool == 'gpu' else [500, 1000, 2000, 4000]
    deferrable = bool(rng.random() < 0.5) if deferrable is None else deferrable
    return Job(job_id=job_id, submit_s=submit_s, runtime_s=int(rng.integers(1, 2400)), pool=pool,
               units_milli=int(rng.choice(sizes)), priority_class=int(rng.integers(0, 5)), deferrable=deferrable,
               latest_start_s=submit_s + (int(rng.integers(1, 1500)) if deferrable else 0),
               power_w=float(rng.integers(50, 20_000)))


def _case(seed):
    """A random interval: a mid-run state, arrivals, a decision and an episode end. Returns (args, kwargs)."""
    rng = np.random.default_rng(seed)
    now = 10_000
    end = now + INTERVAL_S
    busy, running = {pool: 0 for pool in POOLS}, []
    for k in range(int(rng.integers(0, 8))):
        j = _random_job(rng, f'r{k}', now - int(rng.integers(0, 3000)))
        if busy[j.pool] + j.units_milli <= POOLS[j.pool]:
            busy[j.pool] += j.units_milli
            running.append((now + int(rng.integers(0, 1200)), j))                       # some end at now exactly
    held = [_random_job(rng, f'h{k}', now - int(rng.integers(1, 3000)), deferrable=True)
            for k in range(int(rng.integers(0, 6)))]
    held = [Job(**{**j.__dict__, 'latest_start_s': max(j.submit_s, now + int(rng.integers(-300, 1500)))})
            for j in held]                                                                # some already due
    waiting = [_random_job(rng, f'w{k}', now - int(rng.integers(0, 3000))) for k in range(int(rng.integers(0, 6)))]
    arrivals = [_random_job(rng, f'a{k}', now + int(rng.integers(0, INTERVAL_S)))
                for k in range(int(rng.integers(0, 12)))]
    candidates = [j.job_id for j in waiting + arrivals]
    hold = frozenset(i for i in candidates if rng.random() < 0.5)
    release = [j.job_id for j in sorted(held, key=_key) if rng.random() < 0.7]
    if rng.random() < 0.3:
        rng.shuffle(release)
    state = EngineState(now_s=now, busy_milli=tuple(sorted(busy.items())),
                        running=tuple(sorted(running, key=lambda pair: (pair[0], pair[1].job_id))),
                        held=tuple(sorted(held, key=_key)), waiting=tuple(sorted(waiting, key=_key)))
    episode_end = [None, now + 2000, 10 ** 7][int(rng.integers(0, 3))]
    return (state, arrivals, Decision(hold=hold, release=tuple(release)), end, _power()), {'episode_end_s': episode_end}


def _chain(seed, intervals=200):
    """Yield (state before, arrivals, decision, result, state after, episode end) over ``intervals`` random-length
    intervals."""
    rng = np.random.default_rng(1000 + seed)
    state = empty_state(0, POOLS)
    lengths = [int(rng.choice([1, 2, 7, 60, 300, 900])) for _ in range(intervals)]
    total = sum(lengths)
    table = sorted((_random_job(rng, f'j{k}', int(rng.integers(0, total))) for k in range(150)),
                   key=lambda j: j.submit_s)
    for length in lengths:
        end = state.now_s + length
        arrivals = [j for j in table if state.now_s <= j.submit_s < end]
        candidates = [j.job_id for j in list(state.waiting) + arrivals]
        hold = frozenset(i for i in candidates if rng.random() < 0.3)
        release = tuple(j.job_id for j in state.held if rng.random() < 0.5)
        decision = Decision(hold=hold, release=release)
        result, nxt = advance(state, arrivals, decision, end, _power(), episode_end_s=total + 5000)
        yield state, arrivals, decision, result, nxt, total + 5000
        state = nxt


def test_interval_energy_equals_a_one_second_tick_loop():
    for seed in range(20):
        args, kwargs = _case(seed)
        expected = tick_reference(*args, **kwargs)
        got = advance(*args, **kwargs)
        assert got[0].energy_j == expected[0].energy_j, (seed, got[0].energy_j, expected[0].energy_j)
        assert got == expected, (seed, got, expected)


def test_chained_intervals_equal_the_one_second_tick_loop():
    for seed in range(3):
        for state, arrivals, decision, result, nxt, episode_end in _chain(seed):
            expected = tick_reference(state, arrivals, decision, nxt.now_s, _power(), episode_end_s=episode_end)
            assert (result, nxt) == expected, (seed, state.now_s, result, expected[0])


def test_units_are_never_over_allocated():
    for seed in range(3):
        for _, _, _, _, nxt, _ in _chain(seed):
            busy = dict(nxt.busy_milli)
            for pool, cap in POOLS.items():
                in_use = sum(j.units_milli for _, j in nxt.running if j.pool == pool)
                assert busy[pool] == in_use <= cap, (seed, pool, busy[pool], in_use)


def test_every_job_starts_once_or_is_still_waiting():
    for seed in range(3):
        seen_started, seen_completed, offered = set(), set(), set()
        nxt = None
        for _, arrivals, _, result, nxt, _ in _chain(seed):
            offered |= {j.job_id for j in arrivals}
            assert not seen_started & set(result.started), result.started
            assert len(set(result.started)) == len(result.started)
            assert set(result.guard_started) | set(result.released) <= set(result.started)
            seen_started |= set(result.started)
            assert set(result.completed) <= seen_started and not seen_completed & set(result.completed)
            seen_completed |= set(result.completed)
            ids = [j.job_id for _, j in nxt.running] + [j.job_id for j in nxt.held + nxt.waiting]
            assert len(ids) == len(set(ids)), 'a job is in two places'
        running = {j.job_id for _, j in nxt.running}
        queued = {j.job_id for j in nxt.held + nxt.waiting}
        assert seen_started == seen_completed | running and not seen_started & queued
        assert offered == seen_started | queued, offered ^ (seen_started | queued)


def test_advance_never_mutates_its_input_state():
    for seed in range(5):
        args, kwargs = _case(seed)
        before = copy.deepcopy((args, kwargs))
        first = advance(*args, **kwargs)
        assert (args, kwargs) == before
        assert advance(*args, **kwargs) == first


def test_first_fit_starts_a_smaller_job_behind_one_that_does_not_fit():
    x = job('X', units=6, runtime_s=5000)
    state = _state(running=((5000, x),), waiting=(job('J1', units=4, priority_class=0),
                                                  job('J2', units=2, priority_class=1)))
    result, nxt = advance(state, (), Decision(), 900, model(), episode_end_s=10 ** 7)
    assert result.started == ('J2',) and [j.job_id for j in nxt.waiting] == ['J1'] and result.energy_j == 7_200_000.0
    assert result.longest_capacity_wait_s == 900 and result.avg_w == 8000.0 and result.max_w == 8000.0


def test_the_guard_starts_a_held_job_at_its_latest_start_second():
    h = job('H', units=2, power_w=2000, deferrable=True, latest_start_s=300)
    result, nxt = advance(_state(held=(h,)), (), Decision(), 900, model(), episode_end_s=10 ** 7)
    assert result.guard_started == ('H',) and result.energy_j == 1_200_000.0 and result.max_w == 2000.0
    assert result.started == ('H',) and nxt.held == () and nxt.running == ((300 + 3600, h),)


def test_drain_starts_the_release_prefix_and_stops_at_the_first_that_does_not_fit():
    held = (job('P1', units=4, deferrable=True), job('P2', units=6, deferrable=True),
            job('P3', units=2, priority_class=1, deferrable=True))
    result, nxt = advance(_state(held=held), (), Decision(release=('P1', 'P2', 'P3')), 900, model(),
                          episode_end_s=10 ** 7)
    assert result.started == ('P1',) and result.released == ('P1',)
    assert [j.job_id for j in nxt.held] == ['P2', 'P3']


def test_the_swap_holds_a_holdable_arrival_while_a_due_job_waits():
    r = job('R', units=8, runtime_s=600)
    d = job('D', units=8, deferrable=True, latest_start_s=60)
    e = job('E', submit_s=120, units=2, deferrable=True)
    result, nxt = advance(_state(running=((600, r),), held=(d,)), (e,), Decision(), 900, model(),
                          episode_end_s=10 ** 7)
    assert result.guard_started == ('D',) and [j.job_id for j in nxt.held] == ['E']
    assert result.held == ('E',) and result.completed == ('R',) and nxt.waiting == ()


def test_a_job_that_could_not_finish_by_the_episode_end_is_not_holdable():
    assert not holdable(job('L', deferrable=True, latest_start_s=86_400, runtime_s=172_800), episode_end_s=172_800)
    assert holdable(job('L', deferrable=True, latest_start_s=86_400, runtime_s=86_400), episode_end_s=172_800)
    assert not holdable(job('L', deferrable=True, latest_start_s=0, runtime_s=1), episode_end_s=None)
    assert not holdable(job('N', deferrable=False, runtime_s=1), episode_end_s=10 ** 7)


def test_same_second_events_follow_the_fixed_order():          # Review Focus 2
    a = job('A', units=8, runtime_s=100)
    d = job('D', units=8, deferrable=True, latest_start_s=100)
    c = job('C', submit_s=100, units=8)
    result, nxt = advance(_state(running=((100, a),), held=(d,)), (c,), Decision(), 900, model(),
                          episode_end_s=10 ** 7)
    assert result.started == ('D',) and [j.job_id for j in nxt.waiting] == ['C'] and result.energy_j == 7_200_000.0


def test_a_hold_of_a_job_already_at_its_latest_start_is_ignored():          # final review I1
    r = job('R', units=8, runtime_s=10_000, power_w=8000)
    n = job('N', submit_s=20, units=8, priority_class=0, runtime_s=10_000, power_w=8000)
    w = job('W', submit_s=0, units=8, priority_class=4, deferrable=True, latest_start_s=50, runtime_s=100,
            power_w=8000)
    case = (_state(now_s=100, running=((600, r),), waiting=(n, w)), (), Decision(hold=frozenset({'W'})), 1000, model())
    result, nxt = advance(*case, episode_end_s=10 ** 7)
    assert (result, nxt) == tick_reference(*case, episode_end_s=10 ** 7)
    assert result.held == () and result.guard_started == () and result.started == ('N',)   # W cannot jump N
    assert nxt.waiting == (w,) and nxt.held == ()
    late = job('L', submit_s=1000, units=2, deferrable=True, latest_start_s=1000, runtime_s=100, power_w=2000)
    case = (_state(now_s=1000), (late,), Decision(hold=frozenset({'L'})), 1900, model())
    result, nxt = advance(*case, episode_end_s=10 ** 7)                  # arrives at its own latest start: it waits
    assert (result, nxt) == tick_reference(*case, episode_end_s=10 ** 7)
    assert result.held == () and result.started == ('L',) and result.energy_j == 200_000.0
    soon = job('S', submit_s=0, units=2, deferrable=True, latest_start_s=1001, runtime_s=100, power_w=2000)
    case = (_state(now_s=1000, waiting=(soon,)), (), Decision(hold=frozenset({'S'})), 1900, model())
    result, nxt = advance(*case, episode_end_s=10 ** 7)                  # due one second later: held, then the guard
    assert (result, nxt) == tick_reference(*case, episode_end_s=10 ** 7)
    assert result.held == ('S',) and result.guard_started == ('S',) and result.energy_j == 200_000.0
    edge = job('E', submit_s=0, units=2, deferrable=True, latest_start_s=1000, runtime_s=100, power_w=2000)
    case = (_state(now_s=1000, waiting=(edge,)), (), Decision(hold=frozenset({'E'})), 1900, model())
    result, nxt = advance(*case, episode_end_s=10 ** 7)                  # waiting, due this very second: it waits
    assert result.held == () and result.guard_started == () and result.started == ('E',)
    assert (result, nxt) == tick_reference(*case, episode_end_s=10 ** 7)


def test_a_held_job_due_at_the_interval_start_is_guarded_at_that_second():   # final pass: due-at-now boundary
    x = job('X', units=2, deferrable=True, latest_start_s=900, runtime_s=100)
    y = job('Y', units=2, deferrable=True, latest_start_s=901, runtime_s=100)
    case = (_state(now_s=900, held=(x, y)), (), Decision(), 1800, model())
    result, nxt = advance(*case, episode_end_s=10 ** 7)
    assert result.guard_started == ('X', 'Y') and result.started == ('X', 'Y') and nxt.held == ()
    assert result.completed == ('X', 'Y') and dict(nxt.busy_milli) == {'gpu': 0}
    assert (result, nxt) == tick_reference(*case, episode_end_s=10 ** 7)
    r = job('R', units=8, runtime_s=100)                     # pool full until 1000: X claims it, A is swapped to held
    a = job('A', submit_s=950, units=2, deferrable=True, runtime_s=100)
    case = (_state(now_s=900, running=((1000, r),), held=(x,)), (a,), Decision(), 1800, model())
    result, nxt = advance(*case, episode_end_s=10 ** 7)
    assert result.guard_started == ('X',) and result.held == ('A',) and nxt.held == (a,)
    assert (result, nxt) == tick_reference(*case, episode_end_s=10 ** 7)


def test_a_released_job_is_not_started_again_at_its_latest_start():          # final pass: heap entries left behind
    p_ = job('P', units=2, priority_class=0, deferrable=True, latest_start_s=300, runtime_s=100)
    q = job('Q', units=2, priority_class=1, deferrable=True, latest_start_s=300, runtime_s=100)
    case = (_state(now_s=0, held=(p_, q)), (), Decision(release=('Q',)), 900, model())
    result, nxt = advance(*case, episode_end_s=10 ** 7)
    assert result.released == ('Q',) and result.guard_started == ('P',) and result.started == ('Q', 'P')
    assert result.completed == ('Q', 'P') and nxt.held == () and dict(nxt.busy_milli) == {'gpu': 0}
    assert (result, nxt) == tick_reference(*case, episode_end_s=10 ** 7)


def _min_time(fn, repeats=3):
    best = None
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        took = time.perf_counter() - t
        best = took if best is None else min(best, took)
    return best


def test_an_event_costs_about_the_same_with_a_large_held_backlog():                # final review I2
    power = model(units=6000.0)
    backlog = [job(f'h{k:05d}', units=4, deferrable=True, latest_start_s=10 ** 6 + k) for k in range(8000)]

    def arrival_events(n):
        arrivals = [job(f'a{k}', submit_s=k + 1, units=4, runtime_s=10 ** 5) for k in range(n)]
        state = _state(held=backlog)
        return lambda: advance(state, arrivals, Decision(), 900, power, episode_end_s=10 ** 7)

    def due_events(n):
        due = [job(f'd{k}', units=4, deferrable=True, latest_start_s=k + 1, runtime_s=10 ** 5) for k in range(n)]
        state = _state(held=backlog + due)
        return lambda: advance(state, (), Decision(), 900, power, episode_end_s=10 ** 7)

    for events in (arrival_events, due_events):
        few, many = _min_time(events(10)), _min_time(events(400))
        assert many / few < 4.0, (events.__name__, few, many)


def test_a_hold_of_a_job_that_cannot_be_held_is_ignored():
    w = job('W', units=8, runtime_s=100)                                  # not deferrable
    e = job('E', submit_s=10, units=2, deferrable=True, runtime_s=100)
    result, nxt = advance(_state(waiting=(w,)), (e,), Decision(hold=frozenset({'W', 'E'})), 900, model(),
                          episode_end_s=None)                             # no episode: every hold is blocked
    assert result.held == () and nxt.held == () and result.started == ('W', 'E')


def test_an_empty_interval_draws_idle_units_and_overhead_only():
    result, nxt = advance(empty_state(0, ['gpu']), (), Decision(), 900, model(units=10.0, idle_w=300.0,
                                                                                    overhead_w=500.0),
                          episode_end_s=None)
    assert result == IntervalResult(energy_j=3_150_000.0, avg_w=3500.0, max_w=3500.0, started=(),
                                    guard_started=(), held=(), released=(), completed=(), longest_capacity_wait_s=0)
    assert nxt == EngineState(now_s=900, busy_milli=(('gpu', 0),), running=(), held=(), waiting=())


def test_what_the_engine_cannot_place_is_refused():
    state = _state(held=(job('H', deferrable=True, latest_start_s=5000),), waiting=(job('W', units=1),))
    m = model()
    _expect(ValueError, 'release', advance, state, (), Decision(release=('nobody',)), 900, m, episode_end_s=None)
    _expect(ValueError, 'hold', advance, state, (), Decision(hold=frozenset({'nobody'})), 900, m,
            episode_end_s=None)
    _expect(ValueError, 'submit', advance, state, (job('late', submit_s=900),), Decision(), 900, m,
            episode_end_s=None)
    _expect(ValueError, 'units', advance, state, (job('big', units=9),), Decision(), 900, m, episode_end_s=None)
    _expect(ValueError, "'W'", advance, state, (job('W', submit_s=5),), Decision(), 900, m, episode_end_s=None)
    _expect(ValueError, 'end_s', advance, state, (), Decision(), 0, m, episode_end_s=None)
    _expect(ValueError, 'pool', advance, state, (job('c', pool='cpu', units=1),), Decision(), 900, m,
            episode_end_s=None)


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
