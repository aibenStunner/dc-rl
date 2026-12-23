"""The job event engine (design 9.5): jobs start, run and finish at whole seconds, and power is constant between events.

``advance`` takes the state at an interval's start, the interval's arrivals, the workload agent's decision and the
interval's end, and returns what happened and the state at the end. It is pure: the same arguments give the same
result, and nothing passed in changes. The commit and every dry run call it alike, so there is no randomness here.

At each event second s, ascending from ``state.now_s``:

1. Every running job whose end second is at most s completes.
2. Guard: held jobs whose latest start is at most s start, in release order. A due job that does not fit puts a claim
   on its pool: no other job of that pool starts until it does. Claims follow from the held jobs, so the state has no
   field for them.
3. At s = ``state.now_s`` only: the decision's release jobs start in the given order, stopping at the first that does
   not fit or whose pool has a claim. Then every holdable job of ``decision.hold`` moves from waiting to held.
4. Arrivals at s: a holdable job in ``decision.hold`` is held, and so is a holdable job whose pool has a claim (the
   swap). Every other arrival waits.
5. Waiting jobs start by first fit in release order. Pools with a claim are skipped.

Rules 3 and 4 hold a job only while s is before its latest start. A job already at or past it stays waiting in
release order: holding it would make it due at once and move it ahead of higher-priority work.

Event seconds are ``now_s``, each arrival, each completion before the end and each held job's latest start in
[now_s, end_s). Power is constant from one event second to the next, so the interval energy is exact. Held jobs not
yet due sit in a heap by latest start, so an event costs the same however many jobs are held.
"""
import bisect
import heapq
from dataclasses import dataclass
from typing import Iterable, Sequence

from utils.jobs.power import PowerModel

INTERVAL_S = 900
_MICRO = 1_000_000          # running power is summed in integer microwatts, so it never drifts


@dataclass(frozen=True)
class Job:
    """One job as the engine sees it. ``power_w`` is its whole draw while running."""
    job_id: str
    submit_s: int
    runtime_s: int
    pool: str
    units_milli: int
    priority_class: int
    deferrable: bool
    latest_start_s: int
    power_w: float


@dataclass(frozen=True)
class EngineState:
    """``running`` holds (end second, job) pairs sorted by (end second, job id); ``held`` and ``waiting`` are in
    release order."""
    now_s: int
    busy_milli: tuple[tuple[str, int], ...]
    running: tuple[tuple[int, Job], ...]
    held: tuple[Job, ...]
    waiting: tuple[Job, ...]


@dataclass(frozen=True)
class Decision:
    """The workload agent's decision for one interval: job ids to hold, and held job ids to release, in order."""
    hold: frozenset[str] = frozenset()
    release: tuple[str, ...] = ()


@dataclass(frozen=True)
class IntervalResult:
    """What one interval did. ``started`` lists every start in order, guard and release starts included."""
    energy_j: float
    avg_w: float
    max_w: float
    started: tuple[str, ...]
    guard_started: tuple[str, ...]
    held: tuple[str, ...]
    released: tuple[str, ...]
    completed: tuple[str, ...]
    longest_capacity_wait_s: int


def release_key(job: Job) -> tuple[int, int, str]:
    """Release order: highest priority (class 0) first, then the oldest, then the job id. Hold order is the reverse."""
    return job.priority_class, job.submit_s, job.job_id


def empty_state(now_s: int, pools: Iterable[str]) -> EngineState:
    """Nothing running, held or waiting."""
    return EngineState(now_s=now_s, busy_milli=tuple(sorted((pool, 0) for pool in set(pools))), running=(), held=(),
                       waiting=())


def holdable(job: Job, episode_end_s: int | None) -> bool:
    """Whether ``job`` may be held: it is deferrable and, started at its latest start, finishes by the episode end."""
    return job.deferrable and episode_end_s is not None and job.latest_start_s + job.runtime_s <= episode_end_s


def _check(state: EngineState, incoming: list[Job], decision: Decision, end_s: int, power: PowerModel) -> None:
    now, capacity = state.now_s, power.units_milli
    if not end_s > now:
        raise ValueError(f'end_s {end_s} must be after now_s {now}')
    pools = {pool for pool, _ in state.busy_milli}
    if pools != set(capacity):
        raise ValueError(f'the state pools {sorted(pools)} are not the power model pools {sorted(capacity)}')
    seen = set()
    for job in [j for _, j in state.running] + list(state.held) + list(state.waiting) + incoming:
        if job.job_id in seen:
            raise ValueError(f'job id {job.job_id!r} appears more than once')
        seen.add(job.job_id)
    for job in incoming:
        if not now <= job.submit_s < end_s:
            raise ValueError(f'job {job.job_id!r}: submit_s {job.submit_s} is outside this interval [{now}, {end_s})')
        if job.pool not in capacity:
            raise ValueError(f'job {job.job_id!r}: pool {job.pool!r} is not a facility pool {sorted(capacity)}')
        if job.units_milli > capacity[job.pool]:
            raise ValueError(f'job {job.job_id!r} needs {job.units_milli / 1000:g} units, but pool {job.pool!r} has '
                             f'{capacity[job.pool] / 1000:g}')
    held_ids = {job.job_id for job in state.held}
    unknown = [job_id for job_id in decision.release if job_id not in held_ids]
    if unknown or len(set(decision.release)) != len(decision.release):
        raise ValueError(f'release must name distinct held jobs; not held: {unknown}')
    known = held_ids | {job.job_id for job in state.waiting} | {job.job_id for job in incoming}
    unknown = sorted(set(decision.hold) - known)
    if unknown:
        raise ValueError(f'hold names jobs that are neither waiting, held nor arriving: {unknown}')


def advance(state: EngineState, arrivals: Sequence[Job], decision: Decision, end_s: int, power: PowerModel, *,
            episode_end_s: int | None) -> tuple[IntervalResult, EngineState]:
    """Run the interval [``state.now_s``, ``end_s``) and return its result and the state at ``end_s``."""
    incoming = sorted(arrivals, key=release_key)
    _check(state, incoming, decision, end_s, power)
    now, capacity = state.now_s, power.units_milli
    busy = dict(state.busy_milli)
    running = [(end, job.job_id, job) for end, job in state.running]
    held, waiting = list(state.held), list(state.waiting)
    gone: set[str] = set()                  # held jobs started or released here; dropped from ``held`` at the end
    due = [job for job in held if job.latest_start_s <= now]                              # release order
    pending = [(job.latest_start_s, release_key(job), job) for job in held if job.latest_start_s > now]
    heapq.heapify(pending)                  # held jobs not yet due; ids are unique, so jobs are never compared
    running_uw = sum(round(job.power_w * _MICRO) for _, _, job in running)
    arrivals_at: dict[int, list[Job]] = {}
    for job in incoming:
        arrivals_at.setdefault(job.submit_s, []).append(job)
    arrival_seconds = sorted(arrivals_at)
    started, guard_started, newly_held, released, completed = [], [], [], [], []
    longest_wait, energy, max_w = 0, 0.0, None

    def fits(job: Job) -> bool:
        return busy[job.pool] + job.units_milli <= capacity[job.pool]

    def start(job: Job, s: int) -> None:
        nonlocal running_uw
        busy[job.pool] += job.units_milli
        bisect.insort(running, (s + job.runtime_s, job.job_id, job))
        running_uw += round(job.power_w * _MICRO)
        started.append(job.job_id)

    def hold(job: Job) -> None:
        bisect.insort(held, job, key=release_key)
        heapq.heappush(pending, (job.latest_start_s, release_key(job), job))
        newly_held.append(job.job_id)

    s, next_arrival = now, 0
    while True:
        done = 0                                                                         # 1. completions
        while done < len(running) and running[done][0] <= s:
            _, job_id, job = running[done]
            busy[job.pool] -= job.units_milli
            running_uw -= round(job.power_w * _MICRO)
            completed.append(job_id)
            done += 1
        del running[:done]
        while pending and pending[0][0] <= s:                                            # held jobs now due
            job = heapq.heappop(pending)[2]
            if job.job_id not in gone:
                bisect.insort(due, job, key=release_key)
        claims = set()                                                                   # 2. guard
        if due:
            kept = []
            for job in due:
                if job.pool not in claims and fits(job):
                    gone.add(job.job_id)
                    start(job, s)
                    guard_started.append(job.job_id)
                else:
                    claims.add(job.pool)
                    kept.append(job)
            due = kept
        if s == now:                                                                     # 3. release, then hold
            if decision.release:
                by_id, guarded = {job.job_id: job for job in held}, set(guard_started)
                for job_id in decision.release:
                    if job_id in guarded:
                        continue
                    job = by_id[job_id]
                    if job.pool in claims or not fits(job):
                        break
                    gone.add(job_id)
                    start(job, s)
                    released.append(job_id)
            if decision.hold:
                kept = []
                for job in waiting:
                    if job.job_id in decision.hold and holdable(job, episode_end_s) and job.latest_start_s > s:
                        hold(job)
                    else:
                        kept.append(job)
                waiting = kept
        arriving = arrivals_at.get(s, ())                                                # 4. arrivals
        for job in arriving:
            if (holdable(job, episode_end_s) and job.latest_start_s > s
                    and (job.job_id in decision.hold or job.pool in claims)):
                hold(job)
            else:
                bisect.insort(waiting, job, key=release_key)
        if s == now or done or arriving:                     # 5. first fit; nothing else can free or add a job
            free = sum(capacity[pool] - busy[pool] for pool in capacity if pool not in claims)
            kept = []
            for index, job in enumerate(waiting):
                if free <= 0:                                # no unit left anywhere: nothing behind can start
                    kept.extend(waiting[index:])
                    break
                if job.pool not in claims and fits(job):
                    start(job, s)
                    free -= job.units_milli
                    longest_wait = max(longest_wait, s - job.submit_s)
                else:
                    kept.append(job)
            waiting = kept

        while next_arrival < len(arrival_seconds) and arrival_seconds[next_arrival] <= s:
            next_arrival += 1
        following = [end_s]
        if next_arrival < len(arrival_seconds):
            following.append(arrival_seconds[next_arrival])
        if running:
            following.append(running[0][0])
        while pending and pending[0][2].job_id in gone:                  # released at now_s
            heapq.heappop(pending)
        if pending:                                                    # after the guard, every pending one is > s
            following.append(pending[0][0])
        nxt = min(following)
        p = power.it_w(busy, running_uw / _MICRO)
        energy += p * (nxt - s)
        max_w = p if max_w is None else max(max_w, p)
        if nxt >= end_s:
            break
        s = nxt

    if gone:
        held = [job for job in held if job.job_id not in gone]
    for job in waiting:
        longest_wait = max(longest_wait, end_s - job.submit_s)
    result = IntervalResult(energy_j=energy, avg_w=energy / (end_s - now), max_w=max_w, started=tuple(started),
                            guard_started=tuple(guard_started), held=tuple(newly_held), released=tuple(released),
                            completed=tuple(completed), longest_capacity_wait_s=longest_wait)
    nxt_state = EngineState(now_s=end_s, busy_milli=tuple(sorted(busy.items())),
                            running=tuple((end, job) for end, _, job in running), held=tuple(held),
                            waiting=tuple(waiting))
    return result, nxt_state
