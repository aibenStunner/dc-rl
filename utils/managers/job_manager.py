"""The job workload manager (design 9.4, 9.9 and 9.12): one portion of a prepared job dataset on the simulator calendar.

It loads the configured portion once, checks it against the manifest, scales it to the facility, and serves the jobs
of any window of simulator seconds. It also keeps the episode's engine state: ``reset`` warm-starts it, ``commit``
runs one interval under the workload agent's decision, and ``step`` moves to the next interval.

Calendar. Simulator second t reads portion second ``t mod L``, where L is the portion length, a whole number of weeks.
Portion second 0 is the week anchor and sits on simulator day 0, 00:00, so hour of day and day of week are kept on
every lap. A job of lap ``n = t // L`` gets the id ``f"{job_id}@{n}"``.

Scaling, per pool. r = facility units / ``trace_units``, and ``copies = ceil(r)``. Copy k is the portion shifted by
``k * (weeks // copies)`` whole weeks, modulo L, with the id suffix ``#k`` (copy 0 keeps the id). When r is not an
integer, the last copy keeps a job only if the first 8 bytes of ``sha256(f"{job_id}#{k}")``, big-endian, are below
``(r - floor(r)) * 2**64``. A generated dataset is never scaled.

The as-scheduled fraction of an interval is its average IT power with no job held, ``plan(Decision())``, divided by
``power.design_w``. Dry runs use ``episode_end_s=None``, so they hold nothing.
"""
import hashlib
import io
import math
import re
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

import numpy as np

from envs.job_engine import INTERVAL_S, Decision, EngineState, IntervalResult, Job, advance, empty_state, \
    holdable, release_key
from utils.jobs.config import JOB_SOURCES, JobsConfig
from utils.jobs.power import PowerModel
from utils.jobs.schema import DAY_S, MIN_PORTION_WEEKS, WEEK_S, read_manifest, read_portion

JOB_DATA_DIR = Path(__file__).resolve().parents[2] / 'data' / 'Workload'

_KIND_OF_SOURCE = {'job_trace': 'trace', 'job_generator': 'generator'}
_MONTH_DAYS = 31
_WARM_CACHE_SIZE = 32
_YEAR_S = 365 * DAY_S
_INTERVALS_PER_DAY = DAY_S // INTERVAL_S


def _milli(units) -> int:
    return int(round(float(units) * 1000))


def _first(bad) -> int:
    return int(np.flatnonzero(np.asarray(bad))[0])


class JobWorkloadManager:
    """One portion of a job dataset, scaled to the facility, on the simulator calendar."""

    n_intervals = 35_040

    def __init__(self, jobs: JobsConfig, power: PowerModel, *, source: str):
        if source not in JOB_SOURCES:
            raise ValueError(f'workload.source must be a job source {JOB_SOURCES} for the job workload manager, '
                             f'not {source!r}')
        facility = {pool: _milli(units) for pool, units in jobs.pools.items()}
        if facility != dict(power.units_milli):
            raise ValueError(f'jobs.pools {dict(jobs.pools)} do not match the power model units '
                             f'{ {pool: milli / 1000 for pool, milli in power.units_milli.items()} }')
        self.power = power
        self.pool_units = MappingProxyType({pool: float(units) for pool, units in jobs.pools.items()})
        self._warmup_days = jobs.warmup_days
        data_dir = JOB_DATA_DIR
        manifest = read_manifest(data_dir / jobs.dataset)
        if manifest.kind != _KIND_OF_SOURCE[source]:
            raise ValueError(f'workload.source {source!r} reads a {_KIND_OF_SOURCE[source]!r} dataset, but the '
                             f'manifest kind is {manifest.kind!r}')
        self._length, data = self._read_portion(data_dir, jobs.portion_file, manifest)
        self._load(read_portion(io.BytesIO(data)), manifest, facility)
        self.interval: tuple[int, int] | None = None
        self.state: EngineState | None = None
        self.wraps = 0
        self._start_lap = 0
        self._fraction: float | None = None
        self._warm: OrderedDict = OrderedDict()

    # --- loading ------------------------------------------------------------------------------------------------

    def _read_portion(self, data_dir: Path, portion_file: str, manifest) -> tuple[int, bytes]:
        """The portion's length and bytes, checked against the manifest. A held-out portion is never named here."""
        training = portion_file == manifest.training['file']
        if training:
            length, expected = manifest.training['length_s'], manifest.training['sha256']
        else:
            match = re.fullmatch(re.escape(manifest.dataset_id) + r'-h-([0-9a-f]{12})\.csv\.gz', portion_file)
            if match is None:
                raise ValueError(f'jobs.portion_file is neither the training portion of dataset '
                                 f'{manifest.dataset_id!r} nor named like one of its held-out portions '
                                 f'({manifest.dataset_id}-h-<12 hex digits>.csv.gz)')
            length, expected = manifest.heldout_length_s, match.group(1)
        # Spec 9.10: a portion of a year or more (the generator's) maps by second of the year, so it needs whole days
        # only; a shorter one (a trace) loops by whole weeks, which keeps the day of week across laps.
        if not (isinstance(length, int) and not isinstance(length, bool)) or (
                length % DAY_S if length >= _YEAR_S else length % WEEK_S):
            raise ValueError(f'the portion length {length!r} s is neither whole weeks nor, at 365 days or more, '
                             f'whole days; a portion must be at least {MIN_PORTION_WEEKS} whole weeks')
        if length < MIN_PORTION_WEEKS * WEEK_S:
            raise ValueError(f'the portion is {length // WEEK_S} weeks long; it must be at least {MIN_PORTION_WEEKS} '
                             f'whole weeks')
        if length < (_MONTH_DAYS + self._warmup_days) * DAY_S:
            raise ValueError(f'the portion is {length // DAY_S} days long; it must cover {_MONTH_DAYS} days plus the '
                             f'{self._warmup_days}-day warm-up ({_MONTH_DAYS + self._warmup_days} days), or an '
                             f'episode would wrap')
        data = (data_dir / portion_file).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if training and digest != expected:
            raise ValueError(f"the training portion SHA-256 {digest} is not the manifest's {expected}")
        if not training and not digest.startswith(expected):
            raise ValueError('the held-out portion SHA-256 does not start with the 12 hex digits in its name')
        return length, data

    def _load(self, table, manifest, facility: dict[str, int]) -> None:
        power, length = self.power, self._length
        ids = table['job_id'].to_numpy(dtype=object)
        marked = table['job_id'].str.contains('[@#]', regex=True)
        if marked.any():
            raise ValueError(f"job ids may not hold '@' or '#', which mark laps and copies; first: "
                             f"{ids[_first(marked)]!r}")
        submit = table['submit_s'].to_numpy(dtype=np.int64)
        if (submit >= length).any():
            i = _first(submit >= length)
            raise ValueError(f"job {ids[i]!r} is submitted at {submit[i]} s, outside the portion's {length} s")
        pool_s, type_s = table['pool'], table['type']
        bad = ~pool_s.isin(list(facility))
        if bad.any():
            i = _first(bad)
            raise ValueError(f'job {ids[i]!r} is in pool {pool_s.iloc[i]!r}, which the facility does not have '
                             f'({sorted(facility)})')
        bad = ~type_s.isin(list(power.active_w))
        if bad.any():
            raise ValueError(f'job type {type_s.iloc[_first(bad)]!r} has no power figure in the power table')
        bad = type_s.map(dict(power.type_pool)) != pool_s
        if bad.any():
            i = _first(bad)
            raise ValueError(f'job {ids[i]!r} of type {type_s.iloc[i]!r} is in pool {pool_s.iloc[i]!r}, but the power '
                             f'table puts that type in pool {power.type_pool[type_s.iloc[i]]!r}')
        units = np.round(table['units'].to_numpy(dtype=float) * 1000.0).astype(np.int64)
        capacity = pool_s.map(facility).to_numpy(dtype=np.int64)
        if (units > capacity).any():
            i = _first(units > capacity)
            raise ValueError(f'job {ids[i]!r} needs {units[i] / 1000:g} units in pool {pool_s.iloc[i]!r}, which has '
                             f'{capacity[i] / 1000:g}')
        pools, types = pool_s.to_numpy(dtype=object), type_s.to_numpy(dtype=object)
        scale = table['power_scale'].to_numpy(dtype=float)
        watts = np.array([power.job_w(types[i], int(units[i]), float(scale[i])) for i in range(len(table))],
                         dtype=float)

        weeks = length // WEEK_S
        rows, seconds, names = [], [], []
        for pool, facility_milli in sorted(facility.items()):
            if pool not in manifest.trace_units:
                raise ValueError(f'the dataset trace_units has no pool {pool!r}')
            trace_milli = _milli(manifest.trace_units[pool])
            if trace_milli <= 0:
                raise ValueError(f'the dataset trace_units for pool {pool!r} must be above 0')
            r = Fraction(facility_milli, trace_milli)
            if manifest.kind == 'generator' and r != 1:
                raise ValueError(f'a generated dataset is never scaled, so jobs.pools must equal its trace_units: '
                                 f'pools {pool}: {facility_milli / 1000:g} units, trace_units {pool}: '
                                 f'{trace_milli / 1000:g} units')
            copies = math.ceil(r)
            if copies > weeks:
                raise ValueError(f'pool {pool!r} scales the trace by {float(r):g}, which needs {copies} copies of the '
                                 f'portion, but it has only {weeks} whole weeks')
            in_pool = np.flatnonzero(pools == pool)
            fraction = r - math.floor(r)
            for k in range(copies):
                kept = in_pool
                if k == copies - 1 and fraction:
                    threshold = fraction.numerator * 2 ** 64
                    kept = np.array([i for i in in_pool
                                     if int.from_bytes(hashlib.sha256(f'{ids[i]}#{k}'.encode()).digest()[:8], 'big')
                                     * fraction.denominator < threshold], dtype=np.int64)
                rows.append(kept)
                seconds.append((submit[kept] + k * (weeks // copies) * WEEK_S) % length)
                names.append(ids[kept] if k == 0 else np.array([f'{job_id}#{k}' for job_id in ids[kept]], dtype=object))

        rows, seconds, names = np.concatenate(rows), np.concatenate(seconds), np.concatenate(names)
        order = np.lexsort((names.astype(str), seconds))                # by portion second, then id
        rows = rows[order]
        self._second, self._ids = seconds[order].astype(np.int64), names[order]
        self._runtime = table['runtime_s'].to_numpy(dtype=np.int64)[rows]
        self._priority = table['priority_class'].to_numpy(dtype=np.int64)[rows]
        self._deferrable = table['deferrable'].to_numpy(dtype=bool)[rows]
        self._delay = table['max_delay_s'].to_numpy(dtype=np.int64)[rows]
        self._units, self._watts, self._pools = units[rows], watts[rows], pools[rows]

    # --- the calendar -------------------------------------------------------------------------------------------

    def arrivals(self, start_s: int, end_s: int) -> tuple[Job, ...]:
        """The jobs submitted in simulator seconds [``start_s``, ``end_s``), by submit second, then id."""
        if end_s < start_s:
            raise ValueError(f'end_s {end_s} is before start_s {start_s}')
        if end_s == start_s:
            return ()
        length, found = self._length, []
        for lap in range(start_s // length, (end_s - 1) // length + 1):
            base = lap * length
            lo = int(np.searchsorted(self._second, max(start_s - base, 0), side='left'))
            hi = int(np.searchsorted(self._second, min(end_s - base, length), side='left'))
            if lo == hi:
                continue
            window = slice(lo, hi)
            for p, job_id, runtime, pool, units, priority, deferrable, delay, watts in zip(
                    self._second[window].tolist(), self._ids[window].tolist(), self._runtime[window].tolist(),
                    self._pools[window].tolist(), self._units[window].tolist(), self._priority[window].tolist(),
                    self._deferrable[window].tolist(), self._delay[window].tolist(), self._watts[window].tolist()):
                submit = base + p
                found.append(Job(job_id=f'{job_id}@{lap}', submit_s=submit, runtime_s=runtime, pool=pool,
                                 units_milli=units, priority_class=priority, deferrable=deferrable,
                                 latest_start_s=submit + delay, power_w=watts))
        return tuple(found)

    # --- the episode --------------------------------------------------------------------------------------------

    def _warm_state(self, t: int) -> EngineState:
        """The state at second ``t`` after the warm-up: ``warmup_days`` of intervals under ``Decision()``. Cached;
        states are immutable."""
        if t in self._warm:
            self._warm.move_to_end(t)
            return self._warm[t]
        at = t - self._warmup_days * DAY_S
        state = empty_state(at, self.power.units_milli)
        for _ in range(self._warmup_days * _INTERVALS_PER_DAY):
            _, state = self._scheduled(state, at, at + INTERVAL_S)
            at += INTERVAL_S
        self._warm[t] = state
        if len(self._warm) > _WARM_CACHE_SIZE:
            self._warm.popitem(last=False)
        return state

    def _scheduled(self, state: EngineState, start: int, end: int) -> tuple[IntervalResult, EngineState]:
        return advance(state, self.arrivals(start, end), Decision(), end, self.power, episode_end_s=None)

    def _require_reset(self) -> None:
        if self.interval is None:
            raise ValueError('call reset() first')

    def _require_open(self) -> None:
        self._require_reset()
        if self.state.now_s != self.interval[0]:
            raise ValueError('this interval is already committed; call step() first')

    def reset(self, init_day: int, init_hour: float) -> float:
        """Warm-start at day ``init_day``, hour ``init_hour``; return this interval's as-scheduled fraction."""
        t = int(init_day) * DAY_S + int(round(init_hour * 3600))
        self.state = self._warm_state(t)
        self.interval = (t, t + INTERVAL_S)
        self._start_lap = t // self._length
        self.wraps = 0
        self._fraction = self._scheduled(self.state, *self.interval)[0].avg_w / self.power.design_w
        return self._fraction

    def plan(self, decision: Decision, *, episode_end_s: int | None) -> tuple[IntervalResult, EngineState]:
        """Run this interval under ``decision`` and keep nothing."""
        self._require_open()
        start, end = self.interval
        return advance(self.state, self.arrivals(start, end), decision, end, self.power, episode_end_s=episode_end_s)

    def commit(self, decision: Decision, *, episode_end_s: int) -> IntervalResult:
        """Run this interval under ``decision`` and keep its end state. Once per interval."""
        result, self.state = self.plan(decision, episode_end_s=episode_end_s)
        return result

    def step(self) -> float:
        """Move to the next interval and return its as-scheduled fraction. This interval must be committed."""
        self._require_reset()
        if self.state.now_s != self.interval[1]:
            raise ValueError("step() needs this interval's commit first")
        end = self.interval[1]
        self.interval = (end, end + INTERVAL_S)
        self.wraps = end // self._length - self._start_lap
        self._fraction = self._scheduled(self.state, *self.interval)[0].avg_w / self.power.design_w
        return self._fraction

    def get_current_workload(self) -> float:
        """This interval's as-scheduled fraction."""
        self._require_reset()
        return self._fraction

    def get_next_workload(self) -> float:
        """The next interval's as-scheduled fraction: this interval as committed (as scheduled if it is not yet),
        then the next one as scheduled. Changes nothing."""
        self._require_reset()
        start, end = self.interval
        state = self.state
        if state.now_s == start:
            state = self._scheduled(state, start, end)[1]
        return self._scheduled(state, end, end + INTERVAL_S)[0].avg_w / self.power.design_w

    def candidates(self, episode_end_s: int | None) -> tuple[Job, ...]:
        """The jobs the agent may hold this interval, in hold order (lowest priority, then newest, first): this
        interval's deferrable, holdable arrivals, and the waiting ones still before their latest start."""
        self._require_open()
        start, end = self.interval
        jobs = [job for job in self.arrivals(start, end) if holdable(job, episode_end_s)]
        jobs += [job for job in self.state.waiting if holdable(job, episode_end_s) and job.latest_start_s > start]
        return tuple(sorted(jobs, key=release_key, reverse=True))
