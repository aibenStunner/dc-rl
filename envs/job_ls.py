"""The workload agent's job actions (design 9.6 to 9.8): ``JobLoadEnv``, the job-mode twin of ``CarbonLoadEnv``.

It has the same spaces, the same three actions, the same peak context and every ``ls_*`` info key, filled in job
units. A job's share is its units divided by its pool's facility units; one unit-percent is 100 x share.

- Action 0 (defer). ``legacy`` holds every candidate. ``peak_limit`` holds the smallest prefix, in hold order, whose
  dry run keeps ``power_kw(avg IT W) - pv_kw <= theta_kw``, or every candidate if holding them all does not; nothing
  when the context says holds are blocked.
- Action 1 (run). Holds and releases nothing.
- Action 2 (drain). ``legacy`` releases every held job in release order. ``peak_limit`` releases the largest
  release-order prefix that meets the cap, or none if releasing none does not.

The candidates are the manager's: this interval's deferrable, holdable arrivals and deferrable, holdable
capacity-waiting jobs, in hold order (lowest priority, then newest, first). The capped searches bisect the count
(design 9.6, amended 2026-12-22): at most 2 + ceil(log2 N) dry runs for N candidates. When holding one more job never
raises facility power, that is the linear scan's answer. Power need not fall with the count, since a hold can free
units a larger waiting job then takes; there the answer is still a count that meets the cap beside one that does not,
or an end, but it can be a different such count than a linear scan's first.

The queue and age slots describe held jobs only. Capacity-waiting jobs are the facility being full, not the agent's
choice; they appear in ``ls_job_capacity_waiting_units`` and nowhere else. Ages are taken at the decision time (the
interval start), as ``CarbonLoadEnv`` takes them, and a job held inside the interval reads age 0.
"""
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.job_engine import Decision
from utils.jobs.schema import MAX_PRIORITY_CLASSES

MODES = ('legacy', 'peak_limit')
_SLOT_CLIP = 2.0


class JobLoadEnv(gym.Env):
    """The workload agent's environment in job modes, on a ``JobWorkloadManager``."""

    def __init__(self, manager, *, mode: str):
        if mode not in MODES:
            raise ValueError(f"mode must be 'legacy' or 'peak_limit', not {mode!r}")
        self.manager, self.mode = manager, mode
        self.observation_space = spaces.Box(low=-2.0, high=2.0, shape=(40,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        self._pool_milli = dict(manager.power.units_milli)
        self.n_pools = len(self._pool_milli)
        self.queue_max_len = 100 * self.n_pools
        self._bounds: tuple[int, int] | None = None
        # The last step's interval-average IT watts, the engine's own figure, for the cooling model; None until a step.
        self.delivered_it_w: float | None = None
        self.workload = 0.0
        self.current_day, self.current_hour = 0, 0.0

    # --- inputs -------------------------------------------------------------------------------------------------

    def set_episode_bounds(self, start_s: int, end_s: int) -> None:
        """The episode's first and end simulator seconds. A job is held only if it can finish by ``end_s``."""
        if not end_s > start_s:
            raise ValueError(f'the episode end {end_s} must be after its start {start_s}')
        self._bounds = (int(start_s), int(end_s))

    def update_workload(self, workload) -> None:
        """This interval's as-scheduled IT fraction, as ``SustainDC`` passes it. Kept for parity; the info reads the
        manager directly."""
        value = float(workload)
        if not (math.isfinite(value) and value >= 0.0):
            raise ValueError(f'the workload must be a finite fraction at least 0, not {workload!r}')
        self.workload = value

    def update_current_date(self, current_day, current_hour) -> None:
        self.current_day, self.current_hour = current_day, current_hour

    def _episode_end(self) -> int:
        if self._bounds is None:
            raise ValueError('call set_episode_bounds(start_s, end_s) first')
        return self._bounds[1]

    @staticmethod
    def _action(action) -> int:
        value = np.asarray(action).reshape(-1)
        if value.size != 1 or value[0] not in (0, 1, 2):
            raise ValueError(f'action must be 0, 1 or 2, not {action!r}')
        return int(value[0])

    def _check_context(self, peak_context) -> None:
        if self.mode == 'legacy' and peak_context is not None:
            raise ValueError('legacy mode takes no peak_context')
        if self.mode == 'peak_limit' and peak_context is None:
            raise ValueError('peak_limit mode needs a peak_context')

    # --- decisions ----------------------------------------------------------------------------------------------

    def _within_cap(self, decision: Decision, peak_context: dict, end: int) -> bool:
        result, _ = self.manager.plan(decision, episode_end_s=end)
        return peak_context['power_kw'](result.avg_w) - peak_context['pv_kw'] <= peak_context['theta_kw']

    def decision_for(self, action: int, peak_context: dict | None) -> Decision:
        """The decision ``action`` delivers this interval. Pure: it only dry-runs the manager."""
        action = self._action(action)
        self._check_context(peak_context)
        end = self._episode_end()
        if action == 1:
            return Decision()
        if action == 0:
            if peak_context is not None and bool(peak_context['defer_blocked']):
                return Decision()
            order = [job.job_id for job in self.manager.candidates(end)]                 # hold order
            if peak_context is None:
                return Decision(hold=frozenset(order))
            count = self._capped_count(
                len(order), lambda k: self._within_cap(Decision(hold=frozenset(order[:k])), peak_context, end),
                fewest=True)
            return Decision(hold=frozenset(order[:count]))
        order = [job.job_id for job in self.manager.state.held]                           # release order
        if peak_context is None:
            return Decision(release=tuple(order))
        count = self._capped_count(
            len(order), lambda k: self._within_cap(Decision(release=tuple(order[:k])), peak_context, end),
            fewest=False)
        return Decision(release=tuple(order[:count]))

    @staticmethod
    def _capped_count(n: int, meets, *, fewest: bool) -> int:
        """The count a capped search delivers, of ``0..n``, by bisection. ``fewest`` (defer) wants the fewest holds
        that meet the cap, else ``n``; otherwise (drain) the most releases that meet it, else 0.

        It tries the wanted end, then the other end, then halves the gap between a count that meets the cap and one
        that does not. The answer meets the cap and its neighbour towards the wanted end does not, or it is an end.
        At most ``2 + ceil(log2 n)`` dry runs; when the counts that meet the cap are all those past one count, the
        answer is the one a linear scan from the wanted end finds."""
        if n == 0:
            return 0
        wanted, other = (0, n) if fewest else (n, 0)
        if meets(wanted):
            return wanted
        if not meets(other):
            return n if fewest else 0
        good, bad = other, wanted
        while abs(good - bad) > 1:
            mid = (good + bad) // 2
            if meets(mid):
                good = mid
            else:
                bad = mid
        return good

    def planned_noop_kw(self, peak_context: dict) -> float:
        """Facility power (kW) of this interval run as scheduled (action 1, after the guard). Changes nothing."""
        result, _ = self.manager.plan(Decision(), episode_end_s=self._episode_end())
        return peak_context['power_kw'](result.avg_w)

    def peak_cap_action(self, peak_context: dict) -> int:
        """The no-training peak-cap rule: 0 defer over the cap unless holds are blocked, else 2 drain while any job is
        held, else 1 run as scheduled. Changes nothing."""
        planned_kw = self.planned_noop_kw(peak_context)
        if planned_kw - peak_context['pv_kw'] > peak_context['theta_kw'] and not bool(peak_context['defer_blocked']):
            return 0
        if self.manager.state.held:
            return 2
        return 1

    def holds_blocked(self) -> bool:
        """True when no candidate of this interval may be held."""
        return not self.manager.candidates(self._episode_end())

    # --- slots and info -----------------------------------------------------------------------------------------

    def _milli_by_pool(self, jobs) -> dict[str, int]:
        by_pool = dict.fromkeys(self._pool_milli, 0)
        for job in jobs:
            by_pool[job.pool] += job.units_milli
        return by_pool

    def _unit_percent(self, jobs) -> float:
        return sum(100.0 * milli / self._pool_milli[pool] for pool, milli in self._milli_by_pool(jobs).items())

    def _share_slot(self, jobs) -> float:
        share = sum(milli / self._pool_milli[pool] for pool, milli in self._milli_by_pool(jobs).items())
        return min(share / self.n_pools, _SLOT_CLIP)

    def _slots(self, held, at: int):
        """Queue fraction, oldest and average wait / max delay, and the five priority-class slots of ``held``."""
        queue = self._share_slot(held)
        histogram = np.array([self._share_slot([job for job in held if job.priority_class == cls])
                              for cls in range(MAX_PRIORITY_CLASSES)], dtype=float)
        ratios = [min(max(at - job.submit_s, 0) / (job.latest_start_s - job.submit_s), _SLOT_CLIP) for job in held]
        weights = [job.units_milli / self._pool_milli[job.pool] for job in held]
        oldest = max(ratios, default=0.0)
        average = sum(w * r for w, r in zip(weights, ratios)) / sum(weights) if held else 0.0
        return queue, oldest, average, histogram

    def _job_info(self, *, started=0, held=0, released=0, completed=0, overdue=(), longest_wait_s=0, energy_j=0.0,
                  avg_w=0.0, max_w=0.0) -> dict:
        state = self.manager.state
        return {
            'ls_job_started': started,
            'ls_job_held': held,
            'ls_job_released': released,
            'ls_job_completed': completed,
            'ls_job_overdue': len(overdue),
            'ls_job_capacity_waiting_units': sum(job.units_milli for job in state.waiting) / 1000,
            'ls_job_longest_capacity_wait_s': longest_wait_s,
            'ls_job_it_energy_kwh': energy_j / 3.6e6,
            'ls_job_it_avg_kw': avg_w / 1e3,
            'ls_job_it_max_kw': max_w / 1e3,
            'ls_job_busy_units': {pool: milli / 1000 for pool, milli in state.busy_milli},
            'ls_job_wraps': self.manager.wraps,
        }

    @staticmethod
    def _state(workload, queue, oldest, average, histogram) -> np.ndarray:
        return np.asarray(np.hstack(([workload, queue, oldest, average], histogram)), dtype=np.float32)

    # --- episode ------------------------------------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        """The state and info at the manager's current interval (after its reset and warm-up)."""
        self.delivered_it_w = None
        manager = self.manager
        start = manager.interval[0]
        held = manager.state.held
        queue, oldest, average, histogram = self._slots(held, start)
        scheduled = manager.get_current_workload()
        overdue = [job for job in held if job.latest_start_s < start]
        info = {
            'ls_original_workload': scheduled,
            'ls_shifted_workload': scheduled,
            'action': 0,
            'info_load_left': 0,
            'ls_queue_max_len': self.queue_max_len,
            'ls_tasks_dropped': 0,
            'ls_tasks_in_queue': self._unit_percent(held),
            'ls_norm_tasks_in_queue': queue,
            'ls_tasks_processed': 0.0,
            'ls_enforced': False,
            'ls_oldest_task_age': oldest,
            'ls_average_task_age': average,
            'ls_overdue_penalty': self._unit_percent(overdue),
            'ls_task_age_histogram': histogram,
            **self._job_info(overdue=overdue),
        }
        return self._state(scheduled, queue, oldest, average, histogram), info

    def step(self, action, workload_rest_day=0, peak_context=None):
        """Commit this interval through the manager once, under the decision ``action`` delivers."""
        action = self._action(action)
        self._check_context(peak_context)
        end = self._episode_end()
        manager = self.manager
        start, stop = manager.interval
        before = manager.state
        scheduled = manager.get_current_workload()
        decision = self.decision_for(action, peak_context)
        known = {job.job_id: job for job in (*manager.arrivals(start, stop), *before.waiting, *before.held)}
        overdue = [job for job in before.held if job.latest_start_s < start]
        result = manager.commit(decision, episode_end_s=end)
        self.delivered_it_w = result.avg_w
        held = manager.state.held
        queue, oldest, average, histogram = self._slots(held, start)
        delivered = result.avg_w / manager.power.design_w
        started = [known[job_id] for job_id in result.started]
        processed = self._unit_percent(started)
        info = {
            'ls_original_workload': scheduled,
            'ls_shifted_workload': delivered,
            'ls_action': action,
            'ls_norm_load_left': 0,
            'ls_unasigned_day_load_left': 0,
            'ls_penalty_flag': 0,
            'ls_queue_max_len': self.queue_max_len,
            'ls_tasks_in_queue': self._unit_percent(held),
            'ls_norm_tasks_in_queue': queue,
            'ls_tasks_dropped': 0,
            'ls_current_hour': self.current_hour,
            'ls_tasks_processed': processed,
            'ls_enforced': bool(result.guard_started),
            'ls_oldest_task_age': oldest,
            'ls_average_task_age': average,
            'ls_overdue_penalty': self._unit_percent(overdue),
            'ls_computed_tasks': processed,
            'ls_task_age_histogram': histogram,
            **self._job_info(started=len(result.started), held=len(result.held), released=len(result.released),
                             completed=len(result.completed), overdue=overdue,
                             longest_wait_s=result.longest_capacity_wait_s, energy_j=result.energy_j,
                             avg_w=result.avg_w, max_w=result.max_w),
        }
        if peak_context is not None:
            deferred = [known[job_id] for job_id in result.held if job_id in decision.hold]
            swapped = [known[job_id] for job_id in result.held if job_id not in decision.hold]
            released = [known[job_id] for job_id in result.released]
            guard = [known[job_id] for job_id in result.guard_started]
            info.update({
                'ls_peak_limit_requested_action': action,
                'ls_peak_limit_delivered_action': 0 if deferred else (2 if released else 1),
                'ls_peak_limit_deferred': self._unit_percent(deferred),
                'ls_peak_limit_drained': self._unit_percent(released),
                'ls_peak_limit_swapped': self._unit_percent(swapped),
                'ls_peak_limit_guard_served': self._unit_percent(guard),
                'ls_peak_limit_guard_forced': int(bool(guard)),
                'ls_peak_limit_blocked': int(bool(peak_context['defer_blocked'])),
            })
        state = self._state(delivered, queue, oldest, average, histogram)
        return state, 0, False, False, info
