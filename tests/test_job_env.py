"""``SustainDC`` with a job source (job-level workload plan, Task 9).

The physics is the pipeline environment's; the workload is the synthetic six-week dataset of
``tests._job_fixtures.job_env_config``: a deferrable job every 900 s, each running 2 h on about 0.7 x 1/8 of the
facility's GPUs, so 8 jobs run at once. The power table is the shipped ``JOB_POWER_TABLE``. The utilization twin is
the pipeline environment unchanged apart from the workload flags under test.
"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests._harness import run_module_tests
from tests._job_fixtures import job_data_dir, job_env_config, matching_gpu_units, pipeline_physics
from tests._plant_month import canonical, pipeline_env_args
from sustaindc_env import SustainDC
from harl.envs.sustaindc.sustaindc_ptzoo import SustainDCPettingZooEnv

DAY, HOUR, INTERVAL = 86_400, 3_600, 900
WEEK = 7 * DAY
LENGTH = 6 * WEEK
LS_DC_NOOP = {'agent_ls': 1, 'agent_dc': 1}
NOOP = {**LS_DC_NOOP, 'agent_bat': 2}


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _workload(observe):
    return {'observe_peak_context': observe, 'peak_context_with_learned_cooling': observe}


def _utilization_twin(observe):
    args = pipeline_env_args()
    args['workload'] = {**args['workload'], **_workload(observe)}
    return args


def _job_env(*, wrapper=SustainDC, **overrides):
    """A job-source env on its own dataset folder; the manager reads its files at construction, so the folder
    can go once the env exists."""
    with tempfile.TemporaryDirectory() as tmp, job_data_dir(tmp):
        return wrapper(job_env_config(tmp, **overrides))


def _job_id(t):
    """The id the manager gives the dataset job that arrives at simulator second ``t`` (a multiple of 900)."""
    return f'p{t % LENGTH // INTERVAL}@{t // LENGTH}'


def _spaces(env):
    def box(space):
        return (space.shape, str(space.dtype), space.low.tolist(), space.high.tolist())
    return ({name: box(space) for name, space in env.observation_spaces.items()},
            {name: space.n for name, space in env.action_spaces.items()},
            {name: box(space) for name, space in env.share_observation_space.items()})


def _run(env, *, day, hour=0, steps=4, seed=3):
    """Reset at (day, hour), then ``steps`` all-noop intervals; the canonical text of every output.

    The battery's reset info is left out of ``bat_avg_CI``: it reports the previous episode's carbon intensity until
    the first update, on the utilization path too, so it is not a property of the job workload.
    """
    obs = env.reset(seed=seed, options={'init_day': day, 'init_hour': hour})
    infos = {agent: ({k: v for k, v in value.items() if k != 'bat_avg_CI'} if agent == 'agent_bat' else value)
             for agent, value in env.infos.items()}
    rows = [canonical(obs), canonical(infos)]
    for _ in range(steps):
        env.begin_step(dict(LS_DC_NOOP))
        rows.append(canonical(env.step(dict(NOOP))))
    return rows


def test_spaces_equal_the_utilization_path_for_every_agent_and_the_critic():
    for observe in (False, True):
        job = _job_env(wrapper=SustainDCPettingZooEnv, workload=_workload(observe))
        twin = SustainDCPettingZooEnv(_utilization_twin(observe))
        assert _spaces(job) == _spaces(twin), observe
        assert job.observation_spaces['agent_ls'].shape == ((43,) if observe else (40,))


def test_full_allocation_is_within_two_percent_of_capacity_at_design_conditions():
    env = _job_env()
    meta = env.dc_env.sizing_metadata
    design_w = env.workload_m.power.design_w
    assert abs(design_w - meta['it_mw'] * 1e6) <= 1275.0 / 2
    env.dc_env.set_ambient_temp(meta['ambient_temperature_c'], meta['ambient_temperature_c'])
    env.dc_env.raw_curr_stpt = meta['crac_setpoint_c']
    facility_kw = env.dc_env.peek_job_power_kw(1, design_w, 1.0)
    assert abs(facility_kw - 10_000.0) <= 200.0, facility_kw


def test_a_mismatched_fleet_is_refused_naming_the_matching_unit_count():
    units = int(matching_gpu_units(pipeline_physics()))
    _expect(ValueError, f'matching unit counts are gpu: {units} units', _job_env, jobs={'pools': {'gpu': 100.0}})


def test_begin_step_then_step_runs_the_jobs_once():
    env = _job_env()
    env.reset(seed=0, options={'init_day': 31, 'init_hour': 0})
    manager = env.workload_m
    committed = []
    commit = manager.commit

    def counted(*args, **kwargs):
        committed.append(manager.interval)
        return commit(*args, **kwargs)

    manager.commit = counted
    start = 31 * DAY
    design_w = manager.power.design_w
    for k in range(4):
        env.begin_step(dict(LS_DC_NOOP))
        assert len(committed) == k + 1
        _, _, _, _, info = env.step(dict(NOOP))
        assert committed == [(start + i * INTERVAL, start + (i + 1) * INTERVAL) for i in range(k + 1)]
        assert manager.interval == (start + (k + 1) * INTERVAL, start + (k + 2) * INTERVAL)
        merged = info['agent_ls']
        assert merged['dc_ITE_total_power_kW'] == merged['ls_job_it_avg_kw']
        assert merged['dc_cpu_workload_fraction'] == min(1.0, merged['ls_shifted_workload'])
        assert env.ls_env.delivered_it_w / design_w == merged['ls_shifted_workload']
        assert merged['ls_job_started'] == 1 and merged['ls_job_completed'] == 1
    _expect(RuntimeError, 'begin_step', env.step, dict(NOOP))


def test_a_peak_context_peeks_each_it_power_once_and_a_new_context_peeks_again():
    env = _job_env()
    env.reset(seed=3, options={'init_day': 0, 'init_hour': 0})
    assert env.workload_config['mode'] == 'peak_limit'
    dc = env.dc_env
    design = env.workload_m.power.design_w
    original = dc.peek_job_power_kw
    peeks = []

    def counting(action, it_w, u_air):
        peeks.append(it_w)
        return original(action, it_w, u_air)

    dc.peek_job_power_kw = counting
    try:
        context = env._workload_peak_context(np.int64(2))
        first = context['power_kw'](0.4 * design)
        assert first == original(2, 0.4 * design, 0.4)
        assert context['power_kw'](0.4 * design) == first
        context['power_kw'](0.6 * design)
        assert len(peeks) == 2
        context['power_kw'](0.0)
        context['power_kw'](-0.0)
        assert len(peeks) == 4                                     # 0.0 and -0.0 are different inputs
        assert env._workload_peak_context(np.int64(2))['power_kw'](0.4 * design) == first
        assert len(peeks) == 5                                     # a new context peeks again
        assert env._workload_peak_context(np.int64(0))['power_kw'](0.4 * design) == original(0, 0.4 * design, 0.4)
    finally:
        del dc.peek_job_power_kw


def test_grouped_racks_and_cached_peeks_run_the_same_episode_as_the_per_rack_uncached_plant():
    import types
    from tests.test_job_dc_bridge import _one_rack_at_a_time
    actions = [tuple(int(a) for a in pair) for pair in np.random.default_rng(7).integers(0, 3, size=(192, 2))]
    runs, held = [], []
    for reference in (False, True):
        env = _job_env()
        if reference:
            env.dc_env._evaluate_plant_job = types.MethodType(_one_rack_at_a_time, env.dc_env)
            cached_context = env._workload_peak_context

            def uncached(dc_action, env=env, cached_context=cached_context):
                context = cached_context(dc_action)
                if context is not None:
                    context['power_kw'] = lambda it_w: env.dc_env.peek_job_power_kw(dc_action, it_w,
                                                                                     env._job_u_air(it_w))
                return context

            env._workload_peak_context = uncached
        rows = [canonical(env.reset(seed=3, options={'init_day': 0, 'init_hour': 0}))]
        for ls_action, dc_action in actions:
            env.begin_step({'agent_ls': ls_action, 'agent_dc': dc_action})
            rows.append(canonical(env.step({'agent_ls': ls_action, 'agent_dc': dc_action, 'agent_bat': 2})))
            held.append(len(env.ls_env.manager.state.held))
        runs.append(rows)
    assert max(held) > 0                                           # the cap scans ran over held jobs
    assert runs[0] == runs[1]


def test_reset_with_the_same_seed_and_options_is_identical():
    env, other = _job_env(), _job_env()
    first = _run(env, day=59)
    assert _run(env, day=59) == first
    assert _run(other, day=59) == first
    assert _run(env, day=31) != first


def test_the_week_phase_follows_the_job_timeline():
    env = _job_env()
    cos_i, sin_i = env.BAT_WEEK_IDX['week_phase_cos'], env.BAT_WEEK_IDX['week_phase_sin']
    for day in (0, 59, 181):
        obs = env.reset(seed=0, options={'init_day': day, 'init_hour': 0})
        t = day * DAY
        arrivals = env.workload_m.arrivals(*env.workload_m.interval)
        assert [job.job_id for job in arrivals] == [_job_id(t)], day
        portion_week_s = int(arrivals[0].job_id[1:].split('@')[0]) * INTERVAL % WEEK
        angle = 2.0 * math.pi * (portion_week_s / HOUR) / 168.0
        assert math.isclose(obs['agent_bat'][cos_i], math.cos(angle) * 0.5 + 0.5, abs_tol=1e-6), day
        assert math.isclose(obs['agent_bat'][sin_i], math.sin(angle) * 0.5 + 0.5, abs_tol=1e-6), day
    assert portion_week_s != 0


def test_info_carries_every_utilization_key():
    job = _job_env()
    twin = SustainDC(_utilization_twin(True))
    outputs = []
    for env in (job, twin):
        env.reset(seed=0, options={'init_day': 31, 'init_hour': 0})
        reset_infos = {agent: set(value) for agent, value in env.infos.items() if isinstance(value, dict)}
        env.begin_step(dict(LS_DC_NOOP))
        _, _, _, _, info = env.step(dict(NOOP))
        outputs.append((reset_infos, {agent: set(value) for agent, value in info.items()}))
    (job_reset, job_step), (twin_reset, twin_step) = outputs
    assert set(job_reset) == set(twin_reset) and set(job_step) == set(twin_step)
    for agent, keys in twin_reset.items():
        assert keys <= job_reset[agent], (agent, sorted(keys - job_reset[agent]))
    for agent, keys in twin_step.items():
        assert keys <= job_step[agent], (agent, sorted(keys - job_step[agent]))
    assert 'ls_job_it_avg_kw' in job_step['agent_bat']


def test_a_mid_day_episode_start_maps_and_warms_up_like_a_midnight_one():
    env = _job_env(episode_start_policy='legacy_random', days_per_episode=7, reward={'mode': 'legacy'})
    manager = env.workload_m
    for hour in (0, 13):
        env.reset(seed=0, options={'init_day': 100, 'init_hour': hour})
        t = 100 * DAY + hour * HOUR
        assert manager.interval == (t, t + INTERVAL), hour
        assert env.ls_env._bounds == (t, t + 7 * DAY), hour
        assert [job.job_id for job in manager.arrivals(*manager.interval)] == [_job_id(t)], hour
        # The job ending exactly at t is still listed; it completes at t and draws nothing after it.
        assert all(end >= t for end, _ in manager.state.running), hour
        running = sorted(job.job_id for end, job in manager.state.running if end > t)
        assert running == sorted(_job_id(t - k * INTERVAL) for k in range(1, 8)), hour
        job_w = manager.arrivals(*manager.interval)[0].power_w
        assert math.isclose(manager.get_current_workload(), 8 * job_w / manager.power.design_w, rel_tol=1e-12), hour


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
