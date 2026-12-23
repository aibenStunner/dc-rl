"""Job-level workload plan, Task 13: the pipeline lockstep and the workload gate in a job mode.

The pipeline's two simulators, M and R, must stay identical under identical actions, two wrappers built from one
config must agree step for step, and the workload rule partner must bill exactly as the simulator's own peak-cap rule
path. A job mode draws nothing at step time (every random choice is fixed in the job table), so each comparison is
exact, with no tolerance.

The env args come through the Task 12 path: a job environment yaml in a temporary tree, read by
``pipeline_env_args``, on a stand-in dataset ``job_env_config`` writes (a fleet matching the pipeline facility,
offered load about 0.7, so the facility crosses the rule floor and the rule acts).

Run: ``$PY tests/test_job_lockstep.py`` from ``dc-rl/``.
"""
import contextlib
import copy
import dataclasses
import io
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import yaml

from tests._harness import run_module_tests
from tests._job_fixtures import job_data_dir, job_env_config
from tests.test_utilization_golden import canon
from harl.envs.sustaindc.partner_rules import NOOP_ACTIONS
from harl.envs.sustaindc.pipeline_env import PIPELINE_AGENTS, make_pipeline_env, validate_pipeline_block
from pipeline import config as config_module
from pipeline.config import Traces, load_pipeline_config, pipeline_env_args
from pipeline.gates import workload_rule_fidelity_month

CFG = load_pipeline_config(_ROOT / 'harl/configs/pipeline/thesis.yaml')
SEED = 102
JANUARY = {'init_day': 0, 'init_hour': 0}
JANUARY_STEPS = 31 * 96
WEEK_STEPS = 7 * 96
_JOB_YAML = 'custom/job.yaml'


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _job_args(tmp, learners, partners=None, *, source='job_trace'):
    """Pipeline env args for a job source, built as a pipeline run builds them: ``pipeline_env_args`` over a job
    environment yaml in ``tmp``, with the dataset's training portion as the trace."""
    raw = job_env_config(Path(tmp), source=source)
    target = Path(tmp) / _JOB_YAML
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
    train = raw['jobs']['portion_file']
    cfg = dataclasses.replace(CFG, env_config=_JOB_YAML, traces=Traces(train=train, heldout='stand-in-heldout.csv.gz'))
    saved, config_module.ROOT = config_module.ROOT, Path(tmp)
    try:
        args = pipeline_env_args(cfg, learners=learners, partners=partners, workload_file=train, smoke=False)
    finally:
        config_module.ROOT = saved
    assert args['workload']['source'] == source and 'workload_file' not in args
    return args


def _spy(sim, sink):
    """Record every ``(obs, rewards, terminated, truncated, infos)`` ``sim.step`` returns."""
    real = sim.step

    def step(actions):
        out = real(actions)
        sink.append(out)
        return out

    sim.step = step


def test_m_and_r_stay_identical_under_identical_actions_for_a_month():
    with tempfile.TemporaryDirectory() as tmp, job_data_dir(Path(tmp)):
        args = _job_args(tmp, ['agent_ls'], {'agent_dc': 'noop', 'agent_bat': 'noop'})
        env = make_pipeline_env(args)
        seen = {'model': [], 'reference': []}
        _spy(env.model_env, seen['model'])
        _spy(env.reference_env, seen['reference'])
        with _quiet():
            env.reset(seed=SEED, options=JANUARY)
        steps, done, it_kw = 0, False, 0.0
        action = np.array([[NOOP_ACTIONS['agent_ls']]])
        assert NOOP_ACTIONS['agent_ls'] == 1
        while not done:
            with _quiet():
                out = env.step(action)
            done = bool(out[3][0])
            assert canon(seen['model'][-1]) == canon(seen['reference'][-1]), f'M and R differ at step {steps}'
            assert out[2][0][0] == 0.0, (steps, out[2][0][0])
            info = out[4][0]
            assert info['pipeline_actions'] == {'agent_ls': 1, 'agent_dc': 1, 'agent_bat': 2}, steps
            it_kw += info['ls_job_it_avg_kw']
            steps += 1
        assert steps == JANUARY_STEPS, steps
        assert len(seen['model']) == len(seen['reference']) == JANUARY_STEPS
        assert it_kw > 0.0, 'the jobs must draw power, or the comparison proves nothing about them'


def test_two_simulators_from_one_config_agree_step_for_step():
    """Two wrappers from one config, stepped in turn with the same seeded random actions, every agent learning: no
    state is shared between them and nothing random is drawn at step time, so every output is equal."""
    with tempfile.TemporaryDirectory() as tmp, job_data_dir(Path(tmp)):
        args = _job_args(tmp, list(PIPELINE_AGENTS))
        assert validate_pipeline_block(args).partners == {}
        envs = [make_pipeline_env(copy.deepcopy(args)) for _ in range(2)]
        with _quiet():
            starts = [canon(env.reset(seed=SEED, options=JANUARY)) for env in envs]
        assert starts[0] == starts[1]
        rng = np.random.default_rng(SEED)
        acted = set()
        for step in range(WEEK_STEPS):
            ls, dc, bat = (int(value) for value in rng.integers(0, 3, size=3))
            acted.add(ls)
            results = []
            for env in envs:
                with _quiet():
                    battery_obs = env.begin_step(np.array([[ls], [dc]]))
                    out = env.step(np.array([[ls], [dc], [bat]]))
                results.append(canon((battery_obs, out)))
            assert results[0] == results[1], f'the two simulators differ at step {step}'
            assert not out[3][0], step
        assert acted == {0, 1, 2}


def test_workload_rule_fidelity_passes_in_a_job_mode():
    with tempfile.TemporaryDirectory() as tmp, job_data_dir(Path(tmp)):
        args = _job_args(tmp, ['agent_dc', 'agent_bat'])
        assert validate_pipeline_block(args).partners == {'agent_ls': 'rule'}
        result = workload_rule_fidelity_month(args, 0, policy_seed=SEED)
    assert result['mismatched_steps'] == 0 and result['gap_c'] == 0.0, result
    assert result['steps'] == result['rule_steps'] == JANUARY_STEPS, result
    assert result['wrapper_bill_c'] > 0.0, result
    assert sum(result['workload_actions'].values()) == JANUARY_STEPS, result
    # Above the floor the rule must hold work back and release it, or the check never compares a decision.
    assert result['workload_actions']['0'] > 0 and result['workload_actions']['2'] > 0, result


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
