"""The per-agent linear entropy schedule: ``harl/utils/entropy_schedule.py`` and its runner hook.

Spec: ``docs/superpowers/specs/2026-12-15-cooling-entropy-exploration-design.md``. A seed config's
``algo.entropy_schedules`` names an agent and its ``{start, end}``; ``OnPolicyBaseRunner.run`` sets that actor's
``entropy_coef`` before each update, beside ``lr_decay``, and logs the value in force. These tests pin:

- the coefficient, linear over the updates with both ends exact, and the bounds of its update index;
- that a schedule resolves to actor indices by learner name, and every refusal of a malformed block;
- with a stub runner, that each update trains at its scheduled value, the unlisted actor keeps its own, the
  log tag and step, and that a runner without schedules changes and logs nothing;
- with the real happo runner on the prior-cooling environment, that the schedule reaches the run's event files.

Only ``test_a_real_happo_prior_cooling_run_applies_and_logs_the_schedule`` builds a simulator, about a minute, in a
fresh interpreter.
"""
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests._harness import run_module_tests
from harl.runners.on_policy_base_runner import OnPolicyBaseRunner
from harl.utils.entropy_schedule import actor_entropy_schedules, entropy_coef_at, require_entropy_knob
from pipeline.config import EntropySchedule, FrozenMap, Wandb, load_pipeline_config, seed_config

FALLING = (0.1, 0.067, 0.034, 0.001)
_TIMEOUT_SECONDS = 1800
_DRIVER = 'import sys; from tests.test_pipeline_entropy_schedule import _train; _train(sys.argv[1])'


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), f'{fragment!r} not in {str(exc)!r}'
    else:
        raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


class _Writer:
    """Records every ``add_scalar`` call as ``(tag, value, step)``."""

    def __init__(self):
        self.calls = []

    def add_scalar(self, tag, value, step):
        self.calls.append((tag, value, step))


def _stub_runner(schedules):
    """An ``OnPolicyBaseRunner`` with no environment: four updates of two actors, each update recording the
    actors' ``entropy_coef`` in ``seen``. ``schedules`` None leaves the attribute unset."""
    runner = object.__new__(OnPolicyBaseRunner)
    runner.algo_args = {'train': {'num_env_steps': 8, 'episode_length': 2, 'n_rollout_threads': 1,
                                  'use_linear_lr_decay': False, 'log_interval': 1000, 'eval_interval': 1000},
                        'render': {'use_render': False}}
    runner.actor = [SimpleNamespace(entropy_coef=0.1), SimpleNamespace(entropy_coef=0.1)]
    runner.writter = _Writer()
    runner.logger = SimpleNamespace(init=lambda episodes: None, episode_init=lambda episode: None,
                                    per_step=lambda data: None)
    runner.envs = SimpleNamespace(step=lambda actions: (None,) * 6)
    runner.seen = []
    for name in ('warmup', 'prep_rollout', 'prep_training', 'compute', 'insert', 'after_update'):
        setattr(runner, name, lambda *args, **kwargs: None)
    runner.collect = lambda step: (None,) * 5

    def train():
        runner.seen.append([actor.entropy_coef for actor in runner.actor])
        return [{}, {}], {}

    runner.train = train
    if schedules is not None:
        runner.entropy_schedules = schedules
    return runner


def test_coefficient_falls_linearly_with_exact_endpoints():
    assert entropy_coef_at(0.1, 0.001, 0, 100) == 0.1 and entropy_coef_at(0.1, 0.001, 99, 100) == 0.001
    assert all(abs(entropy_coef_at(0.1, 0.001, u, 4) - want) < 1e-15 for u, want in enumerate(FALLING))
    assert entropy_coef_at(0.1, 0.001, 0, 1) == 0.1            # a one-update stage runs at start
    assert entropy_coef_at(0.001, 0.001, 57, 120) == 0.001     # a held value stays exact
    for update, updates in ((-1, 4), (4, 4), (0, 0)):
        _expect(ValueError, 'update', entropy_coef_at, 0.1, 0.001, update, updates)


def test_schedules_resolve_to_actor_indices_by_learner_name():
    algo_args = {'algo': {'entropy_schedules': {'agent_dc': {'start': 0.1, 'end': 0.001}}}}
    agents = ['agent_ls', 'agent_dc', 'agent_bat']
    prior = {'agents': agents, 'pipeline_lockstep': {'learners': ['agent_dc']}}
    assert actor_entropy_schedules(algo_args, prior, 1, share_param=False) == {0: ('agent_dc', 0.1, 0.001)}
    assert actor_entropy_schedules(algo_args, {'agents': agents}, 3, share_param=False) == {1: ('agent_dc', 0.1, 0.001)}
    assert actor_entropy_schedules({'algo': {}}, prior, 1, share_param=False) == {}


def test_schedules_refuse_bad_entries():
    prior = {'agents': ['agent_ls', 'agent_dc', 'agent_bat'], 'pipeline_lockstep': {'learners': ['agent_dc']}}

    def bad(block, fragment, num_agents=1, share_param=False):
        _expect(ValueError, fragment, actor_entropy_schedules, {'algo': {'entropy_schedules': block}}, prior,
                num_agents, share_param=share_param)

    good = {'agent_dc': {'start': 0.1, 'end': 0.001}}
    bad({'agent_bat': {'start': 0.1, 'end': 0.001}}, 'agent_bat')
    bad([0.1, 0.001], 'entropy_schedules')
    bad({'agent_dc': {'start': 0.1}}, 'end')
    bad({'agent_dc': {'start': 0.1, 'end': 0.001, 'shape': 'linear'}}, 'shape')
    bad({'agent_dc': {'start': -0.1, 'end': 0.0}}, 'start')
    bad({'agent_dc': {'start': 0.1, 'end': float('nan')}}, 'end')
    bad({'agent_dc': {'start': True, 'end': 0.0}}, 'start')
    bad(good, 'share_param', share_param=True)
    bad(good, 'num_agents', num_agents=2)
    _expect(ValueError, 'hatrpo', require_entropy_knob, [SimpleNamespace()], {0: ('agent_dc', 0.1, 0.001)}, 'hatrpo')
    require_entropy_knob([SimpleNamespace(entropy_coef=0.1)], {0: ('agent_dc', 0.1, 0.001)}, 'happo')


def test_run_sets_each_scheduled_coefficient_before_its_update():
    runner = _stub_runner({0: ('agent_dc', 0.1, 0.001)})
    runner.run()
    assert all(abs(c - w) < 1e-15 for (c, _), w in zip(runner.seen, FALLING)) and len(runner.seen) == 4
    assert [other for _, other in runner.seen] == [0.1] * 4       # the unlisted actor keeps its yaml value


def test_run_logs_the_coefficient_in_force_under_the_learner_name():
    runner = _stub_runner({0: ('agent_dc', 0.1, 0.001)})
    runner.run()
    calls = [c for c in runner.writter.calls if c[0].endswith('/entropy_coef')]
    assert [(tag, step) for tag, _, step in calls] == [('train/update/actor/dc/entropy_coef', s) for s in (2, 4, 6, 8)]


def test_run_without_schedules_changes_and_logs_nothing():
    for runner in (_stub_runner({}), _stub_runner(None)):          # None: attribute deleted
        runner.run()
        assert runner.seen == [[0.1, 0.1]] * 4 and not runner.writter.calls


# --- The real runner, in a fresh interpreter ------------------------------------------------------------------------

def _train(root):
    """Driver: build happo's runner from ``root/config.json``, train, and close it, which writes logs/summary.json."""
    from harl.runners import RUNNER_REGISTRY
    config = json.loads((Path(root) / 'config.json').read_text(encoding='utf-8'))
    runner = RUNNER_REGISTRY['happo']({**config['main_args'], 'exp_name': 'entropy-schedule'},
                                      config['algo_args'], config['env_args'])
    runner.run()
    runner.close()


def _event_scalars(root):
    """Every scalar the TensorBoard event files under ``root`` hold, as ``(tag, step, value)``; values are float32."""
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto.event_pb2 import Event

    found = []
    for path in sorted(Path(root).rglob('events.out.tfevents.*')):
        for raw in RawEventFileLoader(str(path)).Load():
            event = Event.FromString(raw)
            found.extend((value.tag, event.step, value.simple_value) for value in event.summary.value
                         if value.WhichOneof('value') == 'simple_value')
    return found


def _run_job_in_fresh_interpreter(config, tmp):
    (tmp / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    env = dict(os.environ, WANDB_MODE='disabled', CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1')
    done = subprocess.run([sys.executable, '-c', _DRIVER, str(tmp)], cwd=_ROOT, env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=_TIMEOUT_SECONDS)
    assert done.returncode == 0, \
        f'training driver exited {done.returncode}:\n{done.stdout[-2000:]}\n{done.stderr[-3000:]}'


def test_a_real_happo_prior_cooling_run_applies_and_logs_the_schedule():
    """About a minute: two updates of a real OnPolicyHARunner on the prior-cooling environment."""
    tmp = Path(tempfile.mkdtemp(prefix='entropy_schedule_test_'))
    try:
        cfg = dataclasses.replace(load_pipeline_config(_ROOT / 'harl/configs/pipeline/thesis.yaml'),
                                  prior_order=('cooling', 'workload', 'battery'),
                                  entropy_schedules=FrozenMap({'cooling': EntropySchedule(0.1, 0.001)}),
                                  wandb=Wandb('disabled', 'test', None))
        config = seed_config(cfg, algo='happo', stage='prior-cooling', seed=1, learners=['agent_dc'],
                             log_dir=tmp / 'harl', smoke=True)
        config['algo_args']['train'].update(n_rollout_threads=2, episode_length=4, num_env_steps=16,
                                            eval_interval=1000)
        _run_job_in_fresh_interpreter(config, tmp)
        # The event files, which TensorBoard and the W&B mirror read. logs/summary.json holds only add_scalars
        # output in tensorboardX 2.6, so it never sees an add_scalar series.
        scalars = _event_scalars(tmp)
        logged = [(step, value) for tag, step, value in scalars if tag == 'train/update/actor/dc/entropy_coef']
        assert [step for step, _ in logged] == [8, 16], scalars
        assert all(math.isclose(value, want, rel_tol=1e-6) for (_, value), want in zip(logged, (0.1, 0.001))), logged
        assert not [tag for tag, _, _ in scalars if tag.endswith('/entropy_coef') and '/actor/dc/' not in tag]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
