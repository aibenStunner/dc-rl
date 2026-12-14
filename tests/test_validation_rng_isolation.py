"""Fixed-month validation leaves every training random stream as it found it.

``SustainDC.seed`` reseeds the process-wide Python, NumPy and torch generators (and CUDA's),
and resetting a validation environment calls it. Without isolation, each validation event
leaves those generators at a state fixed by the validation seed, the same in every training
seed, and training goes on drawing from it: action sampling, agent order and minibatch
shuffling. Three seeds meant to be independent then agree on every draw after the first
validation event, and a run with validation draws differently from the same run without it.

``ValidationMixin`` now saves the four generators before each validation (the candidate and
the warm-up entry points both) and restores them in a ``finally``. These tests pin that:

- the generators equal their pre-validation state after a candidate, a warm-up and a failing
  validation, and after the on-policy loop's own calls;
- the loop and a tiny real HAPPO job draw the same numbers with validation as without it;
- two training seeds stay different after a validation event;
- CUDA's generators are saved only when CUDA is in use, and restored then;
- the wrapper is transparent to what a validation returns and writes;
- a validation that runs the real lockstep environment gives the same trajectory whatever the
  generators held on entry, moves exactly the four process-wide generators, and restores them.

A validation here is a stand-in for ``validate_fixed_months`` that reseeds through the real
``SustainDC.seed``, as resetting a real validation environment does, draws from each
generator as a rollout would, and returns a canned report: a real validation month takes
minutes.

The real HAPPO job runs in a fresh interpreter on the joint lockstep environment and the
training trace, like ``test_pretrained_actor_runner``: two environment threads, 16 steps per
update, three updates. It records the process's generator states at the start of every update
rather than the weights: two identical fresh runs of this job end with different weights from
the first update on, though their generator states agree at every update, so the generator
states are what a comparison can pin. They hold the whole draw history, which is what a
validation event used to overwrite.

Run standalone: ``python3 tests/test_validation_rng_isolation.py``.
"""
import atexit
import contextlib
import copy
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch

from tests._harness import run_module_tests
from tests.test_validation_mixin import _CANDIDATES, _WARMUPS, _report, _runner, _tree, _validation_module

_UPDATES = 4
_VALIDATION_SEED = 102     # the runner's validation seed in _runner's rules
_CACHE = {}


# --- Generator states ---------------------------------------------------------

def _digests():
    """One short digest per training generator, so a difference names the generator."""
    numpy_state = np.random.get_state()
    return {
        'python': hashlib.sha256(repr(random.getstate()).encode()).hexdigest()[:16],
        'numpy': hashlib.sha256(numpy_state[1].tobytes() + repr(numpy_state[2:]).encode()).hexdigest()[:16],
        'torch': hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:16],
    }


def _seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _next_draws():
    return [random.random(), float(np.random.random()), float(torch.rand(1))]


def _reseed_like_the_environment(seed):
    """What resetting a validation environment does: the real ``SustainDC.seed``."""
    from sustaindc_env import SustainDC
    SustainDC.seed(SimpleNamespace(_seed_spaces=lambda: None), seed)


def _draw_like_a_rollout():
    random.random()
    np.random.random(4)
    torch.rand(4)


def _validator(*, reseed=True, draw=True, inside=None, fail=False):
    """A ``validate_fixed_months`` stand-in: reseed, draw, optionally record the state inside, return a canned report."""
    def validate(**kwargs):
        if reseed:
            _reseed_like_the_environment(kwargs['seed'])
        if draw:
            _draw_like_a_rollout()
        if inside is not None:
            inside.append(_digests())
        if fail:
            raise RuntimeError('validation failed')
        specs = _WARMUPS if Path(kwargs['output_dir']).parent.name == 'warmup' else _CANDIDATES
        return _report(kwargs['event'], specs[kwargs['event']])
    return validate


# --- A fake CUDA --------------------------------------------------------------

class _FakeCuda:
    """Two CUDA generators whose state seeding moves, behind torch.cuda's own calls.

    ``calls`` records ``get`` and ``set`` so a test can say the state was never touched.
    """

    def __init__(self, *, available=True, initialized=True):
        self.available, self.initialized = available, initialized
        self.states = [torch.tensor([10 + device], dtype=torch.int64) for device in range(2)]
        self.calls = []

    def _manual_seed_all(self, seed):
        self.states = [torch.tensor([1000 * seed + device], dtype=torch.int64) for device in range(2)]

    def _get_all(self):
        self.calls.append('get')
        return [state.clone() for state in self.states]

    def _set_all(self, states):
        self.calls.append('set')
        self.states = [state.clone() for state in states]

    @contextlib.contextmanager
    def installed(self):
        with patch.object(torch.cuda, 'is_available', lambda: self.available), \
             patch.object(torch.cuda, 'is_initialized', lambda: self.initialized), \
             patch.object(torch.cuda, 'manual_seed_all', self._manual_seed_all), \
             patch.object(torch.cuda, 'get_rng_state_all', self._get_all), \
             patch.object(torch.cuda, 'set_rng_state_all', self._set_all):
            yield self


# --- One validation event -----------------------------------------------------

def _entry_point(name, directory):
    """A runner and its bound validation entry point: ``candidate`` or ``warmup``."""
    runner = _runner(Path(directory) / 'models')
    return runner, getattr(runner, '_run_fixed_month_validation' if name == 'candidate' else '_run_warmup_validation')


def _run_validation(name, validator, *, seed=None):
    """One validation event; with ``seed``, the training generators are seeded just before it, after the runner is built."""
    with tempfile.TemporaryDirectory() as directory:
        _, entry = _entry_point(name, directory)
        if seed is not None:
            _seed_training(seed)
        with patch.object(_validation_module(), 'validate_fixed_months', validator):
            entry()


def _assert_restored(name, *, fail=False):
    """One validation event leaves the generators, and so the next draws, as they were."""
    _seed_training(11)
    before = _digests()
    control = _next_draws()                       # what the stream draws with no validation
    inside = []
    try:
        _run_validation(name, _validator(inside=inside, fail=fail), seed=11)
    except RuntimeError:
        assert fail, 'the validation raised'
    else:
        assert not fail, 'the validation did not raise'
    after, drawn = _digests(), _next_draws()
    # The stand-in really did move every generator, so a restore has something to undo.
    assert all(inside[0][key] != before[key] for key in before), (before, inside[0])
    assert after == before, {key: (before[key], after[key]) for key in before if before[key] != after[key]}
    assert drawn == control, (drawn, control)


def test_candidate_validation_restores_the_global_generators():
    _assert_restored('candidate')


def test_warmup_validation_restores_the_global_generators():
    _assert_restored('warmup')


def test_a_candidate_validation_that_raises_restores_the_global_generators():
    _assert_restored('candidate', fail=True)


def test_a_warmup_validation_that_raises_restores_the_global_generators():
    _assert_restored('warmup', fail=True)


def test_a_failure_after_the_validator_returns_still_restores_the_generators():
    """The save and restore wrap the whole validation, not only the validator call."""
    for name in ('candidate', 'warmup'):
        with tempfile.TemporaryDirectory() as directory:
            runner, entry = _entry_point(name, directory)
            _seed_training(11)
            before = _digests()

            def late_failure(report):
                random.random(), np.random.random(), torch.rand(1)
                raise RuntimeError('logging failed')

            runner._log_validation_scalars = late_failure
            with patch.object(_validation_module(), 'validate_fixed_months', _validator()):
                try:
                    entry()
                except RuntimeError as exc:
                    assert 'logging failed' in str(exc), exc
                else:
                    raise AssertionError('the late failure was swallowed')
        assert _digests() == before, name


def test_whatever_validation_draws_after_the_validator_returns_is_rolled_back():
    for name in ('candidate', 'warmup'):
        with tempfile.TemporaryDirectory() as directory:
            runner, entry = _entry_point(name, directory)
            _seed_training(11)
            before = _digests()
            runner._log_validation_scalars = lambda report: _draw_like_a_rollout()
            with patch.object(_validation_module(), 'validate_fixed_months', _validator(reseed=False, draw=False)):
                entry()
        assert _digests() == before, name


# --- CUDA generators ----------------------------------------------------------

def _cuda_event(name, cuda, *, fail=False):
    """One validation with the fake CUDA installed; return its states before, inside and after."""
    with cuda.installed():
        before = [state.clone() for state in cuda.states]
        inside = []

        def validate(**kwargs):
            _reseed_like_the_environment(kwargs['seed'])
            inside.extend(state.clone() for state in cuda.states)
            if fail:
                raise RuntimeError('validation failed')
            specs = _WARMUPS if Path(kwargs['output_dir']).parent.name == 'warmup' else _CANDIDATES
            return _report(kwargs['event'], specs[kwargs['event']])

        try:
            _run_validation(name, validate)
        except RuntimeError:
            assert fail, 'the validation raised'
        return before, inside, [state.clone() for state in cuda.states]


def test_cuda_generators_are_restored_when_cuda_is_in_use():
    for name in ('candidate', 'warmup'):
        for fail in (False, True):
            cuda = _FakeCuda()
            before, inside, after = _cuda_event(name, cuda, fail=fail)
            assert all(not torch.equal(moved, kept) for moved, kept in zip(inside, before)), 'the stand-in moved nothing'
            assert all(torch.equal(restored, kept) for restored, kept in zip(after, before)), (name, fail, before, after)
            assert cuda.calls == ['get', 'set'], (name, fail, cuda.calls)


def test_cuda_generators_are_not_touched_when_cuda_is_not_available():
    for name in ('candidate', 'warmup'):
        cuda = _FakeCuda(available=False)
        _cuda_event(name, cuda)
        assert cuda.calls == [], (name, cuda.calls)


def test_cuda_generators_are_not_touched_before_cuda_has_started():
    """A run on the CPU of a CUDA machine has no CUDA generator to protect, and saving one would start CUDA."""
    for name in ('candidate', 'warmup'):
        cuda = _FakeCuda(initialized=False)
        _cuda_event(name, cuda)
        assert cuda.calls == [], (name, cuda.calls)


# --- The on-policy loop -------------------------------------------------------

def _loop(root, *, seed, validate, warmup=0, updates=_UPDATES):
    """Run ``OnPolicyBaseRunner.run`` on a stand-in whose rollout and update draw from the global generators.

    ``validate`` is False for a run with fixed-month validation off. Returns the draws of each
    completed update and, for each validation the loop called, the generator digests around it.
    """
    runner = _runner(Path(root) / 'models')
    runner.algo_args = {
        'seed': {'seed': seed}, 'logger': {},
        'train': {'num_env_steps': updates * 2, 'episode_length': 2, 'n_rollout_threads': 1,
                  'use_linear_lr_decay': False, 'log_interval': 1, 'eval_interval': 1, 'render_interval': 1},
        'eval': {'use_eval': False}, 'render': {'use_render': False},
    }
    runner.fixed_validation_enabled = validate
    runner.actor_warmup_updates = warmup
    runner.update_chkpoints = False
    runner.actor_buffer, runner.critic_buffer = [], None
    progress, draws, around = [0], {}, []

    class Logger:
        def init(self, episodes):
            assert episodes == updates

        def episode_init(self, episode):
            pass

        def per_step(self, data):
            pass

        def episode_log(self, *args):
            pass

    def collect(step):
        draws.setdefault(progress[0], []).append(_next_draws())
        return (None,) * 5

    def train():
        draws[progress[0]].append(_next_draws() + torch.randperm(4).tolist())
        return {}, {}

    def wrapped(name):
        real = getattr(runner, name)

        def call():
            before = _digests()
            real()
            around.append((name, before, _digests()))
        return call

    runner.logger = Logger()
    runner.warmup = lambda: None
    runner.prep_rollout = lambda: None
    runner.collect = collect
    runner.envs = SimpleNamespace(step=lambda actions: (None,) * 6)
    runner.insert = lambda data: None
    runner.compute = lambda: None
    runner.prep_training = lambda: None
    runner.train = train
    runner.after_update = lambda: progress.__setitem__(0, progress[0] + 1)
    runner._run_fixed_month_validation = wrapped('_run_fixed_month_validation')
    runner._run_warmup_validation = wrapped('_run_warmup_validation')
    runner.eval = lambda: (_ for _ in ()).throw(AssertionError('legacy eval called'))
    runner.save = lambda: (_ for _ in ()).throw(AssertionError('legacy save called'))
    _seed_training(seed)
    with patch.object(_validation_module(), 'validate_fixed_months', _validator()):
        runner.run()
    return {'draws': draws, 'around': around}


def _loop_run(**options):
    with tempfile.TemporaryDirectory() as directory:
        return _loop(directory, **options)


def test_the_loop_leaves_the_generators_as_it_found_them_around_every_validation():
    ran = _loop_run(seed=5, validate=True, warmup=2)
    assert [name for name, _, _ in ran['around']] == (
        ['_run_warmup_validation'] * 2 + ['_run_fixed_month_validation'] * (_UPDATES - 2)), ran['around']
    for name, before, after in ran['around']:
        assert after == before, (name, {key: (before[key], after[key]) for key in before if before[key] != after[key]})


def test_the_loop_draws_the_same_numbers_with_validation_as_without_it():
    for warmup in (0, 2):
        on = _loop_run(seed=5, validate=True, warmup=warmup)
        off = _loop_run(seed=5, validate=False, warmup=warmup)
        assert len(on['around']) == _UPDATES and not off['around'], (len(on['around']), len(off['around']))
        assert on['draws'] == off['draws'], f'warm-up {warmup}: the validation event moved the training draws'


def test_two_seeds_still_differ_in_the_loop_after_a_validation_event():
    first = _loop_run(seed=1, validate=True)
    second = _loop_run(seed=2, validate=True)
    assert first['draws'][0] != second['draws'][0], 'the two seeds drew the same numbers before any validation'
    for update in range(1, _UPDATES):
        assert first['draws'][update] != second['draws'][update], (
            f'seeds 1 and 2 drew the same numbers in update {update + 1}, after a validation event')


# --- The wrapper is transparent -----------------------------------------------

def _reports(isolated):
    """Two warm-up and three candidate validations of a validator whose reports come from its own draws.

    The validator reseeds before it draws, so its reports do not depend on the generator state it is
    entered with, with or without the isolation. That is why this pins the wrapper only.
    """
    from harl.runners import validation_mixin

    assert hasattr(validation_mixin, 'preserved_random_state'), 'the mixin has no random-state isolation to remove'

    def validate(**kwargs):
        _reseed_like_the_environment(kwargs['seed'] + kwargs['event'])
        bills = tuple(float(90_000 + 100 * (int(torch.randint(0, 50, (1,))) + int(np.random.randint(0, 50))
                                              + random.randint(0, 50))) for _ in range(4))
        return _report(kwargs['event'], (bills, 0.0, None))

    with tempfile.TemporaryDirectory() as directory:
        runner = _runner(Path(directory) / 'models')
        _seed_training(21)
        before = _digests()
        with patch.object(_validation_module(), 'validate_fixed_months', validate):
            if isolated:
                for _ in range(2):
                    runner._run_warmup_validation()
                for _ in range(3):
                    runner._run_fixed_month_validation()
            else:
                with patch.object(validation_mixin, 'preserved_random_state', contextlib.nullcontext):
                    for _ in range(2):
                        runner._run_warmup_validation()
                    for _ in range(3):
                        runner._run_fixed_month_validation()
        restored = _digests() == before
        return json.loads(json.dumps(_tree(Path(directory) / 'models'), allow_nan=False)), restored


def test_the_wrapper_changes_nothing_a_validation_returns_or_writes():
    """Pins the wrapper's transparency only: same report files, candidate manifest, retained and exported checkpoints.

    The validator here reseeds before it draws, so it is independent of its entry state whether or not the
    isolation exists; this test cannot show that the isolation leaves a validation's computation alone. The
    real-environment claim is ``test_a_real_lockstep_validation_is_the_same_whatever_the_generators_held_on_entry``.
    """
    isolated, restored = _reports(isolated=True)
    mutated, leaked = _reports(isolated=False)
    assert restored is True, 'the isolation did not restore the generators'
    assert leaked is False, 'the isolation was not removed in the control run'
    assert isolated == mutated, 'the wrapper changed a validation report, the manifest, a retained candidate or an exported file'
    totals = {name: file['aggregate']['episode/tariff/cost/total_c']
              for name, file in isolated['files'].items() if name.endswith('validation.json')}
    assert len(totals) == 5 and len(set(totals.values())) > 1, totals   # the reports differ, so the comparison has teeth


def test_the_wrapper_forwards_arguments_and_return_values_and_keeps_the_method_identity():
    from harl.runners.validation_mixin import _isolated

    class Probe:
        @_isolated
        def method(self, one, two=2, *, three=3):
            """The probe's docstring."""
            return (self, one, two, three)

    probe = Probe()
    assert probe.method(1) == (probe, 1, 2, 3)
    assert probe.method(4, 5, three=6) == (probe, 4, 5, 6)
    assert Probe.method.__name__ == 'method' and Probe.method.__doc__ == "The probe's docstring."
    assert Probe.method.__module__ == __name__


# --- A validation on the real environment -------------------------------------------

_REAL = {}
_REAL_STEPS = 36                      # nine hours of 15-minute intervals
_REAL_ACTIONS = (0, 1, 2, 1)          # a fixed workload action pattern, every action of the space
_FEBRUARY_FIRST_DAY = 31


class _Bystanders:
    """Generators and settings that are not the process-wide four, which a validation must leave alone."""

    def __init__(self):
        self.python = random.Random(5)
        self.numpy = np.random.default_rng(5)
        self.torch = torch.Generator().manual_seed(5)

    @staticmethod
    def _hash(payload):
        return hashlib.sha256(payload).hexdigest()[:16]

    def draw(self):
        self.python.random(), self.numpy.random(), torch.rand(1, generator=self.torch)

    def digest(self):
        return {
            'random.Random instance': self._hash(repr(self.python.getstate()).encode()),
            'numpy Generator instance': self._hash(repr(self.numpy.bit_generator.state).encode()),
            'torch.Generator instance': self._hash(self.torch.get_state().numpy().tobytes()),
            'cudnn and deterministic-algorithm flags': (
                torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
                torch.are_deterministic_algorithms_enabled()),
            'torch threads': torch.get_num_threads(),
            'PYTHONHASHSEED': os.environ.get('PYTHONHASHSEED'),
            'numpy error state': tuple(sorted(np.geterr().items())),
        }


def _four_generators(cuda):
    """The process-wide generators a validation reseeds: Python's, NumPy's, torch's CPU (seed included) and CUDA's."""
    numpy_state = np.random.get_state()
    return {
        'python': _Bystanders._hash(repr(random.getstate()).encode()),
        'numpy': _Bystanders._hash(numpy_state[1].tobytes() + repr(numpy_state[2:]).encode()),
        'torch': _Bystanders._hash(torch.get_rng_state().numpy().tobytes() + str(torch.initial_seed()).encode()),
        'cuda': _Bystanders._hash(b''.join(state.numpy().tobytes() for state in cuda.states)),
    }


def _real_environment():
    """The battery-only-week lockstep environment on the training trace, built once per process by ``make_lockstep_env``.

    Building the two simulators is nearly all of this test's cost, so the three validations share the one
    built here, on the first validation; every validation still resets it with the validation seed, as a
    validation month does.
    """
    from harl.envs.sustaindc.lockstep import make_lockstep_env
    from tests.test_lockstep_env import _load_yaml, _m_args, _write_frozen

    if 'env' not in _REAL:
        frozen = _load_yaml('harl/configs/envs_cfgs/sustaindc_battery_only_week.yaml')
        directory = tempfile.mkdtemp(prefix='validation_rng_isolation_frozen_')
        atexit.register(shutil.rmtree, directory, ignore_errors=True)
        with contextlib.redirect_stdout(io.StringIO()):
            block, _ = _write_frozen(directory, frozen)
            # The month cases validate under calendar_month starts, as validate_fixed_months sets.
            _REAL['env'] = make_lockstep_env(dict(_m_args(block, frozen), episode_start_policy='calendar_month'))
    return _REAL['env']


def _lockstep_trajectory(seed):
    """Reset the real environment as a validation month does, run a short fixed policy, and hash what it returns."""
    env = _real_environment()
    hasher = hashlib.sha256()
    with contextlib.redirect_stdout(io.StringIO()):
        observations, critic, _ = env.reset(seed=seed, options={'init_day': _FEBRUARY_FIRST_DAY, 'init_hour': 0})
        hasher.update(np.asarray(observations[0], dtype=np.float32).tobytes())
        hasher.update(np.asarray(critic, dtype=np.float32).tobytes())
        numeric_infos = 0
        for step in range(_REAL_STEPS):
            observations, critic, rewards, dones, infos, _ = env.step(np.array([[_REAL_ACTIONS[step % 4]]]))
            hasher.update(np.asarray(observations[0], dtype=np.float32).tobytes())
            hasher.update(np.asarray(critic, dtype=np.float32).tobytes())
            hasher.update(np.asarray(rewards, dtype=np.float64).tobytes())
            for key in sorted(infos[0]):
                value = infos[0][key]
                if isinstance(value, (bool, int, float, np.integer, np.floating)):
                    hasher.update(f'{key}={float(value)!r}'.encode())
                    numeric_infos += 1
    assert numeric_infos > _REAL_STEPS, numeric_infos
    return hasher.hexdigest()[:16]


def test_a_real_lockstep_validation_is_the_same_whatever_the_generators_held_on_entry():
    """A validation that runs the real lockstep environment under three entry generator states.

    The entry states are seeds 1, 2 and 1 again, through the candidate, the warm-up and the candidate entry
    point. Resetting the environment with the validation seed reseeds the process-wide generators, so the
    generators move inside the validation; the isolation puts them back. The short trajectory does not depend on
    the entry state. A fake CUDA stands for the fourth generator; nothing else the stand-in could reach
    (independent generator objects, torch and NumPy settings) may change.
    """
    cuda, bystanders, runs = _FakeCuda(), _Bystanders(), []
    with cuda.installed():
        for name, entry_seed in (('candidate', 1), ('warmup', 2), ('candidate', 1)):
            inside = {}

            def validate(**kwargs):
                inside['trajectory'] = _lockstep_trajectory(kwargs['seed'])
                inside['generators'] = _four_generators(cuda)
                inside['bystanders'] = bystanders.digest()
                specs = _WARMUPS if Path(kwargs['output_dir']).parent.name == 'warmup' else _CANDIDATES
                return _report(kwargs['event'], specs[kwargs['event']])

            with tempfile.TemporaryDirectory() as directory:
                _, entry = _entry_point(name, directory)
                _seed_training(entry_seed)
                before = {'generators': _four_generators(cuda), 'bystanders': bystanders.digest()}
                with patch.object(_validation_module(), 'validate_fixed_months', validate):
                    entry()
                after = {'generators': _four_generators(cuda), 'bystanders': bystanders.digest()}
            runs.append(dict(before=before, inside=inside, after=after, name=name, seed=entry_seed))

    for run in runs:
        label = f"{run['name']} validation entered with seed {run['seed']}"
        moved = {key for key, value in run['inside']['generators'].items() if value != run['before']['generators'][key]}
        assert moved == {'python', 'numpy', 'torch', 'cuda'}, (label, 'moved inside the validation:', moved)
        assert run['after']['generators'] == run['before']['generators'], (
            label, 'not restored:', {key: (run['before']['generators'][key], run['after']['generators'][key])
                                     for key in run['before']['generators']
                                     if run['after']['generators'][key] != run['before']['generators'][key]})
        assert run['inside']['bystanders'] == run['before']['bystanders'] == run['after']['bystanders'], (
            label, 'something besides the four generators changed',
            {key: (run['before']['bystanders'][key], run['inside']['bystanders'][key], run['after']['bystanders'][key])
             for key in run['before']['bystanders']
             if not run['before']['bystanders'][key] == run['inside']['bystanders'][key] == run['after']['bystanders'][key]})

    first, second, third = runs
    assert first['before']['generators'] != second['before']['generators'], 'the two entry states are the same'
    assert first['before']['generators'] == third['before']['generators'], 'seed 1 gave different entry states'
    # The reset wipes whatever the generators held: the validation's own state and trajectory are the same.
    assert first['inside']['generators'] == second['inside']['generators'] == third['inside']['generators']
    assert first['inside']['trajectory'] == second['inside']['trajectory'] == third['inside']['trajectory'], (
        [run['inside']['trajectory'] for run in runs])
    # The bystander snapshot can see a change: drawing from the independent generators moves it.
    unchanged = bystanders.digest()
    bystanders.draw()
    assert bystanders.digest() != unchanged


# --- A tiny real HAPPO job -----------------------------------------------------

_DRIVER = ('import sys; from tests.test_validation_rng_isolation import _drive; _drive(sys.argv[1], sys.argv[2])')
_TIMEOUT_SECONDS = 1800
_THREADS = 2
_EPISODE_LENGTH = 16
_JOB_UPDATES = 3


def _month_summary(event):
    keys = ('episode/service/queue_overflow_forced_steps', 'episode/service/overdue_steps',
            'episode/thermal/clamp_steps', 'episode/thermal/capacity_exceeded_steps',
            'episode/terminal/soc_restore_grid_kwh', 'episode/terminal/soc_restore_cost_c',
            'episode/service/terminal_backlog_tasks', 'episode/workload/queue_overflow_forced_tasks',
            'episode/sla/overdue_task_steps', 'episode/thermal/crac_clamp_steps',
            'episode/thermal/cooling_capacity_exceeded_steps')
    summary = {key: 0.0 for key in keys}
    summary.update({'episode/tariff/cost/total_c': 1_000_000.0 - 1000.0 * event,
                    'episode/tariff/cost/demand_increment_c': 5000.0, 'grid_peak_kw': 6000.0})
    return summary


def _drive(root, spec_text):
    """Run one tiny HAPPO job under ``root`` and write ``root/record.json``; runs in a fresh interpreter.

    ``spec``: ``seed``; ``validation``, ``off`` (validation disabled), ``quiet`` (enabled, touches no
    generator) or ``reseed`` (enabled, reseeds like a real validation environment); ``warmup`` updates.
    """
    import yaml
    from harl.envs.sustaindc import fixed_month_validation as fmv
    from harl.runners import RUNNER_REGISTRY, validation_mixin as validation_module
    from harl.runners.on_policy_ha_runner import OnPolicyHARunner
    from tests.test_lockstep_env import _load_yaml, _m_args, _write_frozen

    spec = json.loads(spec_text)
    root = Path(root)
    frozen = _load_yaml('harl/configs/envs_cfgs/sustaindc_battery_only_week.yaml')
    (root / 'frozen').mkdir()
    block, _ = _write_frozen(root / 'frozen', frozen)
    env_args = _m_args(dict(block, learn_battery=True), frozen)

    with open(_ROOT / 'harl/configs/algos_cfgs/happo_battery_only.yaml') as handle:
        algo_args = yaml.safe_load(handle)
    algo_args['seed'].update(seed_specify=True, seed=spec['seed'])
    algo_args['device'].update(cuda=False, torch_threads=1)
    algo_args['train'].update(
        n_rollout_threads=_THREADS, episode_length=_EPISODE_LENGTH,
        num_env_steps=_THREADS * _EPISODE_LENGTH * _JOB_UPDATES, log_interval=1, eval_interval=1,
        model_dir=None, init_actors=None, actor_warmup_updates=spec['warmup'])
    algo_args['algo'].update(fixed_order=False, share_param=False)
    algo_args['eval'].update(use_eval=False)
    algo_args['eval']['fixed_month_validation'] = {
        'enabled': spec['validation'] != 'off', 'seed': _VALIDATION_SEED, 'retain_top_k': 5}
    algo_args['logger']['log_dir'] = str(root / 'results')

    runner = RUNNER_REGISTRY['happo']({'algo': 'happo', 'env': 'sustaindc', 'exp_name': 'rng-isolation'},
                                      algo_args, env_args)
    record = {'updates': [], 'validations': []}
    real_train = OnPolicyHARunner.train

    def train(self):
        record['updates'].append({'generators': _digests()})
        return real_train(self)

    OnPolicyHARunner.train = train

    def validate(**kwargs):
        if spec['validation'] == 'reseed':
            _reseed_like_the_environment(kwargs['seed'])
            _draw_like_a_rollout()
        record['validations'].append({'event': kwargs['event'], 'warmup': Path(kwargs['output_dir']).parent.name == 'warmup'})
        month = [dict(name=case.name, init_day=case.init_day, steps=1, summary=_month_summary(kwargs['event']))
                 for case in kwargs['cases']]
        return fmv.ValidationResult(event=kwargs['event'], cases=tuple(month), aggregate=fmv._aggregate_cases(month))

    validation_module.validate_fixed_months = validate
    try:
        runner.run()
    finally:
        runner.close()
    record['final'] = _digests()
    (root / 'record.json').write_text(json.dumps(record))


def _job(seed, validation, warmup):
    """The record of one tiny job, run once per process and arm; a failed run fails every test that reads it."""
    key = (seed, validation, warmup)
    if key in _CACHE:
        if isinstance(_CACHE[key], BaseException):
            raise _CACHE[key]
        return _CACHE[key]
    root = Path(tempfile.mkdtemp(prefix='validation_rng_isolation_'))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    env = dict(os.environ, WANDB_MODE='disabled', CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1')
    spec = json.dumps({'seed': seed, 'validation': validation, 'warmup': warmup})
    try:
        done = subprocess.run([sys.executable, '-c', _DRIVER, str(root), spec], cwd=_ROOT, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=_TIMEOUT_SECONDS)
        if done.returncode != 0:
            raise RuntimeError(f'job {key} exited {done.returncode}:\n{done.stderr[-3000:]}')
        _CACHE[key] = json.loads((root / 'record.json').read_text())
    except Exception as exc:  # noqa: BLE001 - cached so the arm is not repeated per test
        _CACHE[key] = exc
        raise
    return _CACHE[key]


def _assert_same_draws(left, right):
    """Every update starts from the same generator states in both jobs, and the jobs end alike."""
    assert len(left['updates']) == len(right['updates']) == _JOB_UPDATES
    for update, (one, other) in enumerate(zip(left['updates'], right['updates']), start=1):
        assert one['generators'] == other['generators'], (
            f'update {update} starts from different generator states: {one["generators"]} != {other["generators"]}')
    assert left['final'] == right['final'], (left['final'], right['final'])


def test_a_real_job_draws_the_same_numbers_when_its_validation_reseeds_as_when_it_does_not():
    reseeding = _job(1, 'reseed', 1)
    quiet = _job(1, 'quiet', 1)
    assert [v['warmup'] for v in reseeding['validations']] == [True, False, False], reseeding['validations']
    assert [v['warmup'] for v in quiet['validations']] == [True, False, False], quiet['validations']
    _assert_same_draws(reseeding, quiet)


def test_a_real_job_draws_the_same_numbers_with_validation_as_without_it():
    on = _job(1, 'reseed', 0)
    off = _job(1, 'off', 0)
    assert [v['warmup'] for v in on['validations']] == [False] * _JOB_UPDATES and not off['validations']
    _assert_same_draws(on, off)


def test_two_seeds_of_a_real_job_stay_different_after_a_validation_event():
    first, second = _job(1, 'reseed', 1), _job(2, 'reseed', 1)
    for name, state in first['updates'][0]['generators'].items():
        assert state != second['updates'][0]['generators'][name], f'the seeds start alike in the {name} generator'
    for update in range(1, _JOB_UPDATES):
        left, right = first['updates'][update]['generators'], second['updates'][update]['generators']
        for name in left:
            assert left[name] != right[name], (
                f'seeds 1 and 2 share the {name} generator state at the start of update {update + 1}, after a validation event')


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
