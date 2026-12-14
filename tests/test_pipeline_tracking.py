"""Pipeline tracking: ``pipeline/tracking.py``, the W&B and TensorBoard side of the pipeline.

Three callers use the module. ``seed_logger_args`` builds the logger block a HARL seed run
receives. ``PipelineTracker`` is the writer the orchestrator uses for its own runs, the
baselines and the selection tables. ``log_baseline_run`` charts a baseline under the names
the learners chart, so the lines overlay. These tests pin:

- that a disabled tracker never imports wandb, checked in a fresh interpreter;
- that a W&B failure at start, log, table or finish is reported once through the console,
  never kills the run, and leaves the TensorBoard events complete;
- that a healthy W&B run gets the project, group, name and job type, the scalars at their
  steps and the table, and that the console stays quiet;
- that a baseline run's chart names are the learners' names, ``validation_scalars`` for the
  same months, plus the training reward key the on-policy logger writes;
- that ``seed_logger_args`` carries the name, group and job type through ``seed_config``
  and its W&B normalization, and refuses what it cannot carry;
- that no credential reaches the logger args, the generated seed config or the console;
- that ``wandb_logged_in`` only inspects the environment and a netrc file and prints nothing.

No test imports the real wandb or reaches W&B: the stand-in package sits first on
``sys.path`` for the one block that needs it. The real ``~/.netrc`` is never read.
"""
import contextlib
import dataclasses
import importlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests._harness import run_module_tests
from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc.fixed_month_validation import ValidationResult
from harl.utils.validation_scalars import SOURCE_GATE_KEYS, validation_scalars
from pipeline.config import load_pipeline_config, seed_config, stage_learners
from pipeline.console import Console
from pipeline.tracking import (
    TRAIN_REWARD_KEY, PipelineTracker, log_baseline_run, seed_logger_args, wandb_logged_in)

CFG = load_pipeline_config(_ROOT / 'harl/configs/pipeline/thesis.yaml')
LOG_DIR = Path('/tmp/pipeline-tracking-test/happo/stages/x/seed-1/harl')
# Sentinels only. No test holds or prints a real credential.
WANDB_SENTINEL = 'sentinel-wandb-key-0123456789abcdef'
DECISION_SENTINEL = 'sentinel-decision-key-fedcba9876543210'
RULES = {'enabled': True, 'seed': 102, 'require_zero_queue_overflow': True,
         'require_zero_overdue_steps': True, 'require_zero_thermal_clamp_steps': True,
         'require_zero_capacity_exceeded_steps': True, 'max_terminal_soc_restore_grid_kwh': None}


# --- Helpers ---------------------------------------------------------------------

def _console(directory):
    """A console writing to a string and to ``<directory>/pipeline.log``."""
    stream = io.StringIO()
    return Console(Path(directory) / 'pipeline.log', stream=stream, is_tty=False), stream


def _log_lines(directory):
    return Path(directory, 'pipeline.log').read_text(encoding='utf-8').splitlines()


def _events(run_dir):
    """Every scalar and text the event files in ``run_dir`` hold, as ``(tag, step, value)``."""
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto.event_pb2 import Event

    found = []
    for path in sorted(Path(run_dir).glob('events.out.tfevents.*')):
        for raw in RawEventFileLoader(str(path)).Load():
            event = Event.FromString(raw)
            for value in event.summary.value:
                kind = value.WhichOneof('value')
                if kind == 'simple_value':
                    found.append((value.tag, event.step, value.simple_value))
                elif kind == 'tensor':
                    found.append((value.tag, event.step, value.tensor.string_val[0].decode('utf-8')))
    return found


def _scalars(run_dir):
    return [(tag, step, value) for tag, step, value in _events(run_dir) if not isinstance(value, str)]


def _close(got, want):
    return math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-9)


# A stand-in for the wandb package. RAISE_IN names the call that fails with the two
# credentials in its message, CALLS records what a healthy run receives.
_FAKE_WANDB = textwrap.dedent('''
    import os

    RAISE_IN = ""
    CALLS = []


    def _boom(site):
        if RAISE_IN == site:
            raise RuntimeError("upload refused for " + os.environ.get("WANDB_API_KEY", "") + " and "
                               + os.environ.get("DECISION_API_KEY", ""))


    class Table:
        def __init__(self, columns=None, data=None):
            _boom("table")
            self.columns, self.data = columns, data


    class _Run:
        id = "fake-run"

        def log(self, data, step=None):
            _boom("log")
            CALLS.append(("log", dict(data), step))

        def finish(self, **kwargs):
            _boom("finish")
            CALLS.append(("finish",))


    def init(**kwargs):
        _boom("init")
        CALLS.append(("init", kwargs))
        return _Run()
''')


@contextlib.contextmanager
def _fake_wandb():
    """A stand-in ``wandb`` first on ``sys.path``, so the real package never loads.

    Yields the stand-in module, imported and checked to be the stand-in.
    """
    saved = sys.modules.pop('wandb', None)
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, 'wandb.py').write_text(_FAKE_WANDB, encoding='utf-8')
        sys.path.insert(0, directory)
        importlib.invalidate_caches()
        try:
            module = importlib.import_module('wandb')
            assert Path(module.__file__).parent == Path(directory), module.__file__
            yield module
        finally:
            sys.path.remove(directory)
            sys.modules.pop('wandb', None)
            if saved is not None:
                sys.modules['wandb'] = saved
            importlib.invalidate_caches()


def _run_python(code, **env):
    """Standard output of ``code`` in a fresh interpreter with the repo on its path."""
    result = subprocess.run([sys.executable, '-c', code], cwd=_ROOT, capture_output=True, text=True,
                            timeout=300, env={**os.environ, 'PYTHONPATH': str(_ROOT), **env})
    assert result.returncode == 0, result.stderr
    return result.stdout


def _result(months):
    """A validator report of ``{name: (bill_c, peak_kw, demand_c)}`` with every gate at zero."""
    cases = []
    for index, (name, (bill_c, peak_kw, demand_c)) in enumerate(months.items()):
        summary = {
            'episode/tariff/cost/total_c': bill_c,
            'episode/tariff/cost/demand_increment_c': demand_c,
            'episode/terminal/soc_restore_grid_kwh': 0.0,
            'episode/terminal/soc_restore_cost_c': 0.0,
            'grid_peak_kw': peak_kw,
            **{key: 0.0 for key in SOURCE_GATE_KEYS},
            'episode/service/queue_overflow_forced_steps': 0.0,
            'episode/service/overdue_steps': 0.0,
            'episode/thermal/clamp_steps': 0.0,
            'episode/thermal/capacity_exceeded_steps': 0.0,
        }
        cases.append({'name': name, 'init_day': 90 * index, 'steps': 96, 'summary': summary})
    return ValidationResult(event=1, cases=tuple(cases), aggregate=fmv._aggregate_cases(list(cases)))


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), f'{fragment!r} not in {exc}'
        return
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _logger_args(**overrides):
    kwargs = dict(stage='prior-battery', algo='happo', seed=1, group='run-xyz', mode='offline',
                  log_dir=LOG_DIR, reference_lines=None)
    kwargs.update(overrides)
    return seed_logger_args(CFG, **kwargs)


def _seed_config(logger, stage='prior-battery'):
    return seed_config(CFG, algo='happo', stage=stage, seed=1, learners=list(stage_learners(CFG, stage)),
                       log_dir=LOG_DIR, logger=logger)


# --- Tests -----------------------------------------------------------------------

def test_disabled_mode_never_imports_wandb():
    with tempfile.TemporaryDirectory() as directory:
        # An empty stand-in sits first on the path, so even a failure of this test cannot
        # import the real package, and an import of it still shows in sys.modules.
        Path(directory, 'wandb.py').write_text('# stand-in: disabled mode must never import wandb\n',
                                               encoding='utf-8')
        code = textwrap.dedent(f'''
            import sys
            from pathlib import Path
            import pipeline.tracking as t
            from pipeline.console import Console
            tmp = Path({directory!r})
            console = Console(tmp / 'pipeline.log', stream=open(tmp / 'out.txt', 'w'), is_tty=False)
            tracker = t.PipelineTracker('disabled', 'p', None, 'g', tmp / 'tb', console)
            handle = tracker.start_run('r', 'baseline', {{}})
            tracker.log_scalars(handle, 0, {{'a': 1.0}})
            tracker.finish(handle)
            print('wandb' in sys.modules)
        ''')
        out = _run_python(code, PYTHONPATH=os.pathsep.join([directory, str(_ROOT)]))
        assert out.strip() == 'False', out
        assert list((Path(directory) / 'tb' / 'r').glob('events.out.tfevents.*'))   # TensorBoard still wrote


def test_wandb_failure_keeps_local_outputs():
    # The steps W&B logged before its own failure. The table logs at the last scalar step, 100.
    expected_w_and_b_logs = {'init': [], 'log': [], 'table': [0, 100], 'finish': [0, 100, 100, 200]}
    reported_as = {'init': 'start', 'log': 'log', 'table': 'table', 'finish': 'finish'}
    for site in ('init', 'log', 'table', 'finish'):
        with _fake_wandb() as fake, tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {'WANDB_API_KEY': WANDB_SENTINEL, 'DECISION_API_KEY': DECISION_SENTINEL}):
            fake.RAISE_IN = site
            console, stream = _console(directory)
            tracker = PipelineTracker('offline', 'proj', None, 'grp', Path(directory) / 'tb', console)
            handle = tracker.start_run('baseline-noop', 'baseline', {'seed': 1})
            tracker.log_scalars(handle, 0, {'validation/total/bill_usd': 1.5})
            tracker.log_scalars(handle, 100, {'validation/total/bill_usd': 2.25})
            tracker.log_table(handle, 'selection', ['seed', 'bill'], [[1, '1.5'], [2, '2.25']])
            tracker.log_scalars(handle, 200, {'validation/total/bill_usd': 3.5})
            tracker.finish(handle)
            tracker.finish(handle)                                   # a second finish does nothing

            # Every scalar and the table reached TensorBoard, including those after the failure.
            run_dir = Path(directory) / 'tb' / 'baseline-noop'
            assert [(tag, step, value) for tag, step, value in _scalars(run_dir)] == [
                ('validation/total/bill_usd', 0, 1.5), ('validation/total/bill_usd', 100, 2.25),
                ('validation/total/bill_usd', 200, 3.5)], site
            tables = [value for tag, _, value in _events(run_dir) if tag.startswith('selection')]
            assert len(tables) == 1 and '| seed | bill |' in tables[0] and '| 2 | 2.25 |' in tables[0], site

            # The failure was reported once, in the log and on the console, without the credential.
            errors = [line for line in _log_lines(directory) if 'ERROR' in line]
            assert len(errors) == 1 and 'W&B' in errors[0] and 'baseline-noop' in errors[0], (site, errors)
            assert f'W&B {reported_as[site]} failed' in errors[0], (site, errors[0])
            shown = stream.getvalue() + '\n'.join(_log_lines(directory))
            assert 'ERROR' in stream.getvalue() and 'upload refused' in shown, site
            assert WANDB_SENTINEL not in shown and DECISION_SENTINEL not in shown, site

            # W&B got nothing after its own failure.
            logged = [call[2] for call in fake.CALLS if call[0] == 'log']
            assert logged == expected_w_and_b_logs[site], (site, logged)


def test_healthy_wandb_run_gets_the_run_identity_scalars_and_table():
    with _fake_wandb() as fake, tempfile.TemporaryDirectory() as directory:
        console, stream = _console(directory)
        tracker = PipelineTracker('offline', 'proj', 'team', 'run-xyz', Path(directory) / 'tb', console)
        handle = tracker.start_run('selection', 'report', {'seeds': [1, 2], 'root': Path('/x')})
        tracker.log_scalars(handle, 96, {'a/b': 2.5, 'bad': float('nan'), 'worse': None})
        tracker.log_table(handle, 'table', ['x'], [['a|b']])
        tracker.log_scalars(handle, 97, {'a/b': 3.5, 'bad': float('inf')})
        # A call that is wrong in itself is refused, and writes nothing.
        _expect(ValueError, 'step', tracker.log_scalars, handle, -1, {'a/b': 9.0})
        _expect(ValueError, 'step', tracker.log_scalars, handle, True, {'a/b': 9.0})
        _expect(ValueError, 'columns', tracker.log_table, handle, 'bad', ['x', 'y'], [[1]])
        _expect(ValueError, 'columns', tracker.log_table, handle, 'bad', [], [])
        _expect(ValueError, 'directory name', tracker.start_run, 'a/b', 'report', {})
        _expect(ValueError, 'directory name', tracker.start_run, '..', 'report', {})
        tracker.finish(handle)
        _expect(ValueError, 'finished', tracker.log_scalars, handle, 98, {'a/b': 1.0})
        _expect(ValueError, 'finished', tracker.log_table, handle, 'table', ['x'], [[1]])

        init = next(call[1] for call in fake.CALLS if call[0] == 'init')
        assert {key: init[key] for key in ('project', 'entity', 'group', 'name', 'job_type', 'mode')} == {
            'project': 'proj', 'entity': 'team', 'group': 'run-xyz', 'name': 'selection',
            'job_type': 'report', 'mode': 'offline'}
        assert init['config'] == {'seeds': [1, 2], 'root': '/x'}
        calls = [call for call in fake.CALLS if call[0] != 'init']
        assert calls[0] == ('log', {'a/b': 2.5}, 96)                 # only the finite scalar
        assert calls[1][0] == 'log' and list(calls[1][1]) == ['table'] and calls[1][2] == 96
        assert calls[1][1]['table'].columns == ['x'] and calls[1][1]['table'].data == [['a|b']]
        assert calls[2] == ('log', {'a/b': 3.5}, 97) and calls[-1] == ('finish',) and len(calls) == 4
        assert _scalars(Path(directory) / 'tb' / 'selection') == [('a/b', 96, 2.5), ('a/b', 97, 3.5)]
        text = [value for tag, _, value in _events(Path(directory) / 'tb' / 'selection') if tag.startswith('table')]
        assert text == ['| x |\n| --- |\n| a\\|b |'], text          # the pipe in a cell is escaped
        assert not (Path(directory) / 'tb' / 'bad').exists() and not (Path(directory) / 'tb' / 'a').exists()
        # Scalars that were not finite numbers were skipped, and said so once, naming the first ones.
        notes = [line for line in _log_lines(directory) if 'skipped' in line]
        assert len(notes) == 1 and 'bad' in notes[0] and 'worse' in notes[0], notes
        assert not [line for line in _log_lines(directory) if 'ERROR' in line]
        assert 'ERROR' not in stream.getvalue()


def test_baseline_run_uses_learner_metric_names():
    months = {'winter': (123_456.0, 6100.0, 30_864.0), 'spring': (98_765.0, 6250.0, 24_691.0),
              'summer': (111_111.0, 6375.0, 27_777.0), 'autumn': (100_001.0, 6000.0, 25_000.0)}
    scores = validation_scalars(_result(months), RULES)              # what a learner's runner charts
    steps = (0, 49_152, 98_304)
    with tempfile.TemporaryDirectory() as directory:
        console, _ = _console(directory)
        tracker = PipelineTracker('disabled', 'p', None, 'g', Path(directory) / 'tb', console)
        log_baseline_run(tracker, name='baseline-noop', scores=scores, steps=steps, training_reward_zero=True)
        log_baseline_run(tracker, name='baseline-quiet', scores=scores, steps=steps, training_reward_zero=False)

        logged = _scalars(Path(directory) / 'tb' / 'baseline-noop')
        assert {tag for tag, _, _ in logged} == set(scores) | {TRAIN_REWARD_KEY}
        for step in steps:
            at_step = {tag: value for tag, s, value in logged if s == step}
            assert at_step.pop(TRAIN_REWARD_KEY) == 0.0, step
            assert set(at_step) == set(scores), step
            assert all(_close(at_step[name], scores[name]) for name in scores), step
        assert len(logged) == len(steps) * (len(scores) + 1)
        quiet = _scalars(Path(directory) / 'tb' / 'baseline-quiet')
        assert {tag for tag, _, _ in quiet} == set(scores)

    # With W&B on, the same names reach W&B at the same steps, in a baseline-type run of the group.
    with _fake_wandb() as fake, tempfile.TemporaryDirectory() as directory:
        console, _ = _console(directory)
        tracker = PipelineTracker('offline', 'proj', None, 'run-xyz', Path(directory) / 'tb', console)
        log_baseline_run(tracker, name='baseline-noop', scores=scores, steps=steps, training_reward_zero=True)
        init = next(call[1] for call in fake.CALLS if call[0] == 'init')
        assert (init['name'], init['job_type'], init['group'], init['mode']) == (
            'baseline-noop', 'baseline', 'run-xyz', 'offline')
        sent = [(call[2], call[1]) for call in fake.CALLS if call[0] == 'log']
        assert [step for step, _ in sent] == list(steps)
        assert all(set(values) == set(scores) | {TRAIN_REWARD_KEY} for _, values in sent)
        assert all(values[TRAIN_REWARD_KEY] == 0.0 for _, values in sent)

    # The training reward key is the one the on-policy logger writes.
    assert TRAIN_REWARD_KEY == 'train/average_step_rewards'
    assert f'"{TRAIN_REWARD_KEY}"' in (_ROOT / 'harl/common/base_logger.py').read_text(encoding='utf-8')

    with tempfile.TemporaryDirectory() as directory:
        console, _ = _console(directory)
        tracker = PipelineTracker('disabled', 'p', None, 'g', Path(directory) / 'tb', console)
        # A name no learner writes, an empty step list and steps that do not increase are refused.
        _expect(ValueError, 'validation/', log_baseline_run, tracker, name='x', scores={'val/total/bill': 1.0},
                steps=steps, training_reward_zero=False)
        _expect(ValueError, 'steps', log_baseline_run, tracker, name='x', scores=scores, steps=(),
                training_reward_zero=False)
        _expect(ValueError, 'steps', log_baseline_run, tracker, name='x', scores=scores, steps=(5, 5),
                training_reward_zero=False)
        assert not (Path(directory) / 'tb' / 'x').exists()           # a refused call opens no run


def test_seed_logger_args_name_group_job_type():
    lines = {'all-noop': {'winter': 123_456.0, 'spring': 98_765.0}}
    args = _logger_args(stage='pair-workload-battery', seed=2, reference_lines=lines)
    assert args['wandb'] == {
        'enabled': True, 'mode': 'offline', 'project': CFG.wandb.project, 'entity': CFG.wandb.entity,
        'group': 'run-xyz', 'name': 'pair-workload-battery-happo-s2', 'job_type': 'pair-workload-battery',
        'failure_policy': 'local_only'}
    assert args['pipeline_scalars'] is True and args['log_dir'] == str(LOG_DIR)
    assert args['pipeline_reference_lines'] == lines
    assert args['pipeline_reference_lines'] is not lines             # a copy, so the caller's lines stay theirs
    assert json.loads(json.dumps(args, allow_nan=False)) == args
    assert 'pipeline_reference_lines' not in _logger_args()

    # What seed_config does with it: the keys survive its merge and the W&B normalization.
    for mode, enabled in (('offline', True), ('online', True), ('disabled', False)):
        logger = _seed_config(_logger_args(mode=mode, reference_lines=lines))['algo_args']['logger']
        wandb = logger['wandb']
        assert (wandb['name'], wandb['group'], wandb['job_type']) == ('prior-battery-happo-s1', 'run-xyz',
                                                                       'prior-battery'), mode
        assert (wandb['mode'], wandb['enabled'], wandb['failure_policy']) == (mode, enabled, 'local_only')
        assert (wandb['project'], wandb['entity']) == (CFG.wandb.project, CFG.wandb.entity)
        assert logger['pipeline_scalars'] is True and logger['pipeline_reference_lines'] == lines
        assert logger['log_dir'] == str(LOG_DIR)

    # The explicit mode decides, whatever the config says: a config whose W&B is disabled
    # still uploads offline when the caller asks for offline.
    quiet = dataclasses.replace(CFG, wandb=dataclasses.replace(CFG.wandb, mode='disabled'))
    for mode, enabled in (('offline', True), ('online', True), ('disabled', False)):
        wandb = seed_config(quiet, algo='happo', stage='prior-battery', seed=1, learners=['agent_bat'],
                            log_dir=LOG_DIR, logger=seed_logger_args(
                                quiet, stage='prior-battery', algo='happo', seed=1, group='run-xyz', mode=mode,
                                log_dir=LOG_DIR, reference_lines=None))['algo_args']['logger']['wandb']
        assert (wandb['mode'], wandb['enabled']) == (mode, enabled), mode

    # What it will not carry.
    _expect(ValueError, 'mode', _logger_args, mode='sideways')
    _expect(ValueError, 'group', _logger_args, group='')
    _expect(ValueError, 'stage', _logger_args, stage='')
    _expect(ValueError, 'seed', _logger_args, seed=True)
    _expect(ValueError, 'total', _logger_args, reference_lines={'all-noop': {'total': 1.0}})
    _expect(ValueError, 'finite', _logger_args, reference_lines={'all-noop': {'winter': float('nan')}})


def test_no_secret_in_logger_args():
    with patch.dict(os.environ, {'DECISION_API_KEY': DECISION_SENTINEL, 'WANDB_API_KEY': WANDB_SENTINEL}):
        args = _logger_args(reference_lines={'all-noop': {'winter': 1.0}})
        generated = _seed_config(args)
        for name, payload in (('logger args', args), ('seed config', generated)):
            text = json.dumps(payload)
            assert WANDB_SENTINEL not in text and DECISION_SENTINEL not in text, name


def test_wandb_logged_in_reads_the_key_and_netrc_without_leaking():
    other = 'machine example.com login someone password hunter2-sentinel\n'
    for label, netrc_text, key, want in (
            ('nothing', None, None, False),
            ('another machine', other, None, False),
            ('wandb on one line', 'machine api.wandb.ai login user password PW-SENTINEL\n', None, True),
            ('wandb after another', other + 'machine api.wandb.ai\n  login user\n  password PW-SENTINEL\n', None, True),
            ('commented out', '# machine api.wandb.ai login user password PW-SENTINEL\n', None, False),
            ('a longer host name', 'machine api.wandb.ai.example.com login u password PW-SENTINEL\n', None, False),
            ('password named machine', 'machine example.com login u password machine\napi.wandb.ai\n', None, False),
            ('key only', None, WANDB_SENTINEL, True),
            ('empty key', None, '  ', False)):
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {'HOME': home}):
            os.environ.pop('WANDB_API_KEY', None)
            if key is not None:
                os.environ['WANDB_API_KEY'] = key
            netrc = Path(home) / '.netrc'
            if netrc_text is not None:
                netrc.write_text(netrc_text, encoding='utf-8')
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                by_home = wandb_logged_in()
                by_path = wandb_logged_in(netrc_path=netrc)
            assert by_home is want and by_path is want, label
            assert captured.getvalue() == '', label
    # A netrc that is not there, or holds bytes that are not text, still answers, and never raises.
    with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {'HOME': home}):
        os.environ.pop('WANDB_API_KEY', None)
        assert wandb_logged_in() is False
        Path(home, '.netrc').write_bytes(b'\xff\xfe\x00 machine api.wandb.ai.x login u\n')
        assert wandb_logged_in() is False
        Path(home, '.netrc').write_bytes(b'\xff\xfe\n machine api.wandb.ai login u password p\n')
        assert wandb_logged_in() is True


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
