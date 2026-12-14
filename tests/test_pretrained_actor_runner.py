"""Runner support for starting from saved actors and for critic-only warm-up.

A joint run starts both learners from saved actors, ``train.init_actors``, and
lets the fresh critic fit for the first ``train.actor_warmup_updates`` updates
before any actor moves. One tiny real training job runs on the joint lockstep
environment in a fresh interpreter, and these tests read what it recorded:

- the actors start as the saved files, with the narrower battery actor behind
  the observation slice;
- during warm-up the critic trains and no actor does, and later updates train both;
- warm-up validation is reported under ``warmup/`` and never leaves a ``last``
  snapshot, a candidate or an exported checkpoint, and candidate events are
  numbered from the first update after warm-up;
- each actor's training report reaches the logger under its own agent index,
  whatever order the actors were updated in;
- the runner refuses a wrong number of saved actors and a warm-up without
  fixed-month validation, and the ``train.actor_warmup_updates`` checks hold.

The job is small on purpose: two environment threads, 16 steps per update, three
updates, two of them warm-up. Every validation gate is off, so every candidate is
eligible. The test narrows validation to February by wrapping the validator; the
runner code under test is otherwise untouched.

Run standalone: ``python3 tests/test_pretrained_actor_runner.py``.
"""
import atexit
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym
import numpy as np
import torch
import yaml

from tests._harness import run_module_tests

_ROOT = Path(__file__).resolve().parent.parent
_THREADS = 2
_EPISODE_LENGTH = 16
_UPDATES = 3
_WARMUP = 2
_LS_NATIVE = 43
_BAT_NATIVE = 32
_FEBRUARY_FIRST_DAY = 31
_SEED = 1
_TIMEOUT_SECONDS = 1800
_CHECKPOINTS = ['actor_agent0.pt', 'actor_agent1.pt', 'critic_agent.pt', 'value_normalizer.pt']
_CACHE = {}
_DRIVER = 'import sys; from tests.test_pretrained_actor_runner import _train; _train(sys.argv[1])'


# --- Driver: runs in a fresh interpreter ------------------------------------

def _digest(state):
    hasher = hashlib.sha256()
    for key in sorted(state):
        hasher.update(key.encode())
        hasher.update(state[key].detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


def _algo_yaml():
    with open(_ROOT / 'harl/configs/algos_cfgs/happo_battery_only.yaml') as handle:
        return yaml.safe_load(handle)


def _save_initial(directory, name, width, seed):
    """Save a random actor of the given width; return its entry and the digest of the saved file."""
    from harl.algorithms.actors import ALGO_REGISTRY
    algo_args = _algo_yaml()
    torch.manual_seed(seed)
    agent = ALGO_REGISTRY['happo']({**algo_args['model'], **algo_args['algo']},
                                   gym.spaces.Box(-np.inf, np.inf, (width,), np.float32),
                                   gym.spaces.Discrete(3), device=torch.device('cpu'))
    path = Path(directory) / f'{name}.pt'
    torch.save(agent.actor.state_dict(), path)
    entry = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'obs_dim': width}
    return entry, _digest(torch.load(path, map_location='cpu', weights_only=True))


def _algo_args(logs, entries, *, threads=_THREADS, warmup=_WARMUP, validation=True):
    args = _algo_yaml()
    args['seed'].update(seed_specify=True, seed=_SEED)
    args['device'].update(cuda=False, torch_threads=1)
    args['train'].update(
        n_rollout_threads=threads, episode_length=_EPISODE_LENGTH,
        num_env_steps=threads * _EPISODE_LENGTH * _UPDATES, log_interval=1, eval_interval=1,
        model_dir=None, init_actors=entries, actor_warmup_updates=warmup)
    args['algo'].update(fixed_order=False, share_param=False)
    args['eval'].update(use_eval=False)
    # No gate keys: every validation gate is off and every candidate is eligible.
    args['eval']['fixed_month_validation'] = {'enabled': validation, 'seed': 102, 'retain_top_k': 5}
    args['logger']['log_dir'] = str(logs)
    return args


def _snapshot(runner):
    return {'actors': [_digest(agent.actor.state_dict()) for agent in runner.actor],
            'critic': _digest(runner.critic.critic.state_dict())}


def _refusal(registry, args, algo_args, env_args, algo='happo'):
    """The construction error a configuration earns, or None when the runner builds."""
    try:
        runner = registry[algo](args, algo_args, env_args)
    except Exception as exc:  # noqa: BLE001 - the message is the evidence
        return f'{type(exc).__name__}: {exc}'
    try:
        runner.close()
    except Exception:  # noqa: BLE001 - only construction is under test
        pass
    return None


def _train(root):
    """Run the tiny job under ``root`` and write ``root/record.json``."""
    from harl.envs.sustaindc.fixed_month_validation import ValidationCase
    from harl.runners import RUNNER_REGISTRY, validation_mixin as validation_module
    from harl.runners.on_policy_base_runner import OnPolicyBaseRunner
    from harl.runners.on_policy_ha_runner import OnPolicyHARunner
    from tests.test_lockstep_env import _load_yaml, _m_args, _write_frozen

    root = Path(root)
    frozen = _load_yaml('harl/configs/envs_cfgs/sustaindc_battery_only_week.yaml')
    (root / 'frozen').mkdir()
    block, _ = _write_frozen(root / 'frozen', frozen)
    (root / 'init').mkdir()
    ls_entry, ls_digest = _save_initial(root / 'init', 'ls', _LS_NATIVE, seed=21)
    bat_entry, bat_digest = _save_initial(root / 'init', 'bat', _BAT_NATIVE, seed=22)
    entries = [ls_entry, bat_entry]
    env_args = _m_args(dict(block, learn_battery=True), frozen)
    args = {'algo': 'happo', 'env': 'sustaindc', 'exp_name': 'runner-smoke'}

    runner = RUNNER_REGISTRY['happo'](args, _algo_args(root / 'results', entries), env_args)
    record = {
        'expected_initial': [ls_digest, bat_digest],
        'initial': [_digest(agent.actor.state_dict()) for agent in runner.actor],
        'initial_types': [type(agent.actor).__name__ for agent in runner.actor],
        'updates': [], 'validations': [], 'train_order': [],
    }

    def tag_actor(index, agent):
        real = agent.train

        def train(*train_args, **train_kwargs):
            record['train_order'].append([len(record['updates']) + 1, index])
            info = dict(real(*train_args, **train_kwargs))
            info['agent_tag'] = index
            return info
        agent.train = train

    for index, agent in enumerate(runner.actor):
        tag_actor(index, agent)

    real_train = OnPolicyHARunner.train

    def train(self):
        before = _snapshot(self)
        real_randperm = torch.randperm

        def randperm(size, *rest, **named):
            # The runner's own agent shuffle only: two agents, no other arguments.
            if size == 2 and not rest and not named:
                return torch.tensor([1, 0])
            return real_randperm(size, *rest, **named)

        torch.randperm = randperm
        try:
            infos, critic_info = real_train(self)
        finally:
            torch.randperm = real_randperm
        record['updates'].append({
            'n': len(record['updates']) + 1, 'index': getattr(self, 'update_index', None),
            'before': before, 'after': _snapshot(self),
            'tags': [info.get('agent_tag') for info in infos]})
        return infos, critic_info

    OnPolicyHARunner.train = train

    save_dir = Path(runner.save_dir)
    real_validate = validation_module.validate_fixed_months

    def validate(**kwargs):
        record['validations'].append({
            'event': kwargs['event'],
            'output_dir': str(Path(kwargs['output_dir']).relative_to(save_dir)),
            'last': (save_dir / 'last').exists(),
            'candidates': (save_dir / 'candidates').exists(),
            'exports': sorted(path.name for path in save_dir.glob('*.pt'))})
        return real_validate(**dict(kwargs, cases=(ValidationCase('february', _FEBRUARY_FIRST_DAY),)))

    validation_module.validate_fixed_months = validate
    try:
        runner.run()
    finally:
        runner.close()

    record['files'] = sorted(str(path.relative_to(save_dir)) for path in save_dir.rglob('*') if path.is_file())
    record['reports'] = {}
    for path in sorted(save_dir.glob('*/event-*/validation.json')):
        report = json.loads(path.read_text())
        record['reports'][str(path.relative_to(save_dir))] = {'event': report['event'], 'eligible': report['eligible']}
    manifest = save_dir / 'candidates' / 'manifest.json'
    record['manifest_events'] = (
        [item['event'] for item in json.loads(manifest.read_text())['candidates']] if manifest.is_file() else None)
    last = save_dir / 'last' / 'last.json'
    record['last_event'] = json.loads(last.read_text())['validation_event'] if last.is_file() else None

    # Refusals, on one environment thread so no worker process is needed.
    record['refusals'] = {
        'count': _refusal(RUNNER_REGISTRY, dict(args, exp_name='refuse-count'),
                          _algo_args(root / 'results', [ls_entry], threads=1), env_args),
        'warmup_without_validation': _refusal(
            RUNNER_REGISTRY, dict(args, exp_name='refuse-warmup'),
            _algo_args(root / 'results', entries, threads=1, validation=False), env_args),
        # The base runner's train() is abstract and declares no warm-up support,
        # so it stands in for any runner that cannot honour a critic-only warm-up.
        'warmup_on_unsupported_runner': _refusal(
            {'happo': OnPolicyBaseRunner}, dict(args, exp_name='refuse-unsupported'),
            _algo_args(root / 'results', entries, threads=1), env_args),
    }
    (root / 'record.json').write_text(json.dumps(record))


# --- Test side: one cached run -----------------------------------------------

def _result():
    """The recorded job, run once per process; a failed run fails every test that reads it."""
    if 'error' in _CACHE:
        raise _CACHE['error']
    if 'record' not in _CACHE:
        root = Path(tempfile.mkdtemp(prefix='pretrained_runner_test_'))
        atexit.register(shutil.rmtree, root, ignore_errors=True)
        env = dict(os.environ, WANDB_MODE='disabled', CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1')
        try:
            done = subprocess.run([sys.executable, '-c', _DRIVER, str(root)], cwd=_ROOT, env=env,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  timeout=_TIMEOUT_SECONDS)
            if done.returncode != 0:
                raise RuntimeError(f'training driver exited {done.returncode}:\n{done.stderr[-3000:]}')
            _CACHE['record'] = json.loads((root / 'record.json').read_text())
        except Exception as exc:  # noqa: BLE001 - cached so the run is not repeated per test
            _CACHE['error'] = exc
            raise
    return _CACHE['record']


# --- Starting from saved actors ----------------------------------------------

def test_actors_start_as_the_saved_files_with_the_battery_actor_sliced():
    record = _result()
    assert record['initial'] == record['expected_initial']
    assert record['initial_types'] == ['StochasticPolicy', 'ObservationSlice']


def test_runner_refuses_the_wrong_number_of_saved_actors():
    message = _result()['refusals']['count']
    assert message is not None, 'a runner with one saved actor for two agents was built'
    assert message.startswith('ValueError') and 'needs 2 entries' in message, message


# --- Critic-only warm-up -----------------------------------------------------

def test_runner_counts_updates_from_one():
    assert [update['index'] for update in _result()['updates']] == [1, 2, 3]


def test_no_actor_is_asked_to_train_during_warmup():
    order = _result()['train_order']
    assert [entry for entry in order if entry[0] <= _WARMUP] == []
    assert [entry for entry in order if entry[0] == _WARMUP + 1] != []


def test_warmup_updates_leave_every_actor_unchanged_and_train_the_critic():
    updates = _result()['updates'][:_WARMUP]
    assert len(updates) == _WARMUP
    for update in updates:
        assert update['after']['actors'] == update['before']['actors'], update['n']
        assert update['after']['critic'] != update['before']['critic'], update['n']


def test_the_first_update_after_warmup_trains_both_actors_and_the_critic():
    update = _result()['updates'][_WARMUP]
    assert update['after']['critic'] != update['before']['critic']
    for index, (before, after) in enumerate(zip(update['before']['actors'], update['after']['actors'])):
        assert after != before, index


def test_warmup_reports_no_actor_training_info():
    updates = _result()['updates']
    assert [update['tags'] for update in updates[:_WARMUP]] == [[None, None]] * _WARMUP


def test_training_infos_are_reported_under_the_agent_that_produced_them():
    record = _result()
    called = [index for n, index in record['train_order'] if n == _WARMUP + 1]
    assert called == [1, 0], f'the shuffled order did not reach the runner: {called}'
    assert record['updates'][_WARMUP]['tags'] == [0, 1]


# --- Warm-up validation ------------------------------------------------------

def test_warmup_validations_are_reported_under_warmup_and_candidates_under_candidates():
    reports = _result()['reports']
    assert sorted(reports) == ['candidates/event-1/validation.json', 'warmup/event-1/validation.json',
                               'warmup/event-2/validation.json']
    assert {name: report['event'] for name, report in reports.items()} == {
        'candidates/event-1/validation.json': 1, 'warmup/event-1/validation.json': 1,
        'warmup/event-2/validation.json': 2}
    assert all(report['eligible'] for report in reports.values())


def test_warmup_traces_are_written_under_warmup():
    record = _result()
    assert [call['output_dir'] for call in record['validations']] == [
        'warmup/traces', 'warmup/traces', 'candidates/traces']
    assert [name for name in record['files'] if name.endswith('.csv')] == [
        'candidates/traces/event-1-february.csv', 'warmup/traces/event-1-february.csv',
        'warmup/traces/event-2-february.csv']


def test_warmup_validation_saves_no_snapshot_and_exports_nothing():
    calls = _result()['validations'][:_WARMUP]
    assert len(calls) == _WARMUP
    for call in calls:
        assert call['last'] is False and call['candidates'] is False and call['exports'] == [], call


def test_warmup_events_hold_only_their_report():
    files = _result()['files']
    assert [name for name in files if name.startswith('warmup/event-')] == [
        'warmup/event-1/validation.json', 'warmup/event-2/validation.json']


def test_the_first_candidate_validation_saves_its_snapshot_before_validating():
    call = _result()['validations'][_WARMUP]
    assert call['last'] is True and call['candidates'] is False and call['exports'] == [], call


def test_candidate_events_count_from_the_first_update_after_warmup():
    record = _result()
    assert [call['event'] for call in record['validations']] == [1, 2, 1]
    assert record['manifest_events'] == [1]
    assert record['last_event'] == 1


def test_the_first_candidate_is_exported_after_warmup():
    files = _result()['files']
    assert [name for name in files if '/' not in name and name.endswith('.pt')] == _CHECKPOINTS
    assert [name for name in files if name.startswith('candidates/event-') and name.endswith('.pt')] == [
        f'candidates/event-1/{name}' for name in _CHECKPOINTS]


def test_runner_refuses_warmup_without_fixed_month_validation():
    message = _result()['refusals']['warmup_without_validation']
    assert message is not None, 'a warm-up without fixed-month validation was accepted'
    assert message.startswith('ValueError') and 'fixed_month_validation' in message, message


def test_runner_refuses_warmup_when_its_class_cannot_skip_actor_updates():
    message = _result()['refusals']['warmup_on_unsupported_runner']
    assert message is not None, 'a warm-up was accepted by a runner that updates its actors every step'
    assert message.startswith('ValueError') and 'does not support it' in message, message


# --- The train.actor_warmup_updates checks -----------------------------------

_MISSING = object()


def _helper_args(*, warmup=_MISSING, validation=True, steps=1000, length=10, threads=5):
    """Arguments for 1000 // 10 // 5 = 20 updates."""
    args = {'train': {'num_env_steps': steps, 'episode_length': length, 'n_rollout_threads': threads},
            'eval': {'fixed_month_validation': {'enabled': validation}}}
    if warmup is not _MISSING:
        args['train']['actor_warmup_updates'] = warmup
    return args


def _refused(needle, **kwargs):
    from harl.utils.pretrained_actors import actor_warmup_updates
    supported = kwargs.pop('supported', True)
    try:
        actor_warmup_updates(_helper_args(**kwargs), supported=supported)
    except ValueError as exc:
        assert 'train.actor_warmup_updates' in str(exc) and needle in str(exc), str(exc)
        return
    raise AssertionError(f'{kwargs} was accepted')


def test_an_absent_or_null_setting_means_no_warmup_on_any_runner():
    from harl.utils.pretrained_actors import actor_warmup_updates
    assert actor_warmup_updates(_helper_args(), supported=False) == 0
    assert actor_warmup_updates(_helper_args(warmup=None), supported=False) == 0


def test_a_zero_setting_means_no_warmup_on_any_runner():
    from harl.utils.pretrained_actors import actor_warmup_updates
    assert actor_warmup_updates(_helper_args(warmup=0, validation=False), supported=False) == 0


def test_a_valid_setting_is_returned():
    from harl.utils.pretrained_actors import actor_warmup_updates
    assert actor_warmup_updates(_helper_args(warmup=5), supported=True) == 5
    assert actor_warmup_updates(_helper_args(warmup=19), supported=True) == 19


def test_the_setting_must_be_a_non_negative_integer():
    for value in (2.0, True, '2', -1):
        _refused('non-negative integer', warmup=value)


def test_the_setting_needs_a_runner_that_supports_it():
    _refused('does not support', warmup=2, supported=False)


def test_the_setting_needs_fixed_month_validation():
    _refused('fixed_month_validation', warmup=2, validation=False)


def test_the_setting_needs_fixed_month_validation_to_be_configured_at_all():
    from harl.utils.pretrained_actors import actor_warmup_updates
    args = _helper_args(warmup=2)
    del args['eval']['fixed_month_validation']
    try:
        actor_warmup_updates(args, supported=True)
    except ValueError as exc:
        assert 'fixed_month_validation' in str(exc), str(exc)
        return
    raise AssertionError('a warm-up without any validation block was accepted')


def test_the_setting_must_leave_a_candidate_update():
    _refused('no candidate update', warmup=20)
    _refused('no candidate update', warmup=21)


def test_runner_classes_declare_whether_they_skip_actor_updates():
    from harl.runners.on_policy_base_runner import OnPolicyBaseRunner
    from harl.runners.on_policy_ha_runner import OnPolicyHARunner
    from harl.runners.on_policy_ma_runner import OnPolicyMARunner
    assert OnPolicyHARunner.supports_actor_warmup is True
    assert OnPolicyMARunner.supports_actor_warmup is True
    assert OnPolicyBaseRunner.supports_actor_warmup is False


# --- The train.init_actors checks --------------------------------------------

def _entry(**overrides):
    entry = {'path': '/saved/actor.pt', 'sha256': 'a' * 64, 'obs_dim': 43}
    entry.update(overrides)
    return entry


def _init_args(entries=_MISSING, *, model_dir=None, share_param=False):
    train = {'model_dir': model_dir}
    if entries is not _MISSING:
        train['init_actors'] = entries
    return {'train': train, 'algo': {'share_param': share_param}}


def _refused_entries(needle, args, agents=2):
    from harl.utils.pretrained_actors import initial_actor_entries
    try:
        initial_actor_entries(args, agents)
    except ValueError as exc:
        assert needle in str(exc), f'expected {needle!r} in {str(exc)!r}'
        return str(exc)
    raise AssertionError(f'{args} was accepted')


def test_an_absent_or_null_list_means_a_fresh_start():
    from harl.utils.pretrained_actors import initial_actor_entries
    assert initial_actor_entries(_init_args(), 2) is None
    assert initial_actor_entries(_init_args(None), 2) is None


def test_a_valid_list_is_returned_unchanged():
    from harl.utils.pretrained_actors import initial_actor_entries
    entries = [_entry(), _entry(path='/saved/battery.pt', sha256='0123456789abcdef' * 4, obs_dim=32)]
    assert initial_actor_entries(_init_args(entries), 2) is entries


def test_the_list_needs_one_entry_per_agent_in_both_directions():
    _refused_entries('needs 2 entries, got 3', _init_args([_entry(), _entry(), _entry()]))
    _refused_entries('needs 2 entries, got 1', _init_args([_entry()]))
    _refused_entries('needs 2 entries, got 0', _init_args([]))


def test_the_list_must_be_a_list():
    _refused_entries('must be a list', _init_args((_entry(), _entry())))
    _refused_entries('must be a list', _init_args({'a': _entry(), 'b': _entry()}))
    _refused_entries('must be a list', _init_args('ab'))


def test_the_list_cannot_be_combined_with_a_model_dir():
    _refused_entries('train.model_dir', _init_args([_entry(), _entry()], model_dir='/some/run'))


def test_the_list_needs_separate_actors_per_agent():
    _refused_entries('share_param', _init_args([_entry(), _entry()], share_param=True))


def test_an_entry_must_be_a_mapping():
    for bad in ('path', ['path', 'sha256', 'obs_dim'], None, 3):
        _refused_entries('must be a mapping', _init_args([_entry(), bad]))


def test_an_entry_must_hold_exactly_the_three_keys():
    for key in ('path', 'sha256', 'obs_dim'):
        entry = _entry()
        del entry[key]
        _refused_entries(f'is missing {key}', _init_args([_entry(), entry]))
    _refused_entries('unknown key extra', _init_args([_entry(), _entry(extra=1)]))


def test_an_entry_path_must_be_a_non_empty_string():
    for bad in ('', 5, None, ['/saved/actor.pt']):
        _refused_entries('.path must be a non-empty string', _init_args([_entry(), _entry(path=bad)]))


def test_an_entry_digest_must_be_64_lowercase_hex_characters():
    for bad in ('a' * 63, 'a' * 65, '', 'A' * 64, 'g' * 64, ('a' * 63) + ' ', 7, None):
        _refused_entries('.sha256 must be 64 lowercase hex characters', _init_args([_entry(), _entry(sha256=bad)]))


def test_an_entry_width_must_be_a_positive_integer():
    for bad in (0, -1, 43.0, True, '43', None):
        _refused_entries('.obs_dim must be a positive integer', _init_args([_entry(), _entry(obs_dim=bad)]))


def test_a_refusal_names_the_entry_that_caused_it():
    assert 'init_actors[1]' in _refused_entries('', _init_args([_entry(), _entry(obs_dim=0)]))
    assert 'init_actors[0]' in _refused_entries('', _init_args([_entry(obs_dim=0), _entry()]))


# --- Warm-up window and warm-up report, on a bare runner ----------------------

def _bare_runner(**attributes):
    import types
    return types.SimpleNamespace(**attributes)


def test_the_warmup_window_is_updates_one_to_the_setting():
    from harl.runners.on_policy_base_runner import OnPolicyBaseRunner
    for index, expected in ((0, False), (1, True), (2, True), (3, False), (4, False)):
        stub = _bare_runner(update_index=index, actor_warmup_updates=2)
        assert OnPolicyBaseRunner.in_actor_warmup(stub) is expected, index
    assert OnPolicyBaseRunner.in_actor_warmup(_bare_runner(update_index=1, actor_warmup_updates=0)) is False


def test_a_warmup_report_records_whether_the_gates_would_pass():
    import harl.runners.on_policy_base_runner as base_module
    import harl.runners.validation_mixin as validation_module
    from harl.envs.sustaindc.fixed_month_validation import ValidationResult
    real = validation_module.validate_fixed_months
    validation_module.validate_fixed_months = lambda **kwargs: ValidationResult(
        event=kwargs['event'], cases=(), aggregate={'episode/terminal/soc_restore_grid_kwh': 5.0})
    try:
        for cap, expected in ((1.0, False), (10.0, True)):
            with tempfile.TemporaryDirectory() as directory:
                # A runner built without __init__, so the mixin's own hooks and helpers are present.
                stub = base_module.OnPolicyBaseRunner.__new__(base_module.OnPolicyBaseRunner)
                vars(stub).update(
                    warmup_event=0, save_dir=directory, env_args={}, actor=[], recurrent_n=1, rnn_hidden_size=64,
                    algo_args={'seed': {'seed': 7}},
                    fixed_validation={'seed': 102, 'max_terminal_soc_restore_grid_kwh': cap})
                stub._run_warmup_validation()
                report = json.loads((Path(directory) / 'warmup' / 'event-1' / 'validation.json').read_text())
                assert report['event'] == 1 and report['eligible'] is expected, (cap, report)
    finally:
        validation_module.validate_fixed_months = real


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
