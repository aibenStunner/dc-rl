"""Starting a run from saved actors: the observation slice and the entry checks.

A step-3 run starts both of its learners from saved actors. The workload actor
reads the 43 values its environment emits. The battery actor was trained on 32
values, and the runner buffers pad it to 43 with zeros. ``ObservationSlice``
hands such an actor exactly its native 32, so the saved weights load unchanged
and reproduce the saved policy bit for bit.

Run standalone: ``python3 tests/test_pretrained_actors.py``.
"""
import copy
import hashlib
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
_NATIVE = 32
_PADDED = 43
_BATCH = 5
_CACHE = {}


def _algo_args():
    with open(_ROOT / 'harl/configs/algos_cfgs/happo_battery_only.yaml') as handle:
        return yaml.safe_load(handle)


def _box(width):
    return gym.spaces.Box(-np.inf, np.inf, (width,), np.float32)


def _build(width, seed):
    from harl.algorithms.actors import ALGO_REGISTRY
    algo_args = _algo_args()
    torch.manual_seed(seed)
    return ALGO_REGISTRY['happo']({**algo_args['model'], **algo_args['algo']},
                                  _box(width), gym.spaces.Discrete(3), device=torch.device('cpu'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fixture():
    """One saved native actor per module run: (directory, native actor, entry)."""
    if not _CACHE:
        directory = Path(tempfile.mkdtemp(prefix='pretrained_actors_test_'))
        actor = _build(_NATIVE, seed=11)
        path = directory / 'actor_agent0.pt'
        torch.save(actor.actor.state_dict(), path)
        _CACHE['value'] = (directory, actor, {'path': str(path), 'sha256': _sha(path), 'obs_dim': _NATIVE})
    return _CACHE['value']


def _inputs(width=_PADDED, native=_NATIVE, seed=3):
    generator = np.random.default_rng(seed)
    obs = np.zeros((_BATCH, width), dtype=np.float32)
    obs[:, :native] = generator.normal(size=(_BATCH, native)).astype(np.float32)
    return obs, np.zeros((_BATCH, 1, 64), dtype=np.float32), np.ones((_BATCH, 1), dtype=np.float32)


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _train_args(**train):
    algo_args = _algo_args()
    algo_args['train'].update(train)
    return algo_args


# --- The slice ---------------------------------------------------------------

def test_slice_reproduces_the_native_actor_bit_for_bit():
    from harl.utils.pretrained_actors import ObservationSlice
    _, native, _ = _fixture()
    shim = ObservationSlice(native.actor, _NATIVE)
    obs, rnn, masks = _inputs()
    native_obs = np.ascontiguousarray(obs[:, :_NATIVE])
    shim.eval()
    native.actor.eval()
    with torch.no_grad():
        got = shim(obs, rnn, masks, None, True)
        want = native.actor(native_obs, rnn, masks, None, True)
        for left, right in zip(got, want):
            assert torch.equal(left, right)
        actions = torch.from_numpy(np.array([[0], [1], [2], [1], [0]], dtype=np.float32))
        got = shim.evaluate_actions(obs, rnn, actions, masks)
        want = native.actor.evaluate_actions(native_obs, rnn, actions, masks)
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
        assert torch.equal(got[2].logits, want[2].logits)


def test_slice_refuses_nonzero_padding_in_every_call():
    from harl.utils.pretrained_actors import ObservationSlice
    _, native, _ = _fixture()
    shim = ObservationSlice(native.actor, _NATIVE)
    actions = torch.zeros((_BATCH, 1))
    for column in (_NATIVE, _PADDED - 1):  # the first and the last padding column
        obs, rnn, masks = _inputs()
        obs[2, column] = 0.25
        _expect(ValueError, 'nonzero padding', shim, obs, rnn, masks, None, True)
        _expect(ValueError, 'nonzero padding', shim.evaluate_actions, obs, rnn, actions, masks)


def test_slice_refuses_an_observation_narrower_than_the_actor():
    from harl.utils.pretrained_actors import ObservationSlice
    _, native, _ = _fixture()
    shim = ObservationSlice(native.actor, _NATIVE)
    obs, rnn, masks = _inputs(width=_NATIVE - 1, native=_NATIVE - 1)
    _expect(ValueError, 'narrower', shim, obs, rnn, masks, None, True)


class _Recorder(torch.nn.Module):
    """A policy stand-in that records the observation tensors it is handed."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, obs, *rest):
        self.seen.append(obs)
        return obs

    def evaluate_actions(self, obs, *rest):
        self.seen.append(obs)
        return obs


def test_slice_hands_the_policy_the_native_columns_as_a_contiguous_tensor():
    from harl.utils.pretrained_actors import ObservationSlice
    policy = _Recorder()
    shim = ObservationSlice(policy, _NATIVE)
    obs, rnn, masks = _inputs()
    shim(obs, rnn, masks, None, True)
    shim.evaluate_actions(obs, rnn, None, masks)
    assert len(policy.seen) == 2
    for seen in policy.seen:
        assert tuple(seen.shape) == (_BATCH, _NATIVE)
        assert seen.is_contiguous()
        assert torch.equal(seen, torch.from_numpy(obs[:, :_NATIVE].copy()))


def test_slice_keeps_native_checkpoint_keys_and_round_trips():
    from harl.utils.pretrained_actors import ObservationSlice
    _, native, _ = _fixture()
    shim = ObservationSlice(native.actor, _NATIVE)
    state = shim.state_dict()
    assert list(state) == list(native.actor.state_dict())
    other = _build(_NATIVE, seed=99)
    assert not all(torch.equal(state[key], other.actor.state_dict()[key]) for key in state)
    ObservationSlice(other.actor, _NATIVE).load_state_dict(state)
    for key, value in other.actor.state_dict().items():
        assert torch.equal(value, state[key])


def test_slice_shares_parameters_so_an_existing_optimizer_still_trains_them():
    from harl.utils.pretrained_actors import ObservationSlice
    actor = _build(_NATIVE, seed=5)
    before = {name: parameter.detach().clone() for name, parameter in actor.actor.named_parameters()}
    shim = ObservationSlice(actor.actor, _NATIVE)
    assert [id(p) for p in shim.parameters()] == [id(p) for p in actor.actor.parameters()]
    obs, rnn, masks = _inputs()
    actions = torch.from_numpy(np.array([[0], [1], [2], [1], [0]], dtype=np.float32))
    log_probs, entropy, _ = shim.evaluate_actions(obs, rnn, actions, masks)
    (-log_probs.mean() - 0.1 * entropy.mean()).backward()
    assert any(parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
               for parameter in actor.actor.parameters())
    actor.actor_optimizer.step()
    assert any(not torch.equal(before[name], parameter) for name, parameter in actor.actor.named_parameters())


def test_slice_passes_train_and_eval_modes_to_the_policy():
    from harl.utils.pretrained_actors import ObservationSlice
    actor = _build(_NATIVE, seed=6)
    shim = ObservationSlice(actor.actor, _NATIVE)
    shim.eval()
    assert not actor.actor.training
    shim.train()
    assert actor.actor.training


# --- The entries -------------------------------------------------------------

def test_no_entries_means_no_pretrained_start():
    from harl.utils.pretrained_actors import initial_actor_entries
    assert initial_actor_entries(_train_args(), 2) is None
    assert initial_actor_entries(_train_args(init_actors=None), 2) is None


def test_entries_are_returned_when_complete():
    from harl.utils.pretrained_actors import initial_actor_entries
    _, _, entry = _fixture()
    entries = initial_actor_entries(_train_args(init_actors=[entry, dict(entry)], model_dir=None), 2)
    assert entries == [entry, entry]


def test_entries_refuse_a_wrong_count_a_model_dir_and_shared_parameters():
    from harl.utils.pretrained_actors import initial_actor_entries
    _, _, entry = _fixture()
    _expect(ValueError, 'needs 2 entries, got 1',
            initial_actor_entries, _train_args(init_actors=[entry]), 2)
    _expect(ValueError, 'model_dir',
            initial_actor_entries, _train_args(init_actors=[entry, entry], model_dir='/somewhere'), 2)
    args = _train_args(init_actors=[entry, entry])
    args['algo']['share_param'] = True
    _expect(ValueError, 'share_param', initial_actor_entries, args, 2)


def test_entries_refuse_missing_unknown_and_malformed_keys():
    from harl.utils.pretrained_actors import initial_actor_entries
    _, _, entry = _fixture()
    for missing in ('path', 'sha256', 'obs_dim'):
        broken = {key: value for key, value in entry.items() if key != missing}
        _expect(ValueError, f'init_actors[1] is missing {missing}',
                initial_actor_entries, _train_args(init_actors=[entry, broken]), 2)
    _expect(ValueError, 'init_actors[0] has unknown key extra',
            initial_actor_entries, _train_args(init_actors=[dict(entry, extra=1), entry]), 2)
    for bad in (0, -3, 3.5, True, '32'):
        _expect(ValueError, 'obs_dim',
                initial_actor_entries, _train_args(init_actors=[dict(entry, obs_dim=bad), entry]), 2)
    for bad in ('', 5, None):
        _expect(ValueError, 'path',
                initial_actor_entries, _train_args(init_actors=[dict(entry, path=bad), entry]), 2)
    for bad in ('abc', 'g' * 64, 'A' * 64, 7):  # short, not hex, uppercase, not a string
        _expect(ValueError, 'sha256',
                initial_actor_entries, _train_args(init_actors=[dict(entry, sha256=bad), entry]), 2)
    _expect(ValueError, 'init_actors[1] must be a mapping',
            initial_actor_entries, _train_args(init_actors=[entry, 'not an entry']), 2)
    _expect(ValueError, 'must be a list',
            initial_actor_entries, _train_args(init_actors={'0': entry}), 2)


# --- Building from an entry --------------------------------------------------

def _build_from(entry, width=_PADDED, index=0, algo_args=None):
    from harl.utils.pretrained_actors import build_initial_actor
    algo_args = algo_args or _algo_args()
    return build_initial_actor(entry, index=index, algo='happo', algo_args=algo_args,
                               obs_space=_box(width), act_space=gym.spaces.Discrete(3),
                               device=torch.device('cpu'))


def test_built_actor_reproduces_the_saved_actor_on_padded_observations():
    _, native, entry = _fixture()
    built = _build_from(entry)
    obs, rnn, masks = _inputs()
    with torch.no_grad():
        got = built.act(obs, rnn, masks, None, True)
        want = native.act(obs[:, :_NATIVE], rnn, masks, None, True)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    assert list(built.actor.state_dict()) == list(native.actor.state_dict())
    for key, value in native.actor.state_dict().items():
        assert torch.equal(built.actor.state_dict()[key], value)


def test_built_actor_trains_through_its_own_optimizer_and_saves_native_weights():
    _, _, entry = _fixture()
    built = _build_from(entry)
    before = {key: value.clone() for key, value in built.actor.state_dict().items()}
    obs, rnn, masks = _inputs()
    actions = torch.from_numpy(np.array([[0], [1], [2], [1], [0]], dtype=np.float32))
    log_probs, entropy, _ = built.evaluate_actions(obs, rnn, actions, masks)
    built.actor_optimizer.zero_grad()
    (-log_probs.mean() - 0.1 * entropy.mean()).backward()
    built.actor_optimizer.step()
    after = built.actor.state_dict()
    assert list(after) == list(before)
    assert any(not torch.equal(before[key], after[key]) for key in before)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'actor.pt'
        torch.save(after, path)
        reloaded = _build(_NATIVE, seed=0)
        reloaded.actor.load_state_dict(torch.load(path, weights_only=True))


def test_a_full_width_entry_loads_without_trimming():
    directory, _, _ = _fixture()
    wide = _build(_PADDED, seed=21)
    path = directory / 'wide.pt'
    torch.save(wide.actor.state_dict(), path)
    built = _build_from({'path': str(path), 'sha256': _sha(path), 'obs_dim': _PADDED})
    obs, rnn, masks = _inputs()
    with torch.no_grad():
        got = built.act(obs, rnn, masks, None, True)
        want = wide.act(obs, rnn, masks, None, True)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_building_refuses_a_changed_file_a_missing_file_and_a_wrong_width():
    directory, _, entry = _fixture()
    _expect(ValueError, 'init_actors[1].sha256 mismatch',
            _build_from, dict(entry, sha256='0' * 64), index=1)
    _expect(ValueError, 'init_actors[0] file not found',
            _build_from, dict(entry, path=str(directory / 'missing.pt')))
    _expect(ValueError, 'init_actors[0] does not load',
            _build_from, dict(entry, obs_dim=_NATIVE + 1))
    _expect(ValueError, 'wider than the observation',
            _build_from, entry, width=_NATIVE - 1)


def test_building_refuses_a_checkpoint_with_a_missing_or_extra_tensor():
    directory, native, entry = _fixture()
    state = copy.deepcopy(native.actor.state_dict())
    del state[next(iter(state))]
    short = directory / 'short.pt'
    torch.save(state, short)
    _expect(ValueError, 'init_actors[0] does not load',
            _build_from, {'path': str(short), 'sha256': _sha(short), 'obs_dim': _NATIVE})
    state = copy.deepcopy(native.actor.state_dict())
    state['stray.weight'] = torch.zeros(1)
    extra = directory / 'extra.pt'
    torch.save(state, extra)
    _expect(ValueError, 'init_actors[0] does not load',
            _build_from, {'path': str(extra), 'sha256': _sha(extra), 'obs_dim': _NATIVE})


class _Trap:
    """Unpickling this opens a file, so a loader that runs pickled code leaves a mark."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, 'w'))


def test_building_never_runs_code_stored_in_a_checkpoint():
    directory, _, _ = _fixture()
    marker = directory / 'trap-ran'
    trap = directory / 'trap.pt'
    torch.save({'x': _Trap(str(marker))}, trap)
    _expect(ValueError, 'init_actors[0] does not load',
            _build_from, {'path': str(trap), 'sha256': _sha(trap), 'obs_dim': _NATIVE})
    assert not marker.exists()


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
