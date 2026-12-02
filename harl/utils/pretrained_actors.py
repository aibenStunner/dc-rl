"""Start a run's actors from saved checkpoints.

``train.init_actors`` lists one entry per agent: ``{path, sha256, obs_dim}``.
The runner builds each listed actor from the saved weights instead of a random
start. The file's SHA-256 is checked against the entry before anything loads, so
a run records exactly which weights it began from.

An actor trained on a narrower observation than the runner now provides is
wrapped in ``ObservationSlice``. The runner buffers pad every agent to the widest
observation with zeros, so the slice hands the actor its native values and
refuses any nonzero value beyond them. The saved weights load unchanged and the
saved policy is reproduced bit for bit.

``train.actor_warmup_updates`` holds every actor still for that many updates
while the fresh critic fits to the saved policies' returns. Warm-up needs a
runner that can skip actor updates and fixed-month validation, so a warm-up
report cannot reach the legacy evaluate-and-save path. At least one update must
remain after warm-up.
"""
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces

from harl.algorithms.actors import ALGO_REGISTRY
from harl.utils.envs_tools import check

ENTRY_KEYS = ('path', 'sha256', 'obs_dim')


class ObservationSlice(nn.Module):
    """Give a policy the first ``native_dim`` observation values and nothing else.

    The policy's parameters are the module's own, so an optimizer built on the
    policy still trains them. ``state_dict`` and ``load_state_dict`` pass through,
    which keeps checkpoint keys identical to the policy's.
    """

    def __init__(self, policy, native_dim):
        super().__init__()
        self.policy = policy
        self.native_dim = int(native_dim)

    def _native(self, obs):
        obs = check(obs)
        width = obs.shape[-1]
        if width < self.native_dim:
            raise ValueError(f'observation width {width} is narrower than the actor input {self.native_dim}')
        if width > self.native_dim and bool((obs[..., self.native_dim:] != 0).any()):
            raise ValueError(f'observation has nonzero padding beyond the actor input {self.native_dim}')
        return obs[..., :self.native_dim].contiguous()

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        return self.policy(self._native(obs), rnn_states, masks, available_actions, deterministic)

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        return self.policy.evaluate_actions(
            self._native(obs), rnn_states, action, masks, available_actions, active_masks)

    def state_dict(self, *args, **kwargs):
        return self.policy.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, *args, **kwargs):
        return self.policy.load_state_dict(state_dict, *args, **kwargs)


def _check_entry(index, entry):
    """Refuse an entry that is not exactly {path, sha256, obs_dim} with sound values."""
    label = f'init_actors[{index}]'
    if not isinstance(entry, dict):
        raise ValueError(f'{label} must be a mapping with keys {list(ENTRY_KEYS)}')
    for key in ENTRY_KEYS:
        if key not in entry:
            raise ValueError(f'{label} is missing {key}')
    for key in entry:
        if key not in ENTRY_KEYS:
            raise ValueError(f'{label} has unknown key {key}')
    if not isinstance(entry['path'], str) or not entry['path']:
        raise ValueError(f'{label}.path must be a non-empty string')
    digest = entry['sha256']
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError(f'{label}.sha256 must be 64 lowercase hex characters')
    obs_dim = entry['obs_dim']
    if type(obs_dim) is not int or obs_dim <= 0:
        raise ValueError(f'{label}.obs_dim must be a positive integer, got {obs_dim!r}')


def initial_actor_entries(algo_args, num_agents):
    """Return the validated ``train.init_actors`` entries, or None when the run starts fresh."""
    train = algo_args['train']
    entries = train.get('init_actors')
    if entries is None:
        return None
    if not isinstance(entries, list):
        raise ValueError(f'train.init_actors must be a list, got {type(entries).__name__}')
    if len(entries) != num_agents:
        raise ValueError(f'train.init_actors needs {num_agents} entries, got {len(entries)}')
    if train.get('model_dir') is not None:
        raise ValueError('train.init_actors and train.model_dir are both set; start from one of them')
    if algo_args['algo'].get('share_param'):
        raise ValueError('train.init_actors needs one actor per agent, but algo.share_param is true')
    for index, entry in enumerate(entries):
        _check_entry(index, entry)
    return entries


def actor_warmup_updates(algo_args, *, supported):
    """Return the number of critic-only updates; 0 when ``train.actor_warmup_updates`` is absent, null or 0.

    A positive count is refused unless the runner skips actor updates
    (``supported``), fixed-month validation is enabled, and at least one update
    remains after the warm-up to produce a candidate.
    """
    train = algo_args['train']
    value = train.get('actor_warmup_updates')
    if value is None:
        return 0
    if type(value) is not int or value < 0:
        raise ValueError(f'train.actor_warmup_updates must be a non-negative integer, got {value!r}')
    if value == 0:
        return 0
    if not supported:
        raise ValueError('train.actor_warmup_updates is set but this runner does not support it')
    if not algo_args['eval'].get('fixed_month_validation', {}).get('enabled', False):
        raise ValueError('train.actor_warmup_updates needs eval.fixed_month_validation.enabled')
    updates = train['num_env_steps'] // train['episode_length'] // train['n_rollout_threads']
    if value >= updates:
        raise ValueError(f'train.actor_warmup_updates {value} leaves no candidate update in {updates} updates')
    return value


def build_initial_actor(entry, *, index, algo, algo_args, obs_space, act_space, device):
    """Build agent ``index`` from its saved actor, wrapped in a slice when it is narrower."""
    _check_entry(index, entry)
    label = f'init_actors[{index}]'
    width = int(obs_space.shape[0])
    native = entry['obs_dim']
    if native > width:
        raise ValueError(f'{label}.obs_dim {native} is wider than the observation {width}')
    path = Path(entry['path'])
    if not path.is_file():
        raise ValueError(f'{label} file not found: {path}')
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry['sha256']:
        raise ValueError(f'{label}.sha256 mismatch: file {digest}, entry {entry["sha256"]}')
    agent = ALGO_REGISTRY[algo](
        {**algo_args['model'], **algo_args['algo']},
        spaces.Box(-np.inf, np.inf, (native,), np.float32), act_space, device)
    try:
        # The bytes that were hashed are the bytes that load.
        state = torch.load(io.BytesIO(data), map_location=device, weights_only=True)
        agent.actor.load_state_dict(state)
    except Exception as exc:
        raise ValueError(f'{label} does not load as a {native}-wide actor: {exc}') from exc
    if native < width:
        agent.actor = ObservationSlice(agent.actor, native)
    return agent
