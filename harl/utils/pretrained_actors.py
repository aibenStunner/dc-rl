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

The off-policy algorithms hasac and had3qn take the observation first and hold
no recurrent state. ``build_initial_off_policy_agent`` starts one from its saved
network (hasac's actor, had3qn's Q-network, whose target it refreshes), sliced by
``OffPolicyObservationSlice``. Fixed-month validation drives them through
deterministic adapters: ``DeterministicPolicyActor``, hasac's policy mode, and
``QNetActor``, the argmax over had3qn's online Q-network, each handed a zero
state of shape ``OFF_POLICY_STATE_SHAPE``. ``validation_actor``,
``build_validation_actor`` and ``validation_state_shape`` are that one rule for
every algorithm. The off-policy runner's validation, the pipeline's transfer
gate and its month scorer all take their actors from them, so a run's warm-up
record and the gate's frozen figures come from the same actors.

haddpg, hatd3, maddpg and matd3 (``CONTINUOUS_ADAPTER_ALGORITHMS``) train behind
the pipeline environment's three-bin adapter on ``Box(-1, 1, (1,))``. They take
the observation first and hold no recurrent state either, so they warm-start
through ``build_initial_off_policy_agent``, which refreshes their target policy
too, and validate at ``OFF_POLICY_STATE_SHAPE``. Their validation actor is
``ThreeBinActor``: ``three_bin`` of the policy's action with no exploration
noise, played on the environment without the adapter.
"""
import copy
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces

from harl.algorithms.actors import ALGO_REGISTRY
from harl.utils.action_adapters import three_bin_space, three_bins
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


# --- Off-policy agents and the deterministic validation actors -------------------------

# The off-policy algorithms whose warm start and fixed-month validation are defined: the
# thesis pipeline's group ``port``.
OFF_POLICY_VALIDATED_ALGORITHMS = ("hasac", "had3qn")
# The continuous-action algorithms, the pipeline's group ``opt_in``, whose warm start and fixed-month validation
# are defined behind the three-bin adapter.
CONTINUOUS_ADAPTER_ALGORITHMS = ("haddpg", "hatd3", "maddpg", "matd3")
# ``(recurrent_n, rnn_hidden_size)``: validate_fixed_months hands every actor a zero state
# of shape (1, recurrent_n, rnn_hidden_size). The off-policy networks hold none and pass it
# back, so it only needs a shape; this is the one the off-policy runner validates with.
OFF_POLICY_STATE_SHAPE = (1, 1)


class OffPolicyObservationSlice(ObservationSlice):
    """``ObservationSlice`` for the off-policy networks, which take the observation first.

    hasac's policy is called as ``(obs, available_actions, stochastic)`` and has
    ``get_logits(obs, available_actions)``; had3qn's Q-network is called as ``(obs)``.
    Neither holds a recurrent state, so every other argument passes through unchanged.
    """

    def forward(self, obs, *args, **kwargs):
        return self.policy(self._native(obs), *args, **kwargs)

    def get_logits(self, obs, *args, **kwargs):
        return self.policy.get_logits(self._native(obs), *args, **kwargs)


def build_initial_off_policy_agent(entry, *, index, algo, algo_args, obs_space, act_space, device):
    """Build agent ``index`` from its saved network: hasac's actor, had3qn's Q-network, or a continuous policy.

    ``build_initial_actor`` checks the entry and its SHA-256 and loads the network. A
    network narrower than the observation reads only its native values. had3qn's target
    network, and the target policy of haddpg, hatd3, maddpg and matd3, is then refreshed
    from the loaded network, so the first targets come from the warm start rather than
    from the random network it was copied from at construction.
    """
    known = OFF_POLICY_VALIDATED_ALGORITHMS + CONTINUOUS_ADAPTER_ALGORITHMS
    if algo not in known:
        raise ValueError(f"train.init_actors warm start is defined for {list(known)}, not {algo}")
    agent = build_initial_actor(entry, index=index, algo=algo, algo_args=algo_args,
                                obs_space=obs_space, act_space=act_space, device=device)
    native = None
    if isinstance(agent.actor, ObservationSlice):
        native = agent.actor.native_dim
        agent.actor = OffPolicyObservationSlice(agent.actor.policy, native)
    if algo == "had3qn" or algo in CONTINUOUS_ADAPTER_ALGORITHMS:
        agent.target_actor.load_state_dict(agent.actor.state_dict())
        if native is not None:
            agent.target_actor = OffPolicyObservationSlice(agent.target_actor, native)
    return agent


class DeterministicPolicyActor:
    """hasac's actor in deterministic mode, behind the ``act`` call fixed-month validation makes.

    The action is the policy's mode, as the legacy evaluation's ``add_random=False`` gives.
    The off-policy actors hold no recurrent state, so the state passes through unchanged.
    """

    def __init__(self, agent):
        self.agent = agent

    def act(self, obs, rnn_states, masks, available_actions=None, deterministic=True):
        if not deterministic:
            raise ValueError("a validation actor acts deterministically")
        actions = self.agent.get_actions(obs, available_actions, stochastic=False)
        return actions, torch.as_tensor(rnn_states)


class QNetActor:
    """had3qn's greedy policy: the argmax over one agent's Q-values, behind the validation ``act`` call.

    It reads the Q-network directly. ``HAD3QN.get_actions`` draws ``np.random.random()``
    for its epsilon test even when it acts greedily, which would move NumPy's stream. Like
    that greedy action, it ignores ``available_actions``.
    """

    def __init__(self, qnet):
        self.qnet = qnet

    def act(self, obs, rnn_states, masks, available_actions=None, deterministic=True):
        if not deterministic:
            raise ValueError("a validation actor acts deterministically")
        device = next(self.qnet.parameters()).device
        obs = check(obs).to(dtype=torch.float32, device=device)
        return self.qnet(obs).argmax(dim=-1, keepdim=True), torch.as_tensor(rnn_states)


class ThreeBinActor:
    """A continuous-action agent behind the validation ``act`` call: ``three_bin`` of its noise-free action.

    haddpg, hatd3, maddpg and matd3 train through the pipeline environment's three-bin adapter, which quantizes
    each action before acting. Validation, the transfer gate and the month scorer play the environment without the
    adapter (``validation_env_args``), so the actor quantizes here instead: the deterministic policy's output, with
    no exploration noise (``get_actions(obs, False)``), each value mapped by ``three_bin``, as int64. It draws no
    random number and passes the state back unchanged.
    """

    def __init__(self, agent):
        self.agent = agent

    def act(self, obs, rnn_states, masks, available_actions=None, deterministic=True):
        if not deterministic:
            raise ValueError("a validation actor acts deterministically")
        values = self.agent.get_actions(obs, False).detach().cpu()
        bins = torch.tensor(three_bins(values.numpy()), dtype=torch.int64).reshape(values.shape)
        return bins, torch.as_tensor(rnn_states)


def cpu_validation_agent(agent):
    """A CPU copy of continuous agent ``agent`` that acts as it does, for validation; ``agent`` is untouched.

    Fixed-month validation plays this copy so the runner computes on the CPU, as the transfer gate and the month
    scorer do, wherever training runs. The policy is deep-copied with every tensor it holds on the CPU, including
    the plain ``scale`` and ``mean`` attributes that ``Module.to`` does not move. The target policy and the
    optimizer are left out: a validation actor calls only ``get_actions(obs, False)``.
    """
    cpu = torch.device("cpu")
    clone = copy.copy(agent)
    clone.actor = copy.deepcopy(agent.actor).to(cpu)
    for module in clone.actor.modules():
        for name, value in list(vars(module).items()):
            if isinstance(value, torch.Tensor):
                setattr(module, name, value.to(cpu))
        if isinstance(getattr(module, "tpdv", None), dict):
            module.tpdv = dict(module.tpdv, device=cpu)
    clone.tpdv = dict(agent.tpdv, device=cpu)
    for name, value in list(vars(agent).items()):
        if isinstance(value, torch.Tensor):
            setattr(clone, name, value.to(cpu))
    clone.target_actor = None
    clone.actor_optimizer = None
    return clone


def validation_actor(agent, *, algo):
    """The actor fixed-month validation drives for ``agent``, an ``algo`` agent: the one deterministic rule.

    hasac: ``DeterministicPolicyActor(agent)``, the policy's mode. had3qn:
    ``QNetActor(agent.actor)``, the argmax over the online Q-network. haddpg, hatd3, maddpg
    and matd3: ``ThreeBinActor(agent)``, three_bin of the noise-free action. Any other
    algorithm: the agent itself, whose own ``act(..., deterministic=True)`` the validator
    calls. An agent that is not an ``algo`` agent, or that has no ``act`` and no adapter, is
    refused, so an actor is never driven by another algorithm's rule.
    """
    family = ALGO_REGISTRY.get(algo)
    if family is None or not isinstance(agent, family):
        raise ValueError(f"fixed-month validation of {algo} needs a {algo} agent, not {type(agent).__name__}")
    if algo == "hasac":
        return DeterministicPolicyActor(agent)
    if algo == "had3qn":
        return QNetActor(agent.actor)
    if algo in CONTINUOUS_ADAPTER_ALGORITHMS:
        return ThreeBinActor(agent)
    if not callable(getattr(agent, "act", None)):
        raise ValueError(f"fixed-month validation has no deterministic actor for {algo}")
    return agent


def build_validation_actor(entry, *, index, algo, algo_args, obs_space, act_space, device):
    """Agent ``index``'s deterministic validation actor, built from its saved network.

    hasac, had3qn and the four continuous algorithms: ``build_initial_off_policy_agent``,
    then ``validation_actor``, the adapters the off-policy runner validates with. A
    continuous policy is built on the space it trained on, ``three_bin_space()``, when
    ``act_space`` is that space or the environment's own ``Discrete(3)``, the one the gate
    and the scorer play; any other space is refused. Every other algorithm: the agent
    ``build_initial_actor`` builds, unchanged. Either way the file's SHA-256 is checked
    against the entry before anything loads, and a network narrower than ``obs_space``
    reads only its native values.
    """
    if algo in CONTINUOUS_ADAPTER_ALGORITHMS:
        trained = three_bin_space()
        if not (act_space == trained or (isinstance(act_space, spaces.Discrete) and act_space.n == 3)):
            raise ValueError(f"{algo} validates in the three bins of Discrete(3), not on {act_space}")
        act_space = trained
    common = dict(index=index, algo=algo, algo_args=algo_args, obs_space=obs_space, act_space=act_space,
                  device=device)
    if algo in OFF_POLICY_VALIDATED_ALGORITHMS or algo in CONTINUOUS_ADAPTER_ALGORITHMS:
        return validation_actor(build_initial_off_policy_agent(entry, **common), algo=algo)
    return validation_actor(build_initial_actor(entry, **common), algo=algo)


def validation_state_shape(algo, algo_args):
    """``(recurrent_n, rnn_hidden_size)`` of the zero state the validator hands each ``algo`` actor.

    On-policy: the model's ``recurrent_n`` and last hidden size, as the on-policy runners
    validate. hasac, had3qn, haddpg, hatd3, maddpg and matd3: ``OFF_POLICY_STATE_SHAPE``,
    as the off-policy runner validates; their models name neither.
    """
    if algo in OFF_POLICY_VALIDATED_ALGORITHMS or algo in CONTINUOUS_ADAPTER_ALGORITHMS:
        return OFF_POLICY_STATE_SHAPE
    model = algo_args['model']
    return model['recurrent_n'], model['hidden_sizes'][-1]


def validation_network(actor):
    """The network a validation actor acts with: hasac's or a continuous policy, had3qn's Q-network, or the actor."""
    if isinstance(actor, (DeterministicPolicyActor, ThreeBinActor)):
        return actor.agent.actor
    if isinstance(actor, QNetActor):
        return actor.qnet
    return actor.actor
