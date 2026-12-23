"""Per-agent linear entropy schedules for the on-policy runners (happo, haa2c and mappo).

Design: ``docs/superpowers/specs/2026-12-15-cooling-entropy-exploration-design.md``. A seed config's
``algo.entropy_schedules`` maps an agent name to ``{start, end}``; ``pipeline.config.seed_config`` writes it for a
listed prior. Before update ``u`` of ``U``, counted from 0, the agent's actor trains at

    f = u / (U - 1)
    entropy_coef = (1 - f) * start + f * end

so the first update uses ``start`` and the last ``end``, both exactly, and a one-update stage runs at ``start``.
``OnPolicyBaseRunner.run`` applies it beside ``lr_decay``; an agent the block does not name keeps its yaml
``entropy_coef``.
"""
import math
import numbers
from collections.abc import Mapping, Sequence

# The simulator's agents, in order, for an environment that names none.
_SHIPPED_AGENTS = ('agent_ls', 'agent_dc', 'agent_bat')


def _index(label, value):
    if not isinstance(value, numbers.Integral) or isinstance(value, bool):
        raise ValueError(f'{label} must be an integer, not {value!r}')
    return int(value)


def entropy_coef_at(start: float, end: float, update: int, updates: int) -> float:
    """The coefficient before update ``update`` (0 to ``updates - 1``) of a stage of ``updates`` updates."""
    updates = _index('updates', updates)
    update = _index('update', update)
    if updates < 1:
        raise ValueError(f'updates must be at least 1, not {updates}')
    if not 0 <= update < updates:
        raise ValueError(f'update {update} must lie in 0 to {updates - 1}, the stage\'s {updates} updates')
    if start == end or updates == 1:
        return start
    fraction = update / (updates - 1)
    return (1.0 - fraction) * start + fraction * end


def _coefficient(label, value):
    if not isinstance(value, numbers.Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{label} must be a finite number of at least 0, not {value!r}')
    return float(value)


def actor_entropy_schedules(algo_args: Mapping, env_args: Mapping, num_agents: int, *,
                            share_param: bool) -> dict[int, tuple[str, float, float]]:
    """``{actor index: (agent, start, end)}`` for ``algo.entropy_schedules``, or ``{}`` when the key is absent.

    The actors are the pipeline's learners when the environment has a ``pipeline_lockstep`` block, else its
    ``agents`` or the simulator's three; there must be ``num_agents`` of them. ``ValueError`` names the problem.
    """
    block = (algo_args.get('algo') or {}).get('entropy_schedules')
    if block is None:
        return {}
    if not isinstance(block, Mapping):
        raise ValueError(f'algo.entropy_schedules must map an agent name to {{start, end}}, not {block!r}')
    if share_param:
        raise ValueError('algo.entropy_schedules needs share_param false: shared actors have one entropy_coef')
    lockstep = env_args.get('pipeline_lockstep')
    if isinstance(lockstep, Mapping) and 'learners' in lockstep:
        names = list(lockstep['learners'])
    else:
        names = list(env_args.get('agents') or _SHIPPED_AGENTS)
    if len(names) != num_agents:
        raise ValueError(f'algo.entropy_schedules: the environment names the actors {names}, but the runner '
                         f'has num_agents {num_agents}')
    schedules = {}
    for agent, entry in block.items():
        if agent not in names:
            raise ValueError(f'algo.entropy_schedules.{agent} is not one of the actors {names}')
        if not isinstance(entry, Mapping) or set(entry) != {'start', 'end'}:
            raise ValueError(f'algo.entropy_schedules.{agent} must hold exactly start and end, not {entry!r}')
        start = _coefficient(f'algo.entropy_schedules.{agent}.start', entry['start'])
        end = _coefficient(f'algo.entropy_schedules.{agent}.end', entry['end'])
        schedules[names.index(agent)] = (agent, start, end)
    return dict(sorted(schedules.items()))


def require_entropy_knob(actors: Sequence, schedules: Mapping[int, tuple], algo: str) -> None:
    """``ValueError`` when a scheduled actor has no ``entropy_coef`` to set, as hatrpo's has not."""
    for index, (agent, _, _) in schedules.items():
        if not hasattr(actors[index], 'entropy_coef'):
            raise ValueError(f'{algo} has no entropy_coef to schedule for {agent}: algo.entropy_schedules is for '
                             'happo, haa2c and mappo')
