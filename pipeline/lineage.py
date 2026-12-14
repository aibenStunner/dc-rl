"""Which saved actor each agent starts from at each pipeline stage, and the carry rule.

Every actor that goes forward is an ``ActorRef``: the agent, the file's path relative to
the dc-rl root, its SHA-256, the agent's native observation width and the stage, seed and
validation event that produced it. ``path`` goes into ``init_actors`` unchanged, and
``obs_dim`` is always the agent's native width, never a pair stage's padded width.

A prior's selection record names its headline under ``headline_actor``. A pair stage's
selection record names the actors it started from, ``incoming``, the actors it hands on,
``carried``, and the carry kind, ``carry``:

* ``headline`` when the stage's criteria are met. Both headline actors go forward, and
  they must come from one seed and one event of that stage.
* ``incoming`` when they are not. The stage's incoming actors pass through unchanged.

``fold_lineage`` starts from the prior headlines and applies each pair record's
``carried`` in stage order. A record that does not start from exactly what the fold
before it holds raises ``LineageBreak``. ``incoming_actors`` reads the records a stage
depends on and folds them, so a pair or joint stage loads only what the records say, and
``verify_actor_files`` proves the files on disk are the ones the records name.

Pure bookkeeping: nothing here launches, loads an actor or scores. At import the module
needs only the standard library and ``pipeline.records``. ``pipeline.config`` pulls in
the simulator and torch, so ``incoming_actors`` imports from it when it is called.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path, PurePosixPath

from pipeline.records import sha256_file

CARRY_KINDS = ('headline', 'incoming')
_SHA256 = re.compile(r'[0-9a-f]{64}')


# --- Errors -------------------------------------------------------------------

class LineageError(Exception):
    """A lineage problem at one stage. ``stage`` names it, and so does the message."""

    def __init__(self, stage: str, detail: str = ''):
        super().__init__(stage, detail)
        self.stage = stage
        self.detail = detail

    def __str__(self):
        return f'{self.stage}: {self.detail}' if self.detail else str(self.stage)


class LineageBreak(LineageError):
    """A stage's record does not follow from the records before it."""


class LineageMissing(LineageError):
    """A selection record a later stage depends on does not exist."""


class MixedCarry(LineageError):
    """A met stage would carry actors that are not one headline of that stage.

    ``stage`` is the headline's origin stage, or its distinct origin stages joined by
    commas when the refs disagree even on that.
    """


# --- Actor references -------------------------------------------------------------

def _check_int(name: str, value, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f'ActorRef.{name} must be an integer of at least {minimum}, not {value!r}')


@dataclass(frozen=True)
class ActorRef:
    """One saved actor: whose it is, where it is, its SHA-256 and where it came from."""
    agent: str
    path: str
    sha256: str
    obs_dim: int
    origin_stage: str
    seed: int
    event: int

    def __post_init__(self):
        for name in ('agent', 'path', 'origin_stage'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f'ActorRef.{name} must be a non-empty string, not {value!r}')
        if not isinstance(self.sha256, str) or _SHA256.fullmatch(self.sha256) is None:
            raise ValueError(f'ActorRef.sha256 must be 64 lowercase hex characters, not {self.sha256!r}')
        _check_int('obs_dim', self.obs_dim, 1)
        _check_int('seed', self.seed, 0)
        _check_int('event', self.event, 1)       # validation events count from 1

    def init_entry(self) -> dict:
        """The ``train.init_actors`` entry for this actor: exactly path, sha256 and obs_dim."""
        return {'path': self.path, 'sha256': self.sha256, 'obs_dim': self.obs_dim}

    def to_json(self) -> dict:
        return {name: getattr(self, name) for name in REF_KEYS}

    @classmethod
    def from_json(cls, data: Mapping) -> ActorRef:
        """The ref ``data`` describes. A missing or unknown key raises ``ValueError``."""
        if not isinstance(data, Mapping):
            raise ValueError(f'an actor reference must be a mapping, not {type(data).__name__}')
        missing = [key for key in REF_KEYS if key not in data]
        if missing:
            raise ValueError(f'actor reference is missing {missing}')
        unknown = sorted(str(key) for key in data if key not in REF_KEYS)
        if unknown:
            raise ValueError(f'actor reference has unknown keys {unknown}')
        return cls(**{key: data[key] for key in REF_KEYS})

    def _name(self) -> str:
        return f'{self.origin_stage} seed {self.seed} event {self.event} sha256 {self.sha256[:12]}'


REF_KEYS = tuple(field.name for field in fields(ActorRef))


def _ref_map(label: str, refs) -> dict[str, ActorRef]:
    """``refs`` as a plain dict, checking each value is an ActorRef filed under its own agent."""
    if not isinstance(refs, Mapping):
        raise TypeError(f'{label} must map agent to ActorRef, not {type(refs).__name__}')
    out = {}
    for agent, ref in refs.items():
        if not isinstance(ref, ActorRef):
            raise TypeError(f'{label}[{agent!r}] must be an ActorRef, not {type(ref).__name__}')
        if ref.agent != agent:
            raise ValueError(f'{label}[{agent!r}] holds the actor of {ref.agent}')
        out[agent] = ref
    return out


def headline_refs(harl_run: Path, event: int, *, learners: Sequence[str], native_obs_dim: Mapping[str, int],
                  origin_stage: str, seed: int, root: Path) -> dict[str, ActorRef]:
    """The refs of one candidate event's actors, one per learner, in learner order.

    Learner ``i`` is ``<harl_run>/models/candidates/event-<event>/actor_agent<i>.pt``. Its
    path is stored relative to ``root``, its SHA-256 is read from the file and its
    ``obs_dim`` is the agent's native width from ``native_obs_dim``. A run outside
    ``root`` or a learner without a native width raises ``ValueError``; a missing file
    raises ``FileNotFoundError``.
    """
    _check_int('event', event, 1)
    if isinstance(learners, (str, bytes)):
        raise ValueError(f'learners must be a list of agents, not {learners!r}')
    learners = tuple(learners)
    if not learners or len(set(learners)) != len(learners):
        raise ValueError(f'learners must name at least one agent, each once, not {list(learners)}')
    root_abs = Path(os.path.abspath(root))
    event_dir = Path(os.path.abspath(harl_run)) / 'models' / 'candidates' / f'event-{event}'
    try:
        relative_dir = event_dir.relative_to(root_abs)
    except ValueError:
        raise ValueError(f'{harl_run} is not inside the dc-rl root {root}, so its actors '
                         f'cannot be named relative to it') from None
    refs = {}
    for index, agent in enumerate(learners):
        if agent not in native_obs_dim:
            raise ValueError(f'no native observation width for {agent}')
        name = f'actor_agent{index}.pt'
        refs[agent] = ActorRef(agent=agent, path=(relative_dir / name).as_posix(),
                               sha256=sha256_file(event_dir / name), obs_dim=native_obs_dim[agent],
                               origin_stage=origin_stage, seed=seed, event=event)
    return refs


# --- The carry rule -------------------------------------------------------------

@dataclass(frozen=True)
class CarryOutcome:
    """What a pair stage hands on: ``headline`` or ``incoming``, and the refs themselves."""
    kind: str
    actors: dict[str, ActorRef]

    def __post_init__(self):
        if self.kind not in CARRY_KINDS:
            raise ValueError(f'carry kind must be one of {list(CARRY_KINDS)}, not {self.kind!r}')
        object.__setattr__(self, 'actors', _ref_map('actors', self.actors))


def _sources(refs: Mapping[str, ActorRef]) -> set[tuple[str, int, int]]:
    return {(ref.origin_stage, ref.seed, ref.event) for ref in refs.values()}


def carry(incoming: Mapping[str, ActorRef], *, headline: Mapping[str, ActorRef] | None,
          met: bool) -> CarryOutcome:
    """The actors a pair stage hands on.

    Met: the headline's refs, which must cover exactly ``incoming``'s agents and share one
    ``(origin_stage, seed, event)``, else ``MixedCarry``. Met with no headline raises
    ``ValueError``. Not met: ``incoming`` unchanged, whatever the headline.
    """
    if met not in (True, False):
        raise TypeError(f'met must be true or false, not {met!r}')
    incoming = _ref_map('incoming', incoming)
    if not met:
        return CarryOutcome('incoming', incoming)
    if not headline:
        raise ValueError('the criteria are met but there is no headline to carry')
    headline = _ref_map('headline', headline)
    stage = ', '.join(sorted({ref.origin_stage for ref in headline.values()}))
    if set(headline) != set(incoming):
        raise MixedCarry(stage, f'the headline holds {sorted(headline)}, but the stage trained '
                                f'{sorted(incoming)}')
    if len(_sources(headline)) != 1:
        named = '; '.join(f'{agent} from {ref._name()}' for agent, ref in headline.items())
        raise MixedCarry(stage, f'the headline actors come from different seeds or events: {named}')
    return CarryOutcome('headline', headline)


# --- Folding the records ---------------------------------------------------------

def _refs_from_json(stage: str, key: str, raw) -> dict[str, ActorRef]:
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f'{stage}: {key} must map each learner to an actor reference, not {raw!r}')
    refs = {}
    for agent, data in raw.items():
        try:
            ref = ActorRef.from_json(data)
        except ValueError as exc:
            raise ValueError(f'{stage}: {key}[{agent!r}]: {exc}') from None
        if ref.agent != agent:
            raise ValueError(f'{stage}: {key}[{agent!r}] holds the actor of {ref.agent}')
        refs[agent] = ref
    return refs


def _pair_record(record) -> tuple[str, str, dict[str, ActorRef], dict[str, ActorRef]]:
    """``(stage, carry, incoming, carried)`` from a pair selection record. Other keys are ignored."""
    if not isinstance(record, Mapping):
        raise ValueError(f'a pair selection record must be a mapping, not {type(record).__name__}')
    stage = record.get('stage')
    if not isinstance(stage, str) or not stage:
        raise ValueError(f'a pair selection record must name its stage, not {stage!r}')
    for key in ('carry', 'incoming', 'carried'):
        if key not in record:
            raise ValueError(f'{stage}: the selection record has no {key!r}')
    kind = record['carry']
    if kind not in CARRY_KINDS:
        raise ValueError(f'{stage}: carry must be one of {list(CARRY_KINDS)}, not {kind!r}')
    return (stage, kind, _refs_from_json(stage, 'incoming', record['incoming']),
            _refs_from_json(stage, 'carried', record['carried']))


def _check_carried(stage: str, kind: str, incoming: dict, carried: dict) -> None:
    """A record's ``carried`` must be what its carry kind says it is."""
    if kind == 'incoming':
        if carried != incoming:
            raise LineageBreak(stage, 'carry is incoming, but carried differs from incoming')
        return
    if set(carried) != set(incoming):
        raise LineageBreak(stage, f'carry is headline, but carried holds {sorted(carried)} and '
                                  f'incoming {sorted(incoming)}')
    sources = _sources(carried)
    if len(sources) != 1 or next(iter(sources))[0] != stage:
        named = '; '.join(f'{agent} from {ref._name()}' for agent, ref in carried.items())
        raise LineageBreak(stage, f'carry is headline, but carried is not one seed and event of '
                                  f'this stage: {named}')


def fold_lineage(prior_refs: Mapping[str, ActorRef], pair_records: Sequence[Mapping]) -> dict[str, ActorRef]:
    """The actors in hand after the priors and then each pair record, applied in order.

    A record whose ``incoming`` is not exactly the fold so far, or whose ``carried``
    contradicts its carry kind, raises ``LineageBreak`` naming its stage. A malformed
    record raises ``ValueError`` naming its stage.
    """
    fold = _ref_map('prior_refs', prior_refs)
    for record in pair_records:
        stage, kind, incoming, carried = _pair_record(record)
        changed = [agent for agent, ref in incoming.items() if fold.get(agent) != ref]
        if changed:
            named = '; '.join(
                f'{agent} is {incoming[agent]._name()}, the lineage holds '
                f'{fold[agent]._name() if agent in fold else "no actor"}' for agent in changed)
            raise LineageBreak(stage, f'incoming differs from the stages before it: {named}')
        _check_carried(stage, kind, incoming, carried)
        fold.update(carried)
    return fold


def _prior_headline(stage: str, record, agent: str) -> ActorRef:
    """The headline a prior's selection record names, checked against the prior's agent."""
    if not isinstance(record, Mapping) or 'headline_actor' not in record:
        raise ValueError(f'{stage}: the selection record names no headline_actor')
    try:
        ref = ActorRef.from_json(record['headline_actor'])
    except ValueError as exc:
        raise ValueError(f'{stage}: headline_actor: {exc}') from None
    if ref.agent != agent or ref.origin_stage != stage:
        raise LineageBreak(stage, f'headline_actor is the {ref.agent} actor from {ref.origin_stage}, '
                                  f'not the {agent} actor from {stage}')
    return ref


def incoming_actors(read_selection: Callable[[str], Mapping], order: Sequence[str], stage: str,
                    learners: Sequence[str]) -> dict[str, ActorRef]:
    """The refs ``learners`` start from at ``stage``, in learner order.

    Reads the selection record of every prior and pair stage before ``stage`` in
    ``order``, and nothing else, then folds them. A reader that raises
    ``FileNotFoundError`` becomes ``LineageMissing`` for that stage. A learner the fold
    does not hold, or a ``stage`` outside ``order``, raises ``ValueError``.
    """
    from pipeline.config import AGENT_OF_PRIOR, stage_kind

    order = tuple(order)
    if stage not in order:
        raise ValueError(f'stage {stage!r} is not in the stage order {list(order)}')
    if isinstance(learners, (str, bytes)):
        raise ValueError(f'learners must be a list of agents, not {learners!r}')
    learners = tuple(learners)
    prior_refs = {}
    pair_records = []
    for name in order[:order.index(stage)]:
        kind = stage_kind(name)
        if kind not in ('prior', 'pair'):
            continue
        try:
            record = read_selection(name)
        except FileNotFoundError as exc:
            raise LineageMissing(name, 'its selection record does not exist, so the actors it '
                                       'hands on are unknown') from exc
        if kind == 'prior':
            ref = _prior_headline(name, record, AGENT_OF_PRIOR[name[len('prior-'):]])
            prior_refs[ref.agent] = ref
        else:
            # A record filed under another stage breaks the lineage here. A record with no
            # stage at all is malformed, and fold_lineage refuses it with ValueError.
            if isinstance(record, Mapping) and 'stage' in record and record['stage'] != name:
                raise LineageBreak(name, f'its selection record names stage {record["stage"]!r}')
            pair_records.append(record)
    fold = fold_lineage(prior_refs, pair_records)
    absent = [agent for agent in learners if agent not in fold]
    if absent:
        raise ValueError(f'{stage}: the lineage before it holds no actor for {absent}')
    return {agent: fold[agent] for agent in learners}


# --- Files and comparison ----------------------------------------------------------

def _inside_root(path: str) -> bool:
    posix = PurePosixPath(path)
    return not (posix.is_absolute() or Path(path).is_absolute() or '..' in posix.parts)


def verify_actor_files(refs: Mapping[str, ActorRef], root: Path) -> list[str]:
    """One line per ref whose file is missing, unreadable or of another SHA-256.

    Empty when every file under ``root`` is the one its ref names. Each line names the
    agent and its origin stage. A path that leaves ``root``, absolute or through ``..``,
    is reported and never read.
    """
    root = Path(root)
    problems = []
    for agent, ref in _ref_map('refs', refs).items():
        where = f'{agent} from {ref.origin_stage} seed {ref.seed} event {ref.event}'
        if not _inside_root(ref.path):
            problems.append(f'{where}: {ref.path} is not a path inside the dc-rl root, so it was not read')
            continue
        try:
            actual = sha256_file(root / ref.path)
        except FileNotFoundError:
            problems.append(f'{where}: {ref.path} is missing')
            continue
        except OSError as error:
            problems.append(f'{where}: {ref.path} is unreadable, {type(error).__name__}')
            continue
        if actual != ref.sha256:
            problems.append(f'{where}: {ref.path} has sha256 {actual}, the record names {ref.sha256}')
    return problems


def same_actors(a: Mapping[str, ActorRef], b: Mapping[str, ActorRef]) -> bool:
    """True when ``a`` and ``b`` hold the same agents with equal SHA-256 for each."""
    a = _ref_map('a', a)
    b = _ref_map('b', b)
    return set(a) == set(b) and all(a[agent].sha256 == b[agent].sha256 for agent in a)
