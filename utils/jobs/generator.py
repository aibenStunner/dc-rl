"""Job-type generator (design 9.15): a versioned spec of job classes drawn into two 365-day portions.

A spec declares the pools (units per pool), a target mean utilization per pool and, per job class, its pool, a unit
count and a runtime distribution, a priority class, deferrability and ``max_delay_s``, its share of the pool's
unit-hours and a 7 x 24 hour-of-week arrival profile, Monday first. A class's ``type`` (its own name unless given)
is the job type written to the table; its watts come from the power table the spec names, never from the spec.

Arrival rates follow Little's law, ignoring capacity blocking: lambda = U_pool x units_pool x share /
(E[units] x E[runtime]) per second. Each hour h draws Poisson(lambda x m_h x 3,600) arrivals, with the profile
normalised to mean 1 over the week and day 0 a Monday, at uniform whole seconds within the hour. The portion is
the identity on the simulator's year, so day d uses profile row d mod 7.
"""
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import yaml

from utils.jobs.helios import DATASET_ID
from utils.jobs.power import load_power_table
from utils.jobs.schema import COLUMNS, DAY_S, DEFAULT_MAX_DELAY_S, MAX_PRIORITY_CLASSES, validate_table

ROOT = Path(__file__).resolve().parents[2]
GENERATOR_VERSION = 1
YEAR_S = 365 * DAY_S
HOURS_PER_WEEK = 168
_SPEC_KEYS = {'schema_version', 'dataset_id', 'seed', 'power_table', 'pools', 'target_utilization', 'types'}
_TYPE_KEYS = {'pool', 'units', 'runtime_s', 'priority_class', 'deferrable', 'max_delay_s', 'share', 'profile'}
_LOGNORMAL_KEYS = {'mu', 'sigma', 'min', 'max'}
_SHARE_TOLERANCE = 1e-9


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _whole(value: float, step: float) -> bool:
    return abs(value / step - round(value / step)) <= 1e-9


def _check_dist(where: str, dist, *, step: float, what: str) -> dict:
    """A plain copy of ``dist`` once valid; values are whole multiples of ``step`` (``what`` names the unit)."""
    if not (isinstance(dist, Mapping) and len(dist) == 1 and next(iter(dist)) in ('discrete', 'lognormal')):
        raise ValueError(f'{where}: a distribution is {{discrete: [[value, weight], ...]}} or '
                         f'{{lognormal: {{mu, sigma, min, max}}}}, discrete or lognormal only, not {dist!r}')
    if 'discrete' in dist:
        pairs = dist['discrete']
        if not (isinstance(pairs, (list, tuple)) and pairs):
            raise ValueError(f'{where}: discrete needs at least one [value, weight] pair')
        clean = []
        for pair in pairs:
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and all(map(_is_number, pair))):
                raise ValueError(f'{where}: {pair!r} is not a [value, weight] pair of numbers')
            value, weight = float(pair[0]), float(pair[1])
            if not weight > 0:
                raise ValueError(f'{where}: weight {pair[1]!r} must be above 0')
            if not (value >= step and _whole(value, step)):
                raise ValueError(f'{where}: value {pair[0]!r} must be {what}, at least {step:g}')
            clean.append([value, weight])
        return {'discrete': clean}
    params = dist['lognormal']
    if not (isinstance(params, Mapping) and set(params) == _LOGNORMAL_KEYS and all(map(_is_number, params.values()))):
        raise ValueError(f'{where}: lognormal needs exactly the numbers {sorted(_LOGNORMAL_KEYS)}')
    clean = {key: float(params[key]) for key in ('mu', 'sigma', 'min', 'max')}
    if not clean['sigma'] > 0:
        raise ValueError(f'{where}: lognormal sigma must be above 0')
    if not step <= clean['min'] < clean['max']:
        raise ValueError(f'{where}: lognormal min must be at least {step:g} ({what}) and below max')
    return {'lognormal': clean}


def _largest(dist: Mapping) -> float:
    return max(v for v, _ in dist['discrete']) if 'discrete' in dist else dist['lognormal']['max']


@dataclass(frozen=True)
class TypeSpec:
    """One job class. ``units`` and ``runtime_s`` are distributions (``expected_mean``); ``profile`` is 7 rows of 24
    hour-of-week multipliers, Monday first; ``job_type`` is the table's ``type`` and the power table's key."""
    pool: str
    units: Mapping
    runtime_s: Mapping
    priority_class: int
    deferrable: bool
    max_delay_s: int | None
    share: float
    profile: tuple[tuple[float, ...], ...]
    job_type: str

    @property
    def delay_s(self) -> int:
        if self.max_delay_s is None:
            return DEFAULT_MAX_DELAY_S if self.deferrable else 0
        return self.max_delay_s


def _check_type(name: str, raw, pools: Mapping[str, float]) -> TypeSpec:
    where = f'types.{name}'
    if not (isinstance(raw, Mapping) and _TYPE_KEYS <= set(raw) <= _TYPE_KEYS | {'type'}):
        raise ValueError(f'{where}: keys must be {sorted(_TYPE_KEYS)} and optionally type')
    pool = raw['pool']
    if pool not in pools:
        raise ValueError(f'{where}: pool {pool!r} is not one of the pools {sorted(pools)}')
    units = _check_dist(f'{where}.units', raw['units'], step=0.001, what='whole thousandths of a unit')
    runtime = _check_dist(f'{where}.runtime_s', raw['runtime_s'], step=1.0, what='whole seconds')
    if _largest(units) > pools[pool]:
        raise ValueError(f'{where}: a job of {_largest(units):g} units is larger than the pool {pool!r} of '
                         f'{pools[pool]:g}; it could never run')
    if not (_is_int(raw['priority_class']) and 0 <= raw['priority_class'] < MAX_PRIORITY_CLASSES):
        raise ValueError(f'{where}: priority_class must be 0 (highest) to {MAX_PRIORITY_CLASSES - 1}')
    deferrable, delay = raw['deferrable'], raw['max_delay_s']
    if not isinstance(deferrable, bool):
        raise ValueError(f'{where}: deferrable must be true or false')
    if delay is not None and not _is_int(delay):
        raise ValueError(f'{where}: max_delay_s must be whole seconds or null')
    if deferrable and delay is not None and delay <= 0:
        raise ValueError(f'{where}: max_delay_s must be above 0 for a deferrable class, or null for a day')
    if not deferrable and delay not in (None, 0):
        raise ValueError(f'{where}: max_delay_s must be 0 or null for a class that is not deferrable')
    share = raw['share']
    if not (_is_number(share) and 0 < share <= 1):
        raise ValueError(f'{where}: share must be above 0 and at most 1')
    profile = raw['profile']
    if not (isinstance(profile, (list, tuple)) and len(profile) == 7
            and all(isinstance(row, (list, tuple)) and len(row) == 24 for row in profile)):
        raise ValueError(f'{where}: profile must be 7 rows (Monday first) of 24 hourly multipliers')
    if not all(_is_number(v) and v >= 0 for row in profile for v in row):
        raise ValueError(f'{where}: profile multipliers must be finite and at least 0')
    if not sum(v for row in profile for v in row) > 0:
        raise ValueError(f'{where}: profile has no hour above 0, so the class would never arrive')
    job_type = raw.get('type', name)
    if not (isinstance(job_type, str) and job_type):
        raise ValueError(f'{where}: type must be a non-empty job type name')
    return TypeSpec(pool=pool, units=units, runtime_s=runtime, priority_class=raw['priority_class'],
                    deferrable=deferrable, max_delay_s=delay, share=float(share),
                    profile=tuple(tuple(float(v) for v in row) for row in profile), job_type=job_type)


@dataclass(frozen=True)
class GeneratorSpec:
    """``pools`` maps each pool to its units; ``power_table`` is a path, relative to the dc-rl root unless absolute."""
    dataset_id: str
    seed: int
    power_table: str
    pools: Mapping[str, float]
    target_utilization: Mapping[str, float]
    types: Mapping[str, TypeSpec]


def _resolve(path: str) -> Path:
    return ROOT / path                      # an absolute path stays as it is


def load_spec(path) -> GeneratorSpec:
    """The generator spec at ``path``, refused unless every class's type has a power figure in its pool."""
    raw = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError(f'{path} is not a generator spec mapping')
    if set(raw) != _SPEC_KEYS:
        raise ValueError(f'{path}: keys must be exactly {sorted(_SPEC_KEYS)}; missing {sorted(_SPEC_KEYS - set(raw))}, '
                         f'unexpected {sorted(map(str, set(raw) - _SPEC_KEYS))}')
    if raw['schema_version'] != 1:
        raise ValueError(f'{path}: schema_version must be 1, not {raw["schema_version"]!r}')
    if not (isinstance(raw['dataset_id'], str) and DATASET_ID.match(raw['dataset_id'])):
        raise ValueError(f'{path}: dataset_id must be letters, digits, ".", "_" or "-", starting with a letter or '
                         f'digit')
    if not (_is_int(raw['seed']) and raw['seed'] >= 0):
        raise ValueError(f'{path}: seed must be a whole number, at least 0')
    if not (isinstance(raw['power_table'], str) and raw['power_table']):
        raise ValueError(f'{path}: power_table must name the power table file')
    pools = raw['pools']
    if not (isinstance(pools, dict) and pools
            and all(isinstance(k, str) and k and _is_number(v) and v > 0 for k, v in pools.items())):
        raise ValueError(f'{path}: pools must map each pool name to its units, above 0')
    target = raw['target_utilization']
    if not (isinstance(target, dict) and set(target) == set(pools)
            and all(_is_number(v) and 0 < v <= 1 for v in target.values())):
        raise ValueError(f'{path}: target_utilization must give each pool {sorted(pools)} a value above 0 and at '
                         f'most 1')
    if not (isinstance(raw['types'], dict) and raw['types']):
        raise ValueError(f'{path}: types must declare at least one job class')
    types = {}
    for name, spec in raw['types'].items():
        if not (isinstance(name, str) and DATASET_ID.match(name)):
            raise ValueError(f'{path}: job class {name!r} must be letters, digits, ".", "_" or "-", starting with a '
                             f'letter or digit')
        types[name] = _check_type(name, spec, pools)
    for pool in pools:
        total = sum(t.share for t in types.values() if t.pool == pool)
        if abs(total - 1.0) > _SHARE_TOLERANCE:
            raise ValueError(f'{path}: the shares of pool {pool!r} sum to {total:g}, not 1')
    table = load_power_table(_resolve(raw['power_table']))
    for name, t in types.items():
        if t.job_type not in table.types:
            raise ValueError(f'types.{name}: type {t.job_type!r} has no active_w_per_unit in the power table '
                             f'{raw["power_table"]}')
        if table.types[t.job_type][0] != t.pool:
            raise ValueError(f'types.{name}: type {t.job_type!r} draws from pool {table.types[t.job_type][0]!r} in '
                             f'the power table, not {t.pool!r}')
    return GeneratorSpec(dataset_id=raw['dataset_id'], seed=raw['seed'], power_table=raw['power_table'],
                         pools={k: float(v) for k, v in pools.items()},
                         target_utilization={k: float(v) for k, v in target.items()}, types=types)


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def expected_mean(dist: Mapping) -> float:
    """The mean of a weighted discrete list, or of a lognormal clipped to [min, max]:
    a Phi(alpha) + b (1 - Phi(beta)) + e^(mu + sigma^2/2) [Phi(beta - sigma) - Phi(alpha - sigma)],
    alpha = (ln a - mu) / sigma, beta = (ln b - mu) / sigma."""
    if 'discrete' in dist:
        pairs = dist['discrete']
        return sum(v * w for v, w in pairs) / sum(w for _, w in pairs)
    p = dist['lognormal']
    mu, sigma, a, b = p['mu'], p['sigma'], p['min'], p['max']
    alpha, beta = (math.log(a) - mu) / sigma, (math.log(b) - mu) / sigma
    return (a * _phi(alpha) + b * (1.0 - _phi(beta))
            + math.exp(mu + sigma * sigma / 2.0) * (_phi(beta - sigma) - _phi(alpha - sigma)))


def type_rates(spec: GeneratorSpec) -> dict[str, float]:
    """Arrivals per second per class, by Little's law."""
    return {name: spec.target_utilization[t.pool] * spec.pools[t.pool] * t.share
            / (expected_mean(t.units) * expected_mean(t.runtime_s)) for name, t in spec.types.items()}


def _draw(dist: Mapping, rng: np.random.Generator, n: int, step: float) -> np.ndarray:
    if 'discrete' in dist:
        values = np.array([v for v, _ in dist['discrete']], dtype=float)
        weights = np.array([w for _, w in dist['discrete']], dtype=float)
        return rng.choice(values, size=n, p=weights / weights.sum())
    p = dist['lognormal']
    drawn = np.clip(rng.lognormal(mean=p['mu'], sigma=p['sigma'], size=n), p['min'], p['max'])
    return np.round(drawn / step) * step


def generate_portion(spec: GeneratorSpec, rng: np.random.Generator, *, days: int = 365) -> pd.DataFrame:
    """One portion of ``days`` days on the canonical table; classes are drawn in name order from ``rng``."""
    if not (_is_int(days) and days > 0):
        raise ValueError('days must be a whole number above 0')
    hours = days * 24
    hour_of_week = np.arange(hours) % HOURS_PER_WEEK
    starts = np.arange(hours, dtype=np.int64) * 3600
    rates = type_rates(spec)
    frames = []
    for name in sorted(spec.types):
        t = spec.types[name]
        profile = np.asarray(t.profile, dtype=float).reshape(HOURS_PER_WEEK)
        counts = rng.poisson(rates[name] * (profile / profile.mean())[hour_of_week] * 3600.0)
        n = int(counts.sum())
        submit = np.repeat(starts, counts) + rng.integers(0, 3600, size=n)
        units = _draw(t.units, rng, n, 0.001)
        runtime = _draw(t.runtime_s, rng, n, 1.0).astype(np.int64)
        frames.append(pd.DataFrame({
            'job_id': [f'{name}:{i}' for i in range(n)], 'submit_s': submit, 'runtime_s': runtime, 'pool': t.pool,
            'units': units, 'type': t.job_type, 'priority_class': t.priority_class, 'deferrable': t.deferrable,
            'max_delay_s': t.delay_s, 'power_scale': 1.0, 'source_status': 'generated'}, columns=list(COLUMNS)))
    table = pd.concat(frames, ignore_index=True)
    table = table.astype({'submit_s': 'int64', 'runtime_s': 'int64', 'units': 'float64', 'priority_class': 'int64',
                          'deferrable': 'bool', 'max_delay_s': 'int64', 'power_scale': 'float64'})
    table = table.sort_values(['submit_s', 'job_id'], kind='mergesort').reset_index(drop=True)
    validate_table(table)
    return table


def training_report(spec: GeneratorSpec, train: pd.DataFrame, length_s: int) -> list[str]:
    """Achieved against target utilization per pool, and each class's share of its pool's unit-hours."""
    lines = []
    work = train['units'] * train['runtime_s']
    classes = train['job_id'].str.split(':', n=1).str[0]
    for pool in spec.pools:
        pool_work = float(work[train['pool'] == pool].sum())
        achieved = pool_work / (spec.pools[pool] * length_s)
        lines.append(f'training utilization, pool {pool}: achieved {achieved:.3f} against target '
                     f'{spec.target_utilization[pool]:.3f}')
        for name, t in spec.types.items():
            if t.pool == pool:
                share = float(work[classes == name].sum()) / pool_work if pool_work else 0.0
                lines.append(f'training share of pool {pool} unit-hours, {name}: {share:.3f} against {t.share:.3f}')
    return lines
