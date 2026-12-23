"""The workload source selector and the ``jobs`` block (job-level workload plan, Task 2).

``workload.source`` picks the workload: ``utilization``, today's hourly-utilization path and the default, or one of
the two job sources, which read atomic jobs from a portion of a prepared dataset. Only the job sources read the
top-level ``jobs`` block:

- ``dataset``: the dataset manifest, a bare file name under ``data/Workload/``. It names the training portion and
  never the held-out one.
- ``portion_file``: the portion this simulator reads, a bare file name under ``data/Workload/``. The pipeline sets
  it per phase.
- ``pools``: the facility's units per pool, GPUs or nodes, each positive and a whole number of thousandths, as the
  job table stores units.
- ``power_table``: the power table, a path relative to the dc-rl root.
- ``warmup_days``: whole days of the portion replayed before each episode, default 7.
"""
import math
from dataclasses import dataclass
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Mapping

SOURCES = ('utilization', 'job_trace', 'job_generator')
JOB_SOURCES = ('job_trace', 'job_generator')

_REQUIRED = ('dataset', 'portion_file', 'pools', 'power_table')
_KEYS = _REQUIRED + ('warmup_days',)
_DEFAULT_WARMUP_DAYS = 7


@dataclass(frozen=True)
class JobsConfig:
    dataset: str
    portion_file: str
    pools: Mapping[str, float]
    power_table: str
    warmup_days: int = _DEFAULT_WARMUP_DAYS


def _bare_name(value, key):
    if not isinstance(value, str) or value in ('', '.', '..') or '/' in value or '\\' in value:
        raise ValueError(f'jobs.{key} must be a bare file name under data/Workload/, not {value!r}')
    return value


def _relative_path(value, key):
    if not isinstance(value, str) or value == '' or '\\' in value:
        raise ValueError(f'jobs.{key} must be a path relative to the dc-rl root, not {value!r}')
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'jobs.{key} must be a path relative to the dc-rl root, not {value!r}')
    return value


def _units(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'jobs.pools.{name} must be a finite number of units, not {value!r}')
    milli = float(value) * 1000.0
    whole = round(milli)
    if abs(milli - whole) > 1e-6 or whole < 1:
        raise ValueError(f'jobs.pools.{name} must be a whole number of thousandths, at least 0.001, not {value!r}')
    return float(value)


def validate_jobs_block(raw: Mapping) -> JobsConfig:
    """The ``jobs`` block as a ``JobsConfig``; any unknown, missing or malformed key raises ``ValueError``."""
    if not isinstance(raw, Mapping):
        raise ValueError('jobs must be a mapping')
    unknown = sorted(set(raw) - set(_KEYS), key=repr)
    if unknown:
        raise ValueError(f'jobs.{unknown[0]} is unknown')
    missing = [key for key in _REQUIRED if key not in raw]
    if missing:
        raise ValueError(f'jobs.{missing[0]} is required')
    pools = raw['pools']
    if not isinstance(pools, Mapping) or not pools:
        raise ValueError('jobs.pools must be a non-empty mapping of pool name to units')
    checked = {}
    for name, value in pools.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f'jobs.pools has a pool name that is not a non-empty string: {name!r}')
        checked[name] = _units(value, name)
    warmup = raw.get('warmup_days', _DEFAULT_WARMUP_DAYS)
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f'jobs.warmup_days must be a whole number of days, at least 0, not {warmup!r}')
    return JobsConfig(dataset=_bare_name(raw['dataset'], 'dataset'),
                      portion_file=_bare_name(raw['portion_file'], 'portion_file'),
                      pools=MappingProxyType(checked),
                      power_table=_relative_path(raw['power_table'], 'power_table'),
                      warmup_days=warmup)
