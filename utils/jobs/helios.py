"""Helios adapter: SenseTime's Helios GPU cluster trace (SC '21) to the canonical job table (design 9.2, 9.13).

The raw input is each cluster's ``cluster_log.csv``, the Slurm log the HeliosData README documents, with
``HELIOS_COLUMNS`` in order. Rows are dropped, counted and recorded in the manifest by these rules (``DROP_RULES``):

- ``never_ran``: no ``start_time``, no ``duration``, or ``duration`` <= 0;
- ``cpu_only``: ``gpu_num`` == 0, because this build has a GPU pool only;
- ``outside_whole_weeks``: submitted before the first Monday 00:00 at or after the earliest kept submit, or after the
  last whole week, counted from that Monday to the last kept submit.

Times are naive wall times taken as they are, so every day is 86,400 s and every week 604,800 s: no time zone and no
daylight saving. With ``timestamps: utc`` the trace's UTC times move to its local time by ``utc_offset_hours``.
``runtime_s`` is ``duration`` rounded up to a whole second, and every kept row must have
|duration - (end_time - start_time)| <= 1 s, which checks the duration unit. Types, priority classes and deferrability
come from the config's rules, applied once here: the first matching rule wins and the last must match everything.
"""
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import yaml

from utils.jobs.schema import (COLUMNS, DAY_S, DEFAULT_MAX_DELAY_S, MAX_PRIORITY_CLASSES, MIN_PORTION_WEEKS, WEEK_S,
                               validate_table)

HELIOS_COLUMNS = ('job_id', 'user', 'vc', 'gpu_num', 'cpu_num', 'node_num', 'state', 'submit_time', 'start_time',
                  'end_time', 'duration', 'queue')
HELIOS_URL = 'https://github.com/S-Lab-System-Group/HeliosData'
HELIOS_LICENCE = 'Creative Commons Attribution 4.0 International Public License'
ADAPTER_VERSION = 1
DROP_RULES = {
    'never_ran': 'no start_time, no duration, or duration <= 0',
    'cpu_only': 'gpu_num == 0; this build has a GPU pool only',
    'outside_whole_weeks': 'submitted before the first Monday 00:00 at or after the earliest kept submit, or after '
                           'the last whole week from that Monday',
}
RUNTIME_RULE = 'runtime_s is duration rounded up to a whole second; |duration - (end_time - start_time)| <= 1 s'
DATASET_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*\Z')
_CONFIG_KEYS = {'schema_version', 'adapter', 'dataset_id', 'timestamps', 'utc_offset_hours', 'clusters',
                'heldout_weeks', 'rules'}
_RULE_KEYS = {'match', 'type', 'priority_class', 'deferrable', 'max_delay_s'}
_MATCH_KEYS = {'clusters', 'vc', 'gpu_num_min', 'gpu_num_max'}
_TIME_FORMAT = '%Y-%m-%d %H:%M:%S'
_MONDAY_DAY = 4                         # 1970-01-05, day 4 after the epoch, is a Monday


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Rule:
    """``match`` may hold ``clusters`` and ``vc`` (lists of names), ``gpu_num_min`` and ``gpu_num_max``; an empty
    ``match`` matches every row. ``max_delay_s`` null means a day for a deferrable rule and 0 otherwise."""
    match: Mapping
    type: str
    priority_class: int
    deferrable: bool
    max_delay_s: int | None

    @property
    def delay_s(self) -> int:
        if self.max_delay_s is None:
            return DEFAULT_MAX_DELAY_S if self.deferrable else 0
        return self.max_delay_s

    def as_record(self) -> dict:
        """The rule as the manifest records it, with ``max_delay_s`` resolved."""
        match = {key: list(value) if isinstance(value, (list, tuple)) else value for key, value in self.match.items()}
        return {'match': match, 'type': self.type, 'priority_class': self.priority_class,
                'deferrable': self.deferrable, 'max_delay_s': self.delay_s}


def _check_rule(index: int, rule: Rule, clusters: Mapping[str, int]) -> None:
    where = f'rule {index}'
    if not isinstance(rule.match, Mapping):
        raise ValueError(f'{where}: match must be a mapping, {{}} to match everything')
    unknown = sorted(map(str, set(rule.match) - _MATCH_KEYS))
    if unknown:
        raise ValueError(f'{where}: unknown match keys {unknown}; allowed {sorted(_MATCH_KEYS)}')
    for key in ('clusters', 'vc'):
        if key in rule.match:
            names = rule.match[key]
            if not (isinstance(names, (list, tuple)) and names
                    and all(isinstance(name, str) and name for name in names)):
                raise ValueError(f'{where}: match.{key} must be a non-empty list of names')
    stray = sorted(set(rule.match.get('clusters', ())) - set(clusters))
    if stray:
        raise ValueError(f'{where}: clusters {stray} are not configured clusters {sorted(clusters)}')
    for key in ('gpu_num_min', 'gpu_num_max'):
        if key in rule.match and not (_is_int(rule.match[key]) and rule.match[key] >= 0):
            raise ValueError(f'{where}: match.{key} must be a whole number, at least 0')
    if rule.match.get('gpu_num_min', 0) > rule.match.get('gpu_num_max', math.inf):
        raise ValueError(f'{where}: match.gpu_num_min is above match.gpu_num_max')
    if not (isinstance(rule.type, str) and rule.type):
        raise ValueError(f'{where}: type must be a non-empty name')
    if not (_is_int(rule.priority_class) and 0 <= rule.priority_class < MAX_PRIORITY_CLASSES):
        raise ValueError(f'{where}: priority_class must be 0 (highest) to {MAX_PRIORITY_CLASSES - 1}')
    if not isinstance(rule.deferrable, bool):
        raise ValueError(f'{where}: deferrable must be true or false')
    delay = rule.max_delay_s
    if delay is not None and not _is_int(delay):
        raise ValueError(f'{where}: max_delay_s must be whole seconds or null')
    if rule.deferrable and delay is not None and delay <= 0:
        raise ValueError(f'{where}: max_delay_s must be above 0 for a deferrable rule, or null for a day')
    if not rule.deferrable and delay not in (None, 0):
        raise ValueError(f'{where}: max_delay_s must be 0 or null for a rule that is not deferrable')


@dataclass(frozen=True)
class HeliosConfig:
    """``timestamps`` is ``local`` or ``utc``; ``clusters`` maps each cluster used to its GPU count."""
    dataset_id: str
    timestamps: str
    utc_offset_hours: float
    clusters: Mapping[str, int]
    heldout_weeks: int
    rules: tuple[Rule, ...]

    def __post_init__(self):
        if not (isinstance(self.dataset_id, str) and DATASET_ID.match(self.dataset_id)):
            raise ValueError('dataset_id must be letters, digits, ".", "_" or "-", starting with a letter or digit')
        if self.timestamps not in ('local', 'utc'):
            raise ValueError(f'timestamps must be local or utc, not {self.timestamps!r}')
        offset = self.utc_offset_hours
        if (isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(offset)
                or abs(offset) > 14 or abs(offset * 3600 - round(offset * 3600)) > 1e-9):
            raise ValueError(f'utc_offset_hours must be whole seconds within 14 hours of UTC, not {offset!r}')
        if not (isinstance(self.clusters, Mapping) and self.clusters):
            raise ValueError('clusters must map each cluster used to its GPU count')
        for name, gpus in self.clusters.items():
            if not (isinstance(name, str) and name and _is_int(gpus) and gpus > 0):
                raise ValueError(f'clusters: {name!r} must map to a whole number of GPUs above 0, not {gpus!r}')
        if not (_is_int(self.heldout_weeks) and self.heldout_weeks >= MIN_PORTION_WEEKS):
            raise ValueError(f'heldout_weeks must be a whole number, at least {MIN_PORTION_WEEKS}')
        rules = tuple(self.rules)
        if not rules or not all(isinstance(rule, Rule) for rule in rules):
            raise ValueError('rules must list at least one rule')
        for index, rule in enumerate(rules):
            _check_rule(index, rule, self.clusters)
        if dict(rules[-1].match):
            raise ValueError('the last rule must match everything (match: {})')
        object.__setattr__(self, 'rules', rules)

    @property
    def offset_s(self) -> int:
        return round(self.utc_offset_hours * 3600)


def load_helios_config(path) -> HeliosConfig:
    """The adapter config at ``path``. A null field is refused: it is to verify at download."""
    raw = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError(f'{path} is not an adapter config mapping')
    if set(raw) != _CONFIG_KEYS:
        raise ValueError(f'{path}: keys must be exactly {sorted(_CONFIG_KEYS)}; missing {sorted(_CONFIG_KEYS - set(raw))}'
                         f', unexpected {sorted(map(str, set(raw) - _CONFIG_KEYS))}')
    nulls = sorted(key for key, value in raw.items() if value is None)
    if nulls:
        raise ValueError(f'{path}: {", ".join(nulls)} still null; fill in from the downloaded trace (to verify at '
                         f'download)')
    if raw['schema_version'] != 1:
        raise ValueError(f'{path}: schema_version must be 1, not {raw["schema_version"]!r}')
    if raw['adapter'] != 'helios':
        raise ValueError(f'{path}: adapter must be helios, not {raw["adapter"]!r}')
    if not isinstance(raw['rules'], list):
        raise ValueError(f'{path}: rules must be a list')
    rules = []
    for index, spec in enumerate(raw['rules']):
        if not (isinstance(spec, dict) and set(spec) == _RULE_KEYS):
            raise ValueError(f'{path}: rule {index} must have exactly {sorted(_RULE_KEYS)}')
        rules.append(Rule(**spec))
    return HeliosConfig(dataset_id=raw['dataset_id'], timestamps=raw['timestamps'],
                        utc_offset_hours=raw['utc_offset_hours'], clusters=raw['clusters'],
                        heldout_weeks=raw['heldout_weeks'], rules=tuple(rules))


def _first(ids: pd.Series, bad) -> str:
    return repr(ids.to_numpy()[np.flatnonzero(np.asarray(bad, dtype=bool))[0]])


def _seconds(text: pd.Series, ids: pd.Series, what: str, *, required: bool = False) -> np.ndarray:
    """Naive wall times as float seconds since 1970-01-01 00:00 on the same clock; NaN where blank."""
    text = text.str.strip()
    blank = (text == '').to_numpy()
    if required and blank.any():
        raise ValueError(f'job {_first(ids, blank)}: no {what}')
    parsed = pd.to_datetime(text.where(~blank), format=_TIME_FORMAT, errors='coerce')
    if not pd.api.types.is_datetime64_dtype(parsed.dtype):      # pandas parses a zoned ISO time rather than refuse
        raise ValueError(f'{what}: times must be naive wall times with no zone, as in "2020-04-06 00:00:00"')
    unread = parsed.isna().to_numpy() & ~blank
    if unread.any():
        raise ValueError(f'job {_first(ids, unread)}: {what} {text.to_numpy()[unread][0]!r} is not a date and time')
    nanoseconds = parsed.to_numpy(dtype='datetime64[ns]').astype('int64')
    return np.where(blank, np.nan, (nanoseconds // 1_000_000_000).astype(float))


def _numbers(text: pd.Series, ids: pd.Series, what: str, *, required: bool = False) -> np.ndarray:
    text = text.str.strip()
    blank = (text == '').to_numpy()
    if required and blank.any():
        raise ValueError(f'job {_first(ids, blank)}: no {what}')
    numbers = pd.to_numeric(text.where(~blank), errors='coerce').to_numpy(dtype=float)
    bad = (np.isnan(numbers) & ~blank) | np.isinf(numbers)
    if bad.any():
        raise ValueError(f'job {_first(ids, bad)}: {what} {text.to_numpy()[bad][0]!r} is not a number')
    return numbers


def read_helios(raw: Mapping[str, Path], cfg: HeliosConfig) -> tuple[pd.DataFrame, dict[str, int]]:
    """The canonical job table of the configured clusters' logs, and the drop counts.

    ``submit_s`` is in seconds since the week anchor, a Monday 00:00 in the trace's local time, recorded as
    ``table.attrs['week_anchor']``. Job ids are ``<cluster>:<job_id>``.
    """
    if set(raw) != set(cfg.clusters):
        raise ValueError(f'the raw logs must be exactly the configured clusters {sorted(cfg.clusters)}; missing '
                         f'{sorted(set(cfg.clusters) - set(raw))}, unexpected {sorted(set(raw) - set(cfg.clusters))}')
    frames = []
    for cluster in sorted(raw):
        log = pd.read_csv(raw[cluster], dtype=str, keep_default_na=False, na_filter=False)
        if tuple(log.columns) != HELIOS_COLUMNS:
            raise ValueError(f'{cluster}: the columns {list(log.columns)} are not the Helios cluster_log columns '
                             f'{list(HELIOS_COLUMNS)} in order')
        frames.append(log.assign(cluster=cluster))
    log = pd.concat(frames, ignore_index=True)
    if log.empty:
        raise ValueError('the raw logs hold no rows')
    if (log['job_id'].str.strip() == '').any():
        raise ValueError('a row has no job_id')
    ids = log['cluster'] + ':' + log['job_id'].str.strip()
    if ids.duplicated().any():
        raise ValueError(f'job {_first(ids, ids.duplicated())} appears more than once')

    submit = _seconds(log['submit_time'], ids, 'submit_time', required=True)
    start = _seconds(log['start_time'], ids, 'start_time')
    end = _seconds(log['end_time'], ids, 'end_time')
    duration = _numbers(log['duration'], ids, 'duration')
    gpus = _numbers(log['gpu_num'], ids, 'gpu_num', required=True)
    if (gpus < 0).any():
        raise ValueError(f'job {_first(ids, gpus < 0)}: gpu_num is negative')

    never_ran = np.isnan(start) | np.isnan(duration) | ~(duration > 0)
    cpu_only = ~never_ran & (gpus == 0)
    kept = ~never_ran & ~cpu_only
    if not kept.any():
        raise ValueError('no row ran on a GPU')
    local = submit + (cfg.offset_s if cfg.timestamps == 'utc' else 0)
    day = -(-int(local[kept].min()) // DAY_S)                        # the first midnight at or after it
    anchor = (day + (_MONDAY_DAY - day) % 7) * DAY_S                 # ... moved on to a Monday
    weeks = (int(local[kept].max()) - anchor) // WEEK_S
    if weeks < 1:
        raise ValueError('the GPU rows span no whole week from a Monday 00:00')
    inside = kept & (local >= anchor) & (local < anchor + weeks * WEEK_S)
    outside = kept & ~inside

    gap = np.abs(duration - (end - start))
    disagree = inside & ~(gap <= 1.0)                                # a missing end_time disagrees too
    if disagree.any():
        i = np.flatnonzero(disagree)[0]
        if np.isnan(end[i]):
            raise ValueError(f'job {ids.iloc[i]!r}: no end_time to check its duration of {duration[i]:g} s against')
        raise ValueError(f'job {ids.iloc[i]!r}: duration {duration[i]:g} s disagrees with end_time - start_time '
                         f'= {end[i] - start[i]:g} s by more than 1 s; check the duration unit of the download')

    types = np.empty(len(log), dtype=object)
    classes = np.zeros(len(log), dtype='int64')
    deferrable = np.zeros(len(log), dtype=bool)
    delays = np.zeros(len(log), dtype='int64')
    assigned = ~inside
    for rule in cfg.rules:
        hit = ~assigned
        if 'clusters' in rule.match:
            hit &= log['cluster'].isin(list(rule.match['clusters'])).to_numpy()
        if 'vc' in rule.match:
            hit &= log['vc'].isin(list(rule.match['vc'])).to_numpy()
        if 'gpu_num_min' in rule.match:
            hit &= gpus >= rule.match['gpu_num_min']
        if 'gpu_num_max' in rule.match:
            hit &= gpus <= rule.match['gpu_num_max']
        types[hit], classes[hit], deferrable[hit], delays[hit] = rule.type, rule.priority_class, rule.deferrable, \
            rule.delay_s
        assigned |= hit

    table = pd.DataFrame({
        'job_id': ids.to_numpy()[inside], 'submit_s': (local[inside] - anchor).astype('int64'),
        'runtime_s': np.ceil(duration[inside]).astype('int64'), 'pool': 'gpu', 'units': gpus[inside],
        'type': types[inside], 'priority_class': classes[inside], 'deferrable': deferrable[inside],
        'max_delay_s': delays[inside], 'power_scale': 1.0, 'source_status': log['state'].to_numpy()[inside]},
        columns=list(COLUMNS))
    table = table.sort_values(['submit_s', 'job_id'], kind='mergesort').reset_index(drop=True)
    validate_table(table)
    table.attrs['week_anchor'] = pd.Timestamp(anchor, unit='s').strftime(_TIME_FORMAT)
    drops = {'never_ran': int(never_ran.sum()), 'cpu_only': int(cpu_only.sum()),
             'outside_whole_weeks': int(outside.sum())}
    return table, drops
