"""The canonical job table and the dataset manifest (design 9.2).

A job table has one row per job and exactly the columns in ``COLUMNS``. Times are integer seconds on the portion's
own timeline. ``units`` are GPUs or nodes, positive and a whole number of thousandths. ``priority_class`` 0 is the
highest of at most five classes. A deferrable job has ``max_delay_s > 0``; a job that is not deferrable has
``max_delay_s == 0`` and is never held.

Portions are gzip CSV with ``COLUMNS`` in order, written with a zero gzip time and no file name in the gzip header,
so the same table always gives the same bytes. A manifest is YAML with ``schema_version: 1``. It has no field for the
held-out portion's file name: only the pipeline config and ``run.json`` ever name it.
"""
import dataclasses
import gzip
import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import yaml

COLUMNS = ('job_id', 'submit_s', 'runtime_s', 'pool', 'units', 'type', 'priority_class', 'deferrable',
           'max_delay_s', 'power_scale', 'source_status')
DAY_S = 86_400
WEEK_S = 604_800
MIN_PORTION_WEEKS = 6
MAX_PRIORITY_CLASSES = 5
DEFAULT_MAX_DELAY_S = 86_400
MANIFEST_SCHEMA_VERSION = 1
MANIFEST_KINDS = ('trace', 'generator')

_INTEGER_COLUMNS = ('submit_s', 'runtime_s', 'priority_class', 'max_delay_s')
_TEXT_COLUMNS = ('job_id', 'pool', 'type')                  # non-empty text
_READ_DTYPES = {'job_id': str, 'submit_s': 'int64', 'runtime_s': 'int64', 'pool': str, 'units': 'float64',
                'type': str, 'priority_class': 'int64', 'deferrable': bool, 'max_delay_s': 'int64',
                'power_scale': 'float64', 'source_status': str}


class JobTableError(ValueError):
    """A job table breaks the canonical schema. The message names the column and the first offending job."""


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def _fail(df: pd.DataFrame, column: str, bad, reason: str):
    """Raise for the first row of ``bad`` (a boolean Series aligned with ``df``), naming its job and ``column``."""
    first = int(np.flatnonzero(np.asarray(bad, dtype=bool))[0])
    raise JobTableError(f'{column}: job {df["job_id"].iloc[first]!r} {reason}')


def validate_table(df: pd.DataFrame) -> None:
    """Refuse a table that breaks the canonical schema, naming the column and the first offending job."""
    missing = [name for name in COLUMNS if name not in df.columns]
    extra = [name for name in df.columns if name not in COLUMNS]
    if missing or extra:
        raise JobTableError(f'columns: the job table must have exactly {list(COLUMNS)}; '
                            f'missing {missing}, unexpected {extra}')
    for column in _TEXT_COLUMNS:
        bad = ~df[column].map(lambda value: isinstance(value, str) and value != '')
        if bad.any():
            _fail(df, column, bad, 'is not non-empty text')
    bad = ~df['source_status'].map(lambda value: isinstance(value, str))
    if bad.any():
        _fail(df, 'source_status', bad, 'is not text')
    duplicate = df['job_id'].duplicated(keep='first')
    if duplicate.any():
        _fail(df, 'job_id', duplicate, 'appears more than once')

    for column in _INTEGER_COLUMNS:
        values = df[column]
        if not (pd.api.types.is_integer_dtype(values) and not pd.api.types.is_bool_dtype(values)):
            _fail(df, column, ~values.map(_is_int), 'is not a whole number of seconds or a class number')
    if (df['submit_s'] < 0).any():
        _fail(df, 'submit_s', df['submit_s'] < 0, 'is negative')
    if (df['runtime_s'] <= 0).any():
        _fail(df, 'runtime_s', df['runtime_s'] <= 0, 'must be at least 1 second')
    out_of_range = (df['priority_class'] < 0) | (df['priority_class'] >= MAX_PRIORITY_CLASSES)
    if out_of_range.any():
        _fail(df, 'priority_class', out_of_range, f'must be 0 (highest) to {MAX_PRIORITY_CLASSES - 1}')

    if not pd.api.types.is_bool_dtype(df['deferrable']):
        _fail(df, 'deferrable', ~df['deferrable'].map(lambda value: isinstance(value, (bool, np.bool_))),
              'is not True or False')
    deferrable, delay = df['deferrable'].to_numpy(dtype=bool), df['max_delay_s'].to_numpy()
    if (delay < 0).any():
        _fail(df, 'max_delay_s', delay < 0, 'is negative')
    if (deferrable & (delay <= 0)).any():
        _fail(df, 'max_delay_s', deferrable & (delay <= 0), 'must be above 0 for a deferrable job')
    if (~deferrable & (delay != 0)).any():
        _fail(df, 'max_delay_s', ~deferrable & (delay != 0), 'must be 0 for a job that is not deferrable')

    for column in ('units', 'power_scale'):
        values = df[column]
        if not (pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)):
            _fail(df, column, ~values.map(_is_number), 'is not a number')
        numbers = values.to_numpy(dtype=float)
        bad = ~np.isfinite(numbers) | (numbers <= 0)
        if bad.any():
            _fail(df, column, bad, 'must be a finite number above 0')
    milli = df['units'].to_numpy(dtype=float) * 1000.0
    whole = np.round(milli)
    bad = (np.abs(milli - whole) > 1e-6) | (whole < 1)
    if bad.any():
        _fail(df, 'units', bad, 'must be a whole number of thousandths, at least 0.001')


def portion_bytes(df: pd.DataFrame) -> bytes:
    """The bytes of ``df`` as a portion: validated, gzip CSV with ``COLUMNS`` in order, no gzip time or file name."""
    validate_table(df)
    text = df[list(COLUMNS)].to_csv(index=False, lineterminator='\n')
    buffer = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=buffer, mtime=0) as archive:
        archive.write(text.encode('utf-8'))
    return buffer.getvalue()


def write_portion(df: pd.DataFrame, path: Path) -> str:
    """Write ``df`` as a gzip CSV portion with ``COLUMNS`` in order; return the SHA-256 hex of the bytes written."""
    data = portion_bytes(df)
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_portion(path: Path) -> pd.DataFrame:
    """A portion written by ``write_portion``, with its column types restored and validated."""
    df = pd.read_csv(path, compression='gzip', dtype=_READ_DTYPES, na_filter=False, keep_default_na=False)
    if tuple(df.columns) != COLUMNS:
        raise JobTableError(f'columns: {path} has {list(df.columns)}, not {list(COLUMNS)} in order')
    validate_table(df)
    return df


def _plain(value):
    """``value`` as plain YAML data: mappings as dicts, tuples as lists, numpy scalars unwrapped."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True)
class Manifest:
    """What a prepared dataset is, where it came from and how it was split. It never names the held-out file.

    ``provenance``: for a trace, url, licence, ``raw_sha256``, adapter and ``adapter_version``; for a generator,
    ``spec_file``, ``spec_sha256`` and ``seed`` as well. ``training``: file, sha256, ``length_s`` and rows.
    """
    schema_version: int
    dataset_id: str
    kind: str
    provenance: Mapping
    rules: tuple
    trace_units: Mapping[str, float]
    utc_offset_hours: float | None
    training: Mapping
    heldout_length_s: int
    drops: Mapping[str, int]

    def __post_init__(self):
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f'manifest schema_version must be {MANIFEST_SCHEMA_VERSION}, not {self.schema_version!r}')
        if self.kind not in MANIFEST_KINDS:
            raise ValueError(f'manifest kind must be one of {MANIFEST_KINDS}, not {self.kind!r}')
        if not (isinstance(self.dataset_id, str) and self.dataset_id):
            raise ValueError('manifest dataset_id must be non-empty text')
        for name in ('provenance', 'trace_units', 'training', 'drops'):
            if not isinstance(getattr(self, name), Mapping):
                raise ValueError(f'manifest {name} must be a mapping')
        if set(self.training) != {'file', 'sha256', 'length_s', 'rows'}:
            raise ValueError(f'manifest training must have exactly file, sha256, length_s and rows, '
                             f'not {sorted(self.training)}')
        if self.utc_offset_hours is not None and not (_is_number(self.utc_offset_hours)
                                                      and math.isfinite(self.utc_offset_hours)):
            raise ValueError('manifest utc_offset_hours must be a finite number or null')
        if not (_is_int(self.heldout_length_s) and self.heldout_length_s >= 0):
            raise ValueError('manifest heldout_length_s must be a whole number of seconds')
        object.__setattr__(self, 'rules', tuple(self.rules))


def write_manifest(m: Manifest, path: Path) -> str:
    """Write ``m`` as YAML; return the SHA-256 hex of the bytes written."""
    data = yaml.safe_dump(_plain(dataclasses.asdict(m)), sort_keys=False, allow_unicode=True).encode('utf-8')
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_manifest(path: Path) -> Manifest:
    """The manifest at ``path``. Its keys must be exactly the ``Manifest`` fields."""
    raw = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError(f'{path} is not a manifest mapping')
    fields = {field.name for field in dataclasses.fields(Manifest)}
    if set(raw) != fields:
        raise ValueError(f'{path}: manifest keys must be exactly {sorted(fields)}; '
                         f'missing {sorted(fields - set(raw))}, unexpected {sorted(set(raw) - fields)}')
    return Manifest(**{**raw, 'rules': tuple(raw['rules'] or ())})


def manifest_strings(m: Manifest) -> list[str]:
    """Every string in ``m``, recursively, mapping keys included, so no file name can hide in a key."""
    found = []

    def walk(value):
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, Mapping):
            for key, item in value.items():
                walk(key)
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    walk(_plain(dataclasses.asdict(m)))
    return found
