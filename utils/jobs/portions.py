"""Whole-week portions and the dataset writer (design 9.2, 9.12).

A dataset is two disjoint portions, training and held-out test, split chronologically at a whole-week boundary with
the test portion last. Each is at least ``MIN_PORTION_WEEKS`` weeks and starts at second 0, a Monday 00:00, so hour of
day and day of week are kept. The manifest names the training portion and never the held-out one; the held-out file's
name, row count and SHA-256 are printed once, for the user to put in ``traces.heldout``, and nothing else about it.
"""
import hashlib
import os
from pathlib import Path
from typing import Callable, Mapping

import pandas as pd

from utils.jobs.helios import DATASET_ID
from utils.jobs.schema import (DAY_S, MANIFEST_SCHEMA_VERSION, MIN_PORTION_WEEKS, WEEK_S, Manifest, manifest_strings,
                               portion_bytes, validate_table, write_manifest)

WARMUP_DAYS = 7                 # the env's default warm-up (design 9.9)
LOAD_WARNING = 0.95
_FIELDS = {'dataset_id', 'kind', 'provenance', 'rules', 'trace_units', 'utc_offset_hours', 'drops',
           'training_length_s', 'heldout_length_s'}


def split_whole_weeks(df: pd.DataFrame, *, heldout_weeks: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split a table whose ``submit_s`` counts from a Monday 00:00 into the training weeks and the last
    ``heldout_weeks`` weeks, each re-based to start at 0. A job belongs to the portion that holds its ``submit_s``."""
    if df.empty:
        raise ValueError('the job table is empty')
    if (df['submit_s'] < 0).any():
        raise ValueError('submit_s must count from the week anchor, at 0 or after')
    weeks = int(df['submit_s'].max()) // WEEK_S + 1
    training_weeks = weeks - heldout_weeks
    if heldout_weeks < MIN_PORTION_WEEKS or training_weeks < MIN_PORTION_WEEKS:
        raise ValueError(f'the trace has {weeks} whole weeks; a {heldout_weeks}-week test portion leaves '
                         f'{training_weeks} training weeks, and each portion needs at least {MIN_PORTION_WEEKS}')
    boundary = training_weeks * WEEK_S
    train = df[df['submit_s'] < boundary].reset_index(drop=True)
    heldout = df[df['submit_s'] >= boundary].reset_index(drop=True)
    heldout = heldout.assign(submit_s=heldout['submit_s'] - boundary)
    facts = {'weeks': weeks, 'training_weeks': training_weeks, 'test_weeks': heldout_weeks,
             'training_length_s': boundary, 'heldout_length_s': heldout_weeks * WEEK_S}
    return train, heldout, facts


def _refuse_existing(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f'refusing to overwrite {path.name} in {path.parent}')


def write_dataset(train: pd.DataFrame, heldout: pd.DataFrame, fields: Mapping, out_dir: Path, *,
                  out: Callable[[str], None] = print) -> Manifest:
    """Write the manifest, the training portion and the held-out portion into ``out_dir``; return the manifest.

    ``fields`` holds every manifest field but ``schema_version`` and ``training``, plus ``training_length_s``. Nothing
    is written if any of the three files exists; only those three paths are checked.
    """
    if set(fields) != _FIELDS:
        raise ValueError(f'fields must be exactly {sorted(_FIELDS)}; missing {sorted(_FIELDS - set(fields))}, '
                         f'unexpected {sorted(set(fields) - _FIELDS)}')
    dataset_id = fields['dataset_id']
    if not (isinstance(dataset_id, str) and DATASET_ID.match(dataset_id)):
        raise ValueError('dataset_id must be letters, digits, ".", "_" or "-", starting with a letter or digit')
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        raise ValueError(f'{out_dir} is not a folder')
    for name, frame, length in (('training', train, fields['training_length_s']),
                                ('test', heldout, fields['heldout_length_s'])):
        validate_table(frame)
        if frame.empty:
            raise ValueError(f'the {name} portion has no jobs')
        if not (frame['submit_s'] < length).all():
            raise ValueError(f'the {name} portion has jobs submitted after its {length} s')
    manifest_path = out_dir / f'{dataset_id}.manifest.yaml'
    train_path = out_dir / f'{dataset_id}-train.csv.gz'
    _refuse_existing(manifest_path)
    _refuse_existing(train_path)
    heldout_data = portion_bytes(heldout)
    heldout_sha = hashlib.sha256(heldout_data).hexdigest()
    heldout_path = out_dir / f'{dataset_id}-h-{heldout_sha[:12]}.csv.gz'
    _refuse_existing(heldout_path)
    train_data = portion_bytes(train)
    train_sha = hashlib.sha256(train_data).hexdigest()
    manifest = Manifest(
        schema_version=MANIFEST_SCHEMA_VERSION, dataset_id=dataset_id, kind=fields['kind'],
        provenance=fields['provenance'], rules=tuple(fields['rules']), trace_units=fields['trace_units'],
        utc_offset_hours=fields['utc_offset_hours'],
        training={'file': train_path.name, 'sha256': train_sha, 'length_s': fields['training_length_s'],
                  'rows': len(train)},
        heldout_length_s=fields['heldout_length_s'], drops=fields['drops'])
    if any(heldout_path.name in text for text in manifest_strings(manifest)):
        raise ValueError('the manifest would name the test portion; take its file name out of the fields')

    temporary = out_dir / f'.{dataset_id}-h-incomplete.csv.gz'
    with open(temporary, 'xb') as handle:
        handle.write(heldout_data)
    os.replace(temporary, heldout_path)
    with open(train_path, 'xb') as handle:
        handle.write(train_data)
    manifest_sha = write_manifest(manifest, manifest_path)

    length_s = fields['training_length_s']
    span = f'{length_s // WEEK_S} weeks' if length_s % WEEK_S == 0 else f'{length_s / DAY_S:g} days'
    out(f'training portion: {len(train)} rows, {span}, sha256 {train_sha}, file {train_path.name}')
    for pool, units in manifest.trace_units.items():
        jobs = train[train['pool'] == pool]
        load = float((jobs['units'] * jobs['runtime_s']).sum()) / (length_s * units)
        out(f'offered load, pool {pool}: {load:.3f} of {units:g} units')
        if load > LOAD_WARNING:
            out(f'WARNING: offered load on pool {pool} is {load:.3f}, above {LOAD_WARNING}; sustained overload only '
                f'produces overdue jobs')
    runtime = train['runtime_s']
    share = float(runtime[runtime > WARMUP_DAYS * DAY_S].sum()) / float(runtime.sum())
    out(f'job-hours with a runtime longer than the default {WARMUP_DAYS}-day warm-up: {share:.1%}')
    out(f'manifest: {manifest_path.name}, sha256 {manifest_sha}')
    out(f'held-out portion: {len(heldout)} rows, sha256 {heldout_sha}, file {heldout_path.name}')
    return manifest
