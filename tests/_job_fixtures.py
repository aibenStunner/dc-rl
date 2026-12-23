"""Shared fixtures for the job workload tests (job-level workload plan). Not a test module: run_all.py collects
only ``tests/test_*.py``.

Every job here is synthetic. The ``SustainDC`` fixtures (``matching_gpu_units``, ``job_env_config``) read only named
files: the pipeline yaml, the shipped power table ``JOB_POWER_TABLE`` and the simulator data the pipeline yaml names.
No fixture lists or walks ``data/``.
"""
import contextlib
from pathlib import Path
from typing import Sequence

import pandas as pd
import yaml

_ROW_DEFAULTS = {
    'job_id': 'j0',
    'submit_s': 0,
    'runtime_s': 3600,
    'pool': 'gpu',
    'units': 8.0,
    'type': 'gpu_job',
    'priority_class': 0,
    'deferrable': False,
    'max_delay_s': 0,
    'power_scale': 1.0,
    'source_status': 'COMPLETED',
}


def row(**overrides) -> dict:
    """One canonical job row: the defaults with ``overrides`` on top."""
    unknown = set(overrides) - set(_ROW_DEFAULTS)
    if unknown:
        raise KeyError(f'row() has no column {sorted(unknown)}')
    return {**_ROW_DEFAULTS, **overrides}


def frame(rows: Sequence[dict]) -> pd.DataFrame:
    """A job table of ``rows``, columns in the order of the first row."""
    return pd.DataFrame(list(rows))


_WEEK_S = 604_800


def periodic_rows(weeks: int, *, every_s: int, units=8.0, runtime_s=3600, **fields) -> list[dict]:
    """Rows ``p0``, ``p1``, ... submitted every ``every_s`` seconds from second 0 over ``weeks`` weeks, each with
    ``units``, ``runtime_s`` and ``fields`` on top of ``row()``'s defaults."""
    return [row(job_id=f'p{i}', submit_s=submit, units=float(units), runtime_s=runtime_s, **fields)
            for i, submit in enumerate(range(0, weeks * _WEEK_S, every_s))]


def dataset(tmp: Path, train_rows: Sequence[dict], heldout_rows: Sequence[dict] = (), *, weeks=(6, 6),
            trace_units=None, kind='trace', lengths_s=None) -> tuple[str, str, str]:
    """A dataset ``jt`` written by ``write_dataset`` into ``tmp``: training ``weeks[0]`` weeks of ``train_rows``,
    held-out ``weeks[1]`` weeks of ``heldout_rows`` (one 8-unit job at second 0 when empty). ``lengths_s``, a
    (training, held-out) pair of seconds, replaces ``weeks`` when given. ``trace_units`` defaults to ``{'gpu': 8.0}``.
    Returns the manifest, training and held-out file names, all bare names in ``tmp``."""
    from utils.jobs.portions import write_dataset
    heldout_rows = list(heldout_rows) or [row(job_id='h0')]
    lines = []
    fields = {'dataset_id': 'jt', 'kind': kind, 'provenance': {'note': 'synthetic test fixture'}, 'rules': (),
              'trace_units': dict(trace_units or {'gpu': 8.0}), 'utc_offset_hours': 0.0, 'drops': {},
              'training_length_s': lengths_s[0] if lengths_s else weeks[0] * _WEEK_S,
              'heldout_length_s': lengths_s[1] if lengths_s else weeks[1] * _WEEK_S}
    manifest = write_dataset(frame(train_rows), frame(heldout_rows), fields, Path(tmp), out=lines.append)
    heldout = next(line.rsplit('file ', 1)[1] for line in lines if line.startswith('held-out portion:'))
    return f"{manifest.dataset_id}.manifest.yaml", manifest.training['file'], heldout


def power_table(tmp: Path, *, peak_w=1275.0, idle_w=300.0, active_w=1000.0, overhead_w=0.0) -> Path:
    """A one-pool power table (pool ``gpu``, type ``gpu_job``) written to ``tmp/power.yaml``; returns its path."""
    def figure(value, status):
        return {'value': float(value), 'status': status, 'source': 'synthetic test fixture'}

    raw = {'schema_version': 1,
           'pools': {'gpu': {'idle_w_per_unit': figure(idle_w, 'CHOICE'),
                             'peak_w_per_unit': figure(peak_w, 'VERIFIED')}},
           'types': {'gpu_job': {'pool': 'gpu', 'active_w_per_unit': figure(active_w, 'CHOICE')}},
           'it_overhead_w': figure(overhead_w, 'CHOICE')}
    path = Path(tmp) / 'power.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
    return path


def model(*, units=8.0, idle_w=0.0, active_w=1000.0, overhead_w=0.0, peak_w=None):
    """A one-pool ``PowerModel`` (pool ``gpu``, type ``gpu_job``) built directly, with no fleet check.

    ``peak_w`` defaults to ``active_w``. Imported here, not at module top, so the schema tests never need the power
    module.
    """
    from utils.jobs.power import PowerModel
    return PowerModel(units_milli={'gpu': round(units * 1000)}, idle_w={'gpu': float(idle_w)},
                      peak_w={'gpu': float(active_w if peak_w is None else peak_w)},
                      active_w={'gpu_job': float(active_w)}, type_pool={'gpu_job': 'gpu'},
                      overhead_w=float(overhead_w))


_ROOT = Path(__file__).resolve().parent.parent
_PIPELINE_YAML = _ROOT / 'harl' / 'configs' / 'envs_cfgs' / 'sustaindc_pipeline.yaml'
JOB_POWER_TABLE = 'data/Jobs/dgx_h100_h200_power.yaml'
_MATCHING_UNITS: dict[str, float] = {}


def pipeline_physics() -> dict:
    """The pipeline environment yaml without ``pipeline_lockstep``, ``workload_file`` and ``flexible_load``: the
    physics a job-source config shares with the utilization path."""
    raw = yaml.safe_load(_PIPELINE_YAML.read_text(encoding='utf-8'))
    for key in ('pipeline_lockstep', 'workload_file', 'flexible_load'):
        raw.pop(key, None)
    return raw


def matching_gpu_units(physics: dict) -> float:
    """The GPU count of ``JOB_POWER_TABLE`` whose fleet design IT power is nearest the ``it_mw`` that one utilization
    env built on ``physics`` sizes. Cached per physics."""
    import json
    key = json.dumps(physics, sort_keys=True)
    if key not in _MATCHING_UNITS:
        from sustaindc_env import SustainDC
        from utils.jobs.power import load_power_table
        env = SustainDC(dict(physics))
        table = load_power_table(_ROOT / JOB_POWER_TABLE)
        peak_w = table.pools['gpu']['peak_w_per_unit'].value
        it_w = env.dc_env.sizing_metadata['it_mw'] * 1e6
        _MATCHING_UNITS[key] = float(round((it_w - table.it_overhead.value) / peak_w))
    return _MATCHING_UNITS[key]


def job_env_config(tmp: Path, *, source='job_trace', **overrides) -> dict:
    """A job-source SustainDC config: ``pipeline_physics()`` plus a ``jobs`` block on a dataset written to ``tmp``.

    The dataset is six weeks of ``periodic_rows``: one deferrable job (4 h max delay) every 900 s, each running 2 h on
    ``round(0.7 x units / 8)`` GPUs, so 8 jobs run at once, an offered load of about 0.7. ``trace_units`` equals the
    facility's ``matching_gpu_units``, so no scaling applies. ``workload`` and ``jobs`` overrides are merged into
    their blocks (``workload.source`` stays ``source``); any other override replaces its key. Build the env inside
    ``job_data_dir(tmp)``.
    """
    physics = pipeline_physics()
    units = matching_gpu_units(physics)
    rows = periodic_rows(6, every_s=900, units=float(round(0.7 * units / 8)), runtime_s=7200, deferrable=True,
                         max_delay_s=14_400)
    kind = {'job_trace': 'trace', 'job_generator': 'generator'}.get(source, 'trace')
    manifest, training, _ = dataset(tmp, rows, trace_units={'gpu': units}, kind=kind)
    workload = {**physics['workload'], **overrides.pop('workload', {}), 'source': source}
    jobs = {'dataset': manifest, 'portion_file': training, 'pools': {'gpu': units},
            'power_table': JOB_POWER_TABLE, **overrides.pop('jobs', {})}
    return {**physics, **overrides, 'workload': workload, 'jobs': jobs}


@contextlib.contextmanager
def job_data_dir(tmp: Path):
    """``JOB_DATA_DIR`` patched to ``tmp`` for the duration; the manager reads its files at construction."""
    import utils.managers.job_manager as job_manager
    saved, job_manager.JOB_DATA_DIR = job_manager.JOB_DATA_DIR, Path(tmp)
    try:
        yield
    finally:
        job_manager.JOB_DATA_DIR = saved


def job(job_id, *, submit_s=0, runtime_s=3600, units=8, priority_class=0, deferrable=False, latest_start_s=None,
        power_w=None, pool='gpu'):
    """An engine ``Job``. ``power_w`` defaults to units x 1000 W; ``latest_start_s`` to ``submit_s``, plus a day for
    a deferrable job."""
    from envs.job_engine import Job
    if latest_start_s is None:
        latest_start_s = submit_s + (86_400 if deferrable else 0)
    return Job(job_id=job_id, submit_s=submit_s, runtime_s=runtime_s, pool=pool, units_milli=round(units * 1000),
               priority_class=priority_class, deferrable=deferrable, latest_start_s=latest_start_s,
               power_w=float(units * 1000 if power_w is None else power_w))
