"""The workload source selector and the ``jobs`` block (job-level workload plan, Task 2)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests._harness import run_module_tests
from sustaindc_env import EnvConfig
from utils.jobs.config import JOB_SOURCES, SOURCES, JobsConfig, validate_jobs_block

_JOBS = {'dataset': 'd.manifest.yaml', 'portion_file': 'd-train.csv.gz', 'pools': {'gpu': 8.0},
         'power_table': 'data/Jobs/dgx_h100_h200_power.yaml'}


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _job_raw(**overrides):
    raw = {'workload': {'source': 'job_trace'}, 'facility_sizing': {'mode': 'scaling'}, 'jobs': dict(_JOBS)}
    raw.update(overrides)
    return raw


def test_the_source_names():
    assert SOURCES == ('utilization', 'job_trace', 'job_generator')
    assert JOB_SOURCES == ('job_trace', 'job_generator')


def test_workload_source_defaults_to_utilization():
    assert EnvConfig({})['workload']['source'] == 'utilization'


def test_unknown_source_is_refused():
    _expect(ValueError, "workload.source must be one of 'utilization', 'job_trace', 'job_generator'",
            EnvConfig, {'workload': {'source': 'jobs'}})
    _expect(ValueError, "workload.source must be one of", EnvConfig, {'workload': {'source': None}})


def test_job_source_naming_workload_file_or_flexible_load_is_refused():      # raw config, before defaults merge
    for source in JOB_SOURCES:
        for key, value in (('workload_file', 'x.csv'), ('flexible_load', 0.6)):
            message = _expect(ValueError, key, EnvConfig,
                              _job_raw(workload={'source': source}, **{key: value}))
            assert source in message, message


def test_utilization_source_may_still_name_workload_file_and_flexible_load():
    config = EnvConfig({'workload': {'source': 'utilization'}, 'workload_file': 'x.csv', 'flexible_load': 0.6})
    assert (config['workload_file'], config['flexible_load']) == ('x.csv', 0.6)


def test_jobs_block_with_the_utilization_source_is_refused():
    _expect(ValueError, 'jobs', EnvConfig, {'jobs': _JOBS})
    _expect(ValueError, 'jobs', EnvConfig, {'workload': {'source': 'utilization'}, 'jobs': _JOBS})


def test_job_source_without_a_jobs_block_is_refused():
    raw = _job_raw()
    del raw['jobs']
    message = _expect(ValueError, 'jobs', EnvConfig, raw)
    assert 'job_trace' in message, message


def test_job_source_requires_scaling_sizing():
    _expect(ValueError, 'facility_sizing.mode', EnvConfig, _job_raw(facility_sizing={'mode': 'legacy'}))


def test_job_source_with_a_timezone_shift_is_refused():
    # The weather, carbon, PV and time managers shift by timezone_shift and the job portion does not, so a shift
    # would silently move every job against the other signals.
    for source in JOB_SOURCES:
        for shift in (1, -5):
            _expect(ValueError, 'timezone_shift', EnvConfig, _job_raw(workload={'source': source}, timezone_shift=shift))
    assert EnvConfig(_job_raw(timezone_shift=0))['timezone_shift'] == 0


def test_a_valid_job_config_is_accepted_for_both_job_sources():
    for source in JOB_SOURCES:
        config = EnvConfig(_job_raw(workload={'source': source}))
        assert config['workload']['source'] == source
        assert config['jobs'] == _JOBS                      # the raw block is kept as given
        assert EnvConfig(config)['jobs'] == _JOBS           # SustainDC re-wraps its EnvConfig; the defaults it holds are not raw keys


def test_a_valid_block_gives_its_jobs_config():
    assert validate_jobs_block(_JOBS) == JobsConfig(
        dataset='d.manifest.yaml', portion_file='d-train.csv.gz', pools={'gpu': 8.0},
        power_table='data/Jobs/dgx_h100_h200_power.yaml', warmup_days=7)
    assert validate_jobs_block(dict(_JOBS, warmup_days=0)).warmup_days == 0


def test_missing_jobs_keys_are_refused():
    for key in ('dataset', 'portion_file', 'pools', 'power_table'):
        block = dict(_JOBS)
        del block[key]
        _expect(ValueError, f'jobs.{key}', validate_jobs_block, block)
    _expect(ValueError, 'jobs must be a mapping', validate_jobs_block, ['dataset'])


def test_jobs_file_names_must_be_bare():
    _expect(ValueError, 'portion_file', validate_jobs_block, dict(_JOBS, portion_file='a/b.csv.gz'))
    for bad in ('', '..', '.', 'a\\b.yaml', 'a/b.yaml', 3):
        _expect(ValueError, 'dataset', validate_jobs_block, dict(_JOBS, dataset=bad))


def test_power_table_is_a_relative_path_inside_dc_rl():
    for bad in ('/abs/power.yaml', '../power.yaml', 'data/../../power.yaml', '', 7):
        _expect(ValueError, 'power_table', validate_jobs_block, dict(_JOBS, power_table=bad))


def test_pool_units_are_positive_thousandths():
    validate_jobs_block(dict(_JOBS, pools={'gpu': 0.5}))
    validate_jobs_block(dict(_JOBS, pools={'gpu': 1024, 'cpu': 2.125}))
    _expect(ValueError, 'pools.gpu', validate_jobs_block, dict(_JOBS, pools={'gpu': 0.0005}))
    for bad in (0, -8.0, float('nan'), float('inf'), True, '8'):
        _expect(ValueError, 'pools.gpu', validate_jobs_block, dict(_JOBS, pools={'gpu': bad}))
    _expect(ValueError, 'jobs.pools', validate_jobs_block, dict(_JOBS, pools={}))
    _expect(ValueError, 'jobs.pools', validate_jobs_block, dict(_JOBS, pools=[('gpu', 8.0)]))


def test_warmup_days_is_a_whole_number_of_days():
    for bad in (-1, 7.5, True, '7'):
        _expect(ValueError, 'jobs.warmup_days', validate_jobs_block, dict(_JOBS, warmup_days=bad))


def test_unknown_jobs_key_is_refused():
    _expect(ValueError, 'jobs.colour', validate_jobs_block, dict(_JOBS, colour=1))


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
