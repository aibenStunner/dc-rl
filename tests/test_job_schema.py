"""The canonical job table and the dataset manifest (job-level workload plan, Task 3)."""
import dataclasses
import gzip
import hashlib
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests._harness import run_module_tests
from tests._job_fixtures import frame, row
from utils.jobs.schema import (COLUMNS, JobTableError, Manifest, manifest_strings, read_manifest, read_portion,
                               validate_table, write_manifest, write_portion)


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _manifest(**changes):
    fields = dict(
        schema_version=1, dataset_id='helios-test', kind='trace',
        provenance={'url': 'https://example.invalid/trace', 'licence': 'CC BY 4.0', 'raw_sha256': {'Earth': 'ab' * 32},
                    'adapter': 'helios', 'adapter_version': 1},
        rules=({'when': {'units_at_least': 8}, 'type': 'training', 'priority_class': 1},),
        trace_units={'gpu': 1024.0}, utc_offset_hours=8.0,
        training={'file': 'helios-test-train.csv.gz', 'sha256': 'cd' * 32, 'length_s': 20 * 604_800, 'rows': 3},
        heldout_length_s=6 * 604_800, drops={'cpu_only': 2, 'never_ran': 1})
    fields.update(changes)
    return Manifest(**fields)


def test_a_table_with_the_canonical_columns_validates():
    validate_table(frame([row(), row(job_id='j1')]))
    validate_table(frame([row(deferrable=True, max_delay_s=3600, priority_class=4, units=0.5, power_scale=0.8)]))


def test_a_missing_or_extra_column_is_refused():
    _expect(JobTableError, 'pool', validate_table, frame([row()]).drop(columns=['pool']))
    _expect(JobTableError, 'gpu_model', validate_table, frame([row()]).assign(gpu_model='H100'))


def test_deferrable_needs_a_positive_max_delay_and_others_none():
    _expect(JobTableError, 'max_delay_s', validate_table, frame([row(deferrable=True, max_delay_s=0)]))
    _expect(JobTableError, 'max_delay_s', validate_table, frame([row(deferrable=False, max_delay_s=3600)]))


def test_priority_class_above_four_is_refused():
    _expect(JobTableError, 'priority_class', validate_table, frame([row(priority_class=5)]))
    _expect(JobTableError, 'priority_class', validate_table, frame([row(priority_class=-1)]))


def test_each_error_names_the_first_offending_job_and_the_column():
    text = _expect(JobTableError, 'priority_class', validate_table,
                   frame([row(), row(job_id='j1', priority_class=5), row(job_id='j2', priority_class=7)]))
    assert "'j1'" in text and "'j2'" not in text, text


def test_units_are_positive_thousandths():
    validate_table(frame([row(units=0.5)]))
    validate_table(frame([row(units=0.125)]))
    _expect(JobTableError, 'units', validate_table, frame([row(units=0.0005)]))
    _expect(JobTableError, 'units', validate_table, frame([row(units=0.0)]))
    _expect(JobTableError, 'units', validate_table, frame([row(units=1e-10)]))   # positive, but under a thousandth
    _expect(JobTableError, 'units', validate_table, frame([row(units=-1.0)]))


def test_runtime_is_a_positive_integer():
    _expect(JobTableError, 'runtime_s', validate_table, frame([row(runtime_s=0)]))
    _expect(JobTableError, 'runtime_s', validate_table, frame([row(runtime_s=-5)]))
    _expect(JobTableError, 'runtime_s', validate_table, frame([row(), row(job_id='j1', runtime_s=1.5)]))


def test_submit_is_a_non_negative_integer_and_power_scale_positive():
    _expect(JobTableError, 'submit_s', validate_table, frame([row(submit_s=-1)]))
    _expect(JobTableError, 'submit_s', validate_table, frame([row(submit_s=0.5)]))
    _expect(JobTableError, 'power_scale', validate_table, frame([row(power_scale=0.0)]))
    _expect(JobTableError, 'deferrable', validate_table, frame([row(deferrable='yes')]))


def test_a_duplicate_job_id_is_refused():
    text = _expect(JobTableError, 'job_id', validate_table, frame([row(), row(job_id='j1'), row(job_id='j1')]))
    assert "'j1'" in text, text


def test_writing_a_portion_twice_gives_the_same_bytes():
    df = frame([row(), row(job_id='j1', submit_s=900, deferrable=True, max_delay_s=7200, units=0.5)])
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / 'a.csv.gz', Path(tmp) / 'b.csv.gz'
        assert write_portion(df, a) == write_portion(df, b)
        assert a.read_bytes() == b.read_bytes()
        assert write_portion(df, a) == hashlib.sha256(a.read_bytes()).hexdigest()
        header = a.read_bytes()[:10]                      # RFC 1952: FLG at byte 3, MTIME at bytes 4 to 7
        assert header[3] == 0, 'the gzip header must carry no file name'
        assert header[4:8] == b'\x00\x00\x00\x00', 'the gzip header time must be 0'
        back = read_portion(a)
        assert list(back.columns) == list(COLUMNS)
        assert back.to_dict('records') == df[list(COLUMNS)].to_dict('records')
        assert str(back['deferrable'].dtype) == 'bool' and str(back['job_id'].dtype) == 'object'
        swapped = Path(tmp) / 'swapped.csv.gz'          # the right columns in the wrong order
        order = ['submit_s', 'job_id'] + list(COLUMNS[2:])
        swapped.write_bytes(gzip.compress(df[order].to_csv(index=False).encode('utf-8')))
        _expect(JobTableError, 'columns', read_portion, swapped)


def test_the_manifest_round_trips_and_lists_its_strings():
    m = _manifest()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'helios-test.manifest.yaml'
        digest = write_manifest(m, path)
        assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
        assert 'schema_version: 1' in path.read_text()
        assert read_manifest(path) == m
        extra = Path(tmp) / 'extra.manifest.yaml'          # a key outside the fields, such as a test file name
        extra.write_text(path.read_text() + 'test_file: never-written.csv.gz\n')
        _expect(ValueError, 'test_file', read_manifest, extra)
        missing = Path(tmp) / 'missing.manifest.yaml'
        raw = yaml.safe_load(path.read_text())
        raw.pop('drops')
        missing.write_text(yaml.safe_dump(raw, sort_keys=False))
        _expect(ValueError, 'drops', read_manifest, missing)
    strings = manifest_strings(m)
    for expected in ('helios-test', 'trace', 'https://example.invalid/trace', 'CC BY 4.0', 'ab' * 32, 'helios',
                     'training', 'helios-test-train.csv.gz', 'cd' * 32):
        assert expected in strings, expected
    assert 'never_ran' in strings and 'Earth' in strings         # keys too: a file name cannot hide in a key


def test_the_manifest_refuses_an_unknown_kind_and_schema_version():
    _expect(ValueError, 'kind', _manifest, kind='mixed')
    _expect(ValueError, 'schema_version', _manifest, schema_version=2)


def test_the_manifest_has_no_field_for_the_heldout_file():
    assert {f.name for f in dataclasses.fields(Manifest)} == {
        'schema_version', 'dataset_id', 'kind', 'provenance', 'rules', 'trace_units', 'utc_offset_hours', 'training',
        'heldout_length_s', 'drops'}


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
