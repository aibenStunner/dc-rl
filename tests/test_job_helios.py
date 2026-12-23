"""The Helios adapter, whole-week portions and the prepare command (job-level workload plan, Task 10).

Every fixture is a synthetic ``cluster_log.csv`` written into a temporary folder. Nothing here reads ``data/`` except
the shipped adapter template, by name.
"""
import contextlib
import hashlib
import io
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests._harness import run_module_tests
from utils.jobs.helios import (DROP_RULES, HELIOS_COLUMNS, HELIOS_LICENCE, HELIOS_URL, RUNTIME_RULE,
                               load_helios_config, read_helios)
from utils.jobs.portions import split_whole_weeks, write_dataset
from utils.jobs.prepare import main
from utils.jobs.schema import (COLUMNS, WEEK_S, manifest_strings, portion_bytes, read_manifest, read_portion,
                               validate_table)

MONDAY = datetime(2020, 4, 6)                               # a Monday, inside the Helios span
DEFAULT_RULES = [{'match': {}, 'type': 'gpu_job', 'priority_class': 0, 'deferrable': False, 'max_delay_s': None}]


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _t(seconds, base=MONDAY):
    return (base + timedelta(seconds=seconds)).strftime('%Y-%m-%d %H:%M:%S')


def _row(job_id, submit_s, *, runtime_s=3600, gpu_num=1, vc='vc1', state='COMPLETED', wait_s=0, duration=None,
         started=True, base=MONDAY):
    start = submit_s + wait_s
    return {'job_id': job_id, 'user': 'u1', 'vc': vc, 'gpu_num': str(gpu_num), 'cpu_num': '4', 'node_num': '1',
            'state': state, 'submit_time': _t(submit_s, base), 'start_time': _t(start, base) if started else '',
            'end_time': _t(start + runtime_s, base) if started else '',
            'duration': str(runtime_s if duration is None else duration), 'queue': str(wait_s)}


def _weekly(weeks, *, per_week=4, prefix='j', **fields):
    """Jobs spread evenly over ``weeks`` whole weeks from Monday 00:00, plus one row at the boundary that ends them."""
    step = WEEK_S // per_week
    rows = [_row(f'{prefix}{k}', k * step, **fields) for k in range(weeks * per_week)]
    return rows + [_row(f'{prefix}end', weeks * WEEK_S, **fields)]


def _log(folder: Path, rows, name='Earth') -> Path:
    path = folder / f'{name}_cluster_log.csv'
    pd.DataFrame(rows, columns=list(HELIOS_COLUMNS)).to_csv(path, index=False)
    return path


def _config(folder: Path, **changes) -> Path:
    raw = {'schema_version': 1, 'adapter': 'helios', 'dataset_id': 'helios-test', 'timestamps': 'local',
           'utc_offset_hours': 8.0, 'clusters': {'Earth': 64}, 'heldout_weeks': 6, 'rules': DEFAULT_RULES}
    raw.update(changes)
    path = folder / 'helios.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
    return path


def _prepare(folder: Path, rows, out_dir: Path, **config_changes):
    """Run ``prepare helios`` in-process; return (exit code, stdout, stderr)."""
    out_dir.mkdir(exist_ok=True)
    argv = ['helios', '--config', str(_config(folder, **config_changes)), '--raw', f'Earth={_log(folder, rows)}',
            '--out-dir', str(out_dir)]
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _heldout_file(out_dir: Path) -> Path:
    found = [p for p in out_dir.iterdir() if p.name.startswith('helios-test-h-')]      # a temporary folder
    assert len(found) == 1, found
    return found[0]


def test_the_documented_columns_become_the_canonical_table():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        rows = [_row('a', 0, gpu_num=8, runtime_s=7200), _row('b', 3600, gpu_num=2, state='FAILED', wait_s=30),
                _row('end', WEEK_S)]
        table, drops = read_helios({'Earth': _log(tmp, rows)}, load_helios_config(_config(tmp)))
        assert tuple(table.columns) == COLUMNS
        validate_table(table)
        assert table.to_dict('records') == [
            {'job_id': 'Earth:a', 'submit_s': 0, 'runtime_s': 7200, 'pool': 'gpu', 'units': 8.0, 'type': 'gpu_job',
             'priority_class': 0, 'deferrable': False, 'max_delay_s': 0, 'power_scale': 1.0,
             'source_status': 'COMPLETED'},
            {'job_id': 'Earth:b', 'submit_s': 3600, 'runtime_s': 3600, 'pool': 'gpu', 'units': 2.0, 'type': 'gpu_job',
             'priority_class': 0, 'deferrable': False, 'max_delay_s': 0, 'power_scale': 1.0,
             'source_status': 'FAILED'}]
        assert drops == {'never_ran': 0, 'cpu_only': 0, 'outside_whole_weeks': 1}
        assert table.attrs['week_anchor'] == '2020-04-06 00:00:00'
        shuffled = tmp / 'shuffled.csv'
        pd.DataFrame(rows, columns=list(HELIOS_COLUMNS))[list(reversed(HELIOS_COLUMNS))].to_csv(shuffled, index=False)
        _expect(ValueError, 'columns', read_helios, {'Earth': shuffled}, load_helios_config(_config(tmp)))


def test_the_week_anchor_is_the_first_monday_midnight_at_or_after_the_first_job():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        next_monday = MONDAY + timedelta(days=7)
        rows = [_row('mon', 10 * 3600), _row('wed', 2 * 86_400 + 12 * 3600), _row('a', 0, base=next_monday),
                _row('b', 3600, base=next_monday), _row('end', WEEK_S, base=next_monday)]
        table, drops = read_helios({'Earth': _log(tmp, rows)}, load_helios_config(_config(tmp)))
        assert table.attrs['week_anchor'] == '2020-04-13 00:00:00'
        assert table['job_id'].tolist() == ['Earth:a', 'Earth:b'] and table['submit_s'].tolist() == [0, 3600]
        assert drops['outside_whole_weeks'] == 3


def test_rows_that_never_ran_and_cpu_only_rows_are_dropped_and_counted():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        rows = [_row('ok1', 0), _row('ok2', 7200), _row('ok3', 86_400),
                _row('nostart', 100, started=False), _row('zero', 200, duration=0),
                _row('cpu1', 300, gpu_num=0), _row('cpu2', 400, gpu_num=0), _row('cpu3', 500, gpu_num=0),
                _row('end', WEEK_S)]
        table, drops = read_helios({'Earth': _log(tmp, rows)}, load_helios_config(_config(tmp)))
        assert drops == {'never_ran': 2, 'cpu_only': 3, 'outside_whole_weeks': 1}
        assert list(table['job_id']) == ['Earth:ok1', 'Earth:ok2', 'Earth:ok3']


def test_a_duration_that_disagrees_with_end_minus_start_is_refused():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        cfg = load_helios_config(_config(tmp))
        good = [_row('a', 0, duration=3601), _row('end', WEEK_S)]                        # 1 s apart: accepted
        assert read_helios({'Earth': _log(tmp, good)}, cfg)[0]['runtime_s'].tolist() == [3601]
        fraction = [_row('a', 0, duration=3599.2), _row('end', WEEK_S)]                  # rounded up, never down
        assert read_helios({'Earth': _log(tmp, fraction)}, cfg)[0]['runtime_s'].tolist() == [3600]
        bad = [_row('a', 0), _row('bad', 60, duration=3602), _row('end', WEEK_S)]
        message = _expect(ValueError, 'Earth:bad', read_helios, {'Earth': _log(tmp, bad)}, cfg)
        assert 'duration' in message
        no_end = [_row('a', 0), {**_row('noend', 60), 'end_time': ''}, _row('end', WEEK_S)]
        message = _expect(ValueError, 'Earth:noend', read_helios, {'Earth': _log(tmp, no_end)}, cfg)
        assert 'no end_time' in message and 'nan' not in message


def test_times_in_another_naive_form_are_read_and_zoned_times_are_refused():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        cfg = load_helios_config(_config(tmp))
        iso = {**_row('iso', 60), 'submit_time': '2020-04-06T00:01:00'}
        table, _ = read_helios({'Earth': _log(tmp, [_row('a', 0), iso, _row('end', WEEK_S)])}, cfg)
        assert table['job_id'].tolist() == ['Earth:a', 'Earth:iso'] and table['submit_s'].tolist() == [0, 60]
        zoned = {**_row('zoned', 60), 'submit_time': '2020-04-06 00:01:00+08:00'}
        message = _expect(ValueError, 'submit_time', read_helios,
                          {'Earth': _log(tmp, [_row('a', 0), zoned, _row('end', WEEK_S)])}, cfg)
        assert 'no zone' in message
        junk = {**_row('junk', 60), 'start_time': 'yesterday'}
        message = _expect(ValueError, 'Earth:junk', read_helios,
                          {'Earth': _log(tmp, [_row('a', 0), junk, _row('end', WEEK_S)])}, cfg)
        assert 'not a date and time' in message and 'start_time' in message


def test_the_first_matching_rule_sets_type_priority_and_deferrability():
    rules = [
        {'match': {'clusters': ['Earth'], 'gpu_num_min': 8}, 'type': 'big', 'priority_class': 2, 'deferrable': True,
         'max_delay_s': 7200},
        {'match': {'vc': ['vcX']}, 'type': 'research', 'priority_class': 1, 'deferrable': True, 'max_delay_s': None},
        {'match': {'gpu_num_max': 1}, 'type': 'small', 'priority_class': 3, 'deferrable': False, 'max_delay_s': None},
        {'match': {}, 'type': 'gpu_job', 'priority_class': 0, 'deferrable': False, 'max_delay_s': None}]
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        cfg = load_helios_config(_config(tmp, clusters={'Earth': 64, 'Saturn': 32}, rules=rules))
        earth = _log(tmp, [_row('e1', 0, gpu_num=8), _row('e2', 60, gpu_num=1, vc='vcX'), _row('end', WEEK_S)],
                     'Earth')
        saturn = _log(tmp, [_row('s1', 120, gpu_num=8, vc='vcX'), _row('s2', 180, gpu_num=1),
                            _row('s3', 240, gpu_num=4)], 'Saturn')
        table, _ = read_helios({'Earth': earth, 'Saturn': saturn}, cfg)
        got = {r['job_id']: (r['type'], r['priority_class'], r['deferrable'], r['max_delay_s'])
               for r in table.to_dict('records')}
        assert got == {'Earth:e1': ('big', 2, True, 7200), 'Earth:e2': ('research', 1, True, 86_400),
                       'Saturn:s1': ('research', 1, True, 86_400), 'Saturn:s2': ('small', 3, False, 0),
                       'Saturn:s3': ('gpu_job', 0, False, 0)}, got


def test_rules_without_a_catch_all_are_refused():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        no_catch_all = [{'match': {'gpu_num_min': 1}, 'type': 'gpu_job', 'priority_class': 0, 'deferrable': False,
                         'max_delay_s': None}]
        _expect(ValueError, 'match everything', load_helios_config, _config(tmp, rules=no_catch_all))
        unknown_key = [{'match': {'user': ['u1']}, 'type': 'gpu_job', 'priority_class': 0, 'deferrable': False,
                        'max_delay_s': None}] + DEFAULT_RULES
        _expect(ValueError, 'user', load_helios_config, _config(tmp, rules=unknown_key))
        bad_delay = [{**DEFAULT_RULES[0], 'deferrable': True, 'max_delay_s': 0}]
        _expect(ValueError, 'max_delay_s', load_helios_config, _config(tmp, rules=bad_delay))
        held_but_not_deferrable = [{**DEFAULT_RULES[0], 'deferrable': False, 'max_delay_s': 3600}]
        _expect(ValueError, 'max_delay_s', load_helios_config, _config(tmp, rules=held_but_not_deferrable))
        unknown_cluster = [{'match': {'clusters': ['Venus']}, 'type': 'gpu_job', 'priority_class': 0,
                            'deferrable': False, 'max_delay_s': None}] + DEFAULT_RULES
        _expect(ValueError, 'Venus', load_helios_config, _config(tmp, rules=unknown_cluster))


def test_the_split_is_chronological_whole_weeks_with_the_test_portion_last():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        table, _ = read_helios({'Earth': _log(tmp, _weekly(14))}, load_helios_config(_config(tmp)))
        train, heldout, facts = split_whole_weeks(table, heldout_weeks=6)
        assert facts == {'weeks': 14, 'training_weeks': 8, 'test_weeks': 6, 'training_length_s': 8 * WEEK_S,
                         'heldout_length_s': 6 * WEEK_S}
        assert len(train) == 32 and len(heldout) == 24 and len(train) + len(heldout) == len(table)
        assert train['submit_s'].max() < 8 * WEEK_S and heldout['submit_s'].min() >= 0
        assert heldout['submit_s'].max() < 6 * WEEK_S
        back = heldout.assign(submit_s=heldout['submit_s'] + 8 * WEEK_S)
        assert back.to_dict('records') == table.iloc[32:].reset_index(drop=True).to_dict('records')
        assert train.to_dict('records') == table.iloc[:32].to_dict('records')


def test_a_portion_shorter_than_six_weeks_is_refused():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        table, _ = read_helios({'Earth': _log(tmp, _weekly(11))}, load_helios_config(_config(tmp)))
        message = _expect(ValueError, '6', split_whole_weeks, table, heldout_weeks=6)
        assert '11' in message and '5' in message
        _expect(ValueError, 'heldout_weeks', load_helios_config, _config(tmp, heldout_weeks=5))


def test_the_manifest_never_names_the_heldout_portion():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        out_dir = tmp / 'out'
        code, _, _ = _prepare(tmp, _weekly(14), out_dir)
        assert code == 0
        heldout_name = _heldout_file(out_dir).name
        m = read_manifest(out_dir / 'helios-test.manifest.yaml')
        assert heldout_name not in manifest_strings(m)
        assert not any(heldout_name in s for s in manifest_strings(m))
        assert m.training['file'] == 'helios-test-train.csv.gz' and m.heldout_length_s == 6 * WEEK_S
        assert m.trace_units == {'gpu': 64.0} and m.kind == 'trace' and m.utc_offset_hours == 8.0
        assert m.provenance['raw_sha256'] == {'Earth': hashlib.sha256((tmp / 'Earth_cluster_log.csv')
                                                                      .read_bytes()).hexdigest()}
        assert m.drops == {'never_ran': 0, 'cpu_only': 0, 'outside_whole_weeks': 1}


def test_prepare_prints_the_heldout_name_once_and_no_heldout_statistic():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        out_dir = tmp / 'out'
        code, out, err = _prepare(tmp, _weekly(14), out_dir)
        assert code == 0, err
        path = _heldout_file(out_dir)
        heldout_name, n = path.name, len(read_portion(path))
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        assert out.count(heldout_name) == 1
        assert [line for line in out.splitlines() if 'held-out' in line] == [
            f'held-out portion: {n} rows, sha256 {h}, file {heldout_name}']
        assert heldout_name == f'helios-test-h-{h[:12]}.csv.gz'
        train_sha = hashlib.sha256((out_dir / 'helios-test-train.csv.gz').read_bytes()).hexdigest()
        assert f'training portion: 32 rows, 8 weeks, sha256 {train_sha}, file helios-test-train.csv.gz' in out
        assert sorted(p.name for p in out_dir.iterdir()) == sorted(
            ['helios-test.manifest.yaml', 'helios-test-train.csv.gz', heldout_name])


def test_prepare_refuses_to_overwrite_an_existing_file():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        out_dir = tmp / 'out'
        assert _prepare(tmp, _weekly(14), out_dir)[0] == 0
        before = {p.name: p.read_bytes() for p in out_dir.iterdir()}
        code, _, err = _prepare(tmp, _weekly(14), out_dir)
        assert code == 1 and 'overwrite' in err
        assert {p.name: p.read_bytes() for p in out_dir.iterdir()} == before
        heldout_name = _heldout_file(out_dir).name
        for name in ('helios-test.manifest.yaml', 'helios-test-train.csv.gz', heldout_name):
            other = tmp / f'other-{name}'
            other.mkdir()
            (other / name).write_bytes(b'not mine')
            code, _, err = _prepare(tmp, _weekly(14), other)
            assert code == 1 and name in err, err
            assert [p.name for p in other.iterdir()] == [name] and (other / name).read_bytes() == b'not mine'


def test_the_same_input_gives_the_same_bytes():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        assert _prepare(tmp, _weekly(14), tmp / 'a')[0] == 0
        assert _prepare(tmp, _weekly(14), tmp / 'b')[0] == 0
        a = {p.name: p.read_bytes() for p in (tmp / 'a').iterdir()}
        b = {p.name: p.read_bytes() for p in (tmp / 'b').iterdir()}
        assert a == b and len(a) == 3


def test_offered_load_above_0_95_warns_on_the_training_portion():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        code, out, _ = _prepare(tmp, _weekly(14, gpu_num=8), tmp / 'light')
        assert code == 0 and 'WARNING' not in out
        load = 4 * 8 * 3600 / (64 * WEEK_S)
        assert f'offered load, pool gpu: {load:.3f} of 64 units' in out
        heavy = _weekly(14, per_week=2, runtime_s=4 * 86_400)                            # 8 GPU-days a week on 1 GPU
        code, out, _ = _prepare(tmp, heavy, tmp / 'heavy', clusters={'Earth': 1})
        warnings = [line for line in out.splitlines() if line.startswith('WARNING')]
        assert code == 0 and len(warnings) == 1 and 'gpu' in warnings[0] and '0.95' in warnings[0], out
        assert 'held-out' not in warnings[0]
        for load, warned in ((0.94, False), (0.96, True)):                             # two jobs a week on 1 GPU
            rows = _weekly(14, per_week=2, runtime_s=round(load * WEEK_S / 2))
            code, out, _ = _prepare(tmp, rows, tmp / f'at-{load}', clusters={'Earth': 1})
            assert code == 0 and f'offered load, pool gpu: {load:.3f} of 1 units' in out, out
            assert ('WARNING' in out) == warned, out


def test_the_shipped_template_is_refused_until_its_to_verify_fields_are_filled():
    template = ROOT / 'data/Jobs/helios_adapter_template.yaml'
    message = _expect(ValueError, 'to verify at download', load_helios_config, template)
    for field in ('clusters', 'timestamps', 'utc_offset_hours'):
        assert field in message, message
    raw = yaml.safe_load(template.read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory() as folder:
        filled = Path(folder) / 'filled.yaml'
        filled.write_text(yaml.safe_dump({**raw, 'clusters': {'Earth': 64}, 'timestamps': 'local',
                                          'utc_offset_hours': 8.0}), encoding='utf-8')
        cfg = load_helios_config(filled)
        assert cfg.heldout_weeks == 6 and len(cfg.rules) == 1 and dict(cfg.rules[-1].match) == {}


def test_weeks_are_604800_seconds_with_naive_times_read_at_a_fixed_offset():          # Review Focus 5
    dst_monday = datetime(2020, 3, 2)                       # 2020-03-08 02:00 is a US daylight-saving change
    hours = 14 * 168
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        rows = [_row(f'h{k}', k * 3600, runtime_s=600, base=dst_monday) for k in range(hours + 1)]
        assert any(r['submit_time'] == '2020-03-08 02:00:00' for r in rows)
        table, drops = read_helios({'Earth': _log(tmp, rows)}, load_helios_config(_config(tmp, timestamps='local')))
        assert list(table['submit_s']) == [k * 3600 for k in range(hours)]               # none lost or doubled
        assert table.loc[table['job_id'] == 'Earth:h168', 'submit_s'].item() == WEEK_S
        assert drops['outside_whole_weeks'] == 1
        train, heldout, facts = split_whole_weeks(table, heldout_weeks=6)
        assert facts['weeks'] == 14 and len(train) == 8 * 168 and len(heldout) == 6 * 168
        sunday = dst_monday - timedelta(hours=8)                                         # UTC 16:00 is UTC+8 00:00
        rows = [_row(f'u{k}', k * 3600, runtime_s=600, base=sunday) for k in range(hours + 1)]
        table, drops = read_helios({'Earth': _log(tmp, rows)},
                                   load_helios_config(_config(tmp, timestamps='utc', utc_offset_hours=8.0)))
        assert list(table['submit_s']) == [k * 3600 for k in range(hours)]               # shifted before the cut
        assert table.attrs['week_anchor'] == '2020-03-02 00:00:00' and drops['outside_whole_weeks'] == 1


def test_prepare_runs_isolated_from_the_dc_rl_root():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        out_dir = tmp / 'out'
        out_dir.mkdir()
        run = subprocess.run([sys.executable, '-I', str(ROOT / 'utils/jobs/prepare.py'), 'helios', '--config',
                              str(_config(tmp)), '--raw', f'Earth={_log(tmp, _weekly(14))}', '--out-dir',
                              str(out_dir)], cwd=tmp, capture_output=True, text=True, timeout=300)
        assert run.returncode == 0, run.stderr
        assert run.stdout.count('held-out portion: 24 rows') == 1


def test_the_raw_clusters_must_be_the_configured_clusters():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        cfg = load_helios_config(_config(tmp, clusters={'Earth': 64, 'Saturn': 32}))
        _expect(ValueError, 'Saturn', read_helios, {'Earth': _log(tmp, _weekly(1))}, cfg)
        out_dir = tmp / 'out'
        out_dir.mkdir()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            code = main(['helios', '--config', str(_config(tmp)), '--raw', 'Earth', '--out-dir', str(out_dir)])
        assert code == 1 and 'CLUSTER=PATH' in stderr.getvalue()
        stderr = io.StringIO()
        log = _log(tmp, _weekly(14))
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            code = main(['helios', '--config', str(_config(tmp)), '--raw', f'Earth={log}', '--raw', f'Earth={log}',
                         '--out-dir', str(out_dir)])
        assert code == 1 and 'twice' in stderr.getvalue() and list(out_dir.iterdir()) == []


def test_a_job_id_twice_in_one_cluster_is_refused_and_ids_are_per_cluster():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        cfg = load_helios_config(_config(tmp, clusters={'Earth': 64, 'Saturn': 32}))
        earth = _log(tmp, [_row('x', 0), _row('x', 60, started=False), _row('end', WEEK_S)], 'Earth')  # one dropped
        saturn = _log(tmp, [_row('x', 120)], 'Saturn')
        message = _expect(ValueError, 'Earth:x', read_helios, {'Earth': earth, 'Saturn': saturn}, cfg)
        assert 'more than once' in message
        earth = _log(tmp, [_row('x', 0), _row('end', WEEK_S)], 'Earth')
        table, _ = read_helios({'Earth': earth, 'Saturn': saturn}, cfg)
        assert table['job_id'].tolist() == ['Earth:x', 'Saturn:x']


def test_the_utc_offset_is_whole_seconds_within_14_hours():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        for good in (5.5, -14, 14, 0, 5.75):
            assert load_helios_config(_config(tmp, utc_offset_hours=good)).utc_offset_hours == good
        for bad in (14.5, -15, 0.0001, True, '8'):
            _expect(ValueError, 'utc_offset_hours', load_helios_config, _config(tmp, utc_offset_hours=bad))


def _fields(facts, **changes):
    fields = {'dataset_id': 'helios-test', 'kind': 'trace', 'provenance': {'note': 'synthetic'},
              'rules': [{'type': 'gpu_job'}], 'trace_units': {'gpu': 64.0}, 'utc_offset_hours': 8.0,
              'drops': {'never_ran': 0}, 'training_length_s': facts['training_length_s'],
              'heldout_length_s': facts['heldout_length_s']}
    return {**fields, **changes}


def test_write_dataset_refuses_fields_naming_the_heldout_file_and_portions_that_do_not_fit():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        table, _ = read_helios({'Earth': _log(tmp, _weekly(14))}, load_helios_config(_config(tmp)))
        train, heldout, facts = split_whole_weeks(table, heldout_weeks=6)
        out_dir = tmp / 'out'
        out_dir.mkdir()
        name = f'helios-test-h-{hashlib.sha256(portion_bytes(heldout)).hexdigest()[:12]}.csv.gz'
        quiet = {'out': lambda line: None}
        _expect(ValueError, 'test portion', write_dataset, train, heldout,
                _fields(facts, provenance={'note': f'from {name}'}), out_dir, **quiet)
        _expect(ValueError, 'no jobs', write_dataset, train.iloc[0:0], heldout, _fields(facts), out_dir, **quiet)
        _expect(ValueError, 'submitted after', write_dataset, train, heldout,
                _fields(facts, training_length_s=7 * WEEK_S), out_dir, **quiet)
        _expect(ValueError, 'submitted after', write_dataset, train, heldout,
                _fields(facts, heldout_length_s=5 * WEEK_S), out_dir, **quiet)
        assert list(out_dir.iterdir()) == []
        write_dataset(train, heldout, _fields(facts), out_dir, **quiet)
        assert sorted(p.name for p in out_dir.iterdir()) == sorted(
            ['helios-test.manifest.yaml', 'helios-test-train.csv.gz', name])


def test_the_manifest_records_rules_units_anchor_and_training_for_two_clusters():
    rules = [{'match': {'vc': ['vcX']}, 'type': 'research', 'priority_class': 1, 'deferrable': True,
              'max_delay_s': None}] + DEFAULT_RULES
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        out_dir = tmp / 'out'
        out_dir.mkdir()
        earth, saturn = _log(tmp, _weekly(14), 'Earth'), _log(tmp, _weekly(14, prefix='s', vc='vcX'), 'Saturn')
        config = _config(tmp, clusters={'Earth': 64, 'Saturn': 32}, rules=rules)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = main(['helios', '--config', str(config), '--raw', f'Earth={earth}', '--raw', f'Saturn={saturn}',
                         '--out-dir', str(out_dir)])
        assert code == 0
        m = read_manifest(out_dir / 'helios-test.manifest.yaml')
        train_bytes = (out_dir / 'helios-test-train.csv.gz').read_bytes()
        assert m.training == {'file': 'helios-test-train.csv.gz', 'sha256': hashlib.sha256(train_bytes).hexdigest(),
                              'length_s': 8 * WEEK_S, 'rows': 64}
        assert m.trace_units == {'gpu': 96.0} and m.heldout_length_s == 6 * WEEK_S
        assert m.rules == ({'match': {'vc': ['vcX']}, 'type': 'research', 'priority_class': 1, 'deferrable': True,
                            'max_delay_s': 86_400},
                           {'match': {}, 'type': 'gpu_job', 'priority_class': 0, 'deferrable': False,
                            'max_delay_s': 0}), m.rules
        sha = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in (('Earth', earth),
                                                                                      ('Saturn', saturn))}
        assert m.provenance == {
            'url': HELIOS_URL, 'licence': HELIOS_LICENCE, 'raw_sha256': sha, 'adapter': 'helios',
            'adapter_version': 1, 'timestamps': 'local', 'week_anchor': '2020-04-06 00:00:00',
            'split': {'weeks': 14, 'training_weeks': 8, 'test_weeks': 6}, 'drop_rules': DROP_RULES,
            'runtime_rule': RUNTIME_RULE}, m.provenance
        assert m.drops == {'never_ran': 0, 'cpu_only': 0, 'outside_whole_weeks': 2}
        assert 'offered load, pool gpu: ' + f'{2 * 4 * 3600 / (96 * WEEK_S):.3f} of 96 units' in out.getvalue()
        assert len(read_portion(out_dir / 'helios-test-train.csv.gz')) == 64


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
