"""The job power table and the power model (job-level workload plan, Task 4)."""
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests._harness import run_module_tests
from tests._job_fixtures import model, power_table
from utils.jobs.power import PowerFigure, build_power_model, load_power_table


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _rewrite(path: Path, change) -> Path:
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    change(raw)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
    return path


def test_the_shipped_table_pins_the_sourced_figures():
    t = load_power_table(ROOT / 'data/Jobs/dgx_h100_h200_power.yaml')
    peak = t.pools['gpu']['peak_w_per_unit']
    assert peak == PowerFigure(1275.0, 'VERIFIED', peak.source) and 'row 3' in peak.source            # row 3
    assert t.types['gpu_job'][0] == 'gpu'
    assert t.types['gpu_job'][1].value == 1275.0 and t.types['gpu_job'][1].status == 'CHOICE'       # row 8
    assert 'row 8' in t.types['gpu_job'][1].source
    assert t.it_overhead.value == 0.0 and t.it_overhead.status == 'CHOICE' and 'row 9' in t.it_overhead.source
    idle = t.pools['gpu']['idle_w_per_unit']                                                           # row 7
    assert idle.status == 'CHOICE' and 'row 7' in idle.source and 0.0 <= idle.value <= 1275.0
    assert set(t.pools) == {'gpu'} and set(t.types) == {'gpu_job'}


def test_every_figure_has_a_known_status_and_a_source():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        table = load_power_table(power_table(tmp))
        assert table.pools['gpu']['peak_w_per_unit'].status == 'VERIFIED'
        cases = [
            ('GUESS', lambda raw: raw['pools']['gpu']['peak_w_per_unit'].update(status='GUESS')),
            ('source', lambda raw: raw['types']['gpu_job']['active_w_per_unit'].update(source='  ')),
            ('source', lambda raw: raw['it_overhead_w'].pop('source')),
            ('value', lambda raw: raw['pools']['gpu']['idle_w_per_unit'].update(value=-1.0)),
            ('value', lambda raw: raw['pools']['gpu']['idle_w_per_unit'].update(value=True)),
            ('schema_version', lambda raw: raw.update(schema_version=2)),
            ('unknown_key', lambda raw: raw.update(unknown_key=1)),
            ('cpu', lambda raw: raw['types']['gpu_job'].update(pool='cpu')),
        ]
        for fragment, change in cases:
            _expect(ValueError, fragment, load_power_table, _rewrite(power_table(tmp), change))


def test_an_active_draw_above_the_pool_peak_is_refused():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        _expect(ValueError, 'gpu_job', load_power_table, power_table(tmp, active_w=1300.0))
        _expect(ValueError, 'idle_w_per_unit', load_power_table, power_table(tmp, idle_w=1300.0))
        assert load_power_table(power_table(tmp, active_w=1275.0)).types['gpu_job'][1].value == 1275.0


def test_a_fleet_within_two_percent_of_the_it_design_is_accepted():
    with tempfile.TemporaryDirectory() as folder:
        table = load_power_table(power_table(Path(folder)))
        assert build_power_model(table, {'gpu': 6100.0}, it_mw=7.65).design_w == 7_777_500.0         # +1.67 %
        assert build_power_model(table, {'gpu': 5900.0}, it_mw=7.65).design_w == 7_522_500.0         # -1.67 %
        m = build_power_model(table, {'gpu': 6000.0}, it_mw=7.65)
        assert m.units_milli == {'gpu': 6_000_000} and m.type_pool == {'gpu_job': 'gpu'}
        assert m.idle_w == {'gpu': 300.0} and m.peak_w == {'gpu': 1275.0} and m.active_w == {'gpu_job': 1000.0}


def test_a_fleet_outside_two_percent_is_refused_naming_the_matching_units():
    with tempfile.TemporaryDirectory() as folder:
        table = load_power_table(power_table(Path(folder)))
        _expect(ValueError, '6000', build_power_model, table, {'gpu': 6200.0}, 7.65)                  # +3.33 %
        _expect(ValueError, '6000', build_power_model, table, {'gpu': 5800.0}, 7.65)                  # -3.33 %
        _expect(ValueError, 'cpu', build_power_model, table, {'gpu': 6000.0, 'cpu': 10.0}, 7.65)
        _expect(ValueError, 'thousandths', build_power_model, table, {'gpu': 6000.0005}, 7.65)
        with_overhead = load_power_table(power_table(Path(folder), overhead_w=127_500.0))     # leaves room for it
        _expect(ValueError, 'gpu: 5900 units', build_power_model, with_overhead, {'gpu': 6200.0}, 7.65)
        cpu = {'idle_w_per_unit': {'value': 0.0, 'status': 'CHOICE', 'source': 'synthetic'},
               'peak_w_per_unit': {'value': 500.0, 'status': 'CHOICE', 'source': 'synthetic'}}
        two = load_power_table(_rewrite(power_table(Path(folder)), lambda raw: raw['pools'].update(cpu=cpu)))
        message = _expect(ValueError, 'gpu: 5608 units', build_power_model, two, {'gpu': 6200.0, 'cpu': 1000.0}, 7.65)
        assert 'cpu: none' in message and '-510' not in message, message


def test_job_power_is_units_times_active_draw_times_scale():
    assert model(active_w=1275.0).job_w('gpu_job', 8000, 0.5) == 5100.0
    assert model(active_w=1000.0).job_w('gpu_job', 500, 1.0) == 500.0


def test_it_power_counts_running_jobs_idle_units_and_overhead():
    m = model(units=10.0, idle_w=300.0, overhead_w=500.0)
    assert m.it_w({'gpu': 4000}, running_w=4000.0) == 6300.0
    assert m.it_w({}, running_w=0.0) == 3500.0
    _expect(ValueError, 'gpu', m.it_w, {'gpu': 10_001}, running_w=0.0)


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
