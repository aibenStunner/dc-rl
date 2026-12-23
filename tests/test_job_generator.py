"""The job-type generator and ``prepare generator`` (job-level workload plan, Task 11).

Small specs are written into temporary folders with the synthetic power table fixture. The shipped example spec is
read by name, and its one ``prepare`` run writes into a temporary folder.
"""
import contextlib
import hashlib
import io
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests._harness import run_module_tests
from tests._job_fixtures import power_table
from utils.jobs.generator import expected_mean, generate_portion, load_spec, type_rates
from utils.jobs.prepare import main
from utils.jobs.schema import DAY_S, portion_bytes, read_manifest, read_portion, validate_table

EXAMPLE = ROOT / 'data/Jobs/generator_example.yaml'
YEAR_S = 365 * DAY_S
FLAT = [[1.0] * 24 for _ in range(7)]


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _types(**changes):
    types = {
        'urgent': {'type': 'gpu_job', 'pool': 'gpu', 'units': {'discrete': [[1, 2], [8, 1]]},
                   'runtime_s': {'discrete': [[3600, 1], [28800, 1]]}, 'priority_class': 0, 'deferrable': False,
                   'max_delay_s': None, 'share': 0.7, 'profile': FLAT},
        'flexible': {'type': 'gpu_job', 'pool': 'gpu', 'units': {'discrete': [[8, 1]]},
                     'runtime_s': {'discrete': [[7200, 1]]}, 'priority_class': 3, 'deferrable': True,
                     'max_delay_s': 43_200, 'share': 0.3, 'profile': FLAT}}
    for name, fields in changes.items():
        types[name] = {**types[name], **fields}
    return types


def _spec(tmp: Path, **changes) -> Path:
    raw = {'schema_version': 1, 'dataset_id': 'gen-test', 'seed': 7, 'power_table': str(power_table(tmp)),
           'pools': {'gpu': 1024.0}, 'target_utilization': {'gpu': 0.6}, 'types': _types()}
    raw.update(changes)
    path = tmp / 'spec.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
    return path


def _streams(seed):
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]


def _unit_seconds(table, mask=None):
    rows = table if mask is None else table[mask]
    return float((rows['units'] * rows['runtime_s']).sum())


_RUN = {}


def _example_run():
    """Run ``prepare generator`` on the shipped example once; return (out_dir, stdout, stderr, exit code)."""
    if not _RUN:
        folder = tempfile.TemporaryDirectory()
        out_dir = Path(folder.name) / 'out'
        out_dir.mkdir()
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(['generator', '--spec', str(EXAMPLE), '--out-dir', str(out_dir)])
        _RUN.update(folder=folder, out_dir=out_dir, out=stdout.getvalue(), err=stderr.getvalue(), code=code)
    assert _RUN['code'] == 0, _RUN['err']
    return _RUN['out_dir'], _RUN['out'], _RUN['err'], _RUN['code']


def _heldout_file(out_dir: Path) -> Path:
    found = [p for p in out_dir.iterdir() if p.name.startswith('gen-example-h-')]        # a temporary folder
    assert len(found) == 1, found
    return found[0]


def test_the_same_seed_gives_the_same_bytes():
    with tempfile.TemporaryDirectory() as folder:
        spec = load_spec(_spec(Path(folder)))
        first = portion_bytes(generate_portion(spec, _streams(spec.seed)[0], days=28))
        again = portion_bytes(generate_portion(spec, _streams(spec.seed)[0], days=28))
        other = portion_bytes(generate_portion(spec, _streams(spec.seed + 1)[0], days=28))
        assert first == again and first != other


def test_the_two_portions_come_from_independent_labelled_streams():
    out_dir, _, _, _ = _example_run()
    spec = load_spec(EXAMPLE)
    train_rng, heldout_rng = _streams(spec.seed)
    train = (out_dir / 'gen-example-train.csv.gz').read_bytes()
    heldout = _heldout_file(out_dir).read_bytes()
    assert train == portion_bytes(generate_portion(spec, train_rng))                   # spawn index 0: training
    assert heldout == portion_bytes(generate_portion(spec, heldout_rng))               # spawn index 1: held-out
    assert train != heldout
    a, b = read_portion(out_dir / 'gen-example-train.csv.gz'), read_portion(_heldout_file(out_dir))
    assert a['submit_s'].head(50).tolist() != b['submit_s'].head(50).tolist()


def test_offered_utilization_is_within_three_percent_of_target_over_365_days():
    with tempfile.TemporaryDirectory() as folder:
        spec = load_spec(_spec(Path(folder)))
        for seed in (1, 2, 3):
            table = generate_portion(spec, _streams(seed)[0])
            offered = _unit_seconds(table) / (1024.0 * YEAR_S)
            assert abs(offered / 0.6 - 1.0) <= 0.03, (seed, offered)


def test_type_shares_of_unit_hours_are_within_three_percent_of_the_spec():
    with tempfile.TemporaryDirectory() as folder:
        spec = load_spec(_spec(Path(folder)))
        table = generate_portion(spec, _streams(spec.seed)[0])
        total = _unit_seconds(table)
        for name, share in (('urgent', 0.7), ('flexible', 0.3)):
            got = _unit_seconds(table, table['job_id'].str.startswith(f'{name}:')) / total
            assert abs(got / share - 1.0) <= 0.03, (name, got)
        flexible = table[table['job_id'].str.startswith('flexible:')]
        urgent = table[table['job_id'].str.startswith('urgent:')]
        assert set(flexible['priority_class']) == {3} and flexible['deferrable'].all()
        assert set(flexible['max_delay_s']) == {43_200} and set(flexible['units']) == {8.0}
        assert set(urgent['priority_class']) == {0} and not urgent['deferrable'].any()
        assert set(urgent['max_delay_s']) == {0} and set(urgent['runtime_s']) == {3600, 28800}
        assert set(table['type']) == {'gpu_job'} and set(table['pool']) == {'gpu'}
        assert set(table['source_status']) == {'generated'} and set(table['power_scale']) == {1.0}
        assert table['submit_s'].is_monotonic_increasing and table['job_id'].is_unique


def test_arrivals_follow_the_hour_of_week_profile():
    weekday = [0.0] * 8 + [2.0] * 4 + [1.0] * 8 + [0.0] * 4                          # nights off, mornings double
    profile = [weekday] * 5 + [[0.0] * 24] * 2                                         # weekends off
    with tempfile.TemporaryDirectory() as folder:
        types = _types(urgent={'profile': profile}, flexible={'profile': profile})
        spec = load_spec(_spec(Path(folder), types=types))
        table = generate_portion(spec, _streams(spec.seed)[0])
        how = (table['submit_s'] // 3600) % 168
        day, hour = how // 24, how % 24
        multiplier = np.array([profile[d][h] for d, h in zip(day, hour)])
        assert (multiplier > 0).all()                                                   # zero hours get none
        per_hour = {m: (multiplier == m).sum() / sum(1 for row in profile for v in row if v == m) for m in (1.0, 2.0)}
        assert abs(per_hour[2.0] / per_hour[1.0] / 2.0 - 1.0) <= 0.03, per_hour
        offered = _unit_seconds(table) / (1024.0 * YEAR_S)
        assert abs(offered / 0.6 - 1.0) <= 0.03, offered                               # normalised to mean 1


def _simpson(f, a, b, n=200_000):
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return (b - a) / (3 * n) * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def _clipped_mean_numerically(mu, sigma, low, high):
    phi = lambda z: np.exp(-z * z / 2) / math.sqrt(2 * math.pi)                         # noqa: E731
    alpha, beta = (math.log(low) - mu) / sigma, (math.log(high) - mu) / sigma
    lo, hi = min(alpha, -40.0), max(beta, 40.0)
    below = _simpson(lambda z: low * phi(z), lo, alpha) if alpha > lo else 0.0
    inside = _simpson(lambda z: np.exp(mu + sigma * z) * phi(z), alpha, beta)
    above = _simpson(lambda z: high * phi(z), beta, hi) if hi > beta else 0.0
    return below + inside + above


def test_the_clipped_lognormal_mean_matches_a_fine_numerical_integral():
    for mu, sigma, low, high in ((8.9, 1.2, 300.0, 1_209_600.0), (0.0, 0.5, 0.5, 3.0), (2.0, 0.25, 1e-6, 1e9),
                                 (9.6, 1.0, 3600.0, 4000.0)):
        dist = {'lognormal': {'mu': mu, 'sigma': sigma, 'min': low, 'max': high}}
        exact = _clipped_mean_numerically(mu, sigma, low, high)
        assert abs(expected_mean(dist) / exact - 1.0) <= 1e-9, (mu, sigma, low, high, expected_mean(dist), exact)
    assert abs(expected_mean({'lognormal': {'mu': 2.0, 'sigma': 0.25, 'min': 1e-6, 'max': 1e9}})
               / math.exp(2.0 + 0.25 ** 2 / 2) - 1.0) <= 1e-12                          # no clipping: e^(mu + s^2/2)
    assert expected_mean({'discrete': [[1, 2], [8, 1]]}) == 10 / 3


def test_lognormal_draws_are_clipped_rounded_and_meet_the_target():
    clipped = {'runtime_s': {'lognormal': {'mu': 8.0, 'sigma': 1.5, 'min': 600, 'max': 20_000}},
               'units': {'lognormal': {'mu': 1.0, 'sigma': 0.8, 'min': 0.5, 'max': 16}}}
    nearly_fixed = {'runtime_s': {'lognormal': {'mu': math.log(1000.6), 'sigma': 1e-9, 'min': 1, 'max': 1e6}},
                    'units': {'lognormal': {'mu': math.log(2.0006), 'sigma': 1e-9, 'min': 0.001, 'max': 64}}}
    with tempfile.TemporaryDirectory() as folder:
        spec = load_spec(_spec(Path(folder), types=_types(urgent=clipped, flexible=nearly_fixed)))
        table = generate_portion(spec, _streams(spec.seed)[0])
        urgent = table[table['job_id'].str.startswith('urgent:')]
        assert urgent['runtime_s'].between(600, 20_000).all() and urgent['units'].between(0.5, 16).all()
        assert {600, 20_000} <= set(urgent['runtime_s']) and {0.5, 16.0} <= set(urgent['units'])  # both clips hit
        flexible = table[table['job_id'].str.startswith('flexible:')]
        assert set(flexible['runtime_s']) == {1001} and set(flexible['units']) == {2.001}         # rounded, not cut
        offered = _unit_seconds(table) / (1024.0 * YEAR_S)
        assert abs(offered / 0.6 - 1.0) <= 0.03, offered


def test_type_rates_follow_littles_law():
    with tempfile.TemporaryDirectory() as folder:
        rates = type_rates(load_spec(_spec(Path(folder))))
        assert math.isclose(rates['urgent'], 0.6 * 1024 * 0.7 / ((10 / 3) * 16_200), rel_tol=1e-12)
        assert math.isclose(rates['flexible'], 0.6 * 1024 * 0.3 / (8 * 7200), rel_tol=1e-12)


def test_specs_with_unknown_distributions_or_types_without_power_are_refused():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        load_spec(_spec(tmp))
        cases = [
            ('discrete or lognormal', {'types': _types(urgent={'units': {'gamma': {'k': 2.0}}})}),
            ('gpu_infer', {'types': _types(urgent={'type': 'gpu_infer'})}),
            ('batch', {'types': {**_types(flexible={'share': 0.1}),
                                 'batch': {**{k: v for k, v in _types()['flexible'].items() if k != 'type'},
                                           'share': 0.2}}}),
            ('profile', {'types': _types(urgent={'profile': [[1.0] * 23] * 7})}),
            ('profile', {'types': _types(urgent={'profile': [[1.0] * 24] * 6})}),
            ('profile', {'types': _types(urgent={'profile': [[-1.0] + [1.0] * 23] * 7})}),
            ('profile', {'types': _types(urgent={'profile': [[0.0] * 24] * 7})}),
            ('share', {'types': _types(urgent={'share': 0.6})}),
            ('cpu', {'types': _types(urgent={'pool': 'cpu'})}),
            ('target_utilization', {'target_utilization': {'gpu': 0.6, 'cpu': 0.5}}),
            ('target_utilization', {'target_utilization': {'gpu': 1.5}}),
            ('sigma', {'types': _types(urgent={'runtime_s': {'lognormal': {'mu': 8.0, 'sigma': 0.0, 'min': 60,
                                                                            'max': 86_400}}})}),
            ('min', {'types': _types(urgent={'runtime_s': {'lognormal': {'mu': 8.0, 'sigma': 1.0, 'min': 600,
                                                                          'max': 60}}})}),
            ('whole seconds', {'types': _types(urgent={'runtime_s': {'discrete': [[1800.5, 1]]}})}),
            ('weight', {'types': _types(urgent={'units': {'discrete': [[1, 0]]}})}),
            ('larger than the pool', {'types': _types(urgent={'units': {'discrete': [[2048, 1]]}})}),
            ('max_delay_s', {'types': _types(flexible={'max_delay_s': 0})}),
            ('max_delay_s', {'types': _types(urgent={'max_delay_s': 3600})}),
            ('priority_class', {'types': _types(urgent={'priority_class': 5})}),
            ('schema_version', {'schema_version': 2}),
            ('seed', {'seed': -1}),
            ('job class', {'types': {**_types(), 'bad:name': _types()['flexible']}}),
            ('dataset_id', {'dataset_id': 'bad/id'}),
            ('thousandths', {'types': _types(urgent={'units': {'discrete': [[0.0005, 1]]}})}),
            ('optionally type', {'types': _types(urgent={'colour': 'red'})}),
        ]
        for fragment, changes in cases:
            _expect(ValueError, fragment, load_spec, _spec(tmp, **changes))
        raw = yaml.safe_load(_spec(tmp).read_text(encoding='utf-8'))
        raw['extra'] = 1
        (tmp / 'extra.yaml').write_text(yaml.safe_dump(raw), encoding='utf-8')
        _expect(ValueError, 'extra', load_spec, tmp / 'extra.yaml')
        default_type = {'gpu_job': {k: v for k, v in _types()['urgent'].items() if k != 'type'},
                        'flexible': _types()['flexible']}
        assert load_spec(_spec(tmp, types=default_type)).types['gpu_job'].job_type == 'gpu_job'
        figure = {'value': 100.0, 'status': 'CHOICE', 'source': 'synthetic test fixture'}
        two_pools = {'schema_version': 1, 'it_overhead_w': figure,
                     'pools': {'gpu': {'idle_w_per_unit': figure, 'peak_w_per_unit': figure},
                               'cpu': {'idle_w_per_unit': figure, 'peak_w_per_unit': figure}},
                     'types': {'gpu_job': {'pool': 'gpu', 'active_w_per_unit': figure},
                               'cpu_job': {'pool': 'cpu', 'active_w_per_unit': figure}}}
        (tmp / 'two.yaml').write_text(yaml.safe_dump(two_pools), encoding='utf-8')
        cpu = {**_types()['flexible'], 'pool': 'cpu', 'share': 1.0}
        pools = {'pools': {'gpu': 1024.0, 'cpu': 64.0}, 'target_utilization': {'gpu': 0.6, 'cpu': 0.5},
                 'power_table': str(tmp / 'two.yaml')}
        message = _expect(ValueError, 'cpu', load_spec, _spec(tmp, types={**_types(), 'batch': cpu}, **pools))
        assert 'draws from pool' in message
        assert load_spec(_spec(tmp, types={**_types(), 'batch': {**cpu, 'type': 'cpu_job'}}, **pools))


def test_the_example_spec_validates():
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)                                   # power_table is relative to the dc-rl root, not here
        try:
            spec = load_spec(EXAMPLE)
        finally:
            os.chdir(here)
    assert {t.job_type for t in spec.types.values()} == {'gpu_job'}
    assert {t.priority_class for t in spec.types.values()} == {0, 3}
    assert {t.priority_class for t in spec.types.values() if t.deferrable} == {3}
    assert spec.power_table == 'data/Jobs/dgx_h100_h200_power.yaml'


def test_generated_portions_are_365_days_and_map_by_identity():
    out_dir, _, _, _ = _example_run()
    m = read_manifest(out_dir / 'gen-example.manifest.yaml')
    spec = load_spec(EXAMPLE)
    assert m.kind == 'generator' and m.training['length_s'] == YEAR_S and m.heldout_length_s == YEAR_S
    assert m.trace_units == dict(spec.pools) and m.utc_offset_hours is None and m.drops == {}
    assert m.provenance == {'adapter': 'generator', 'adapter_version': 1,
                            'spec_file': 'data/Jobs/generator_example.yaml',
                            'spec_sha256': hashlib.sha256(EXAMPLE.read_bytes()).hexdigest(), 'seed': spec.seed}
    assert m.rules == tuple({'name': name, 'type': t.job_type, 'pool': t.pool, 'priority_class': t.priority_class,
                             'deferrable': t.deferrable, 'max_delay_s': 86_400 if t.deferrable else 0,
                             'share': t.share} for name, t in sorted(spec.types.items())), m.rules
    for path in (out_dir / 'gen-example-train.csv.gz', _heldout_file(out_dir)):
        table = read_portion(path)
        validate_table(table)
        assert table['submit_s'].min() >= 0 and table['submit_s'].max() < YEAR_S
    monday_nine = [[0.0] * 9 + [1.0] + [0.0] * 14] + [[0.0] * 24] * 6                 # Monday 09:00 only
    with tempfile.TemporaryDirectory() as folder:
        types = _types(urgent={'profile': monday_nine}, flexible={'profile': monday_nine})
        table = generate_portion(load_spec(_spec(Path(folder), types=types)), _streams(3)[0])
        days, seconds = table['submit_s'] // DAY_S, table['submit_s'] % DAY_S
        assert set(days % 7) == {0} and seconds.between(9 * 3600, 10 * 3600 - 1).all()  # simulator day 0 is Monday
        assert days.max() == 364                                                       # day 364 is a Monday too
        within = seconds - 9 * 3600
        assert within.min() < 36 and within.max() > 3564 and abs(within.mean() / 1799.5 - 1.0) < 0.02


def test_prepare_generator_prints_achieved_utilization_and_shares_for_the_training_portion_only():
    out_dir, out, _, _ = _example_run()
    spec = load_spec(EXAMPLE)
    train = read_portion(out_dir / 'gen-example-train.csv.gz')
    achieved = _unit_seconds(train) / (spec.pools['gpu'] * YEAR_S)
    target = spec.target_utilization['gpu']
    assert f'training utilization, pool gpu: achieved {achieved:.3f} against target {target:.3f}' in out, out
    for name, t in spec.types.items():
        share = _unit_seconds(train, train['job_id'].str.startswith(f'{name}:')) / _unit_seconds(train)
        assert f'training share of pool gpu unit-hours, {name}: {share:.3f} against {t.share:.3f}' in out, out
    heldout = _heldout_file(out_dir)
    assert [line for line in out.splitlines() if 'held-out' in line] == [
        f'held-out portion: {len(read_portion(heldout))} rows, sha256 '
        f'{hashlib.sha256(heldout.read_bytes()).hexdigest()}, file {heldout.name}']
    assert out.count(heldout.name) == 1
    assert f'training portion: {len(train)} rows, 365 days, sha256 ' in out


def test_prepare_generator_refuses_a_spec_outside_dc_rl():
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        out_dir = tmp / 'out'
        out_dir.mkdir()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            code = main(['generator', '--spec', str(_spec(tmp)), '--out-dir', str(out_dir)])
        assert code == 1 and 'inside dc-rl' in stderr.getvalue() and list(out_dir.iterdir()) == []


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
