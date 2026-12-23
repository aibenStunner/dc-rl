"""Job-level workload plan, Task 12: the pipeline names, protects and discloses job portions.

A job-source run reuses ``traces.train`` and ``traces.heldout`` as portion names under ``data/Workload/``.
``pipeline_env_args`` puts the portion in ``jobs.portion_file`` and leaves the utilization arguments exactly as they
were; the source digests list the manifest, the power table and a generator's spec, and stop on any name that is the
held-out portion; the gates read the portion a job source trains on; the report carries the job disclosures.

Every tree here is temporary, with a stand-in dataset ``dataset()`` writes, so the held-out names below are made-up
test portions and never the thesis trace. Its name holds ``pipeline``, so it runs in the pipeline group.

Run: ``$PY tests/test_job_pipeline.py`` from ``dc-rl/``.
"""
import contextlib
import copy
import dataclasses
import hashlib
import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import yaml

from tests._harness import run_module_tests
from tests._job_fixtures import JOB_POWER_TABLE, dataset, periodic_rows, pipeline_physics
from pipeline import config as config_module
from pipeline import final, gates, report
from pipeline.config import Traces, load_pipeline_config, pipeline_env_args, source_digests
from pipeline.records import sha256_file
from pipeline.stages import PipelineStop, _config_sha256
from utils.jobs.schema import read_manifest, write_manifest

CFG = load_pipeline_config(_ROOT / 'harl/configs/pipeline/thesis.yaml')
_GOLDEN = _ROOT / 'tests/fixtures/utilization_golden.json'
_JOB_YAML = 'custom/job.yaml'
_UTIL_YAML = 'custom/util.yaml'
_SPEC_FILE = 'data/Jobs/stand-in-generator.yaml'
_PARTNERS = {'agent_ls': 'rule', 'agent_dc': 'rule', 'agent_bat': 'rule'}
LOOPING = ('Job portions loop onto the simulator\'s calendar. The test jobs are unseen, but the four test months '
           'replay most of one held-out portion at different phases, under different weather, carbon and tariffs, '
           'so they are not four independent job samples.')


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _golden():
    return json.loads(_GOLDEN.read_text(encoding='utf-8'))


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), f'{fragment!r} not in {str(exc)!r}'
        return str(exc)
    raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


@contextlib.contextmanager
def _root(root):
    """``pipeline.config.ROOT`` pointed at a temporary tree, so ``pipeline_env_args`` reads its yaml."""
    saved, config_module.ROOT = config_module.ROOT, Path(root)
    try:
        yield
    finally:
        config_module.ROOT = saved


@contextlib.contextmanager
def _unreadable(path):
    """``path`` with no permissions, so any attempt to open it fails, then restored."""
    os.chmod(path, 0)
    try:
        yield
    finally:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def _write(root, rel, text):
    target = Path(root) / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding='utf-8')


def _rewrite_manifest(root, name, **provenance):
    """The manifest ``name`` in the tree, written again with ``provenance`` merged into its own."""
    path = Path(root) / 'data/Workload' / name
    manifest = read_manifest(path)
    write_manifest(dataclasses.replace(manifest, provenance={**manifest.provenance, **provenance}), path)


def _job_tree(root, *, source='job_trace', jobs=None):
    """A temporary dc-rl tree for a job run, and its config.

    ``data/Workload`` holds a stand-in dataset (manifest, training and held-out portions); ``custom/job.yaml`` is the
    pipeline physics with ``workload.source`` and a ``jobs`` block naming that dataset, with ``jobs`` merged in. A
    generator dataset's manifest records ``_SPEC_FILE`` as its spec, as ``prepare.py`` does. ``custom/util.yaml`` is
    the same physics on the utilization path. Returns the config and the dataset's three file names.
    """
    root = Path(root)
    kind = 'generator' if source == 'job_generator' else 'trace'
    workload_dir = root / 'data/Workload'
    workload_dir.mkdir(parents=True)
    manifest, train, heldout = dataset(workload_dir, periodic_rows(6, every_s=21_600), kind=kind)
    if kind == 'generator':
        _rewrite_manifest(root, manifest, spec_file=_SPEC_FILE)
        _write(root, _SPEC_FILE, 'stand-in generator spec\n')
    _write(root, JOB_POWER_TABLE, 'stand-in power table\n')
    physics = pipeline_physics()
    env = {**physics, 'workload': {**physics['workload'], 'source': source},
           'jobs': {'dataset': manifest, 'portion_file': train, 'pools': {'gpu': 1000.0},
                    'power_table': JOB_POWER_TABLE, **(jobs or {})}}
    _write(root, _JOB_YAML, yaml.safe_dump(env, sort_keys=False))
    _write(root, _UTIL_YAML, yaml.safe_dump(physics, sort_keys=False))
    cfg = dataclasses.replace(CFG, env_config=_JOB_YAML, traces=Traces(train=train, heldout=heldout))
    return cfg, SimpleNamespace(manifest=manifest, train=train, heldout=heldout)


def _report_ctx(cfg, root):
    """What ``disclosures_for`` reads of a context: no ``run.json``, so the plant resolves from the yaml."""
    return SimpleNamespace(cfg=cfg, run_root=Path(root) / 'no-run', smoke=False, algo='happo')


# --- The utilization path is unchanged ---------------------------------------------------------------------

def test_utilization_env_args_are_unchanged():
    args = pipeline_env_args(CFG, learners=['agent_ls', 'agent_dc', 'agent_bat'], workload_file=CFG.traces.train,
                             smoke=False)
    assert _sha(json.dumps(args, sort_keys=True)) == _golden()['pipeline_env_args_sha256']
    assert args['workload_file'] == CFG.traces.train and 'jobs' not in args and 'source' not in args['workload']


def test_the_thesis_config_hash_is_unchanged():
    assert _config_sha256(CFG) == _golden()['thesis_config_sha256']


# --- pipeline_env_args --------------------------------------------------------------------------------------

def test_a_job_source_gets_the_portion_and_no_workload_file():
    with tempfile.TemporaryDirectory() as tmp:
        cfg, names = _job_tree(tmp)
        with _root(tmp):
            args = pipeline_env_args(cfg, learners=['agent_ls'], workload_file=names.train, smoke=False)
        assert args['jobs']['portion_file'] == names.train and 'workload_file' not in args
        assert args['jobs']['dataset'] == names.manifest and args['workload']['source'] == 'job_trace'
        assert args['workload']['peak_floor_kw'] == CFG.rules.workload_floor_kw
        assert args['pipeline_lockstep']['learners'] == ['agent_ls']

        # The same yaml on the utilization path gets the trace in workload_file, as today, and no source key.
        with _root(tmp):
            util = pipeline_env_args(dataclasses.replace(cfg, env_config=_UTIL_YAML), learners=['agent_ls'],
                                     workload_file=names.train, smoke=False)
        assert util['workload_file'] == names.train and 'jobs' not in util and 'source' not in util['workload']

        # A job source with no jobs block is refused, naming the block.
        _write(tmp, 'custom/no-jobs.yaml', yaml.safe_dump(
            {**pipeline_physics(), 'workload': {**pipeline_physics()['workload'], 'source': 'job_generator'}}))
        with _root(tmp):
            _expect(ValueError, 'jobs block', pipeline_env_args, dataclasses.replace(cfg, env_config='custom/no-jobs.yaml'),
                    learners=['agent_ls'], workload_file=names.train, smoke=False)


def test_the_final_stage_args_carry_the_heldout_portion_in_jobs():
    with tempfile.TemporaryDirectory() as tmp:
        cfg, names = _job_tree(tmp)
        ctx = SimpleNamespace(cfg=cfg, smoke=False)
        arms = (SimpleNamespace(kind='shared', learners=(), partners=dict(_PARTNERS)),
                SimpleNamespace(kind='prior', learners=('agent_ls',), partners=None))
        for arm in arms:
            for trace in (names.heldout, names.train):
                with _root(tmp):
                    args = final._env_args(ctx, arm, trace)
                assert args['jobs']['portion_file'] == trace and 'workload_file' not in args, (arm.kind, trace)
                assert args['jobs']['dataset'] == names.manifest


# --- The gates read the portion a job source trains on ----------------------------------------------------

def test_the_gates_read_the_portion_a_job_source_trains_on():
    with tempfile.TemporaryDirectory() as tmp:
        cfg, names = _job_tree(tmp)
        with _root(tmp):
            job_args = pipeline_env_args(cfg, learners=['agent_ls'], workload_file=names.train, smoke=False)
        util_args = pipeline_env_args(CFG, learners=['agent_ls'], workload_file=CFG.traces.train, smoke=False)
        assert config_module.trained_portion(job_args) == names.train
        assert config_module.trained_portion(util_args) == CFG.traces.train

        def configs(env_args):
            return {1: {'config': {'algo_args': {'seed': {'seed': 1}, 'train': {}}, 'env_args': env_args},
                        'path': 'seed-1.json', 'sha256': 'f' * 64}}

        check = gates._seed_configs_check(cfg, job_args, configs(job_args), None)
        assert check.passed, check.detail
        record = gates._base_record('gate', cfg, 'prior-workload', ['agent_ls'], job_args, {}, {},
                                    configs(job_args), 10, [check])
        assert record['workload_file'] == names.train

        # A seed config whose job source reads the held-out portion fails the gate, as a wrong trace does today.
        wrong = copy.deepcopy(job_args)
        wrong['jobs']['portion_file'] = names.heldout
        failed = gates._seed_configs_check(cfg, job_args, configs(wrong), None)
        assert not failed.passed and 'not the training trace' in failed.detail, failed.detail


# --- The source digests --------------------------------------------------------------------------------------

def test_named_data_files_list_the_manifest_power_table_and_generator_spec():
    for source in ('job_trace', 'job_generator'):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, names = _job_tree(tmp, source=source)
            named = config_module._named_data_files(Path(tmp), cfg)
            util = config_module._named_data_files(Path(tmp), dataclasses.replace(cfg, env_config=_UTIL_YAML))
            jobs = [f'data/Workload/{names.manifest}', JOB_POWER_TABLE]
            if source == 'job_generator':
                jobs.append(_SPEC_FILE)
            assert named == util[:1] + jobs + util[1:], (source, named)
            assert util[0] == f'data/Workload/{names.train}'
            found = source_digests(Path(tmp), cfg)
            for name in jobs:
                assert found[name] == sha256_file(Path(tmp) / name), (source, name)

            # A manifest the source names but that is not written yet is skipped here; preflight reports it.
            os.replace(Path(tmp) / 'data/Workload' / names.manifest, Path(tmp) / 'moved-manifest.yaml')
            assert config_module._named_data_files(Path(tmp), cfg) == util[:1] + jobs[:2] + util[1:]


def test_a_manifest_naming_the_heldout_portion_stops_the_digests():
    for provenance in ({'note': '{heldout}'}, {'note': 'data/Workload/{heldout}'}, {'{heldout}': 'a key'}):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, names = _job_tree(tmp)
            _rewrite_manifest(tmp, names.manifest,
                              **{key.format(heldout=names.heldout): value.format(heldout=names.heldout)
                                 for key, value in provenance.items()})
            for fn in (config_module._named_data_files, source_digests):
                message = _expect(PipelineStop, 'manifest', fn, Path(tmp), cfg)
                assert 'held-out' in message and names.heldout not in message, message

    # A manifest that cannot be read stops too, rather than hashing a dataset whose names were never checked, and
    # the parser's own message, which quotes the broken line, never carries the held-out name into the stop.
    with tempfile.TemporaryDirectory() as tmp:
        cfg, names = _job_tree(tmp)
        _write(tmp, f'data/Workload/{names.manifest}', f'note: [{names.heldout}\n')
        message = _expect(PipelineStop, 'manifest', config_module._named_data_files, Path(tmp), cfg)
        assert 'cannot be read' in message and names.heldout not in message, message


def test_an_env_yaml_naming_the_heldout_portion_in_jobs_stops():
    for key in ('portion_file', 'dataset'):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, names = _job_tree(tmp)
            env = yaml.safe_load((Path(tmp) / _JOB_YAML).read_text(encoding='utf-8'))
            env['jobs'][key] = names.heldout
            _write(tmp, _JOB_YAML, yaml.safe_dump(env))
            # Unreadable, so a check that opened the named file before refusing it would stop another way: as a
            # manifest that cannot be read, which also mentions jobs.dataset and the held-out portion.
            with _unreadable(Path(tmp) / 'data/Workload' / names.heldout):
                for fn in (config_module._named_data_files, source_digests):
                    message = _expect(PipelineStop, f'names the held-out portion in jobs.{key}', fn, Path(tmp), cfg)
                    assert 'cannot be read' not in message and names.heldout not in message, message

    # A job source must name its dataset, and must have a jobs block at all.
    for jobs, fragment in (({'dataset': None}, 'jobs.dataset'), ({'dataset': ''}, 'jobs.dataset')):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _ = _job_tree(tmp, jobs=jobs)
            _expect(PipelineStop, fragment, config_module._named_data_files, Path(tmp), cfg)
    with tempfile.TemporaryDirectory() as tmp:
        cfg, _ = _job_tree(tmp)
        env = yaml.safe_load((Path(tmp) / _JOB_YAML).read_text(encoding='utf-8'))
        del env['jobs']
        _write(tmp, _JOB_YAML, yaml.safe_dump(env))
        _expect(PipelineStop, 'jobs', config_module._named_data_files, Path(tmp), cfg)


def test_the_traces_must_name_the_dataset_portions_before_anything_is_hashed():
    with tempfile.TemporaryDirectory() as tmp:
        cfg, names = _job_tree(tmp)
        cases = (
            # The dataset's held-out portion as the training trace, with some other file as the held-out one.
            (Traces(train=names.heldout, heldout='util-heldout.csv'), 'traces.train is not the training portion'),
            # A held-out name no portion of this dataset can have, so the final stage could not load it.
            (Traces(train=names.train, heldout='util-heldout.csv'), 'traces.heldout is not named like'),
            (Traces(train=names.train, heldout='otherds-h-0123456789ab.csv.gz'), 'traces.heldout is not named like'),
        )
        with _unreadable(Path(tmp) / 'data/Workload' / names.heldout):
            for traces, fragment in cases:
                for fn in (config_module._named_data_files, source_digests):
                    message = _expect(PipelineStop, fragment, fn, Path(tmp), dataclasses.replace(cfg, traces=traces))
                    assert traces.train not in message and traces.heldout not in message, message
            assert config_module._named_data_files(Path(tmp), cfg)            # the dataset's own pair passes


def test_the_heldout_portion_is_never_in_the_source_digests():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg, names = _job_tree(tmp, source='job_generator')
        locked = root / 'data/Workload' / names.heldout
        original = config_module.SOURCE_GLOBS
        config_module.SOURCE_GLOBS = original + ('data/Workload/*', 'data/Jobs/*', 'custom/*')
        try:
            with _unreadable(locked):
                widened = source_digests(root, cfg)
        finally:
            config_module.SOURCE_GLOBS = original
        assert not any(names.heldout in name for name in widened), sorted(widened)
        assert {f'data/Workload/{names.manifest}', f'data/Workload/{names.train}', JOB_POWER_TABLE,
                _SPEC_FILE, _JOB_YAML} <= set(widened), sorted(widened)


# --- The final stage ------------------------------------------------------------------------------------------

def test_the_final_stage_rehashes_the_heldout_portion():
    with tempfile.TemporaryDirectory() as tmp:
        cfg, names = _job_tree(tmp)
        workload_dir = Path(tmp) / 'data/Workload'
        run_root = Path(tmp) / 'run'
        run_root.mkdir()
        digest = sha256_file(workload_dir / names.heldout)
        ctx = SimpleNamespace(cfg=cfg, run_root=run_root, smoke=False)

        def run_json(sha):
            (run_root / 'run.json').write_text(json.dumps(
                {'trace_sha256': {'heldout': {'file': names.heldout, 'sha256': sha}}}), encoding='utf-8')

        saved, final.WORKLOAD_DIR = final.WORKLOAD_DIR, workload_dir
        try:
            run_json(digest)
            assert final._verify_heldout(ctx) == digest
            run_json('0' * 64)
            _expect(PipelineStop, 'not the trace the run was frozen with', final._verify_heldout, ctx)
        finally:
            final.WORKLOAD_DIR = saved


# --- The report ---------------------------------------------------------------------------------------------------

def test_a_job_run_report_carries_the_looping_disclosure_and_a_utilization_report_does_not():
    assert report.JOB_LOOPING_DISCLOSURE == LOOPING
    generator_text = report.JOB_GENERATOR_DISCLOSURE
    assert '365-day' in generator_text and '—' not in generator_text and '–' not in generator_text

    with tempfile.TemporaryDirectory() as tmp:
        util_ctx = _report_ctx(CFG, tmp)
        util = report.disclosures_for(util_ctx)
        assert util == list(report.DISCLOSURES) + [report._plant_disclosure(util_ctx)]   # on-policy, as today
        assert LOOPING not in util and generator_text not in util
        assert report._workload_source(util_ctx) == 'utilization'

    for source, mine, other in (('job_trace', LOOPING, generator_text),
                                ('job_generator', generator_text, LOOPING)):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _ = _job_tree(tmp, source=source)
            ctx = _report_ctx(cfg, tmp)
            with _root(tmp):
                items = report.disclosures_for(ctx)
                assert report._workload_source(ctx) == source
                plant = report._plant_disclosure(ctx)
            assert items == list(report.DISCLOSURES) + [plant, mine], source
            assert other not in items, source


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
