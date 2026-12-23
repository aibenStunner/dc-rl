"""Job-level workload plan, Task 13 Step 3: milliseconds per pipeline step, utilization against job_generator.

Not a test: its name does not start with ``test_``, so ``run_all.py`` never collects it. Run it by hand from
``dc-rl/``: ``$PY tests/job_speed_probe.py``. It prints its figures and always returns 0.

Both runs use the same pipeline physics: the shipped pipeline env args (``pipeline_env_args`` over ``thesis.yaml``,
the workload learning beside the configured rule partners), one reset at January 1, then 192 timed steps (two days)
of seeded random workload actions. The job run swaps the workload for a generated portion with one class: 4 GPUs per
job and a fixed runtime R = round(0.8 N / (0.1 x 4)) s, N the facility GPU count, so arrivals average 0.1 per second
(90 per 900 s, Helios's volume) at offered load 0.8. Its portions are six weeks, the shortest a dataset may be,
written to a temporary folder. Nothing under ``data/`` is written.
"""
import contextlib
import copy
import io
import sys
import tempfile
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from tests._job_fixtures import JOB_POWER_TABLE, job_data_dir, matching_gpu_units, pipeline_physics
from harl.envs.sustaindc.pipeline_env import make_pipeline_env
from pipeline.config import load_pipeline_config, pipeline_env_args
from utils.jobs.generator import GeneratorSpec, TypeSpec, generate_portion, type_rates
from utils.jobs.portions import write_dataset
from utils.jobs.schema import MIN_PORTION_WEEKS

STEPS = 192
SEED = 102
JANUARY = {'init_day': 0, 'init_hour': 0}
UNITS = 4
OFFERED_LOAD = 0.8
ARRIVALS_PER_S = 0.1
RATIO_LIMIT = 2.0
_DATASET = 'speed-probe'


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def probe_spec(gpus: float) -> tuple[GeneratorSpec, int]:
    """The one-class generator spec for a facility of ``gpus`` GPUs, and its fixed runtime in seconds."""
    runtime_s = round(OFFERED_LOAD * gpus / (ARRIVALS_PER_S * UNITS))
    flat = tuple(tuple(1.0 for _ in range(24)) for _ in range(7))
    job = TypeSpec(pool='gpu', units={'discrete': [[float(UNITS), 1.0]]},
                   runtime_s={'discrete': [[float(runtime_s), 1.0]]}, priority_class=0, deferrable=True,
                   max_delay_s=None, share=1.0, profile=flat, job_type='gpu_job')
    spec = GeneratorSpec(dataset_id=_DATASET, seed=SEED, power_table=JOB_POWER_TABLE, pools={'gpu': float(gpus)},
                         target_utilization={'gpu': OFFERED_LOAD}, types={'probe': job})
    return spec, runtime_s


def _write_probe_dataset(spec: GeneratorSpec, folder: Path) -> tuple[str, str, int]:
    """Six-week training and held-out portions of ``spec`` in ``folder``: manifest name, training name, rows."""
    days = 7 * MIN_PORTION_WEEKS
    train_stream, heldout_stream = np.random.SeedSequence(spec.seed).spawn(2)
    train = generate_portion(spec, np.random.default_rng(train_stream), days=days)
    heldout = generate_portion(spec, np.random.default_rng(heldout_stream), days=days)
    fields = {'dataset_id': spec.dataset_id, 'kind': 'generator',
              'provenance': {'note': 'job_speed_probe, generated in memory'}, 'rules': [],
              'trace_units': dict(spec.pools), 'utc_offset_hours': None, 'drops': {},
              'training_length_s': days * 86_400, 'heldout_length_s': days * 86_400}
    manifest = write_dataset(train, heldout, fields, folder, out=lambda line: None)
    return f'{spec.dataset_id}.manifest.yaml', manifest.training['file'], len(train)


def ms_per_step(env_args: dict) -> float:
    """Milliseconds per wrapper step over ``STEPS`` steps of seeded random workload actions, after one reset."""
    env = make_pipeline_env(env_args)
    actions = np.random.default_rng(SEED).integers(0, 3, size=STEPS)
    with _quiet():
        env.reset(seed=SEED, options=JANUARY)
    start = time.perf_counter()
    for action in actions:
        with _quiet():
            env.step(np.array([[int(action)]]))
    return 1000.0 * (time.perf_counter() - start) / STEPS


def main() -> int:
    cfg = load_pipeline_config(_ROOT / 'harl/configs/pipeline/thesis.yaml')
    util_args = pipeline_env_args(cfg, learners=['agent_ls'], workload_file=cfg.traces.train, smoke=False)
    gpus = matching_gpu_units(pipeline_physics())
    spec, runtime_s = probe_spec(gpus)
    rate = type_rates(spec)['probe']
    print(f'facility GPUs N = {gpus:g}; runtime R = {runtime_s} s; arrivals {rate:.4f} per s '
          f'({rate * 900:.1f} per 900 s); expected running jobs {rate * runtime_s:.0f}')
    with tempfile.TemporaryDirectory() as tmp:
        manifest, training, rows = _write_probe_dataset(spec, Path(tmp))
        print(f'training portion: {rows} jobs over {MIN_PORTION_WEEKS} weeks')
        job_args = copy.deepcopy(util_args)
        job_args.pop('workload_file')
        job_args.pop('flexible_load', None)
        job_args['workload']['source'] = 'job_generator'
        job_args['jobs'] = {'dataset': manifest, 'portion_file': training, 'pools': {'gpu': gpus},
                            'power_table': JOB_POWER_TABLE}
        util_ms = ms_per_step(util_args)
        with job_data_dir(Path(tmp)):
            job_ms = ms_per_step(job_args)
    ratio = job_ms / util_ms
    print(f'utilization: {util_ms:.2f} ms per step over {STEPS} steps')
    print(f'job_generator: {job_ms:.2f} ms per step over {STEPS} steps')
    print(f'ratio job_generator / utilization: {ratio:.2f}')
    if ratio > RATIO_LIMIT:
        print(f'the ratio is above {RATIO_LIMIT}: stop and report before optimizing')
    return 0


if __name__ == '__main__':
    sys.exit(main())
