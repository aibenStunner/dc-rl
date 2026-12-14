"""One-month driver for the cooling-plant tests. A helper, not a test module.

It builds the pipeline's simulator (``harl/configs/envs_cfgs/sustaindc_pipeline.yaml`` without its
``pipeline_lockstep`` block, as ``pipeline.gates._plain_args`` does), runs one calendar month at
scenario seed 102 with the all-noop arm (load shifting 1, cooling 1, battery 2, the actions of
``harl.envs.sustaindc.partner_rules.NOOP_ACTIONS``), and returns a digest of every value in every
interval's merged info. It imports nothing from the water-cooled plant, so the digests in
``tests/fixtures/water_cooled_plant/default_month_digests.json`` were recorded from the code as it
was before that plant existed. The workload is the training trace the yaml names. Nothing here
reads any other trace.

Digest rule: for each info key, the SHA-256 of the key's canonical text for every interval, joined
by newlines. Floats are written with ``repr``, which round-trips exactly, so two digests are equal
only when every value of the month is bit-for-bit equal.
"""
import contextlib
import copy
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sustaindc_env import EnvConfig, SustainDC  # noqa: E402

PIPELINE_YAML = _REPO_ROOT / 'harl' / 'configs' / 'envs_cfgs' / 'sustaindc_pipeline.yaml'
SCENARIO_SEED = 102
NOOP = {'agent_ls': 1, 'agent_dc': 1, 'agent_bat': 2}
TEAM = 'agent_ls'
JANUARY_START_DAY = 0
JANUARY_STEPS = 31 * 96


def pipeline_env_args(cooling_plant_extra=None):
    """The pipeline simulator's arguments, one plain SustainDC, with cooling_plant keys added.

    ``cooling_plant_extra`` is merged into the yaml's ``cooling_plant`` mapping, so ``None`` leaves
    it exactly as the yaml has it.
    """
    args = yaml.safe_load(PIPELINE_YAML.read_text())
    args.pop('pipeline_lockstep', None)
    args['episode_start_policy'] = 'calendar_month'
    if cooling_plant_extra:
        args['cooling_plant'] = dict(args['cooling_plant'], **cooling_plant_extra)
    return copy.deepcopy(args)


def canonical(value):
    """A deterministic text for one info value."""
    if isinstance(value, dict):
        return '{' + ','.join(f'{k!r}:{canonical(value[k])}' for k in sorted(value, key=repr)) + '}'
    if isinstance(value, (list, tuple)):
        return '[' + ','.join(canonical(v) for v in value) + ']'
    if isinstance(value, np.ndarray):
        return canonical(value.tolist())
    if isinstance(value, np.generic):
        return canonical(value.item())
    if isinstance(value, bool):
        return 'True' if value else 'False'
    if isinstance(value, float):
        return repr(value)
    return repr(value)


def run_month(env_args, init_day=JANUARY_START_DAY, steps=JANUARY_STEPS, keep=()):
    """Run ``steps`` intervals of the all-noop arm; return digests, counts and the kept columns.

    Returns ``{'steps': n, 'digests': {key: sha256}, 'columns': {key: [values]}}`` where
    ``columns`` holds the raw per-interval values of the keys named in ``keep`` and
    ``digests`` covers every key of the merged info.
    """
    rows = {}
    kept = {key: [] for key in keep}
    n = 0
    with contextlib.redirect_stdout(io.StringIO()):
        env = SustainDC(EnvConfig(env_args))
        env.reset(seed=SCENARIO_SEED, options={'init_day': int(init_day), 'init_hour': 0})
        for _ in range(steps):
            env.begin_step({'agent_ls': NOOP['agent_ls'], 'agent_dc': NOOP['agent_dc']})
            _, _, terminated, truncated, info = env.step(dict(NOOP))
            merged = info[TEAM]
            for key, value in merged.items():
                rows.setdefault(key, []).append(canonical(value))
            for key in keep:
                kept[key].append(merged[key])
            n += 1
            if terminated[TEAM] or truncated[TEAM]:
                break
    digests = {key: hashlib.sha256('\n'.join(values).encode()).hexdigest()
               for key, values in sorted(rows.items())}
    return {'steps': n, 'digests': digests, 'columns': kept}
