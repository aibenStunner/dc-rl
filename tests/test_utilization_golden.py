"""Byte-identity golden for the utilization workload path (job-level workload plan, Task 1).

Three cases run on today's utilization path, every agent's action drawn from ``np.random.default_rng(7)`` over
its action space, one generator per episode:

- ``defaults``: ``SustainDC(EnvConfig({'month': 6}))`` (the defaults have no month), seeds 102 and 103, 672 steps
  each;
- ``pipeline``: the thesis pipeline environment, seed 102, the whole of January (2,976 steps), on the training trace;
- ``peak_cap``: the peak-cap workload rule beside a learning battery, seed 102, init days 14 and 334, 192 steps each.

Each step (the reset is step 0) is stored as the SHA-256 of ``json.dumps(canon(output), sort_keys=True)``, where a
step's output is ``begin_step``'s return, when the battery learns on current timing, and ``step``'s. Each episode also
keeps its last step's full ``canon`` output. The job workload sources must leave this path bit for bit unchanged.

The pipeline's lockstep info carries only part of the reference simulator R (its bill, cost, reward and two counts),
so the pipeline case also digests R's own outputs: its ``reset``, ``begin_step`` and ``step`` returns, recorded by
wrappers on that one instance, per step as ``reference_steps``, with R's last step kept as ``reference_last``. The
wrappers only record; they draw nothing.

Slow: it plays every case in full. Record the fixture with ``JOB_WORKLOAD_WRITE_GOLDEN=1``.
"""
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests._harness import run_module_tests
from sustaindc_env import EnvConfig, SustainDC
from harl.envs.sustaindc.pipeline_env import PIPELINE_AGENTS, make_pipeline_env
from pipeline.config import load_pipeline_config, pipeline_env_args
from pipeline.stages import _config_sha256
from tests.test_workload_peak_cap_env import _PEAK_CAP, _config

CFG = load_pipeline_config(ROOT / 'harl/configs/pipeline/thesis.yaml')
_GOLDEN = ROOT / 'tests/fixtures/utilization_golden.json'
_ACTION_SEED = 7
_SIMULATOR_ORDER = ('agent_ls', 'agent_dc', 'agent_bat')     # the order SustainDC appends its action spaces in


def canon(value):
    """``value`` as plain JSON: floats as ``float.hex()``, numpy arrays and tuples as lists, numpy scalars unwrapped."""
    if isinstance(value, dict):
        out = {str(key): canon(item) for key, item in value.items()}
        if len(out) != len(value):
            raise TypeError('canon would merge two keys that print the same')
        return out
    if isinstance(value, (list, tuple)):
        return [canon(item) for item in value]
    if isinstance(value, np.ndarray):
        return canon(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f'canon cannot represent a {type(value).__name__}')


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _digest(output):
    return _sha(json.dumps(canon(output), sort_keys=True))


def _with_source(config, source):
    """``config`` with ``workload.source`` set, or unchanged when ``source`` is ``None``."""
    if source is None:
        return config
    config = copy.deepcopy(config)
    config.setdefault('workload', {})['source'] = source
    return config


def _sustaindc_episode(config, steps, reset_kwargs):
    # No close(): SustainDC.close() calls self.env.close(), and SustainDC has no ``env`` (upstream).
    env = SustainDC(EnvConfig(config))
    rng = np.random.default_rng(_ACTION_SEED)
    spaces = dict(zip([agent for agent in _SIMULATOR_ORDER if agent in env.agents], env.action_space))
    current = 'agent_bat' in env.agents and env.battery_config['observation_timing'] == 'current'
    digests, last = [_digest(env.reset(**reset_kwargs))], None
    for _ in range(steps):
        actions = {agent: int(rng.integers(spaces[agent].n)) for agent in env.agents}
        begun = env.begin_step({a: actions[a] for a in env.agents if a != 'agent_bat'}) if current else None
        last = {'begin': begun, 'step': env.step(actions)}
        digests.append(_digest(last))
    return {'steps': digests, 'last': canon(last)}


def _keep_reference_outputs(env):
    """Wrap R's ``reset``, ``begin_step`` and ``step`` on this one instance; return the list each call appends
    ``[method name, canon output]`` to. The wrappers only record, so R and its random draws are unchanged."""
    reference, kept = env.reference_env, []
    for name in ('reset', 'begin_step', 'step'):
        def record(*args, _method=getattr(reference, name), _name=name, **kwargs):
            output = _method(*args, **kwargs)
            kept.append([_name, canon(output)])
            return output
        setattr(reference, name, record)
    return kept


def _take(kept, names):
    """The R outputs recorded since the last take, which must be the calls ``names``; ``kept`` is emptied."""
    taken = list(kept)
    kept.clear()
    if [name for name, _ in taken] != list(names):
        raise AssertionError(f'R was called {[name for name, _ in taken]}, expected {list(names)}')
    return taken


def _pipeline_episode(steps, source):
    env_args = pipeline_env_args(CFG, learners=list(PIPELINE_AGENTS), workload_file=CFG.traces.train, smoke=False)
    env = make_pipeline_env(_with_source(env_args, source))
    kept = _keep_reference_outputs(env)
    try:
        rng = np.random.default_rng(_ACTION_SEED)
        digests, last = [_digest(env.reset(seed=102, options={'init_day': 0, 'init_hour': 0}))], None
        reference, reference_last = [_sha(json.dumps(_take(kept, ['reset']), sort_keys=True))], None
        for _ in range(steps):
            actions = {agent: int(rng.integers(space.n)) for agent, space in zip(env.agents, env.action_space)}
            begun = env.begin_step([actions[a] for a in env.agents if a != 'agent_bat'])
            last = {'begin': begun, 'step': env.step([actions[a] for a in env.agents])}
            digests.append(_digest(last))
            reference_last = _take(kept, ['begin_step', 'step'])
            reference.append(_sha(json.dumps(reference_last, sort_keys=True)))
        return {'steps': digests, 'last': canon(last), 'reference_steps': reference, 'reference_last': reference_last}
    finally:
        if hasattr(env, 'close'):
            env.close()


def _trajectory(case, *, source):
    """Every episode of ``case``, as ``{episode: {'steps': [digest, ...], 'last': canon output}}``.

    ``source`` ``None`` leaves ``workload.source`` out of every config; any other value sets it.
    """
    if case == 'defaults':
        # EnvConfig's defaults have no ``month`` and SustainDC needs one; 6 is the shipped env yamls' value.
        return {f'seed-{seed}': _sustaindc_episode(_with_source({'month': 6}, source), 672, {'seed': seed})
                for seed in (102, 103)}
    if case == 'pipeline':
        return {'seed-102-january': _pipeline_episode(2976, source)}
    if case == 'peak_cap':
        config = _with_source(_config(agents=('agent_bat',), workload=_PEAK_CAP), source)
        return {f'init-day-{day}': _sustaindc_episode(config, 192, {'seed': 102,
                                                                     'options': {'init_day': day, 'init_hour': 0}})
                for day in (14, 334)}
    raise ValueError(f'unknown case {case!r}')


def _first_difference(actual, expected):
    """The first place two goldens differ, named by case, episode and step (step 0 is the reset)."""
    for key in sorted(set(actual) | set(expected)):
        if key not in actual or key not in expected:
            return f'{key}: present only in {"this run" if key in actual else "the golden"}'
        mine, theirs = actual[key], expected[key]
        if mine == theirs:
            continue
        if not (isinstance(mine, dict) and isinstance(theirs, dict)):
            return f'{key}: {mine} here, {theirs} in the golden'
        for episode in sorted(set(mine) | set(theirs)):
            if episode not in mine or episode not in theirs:
                return f'{key} {episode}: present only in {"this run" if episode in mine else "the golden"}'
            ours, golden = mine[episode], theirs[episode]
            for field in [*_FIELDS, *sorted((set(ours) | set(golden)) - set(_FIELDS))]:
                if (field in ours) != (field in golden):
                    return f'{key} {episode} {field}: present only in {"this run" if field in ours else "the golden"}'
                if field not in ours or ours[field] == golden[field]:
                    continue
                if field not in _FIELDS:
                    return f'{key} {episode} {field}: a field this test does not write'
                if field.endswith('steps'):
                    for index, (a, b) in enumerate(zip(ours[field], golden[field])):
                        if a != b:
                            return f'{key} {episode} {field}: first differing step {index} (step 0 is the reset)'
                    return f'{key} {episode} {field}: {len(ours[field])} steps here, {len(golden[field])} in the golden'
                return f'{key} {episode}: the {_FIELDS[field]} last step output differs'
    return 'no difference found'


# Each episode's fields, in the order a difference is looked for; for a ``last`` field, whose last step it is.
_FIELDS = {'steps': None, 'last': 'environment\'s', 'reference_steps': None, 'reference_last': 'reference simulator\'s'}


def test_utilization_path_reproduces_the_golden():
    actual = {case: _trajectory(case, source=None) for case in ('defaults', 'pipeline', 'peak_cap')}
    actual['thesis_config_sha256'] = _config_sha256(CFG)
    actual['pipeline_env_args_sha256'] = _sha(json.dumps(
        pipeline_env_args(CFG, learners=list(PIPELINE_AGENTS), workload_file=CFG.traces.train, smoke=False),
        sort_keys=True))
    if os.environ.get('JOB_WORKLOAD_WRITE_GOLDEN') == '1':
        _GOLDEN.write_text(json.dumps(actual, indent=1, sort_keys=True) + '\n')
        return
    expected = json.loads(_GOLDEN.read_text())
    assert actual == expected, _first_difference(actual, expected)


def test_explicit_utilization_source_reproduces_the_golden():
    # workload.source 'utilization' named in every raw config (the pipeline's env-args workload block) changes nothing.
    expected = json.loads(_GOLDEN.read_text())
    cases = ('defaults', 'pipeline', 'peak_cap')
    actual = {case: _trajectory(case, source='utilization') for case in cases}
    golden = {case: expected[case] for case in cases}
    assert actual == golden, _first_difference(actual, golden)


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
