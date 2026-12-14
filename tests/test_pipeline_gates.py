"""Gates before each training stage, ``pipeline.gates``.

A prior gate and a transfer gate each run month checks, write one record and
return it. A stage trains only on a record that says ``passed: true``. These
tests pin:

- the month checks on January, 96 intervals each: reference zero, the
  reconciliation of the wrapper against a plain simulator, and the workload rule
  partner against the simulator's own rule;
- that a gate fails closed, names every check, pins each seed config's SHA-256
  and runs only validation and selection months on the training trace;
- the transfer gate's twin check, its refusal of an actor file its producer did
  not name, and that the frozen set's eligibility is recorded, never gated;
- that a battery actor exported from a 43-wide pair stage loads at its native 32.

Two tests run a whole gate through the real spawn pool: the battery prior gate
in ``test_gate_record_pins_each_seed_config`` and the workload-battery transfer
gate in ``test_transfer_gate_ineligible_incoming_recorded_not_gating``. Each
builds simulators in worker processes, and the month-length check and the
transfer gate's frozen months run whole months, so together they take several
minutes on the Mac. The other gate tests replace the pool with canned month
results, which the gate cannot tell apart from real ones.
"""
import contextlib
import dataclasses
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline.gates as gates  # noqa: E402  (first, so a missing module fails here)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from gymnasium import spaces  # noqa: E402

from tests._harness import run_module_tests  # noqa: E402
from harl.algorithms.actors import ALGO_REGISTRY  # noqa: E402
from harl.envs.sustaindc.fixed_month_validation import month_steps  # noqa: E402
from harl.envs.sustaindc.partner_rules import NOOP_ACTIONS  # noqa: E402
from harl.envs.sustaindc.pipeline_env import make_pipeline_env, validate_pipeline_block  # noqa: E402
from harl.utils.pretrained_actors import ObservationSlice, build_initial_actor  # noqa: E402
from harl.utils.validation_scalars import SOURCE_GATE_KEYS  # noqa: E402
from pipeline.config import ROOT, THESIS_YAML, load_pipeline_config, pipeline_env_args, seed_config, \
    stage_learners  # noqa: E402
from pipeline.lineage import ActorRef  # noqa: E402
from pipeline.records import read_record, sha256_file  # noqa: E402

_CFG = load_pipeline_config(ROOT / THESIS_YAML)
_JANUARY = 0
_NOVEMBER = 304
_STEPS = 96
_SEED = 102
_NATIVE = {'agent_ls': 43, 'agent_dc': 29, 'agent_bat': 32}
_CRITIC_BASE = 43 + 29 + 32 + 2
_PRIOR_OF = {'agent_ls': 'workload', 'agent_dc': 'cooling', 'agent_bat': 'battery'}
_VALIDATION = dict(zip(('winter', 'spring', 'summer', 'autumn'), _CFG.months.validation))
_ALLOWED_DAYS = set(_CFG.months.validation) | set(_CFG.months.selection)
_PRIOR_CHECKS = {'reference_zero', 'reconciliation', 'month_length', 'seeded_months', 'shapes', 'seed_configs'}
_TRANSFER_CHECKS = ['actor_files', 'native_widths', 'reconciliation', 'twin_logits', 'reference_zero', 'shapes',
                    'seed_configs']
_E2E_WORKERS = 4


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _args(learners):
    """The pipeline environment for one learner set, partners as the config sets them."""
    return pipeline_env_args(_CFG, learners=list(learners), workload_file=_CFG.traces.train, smoke=False)


def _algo_args():
    with open(ROOT / 'harl/configs/algos_cfgs/happo.yaml', encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def _box(width):
    return spaces.Box(-np.inf, np.inf, (width,), np.float32)


def _save_actor(path, width, seed):
    """A fresh happo actor of native ``width`` saved as the runners save one; its SHA-256."""
    torch.manual_seed(seed)
    args = _algo_args()
    agent = ALGO_REGISTRY['happo']({**args['model'], **args['algo']}, _box(width), spaces.Discrete(3),
                                   torch.device('cpu'))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agent.actor.state_dict(), path)
    return sha256_file(path)


def _incoming(root, stage):
    """Each learner's prior headline, saved under ``root``, as the lineage would hand it on."""
    refs = {}
    for number, agent in enumerate(stage_learners(_CFG, stage)):
        origin = f'prior-{_PRIOR_OF[agent]}'
        relative = f'{origin}/seed-1/actor_agent0.pt'
        digest = _save_actor(root / relative, _NATIVE[agent], seed=11 + number)
        refs[agent] = ActorRef(agent=agent, path=relative, sha256=digest, obs_dim=_NATIVE[agent],
                               origin_stage=origin, seed=1, event=1)
    return refs


def _seed_configs(directory, stage, *, smoke, incoming=None):
    """The three seed configs of ``stage``, written as the orchestrator writes them."""
    learners = stage_learners(_CFG, stage)
    init_actors = None if incoming is None else [incoming[agent].init_entry() for agent in learners]
    paths = {}
    for seed in _CFG.seeds:
        config = seed_config(_CFG, algo='happo', stage=stage, seed=seed, learners=learners,
                             log_dir=directory / 'logs' / f'seed-{seed}', init_actors=init_actors, smoke=smoke)
        path = directory / f'{stage}-seed{seed}.json'
        path.write_text(json.dumps(config, indent=2), encoding='utf-8')
        paths[seed] = path
    return paths


@contextlib.contextmanager
def _patched(name, value):
    original = getattr(gates, name)
    setattr(gates, name, value)
    try:
        yield
    finally:
        setattr(gates, name, original)


def _failing(record):
    return [(check['name'], check['detail']) for check in record['checks'] if not check['passed']]


def _check(record, name):
    (found,) = [check for check in record['checks'] if check['name'] == name]
    return found


# --- Canned month results ------------------------------------------------------

def _capped(kwargs):
    steps = month_steps(kwargs['init_day'])
    return steps if kwargs.get('max_steps') is None else min(steps, kwargs['max_steps'])


def _canned(job):
    """A passing result for one gate job, in the shape the real worker returns."""
    kwargs, name = job.kwargs, job.fn.__name__
    if name == 'reference_zero_month':
        return {'steps': _capped(kwargs), 'nonzero_steps': 0, 'max_abs_reward': 0.0}
    if name == 'reconcile_month':
        steps = _capped(kwargs)
        rule_battery = validate_pipeline_block(kwargs['env_args']).partners.get('agent_bat') == 'rule'
        return {'steps': steps, 'plain_steps': steps, 'wrapper_bill_c': 1.0e6, 'plain_bill_c': 1.0e6, 'gap_c': 0.0,
                'battery_input_mismatches': 0, 'battery_inputs_compared': steps if rule_battery else 0,
                'off_reference_steps': steps, 'policy_seed': kwargs['policy_seed']}
    if name == 'workload_rule_fidelity_month':
        steps = _capped(kwargs)
        return {'steps': steps, 'rule_steps': steps, 'wrapper_bill_c': 1.0e6, 'rule_bill_c': 1.0e6, 'gap_c': 0.0,
                'mismatched_steps': 0, 'workload_actions': {'0': 0, '1': steps, '2': 0},
                'policy_seed': kwargs['policy_seed']}
    if name == 'cooling_trajectory_month':
        return {'steps': _capped(kwargs), 'target_c': 15.0, 'mismatched_steps': 0, 'first_mismatch_step': None}
    if name == '_month_length_draw':
        index = kwargs['index']
        day = gates._probe_draws(kwargs['seed'], index + 1)[index]
        return {'index': index, 'init_day': day, 'steps': month_steps(day), 'expected_steps': month_steps(day)}
    if name == 'seeded_months_check':
        first, second = [0, 31, 90, 120, 181], [212, 273, 304, 0, 31]
        return {'seeded_months': True, 'seed': 1, 'thread_seeds': [1, 1001], 'same_seed': [first, list(first)],
                'threads': [first, second]}
    if name == '_env_spaces':
        learners = list(validate_pipeline_block(kwargs['env_args']).learners)
        count, width = len(learners), max(_NATIVE[agent] for agent in learners)
        return {'learners': learners, 'observation': [width] * count,
                'share_observation': [_CRITIC_BASE + count] * count, 'action': [3] * count,
                'native': dict(_NATIVE), 'reset_observation': [width] * count,
                'reset_share_observation': [count, _CRITIC_BASE + count]}
    if name == '_frozen_month':
        steps, learners = month_steps(kwargs['init_day']), kwargs['learners']
        width = max(_NATIVE[agent] for agent in learners)
        summary = {'episode/tariff/cost/total_c': 9.0e6, 'episode/tariff/cost/demand_increment_c': 7.5e6,
                   'grid_peak_kw': 6000.0, 'episode/terminal/soc_restore_grid_kwh': 0.0,
                   'episode/terminal/soc_restore_cost_c': 0.0, 'episode/service/queue_overflow_forced_steps': 0.0,
                   'episode/service/overdue_steps': 0.0, 'episode/thermal/clamp_steps': 0.0,
                   'episode/thermal/capacity_exceeded_steps': 0.0, **{key: 0.0 for key in SOURCE_GATE_KEYS}}
        return {'month': {'name': kwargs['name'], 'init_day': kwargs['init_day'], 'steps': steps, 'summary': summary},
                'plain_bill_c': 9.0e6, 'plain_steps': steps,
                'twins': [{'agent': agent, 'calls': steps, 'observations': steps, 'native_width': _NATIVE[agent],
                           'padded_width': width, 'sliced': _NATIVE[agent] < width, 'logits_equal': True}
                          for agent in learners]}
    raise AssertionError(f'no canned result for {name}')


def _canned_pool(*, seen=None, override=None):
    """A stand-in for the spawn pool: every job answered in this process from ``_canned``."""
    def run(jobs, workers):
        assert type(workers) is int and workers >= 1
        results = {}
        for job in jobs:
            if seen is not None:
                seen.append(job)
            result = override(job) if override is not None else None
            results[job.key] = _canned(job) if result is None else result
        return results
    return run


# --- Month checks ----------------------------------------------------------------

def test_reference_zero_passes_at_reference_and_catches_a_nonzero_step():
    # The cooling and battery pair beside the workload rule partner; the battery
    # learns, so the check also drives begin_step.
    args = _args(['agent_dc', 'agent_bat'])
    at_reference = gates.reference_zero_month(args, _JANUARY, max_steps=_STEPS)
    assert at_reference['steps'] == _STEPS, at_reference
    assert at_reference['nonzero_steps'] == 0 and at_reference['max_abs_reward'] == 0.0, at_reference

    # A learner policy off its reference: lower the setpoint and charge the battery.
    with _patched('REFERENCE_ACTIONS', {**NOOP_ACTIONS, 'agent_dc': 0, 'agent_bat': 0}):
        moved = gates.reference_zero_month(args, _JANUARY, max_steps=_STEPS)
    assert moved['steps'] == _STEPS, moved
    assert moved['nonzero_steps'] > 0 and moved['max_abs_reward'] > 0.0, moved


def test_reconciliation_gap_within_one_dollar():
    # Workload and cooling learn at random; the battery is the rule partner.
    args = _args(['agent_ls', 'agent_dc'])
    assert validate_pipeline_block(args).partners == {'agent_bat': 'rule'}
    result = gates.reconcile_month(args, _JANUARY, policy_seed=7, max_steps=_STEPS)
    assert result['steps'] == result['plain_steps'] == _STEPS, result
    assert result['gap_c'] <= 100.0, result
    assert result['battery_input_mismatches'] == 0, result
    # Non-vacuity: the rule's inputs were compared at every step, the learners
    # left their reference actions and the month billed something.
    assert result['battery_inputs_compared'] == _STEPS, result
    assert result['off_reference_steps'] > 0 and result['wrapper_bill_c'] > 0.0, result


def test_workload_rule_fidelity_exact():
    # Cooling and battery learn at random beside the workload rule partner.
    args = _args(['agent_dc', 'agent_bat'])
    assert validate_pipeline_block(args).partners == {'agent_ls': 'rule'}
    result = gates.workload_rule_fidelity_month(args, _JANUARY, policy_seed=7, max_steps=_STEPS)
    assert result['steps'] == result['rule_steps'] == _STEPS, result
    assert result['gap_c'] <= 0.5, result
    assert result['mismatched_steps'] == 0, result
    assert result['wrapper_bill_c'] > 0.0, result
    assert sum(result['workload_actions'].values()) == _STEPS, result
    # On January 1 the facility stays under the 5000 kW floor, so the rule runs
    # the workload as scheduled. November 1 crosses the floor within the day, so
    # there the rule defers and drains, and must still bill as the simulator's.
    acting = gates.workload_rule_fidelity_month(args, _NOVEMBER, policy_seed=7, max_steps=_STEPS)
    assert acting['steps'] == acting['rule_steps'] == _STEPS, acting
    assert acting['gap_c'] <= 0.5 and acting['mismatched_steps'] == 0, acting
    assert acting['workload_actions']['0'] > 0 and acting['workload_actions']['2'] > 0, acting


# --- Gate records --------------------------------------------------------------

def test_gate_fails_closed():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        configs = _seed_configs(tmp, 'prior-battery', smoke=False)
        # The control: with every canned month passing, the gate passes.
        with _patched('_run_jobs', _canned_pool()):
            control = gates.run_prior_gate(_CFG, prior='battery', seed_configs=configs, workers=2,
                                           out=tmp / 'control.json', smoke=False)
        assert control['passed'] is True, _failing(control)
        names = [check['name'] for check in control['checks']]
        # The battery learns beside the workload and cooling rule partners, so
        # both partner checks run.
        assert set(names) == _PRIOR_CHECKS | {'workload_rule_fidelity', 'cooling_trajectory'}, names
        assert len(names) == len(set(names)), names
        assert all(set(check) == {field.name for field in dataclasses.fields(gates.Check)}
                   for check in control['checks'])

        # One stub month check fails: reference zero sees nonzero rewards in July.
        def nonzero_july(job):
            if job.fn is gates.reference_zero_month and job.kwargs['init_day'] == _VALIDATION['summer']:
                return {'steps': month_steps(_VALIDATION['summer']), 'nonzero_steps': 3, 'max_abs_reward': 0.25}
            return None

        with _patched('_run_jobs', _canned_pool(override=nonzero_july)):
            record = gates.run_prior_gate(_CFG, prior='battery', seed_configs=configs, workers=2,
                                          out=tmp / 'gate.json', smoke=False)
        assert record['passed'] is False
        failed = [check for check in record['checks'] if not check['passed']]
        assert [check['name'] for check in failed] == ['reference_zero'], _failing(record)
        assert 'summer' in failed[0]['detail'], failed[0]
        assert read_record(tmp / 'gate.json', allow_smoke=False) == record

        # A worker that dies fails its check too; nothing reads as a pass. One of
        # the three month-length draws is enough to fail month length.
        def crashed(job):
            if job.fn is gates.seeded_months_check or job.key == 'month_length/1':
                return gates._Failed('RuntimeError: worker died')
            return None

        with _patched('_run_jobs', _canned_pool(override=crashed)):
            record = gates.run_prior_gate(_CFG, prior='battery', seed_configs=configs, workers=2,
                                          out=tmp / 'crash.json', smoke=False)
        assert record['passed'] is False
        assert [name for name, _ in _failing(record)] == ['month_length', 'seeded_months'], _failing(record)
        assert 'worker died' in _check(record, 'seeded_months')['detail']
        assert 'draw 1 did not run: RuntimeError: worker died' in _check(record, 'month_length')['detail']

        # A draw that ran a whole gate month, but not the one the month generator
        # gives for its index, fails the drawn-versus-probed cross-check.
        def wrong_month(job):
            if job.key != 'month_length/2':
                return None
            probed = gates._probe_draws(job.kwargs['seed'], 3)[2]
            day = next(day for day in sorted(_ALLOWED_DAYS) if day != probed)
            return {'index': 2, 'init_day': day, 'steps': month_steps(day), 'expected_steps': month_steps(day)}

        with _patched('_run_jobs', _canned_pool(override=wrong_month)):
            record = gates.run_prior_gate(_CFG, prior='battery', seed_configs=configs, workers=2,
                                          out=tmp / 'wrong-month.json', smoke=False)
        assert [name for name, _ in _failing(record)] == ['month_length'], _failing(record)
        assert 'the wrapper drew' in _check(record, 'month_length')['detail']


def test_gate_record_pins_each_seed_config():
    # The battery prior gate end to end through the real spawn pool, at the
    # smoke step cap: every check runs, the workload and cooling rule partners
    # included.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        configs = _seed_configs(tmp, 'prior-battery', smoke=True)
        out = tmp / 'gates' / 'prior-battery.json'
        record = gates.run_prior_gate(_CFG, prior='battery', seed_configs=configs, workers=_E2E_WORKERS,
                                      out=out, smoke=True)
        assert record['seed_config_sha256'] == {str(seed): sha256_file(path) for seed, path in configs.items()}
        assert len(set(record['seed_config_sha256'].values())) == len(_CFG.seeds)
        assert read_record(out, expected_sha256=sha256_file(out), allow_smoke=True) == record
        assert record['smoke'] is True and record['max_steps'] == _CFG.smoke.episode_length
        assert record['passed'] is True, _failing(record)
        assert {check['name'] for check in record['checks']} == \
            _PRIOR_CHECKS | {'workload_rule_fidelity', 'cooling_trajectory'}
        # Each capped month ran exactly the cap, and the month-length check ran
        # whole months.
        cap = _CFG.smoke.episode_length
        assert all(entry['steps'] == cap for entry in _check(record, 'reference_zero')['values']['months'].values())
        lengths = _check(record, 'month_length')['values']['months']
        assert lengths and all(entry['steps'] == month_steps(entry['init_day']) for entry in lengths)
        # One pool job per draw, each recorded with its index.
        assert [entry['index'] for entry in lengths] == list(range(gates.MONTH_LENGTH_DRAWS)), lengths


def test_gate_months_avoid_test_months_and_heldout_trace():
    heldout = _CFG.traces.heldout
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        runs = []
        for prior in ('workload', 'cooling', 'battery'):
            seen = []
            configs = _seed_configs(tmp, f'prior-{prior}', smoke=False)
            with _patched('_run_jobs', _canned_pool(seen=seen)):
                record = gates.run_prior_gate(_CFG, prior=prior, seed_configs=configs, workers=3,
                                              out=tmp / f'prior-{prior}.json', smoke=False)
            runs.append((record, seen))
        stage = 'pair-workload-battery'
        refs = _incoming(tmp, stage)
        seen = []
        configs = _seed_configs(tmp, stage, smoke=False, incoming=refs)
        with _patched('_run_jobs', _canned_pool(seen=seen)):
            record = gates.run_transfer_gate(_CFG, stage=stage, incoming=refs, seed_configs=configs, workers=3,
                                             out=tmp / f'{stage}.json', smoke=False, root=tmp)
        runs.append((record, seen))

        for record, jobs in runs:
            assert record['passed'] is True, (record['stage'], _failing(record))
            run_days = [job.kwargs['init_day'] for job in jobs if 'init_day' in job.kwargs]
            assert run_days and set(run_days) <= _ALLOWED_DAYS, (record['stage'], sorted(set(run_days)))
            # Reference zero covers all eight validation and selection months.
            zero_days = {job.kwargs['init_day'] for job in jobs if job.fn is gates.reference_zero_month}
            assert zero_days == _ALLOWED_DAYS, (record['stage'], zero_days)
            months_run = record['months_run']
            assert set(months_run['validation'].values()) == set(_CFG.months.validation)
            assert set(months_run['selection'].values()) == set(_CFG.months.selection)
            for job in jobs:
                assert job.kwargs['env_args']['workload_file'] == _CFG.traces.train, job.key
                assert heldout not in json.dumps(job.kwargs, default=str), job.key
            assert heldout not in json.dumps(record)
            if record['kind'] == 'prior-gate':
                # The drawn months the month-length check runs are gate months too.
                drawn = [entry['init_day'] for entry in _check(record, 'month_length')['values']['months']]
                assert drawn and set(drawn) <= _ALLOWED_DAYS, drawn
                assert {job.kwargs['init_day'] for job in jobs if job.fn is gates.reconcile_month} == \
                    set(_CFG.months.validation)
            else:
                assert {job.kwargs['init_day'] for job in jobs if job.fn.__name__ == '_frozen_month'} == \
                    set(_CFG.months.validation)


# --- Transfer gate -------------------------------------------------------------

def test_transfer_gate_twin_logits_identical():
    # The battery decides in the workload-battery pair stage, padded from 32 to 43.
    args = _args(['agent_ls', 'agent_bat'])
    with _quiet():
        env = make_pipeline_env(args)
        env.reset(seed=_SEED, options={'init_day': _JANUARY, 'init_hour': 0})
    recorded = []
    for _ in range(64):
        with _quiet():
            recorded.append(env.begin_step(np.array([[NOOP_ACTIONS['agent_ls']]])))
            env.step(np.array([[NOOP_ACTIONS['agent_ls']], [NOOP_ACTIONS['agent_bat']]]))
    observations = np.stack(recorded)
    assert observations.shape == (64, 43) and not observations[:, _NATIVE['agent_bat']:].any()
    assert len(np.unique(observations, axis=0)) > 1, 'the recorded observations must vary'

    algo_args = _algo_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'actor_agent1.pt'
        entry = {'path': str(path), 'sha256': _save_actor(path, _NATIVE['agent_bat'], seed=3),
                 'obs_dim': _NATIVE['agent_bat']}
        padded, native = gates.build_twin(entry, index=1, algo='happo', algo_args=algo_args,
                                          obs_space=env.observation_space[1], act_space=env.action_space[1])
    assert isinstance(padded.actor, ObservationSlice) and not isinstance(native.actor, ObservationSlice)
    padded_logits, native_logits = gates.twin_logits(padded, native, observations,
                                                     native_dim=_NATIVE['agent_bat'], model=algo_args['model'])
    assert padded_logits.shape == (64, 3)
    assert torch.equal(padded_logits, native_logits)
    assert not all(torch.equal(padded_logits[0], row) for row in padded_logits), 'the logits must vary'


def test_transfer_gate_refuses_actor_sha_not_named_by_producer():
    stage = 'pair-workload-battery'
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        refs = _incoming(tmp, stage)
        configs = _seed_configs(tmp, stage, smoke=False, incoming=refs)
        path = tmp / refs['agent_bat'].path
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))

        def no_jobs(jobs, workers):
            raise AssertionError('the gate must stop before any simulator runs')

        with _patched('_run_jobs', no_jobs):
            record = gates.run_transfer_gate(_CFG, stage=stage, incoming=refs, seed_configs=configs, workers=2,
                                             out=tmp / 'gate.json', smoke=False, root=tmp)
    assert record['passed'] is False
    assert [check['name'] for check in record['checks']] == _TRANSFER_CHECKS
    files = _check(record, 'actor_files')
    assert files['passed'] is False
    assert 'agent_bat' in files['detail'] and 'prior-battery' in files['detail'], files['detail']
    assert 'agent_ls' not in files['detail'], files['detail']
    for name in ('reconciliation', 'twin_logits', 'reference_zero', 'shapes'):
        check = _check(record, name)
        assert check['passed'] is False and 'not run' in check['detail'], check
    assert record['frozen_incoming'] == {name: None for name in _VALIDATION}


def test_transfer_gate_ineligible_incoming_recorded_not_gating():
    # The workload-battery transfer gate end to end through the real spawn pool.
    # Only the eligibility scorer is a stub, and it runs in this process.
    stage = 'pair-workload-battery'
    scored = []

    def stub_scorer(month, rules):
        scored.append(month['name'])
        return month['name'] != 'spring'

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        refs = _incoming(tmp, stage)
        configs = _seed_configs(tmp, stage, smoke=True, incoming=refs)
        with _patched('_month_eligible', stub_scorer):
            record = gates.run_transfer_gate(_CFG, stage=stage, incoming=refs, seed_configs=configs,
                                             workers=_E2E_WORKERS, out=tmp / 'gate.json', smoke=True, root=tmp)
    assert sorted(scored) == sorted(_VALIDATION), scored
    assert record['passed'] is True, _failing(record)
    assert [check['name'] for check in record['checks']] == _TRANSFER_CHECKS
    frozen = record['frozen_incoming']
    assert set(frozen) == set(_VALIDATION)
    assert frozen['spring']['strict_eligible'] is False
    assert all(frozen[name]['strict_eligible'] is True for name in _VALIDATION if name != 'spring')
    for name, day in _VALIDATION.items():
        entry = frozen[name]
        assert entry['init_day'] == day and entry['steps'] == month_steps(day), entry
        assert entry['bill_c'] > 0.0 and entry['demand_c'] >= 0.0, entry
    assert record['incoming'] == {agent: ref.to_json() for agent, ref in refs.items()}
    twins = _check(record, 'twin_logits')['values']
    assert all(twin['sliced'] is (twin['agent'] == 'agent_bat') for month in twins.values() for twin in month)


def test_pair_export_loads_at_native_width():
    algo_args = _algo_args()
    model = algo_args['model']
    cpu = torch.device('cpu')
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        start = tmp / 'prior-battery' / 'actor_agent0.pt'
        start_entry = {'path': str(start), 'sha256': _save_actor(start, 32, seed=5), 'obs_dim': 32}
        # A 43-wide pair stage starts the battery inside ObservationSlice, trains
        # it and saves it the way the runner does.
        wide = build_initial_actor(start_entry, index=1, algo='happo', algo_args=algo_args, obs_space=_box(43),
                                   act_space=spaces.Discrete(3), device=cpu)
        assert isinstance(wide.actor, ObservationSlice)
        generator = torch.Generator().manual_seed(9)
        with torch.no_grad():
            for parameter in wide.actor.parameters():
                parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
        export = tmp / 'pair-workload-battery' / 'actor_agent1.pt'
        export.parent.mkdir(parents=True)
        torch.save(wide.actor.state_dict(), export)
        export_entry = {'path': str(export), 'sha256': sha256_file(export), 'obs_dim': 32}
        loaded = build_initial_actor(export_entry, index=1, algo='happo', algo_args=algo_args, obs_space=_box(32),
                                     act_space=spaces.Discrete(3), device=cpu)
        untrained = build_initial_actor(start_entry, index=1, algo='happo', algo_args=algo_args,
                                        obs_space=_box(32), act_space=spaces.Discrete(3), device=cpu)
    assert not isinstance(loaded.actor, ObservationSlice)
    native = np.random.default_rng(4).normal(size=(64, 32)).astype(np.float32)
    padded = np.concatenate([native, np.zeros((64, 11), dtype=np.float32)], axis=1)
    trained_logits = gates.actor_logits(wide, padded, model=model)
    loaded_logits = gates.actor_logits(loaded, native, model=model)
    assert trained_logits.shape == (64, 3)
    assert torch.equal(trained_logits, loaded_logits)
    # The export carries the trained weights, not the starting ones.
    assert not torch.equal(gates.actor_logits(untrained, native, model=model), loaded_logits)


# --- Judging each figure (Task 18 mutation checks) -------------------------------------
# Every test below answers the pool with canned results or replaces the simulator with a stub,
# so none of them runs a month. They pin what the gate does with a figure, at its edge.

def _expect(exc_type, call):
    try:
        call()
    except exc_type as error:
        return error
    raise AssertionError(f'{exc_type.__name__} was not raised')


def _canned_gate(tmp, prior, override, name):
    configs = _seed_configs(tmp, f'prior-{prior}', smoke=False)
    with _patched('_run_jobs', _canned_pool(override=override)):
        return gates.run_prior_gate(_CFG, prior=prior, seed_configs=configs, workers=2, out=tmp / f'{name}.json',
                                    smoke=False)


def test_gate_judges_the_reconciliation_and_fidelity_gaps_at_their_tolerances():
    tolerance = _CFG.criteria.reconciliation_tolerance_c
    assert tolerance == 100.0 and gates.FIDELITY_TOLERANCE_C == 0.5
    summer = _VALIDATION['summer']

    def gaps(reconcile_gap, fidelity_gap):
        def override(job):
            if job.kwargs.get('init_day') != summer:
                return None
            if job.fn is gates.reconcile_month:
                return {**_canned(job), 'gap_c': reconcile_gap}
            if job.fn is gates.workload_rule_fidelity_month:
                return {**_canned(job), 'gap_c': fidelity_gap}
            return None
        return override

    def battery_inputs(changes):
        def override(job):
            if job.fn is gates.reconcile_month and job.kwargs['init_day'] == summer:
                return {**_canned(job), **changes(job)}
            return None
        return override

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Exactly at each tolerance passes.
        edge = _canned_gate(tmp, 'battery', gaps(tolerance, gates.FIDELITY_TOLERANCE_C), 'edge')
        assert edge['passed'] is True, _failing(edge)
        # A hair over either fails its own check, naming the month.
        over = _canned_gate(tmp, 'battery', gaps(tolerance + 0.01, gates.FIDELITY_TOLERANCE_C + 0.01), 'over')
        assert [name for name, _ in _failing(over)] == ['reconciliation', 'workload_rule_fidelity'], _failing(over)
        assert 'summer' in _check(over, 'reconciliation')['detail'] and 'apart' in _check(over, 'reconciliation')['detail']
        assert 'summer' in _check(over, 'workload_rule_fidelity')['detail']
        assert 'simulator rule' in _check(over, 'workload_rule_fidelity')['detail']

        # A battery that is a rule partner must have read the same inputs at every interval.
        steps = month_steps(summer)
        mismatch = _canned_gate(tmp, 'workload', battery_inputs(changes=lambda job: {'battery_input_mismatches': 2}),
                                'mismatch')
        assert [name for name, _ in _failing(mismatch)] == ['reconciliation'], _failing(mismatch)
        assert '2 intervals of battery rule inputs differ' in _check(mismatch, 'reconciliation')['detail']
        short = _canned_gate(tmp, 'workload', battery_inputs(changes=lambda job: {'battery_inputs_compared': steps - 1}),
                             'short')
        assert [name for name, _ in _failing(short)] == ['reconciliation'], _failing(short)
        assert f'compared at {steps - 1} of {steps} intervals' in _check(short, 'reconciliation')['detail']
        control = _canned_gate(tmp, 'workload', lambda job: None, 'control')
        assert control['passed'] is True, _failing(control)


def test_gate_call_refusals_and_the_seed_config_checks():
    def no_jobs(jobs, workers):
        raise AssertionError('the gate must refuse before any job runs')

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        configs = _seed_configs(tmp, 'prior-battery', smoke=False)
        call = dict(prior='battery', seed_configs=configs, workers=2, smoke=False)
        with _patched('_run_jobs', no_jobs):
            other = dataclasses.replace(_CFG, scenario_seed=_SEED + 1)
            error = _expect(ValueError, lambda: gates.run_prior_gate(other, out=tmp / 'seed.json', **call))
            assert f'scenario seed {_SEED}' in str(error), str(error)
            (tmp / 'exists.json').write_text('{}', encoding='utf-8')
            _expect(FileExistsError, lambda: gates.run_prior_gate(_CFG, out=tmp / 'exists.json', **call))
            assert (tmp / 'exists.json').read_text(encoding='utf-8') == '{}'
            _expect(ValueError, lambda: gates.run_prior_gate(_CFG, out=tmp / 'w.json', **{**call, 'workers': 0}))
            _expect(ValueError, lambda: gates.run_prior_gate(_CFG, out=tmp / 's.json', **{**call, 'smoke': 1}))

        # The control pins every seed config's SHA-256.
        with _patched('_run_jobs', _canned_pool()):
            record = gates.run_prior_gate(_CFG, out=tmp / 'ok.json', **call)
        assert record['passed'] is True, _failing(record)
        assert record['seed_config_sha256'] == {str(seed): sha256_file(path) for seed, path in configs.items()}
        assert len(set(record['seed_config_sha256'].values())) == len(_CFG.seeds)

        # A seed config that trains another seed, and a prior that starts from saved actors, fail the check.
        crooked = json.loads(configs[2].read_text(encoding='utf-8'))
        crooked['algo_args']['seed']['seed'] = 99
        configs[2].write_text(json.dumps(crooked, indent=2), encoding='utf-8')
        with _patched('_run_jobs', _canned_pool()):
            record = gates.run_prior_gate(_CFG, out=tmp / 'seed99.json', **call)
        assert [name for name, _ in _failing(record)] == ['seed_configs'], _failing(record)
        assert 'seed 2: it carries seed 99' in _check(record, 'seed_configs')['detail']
        assert record['seed_config_sha256']['2'] == sha256_file(configs[2])

        refs = _incoming(tmp, 'pair-workload-battery')
        started = _seed_configs(tmp, 'prior-battery', smoke=False)
        for path in started.values():
            config = json.loads(path.read_text(encoding='utf-8'))
            config['algo_args']['train']['init_actors'] = [refs['agent_bat'].init_entry()]
            path.write_text(json.dumps(config, indent=2), encoding='utf-8')
        with _patched('_run_jobs', _canned_pool()):
            record = gates.run_prior_gate(_CFG, out=tmp / 'init.json', **{**call, 'seed_configs': started})
        assert [name for name, _ in _failing(record)] == ['seed_configs'], _failing(record)
        assert 'starts from random weights, but it sets init_actors' in _check(record, 'seed_configs')['detail']


def test_transfer_gate_judges_each_check_it_runs():
    stage = 'pair-workload-battery'
    spring = _VALIDATION['spring']

    def run(tmp, name, override=None, *, incoming=None, configs=None, pool=None):
        refs = incoming or _incoming(tmp, stage)
        if configs is None:
            (tmp / f'{name}-configs').mkdir()
            configs = _seed_configs(tmp / f'{name}-configs', stage, smoke=False, incoming=refs)
        with _patched('_run_jobs', pool or _canned_pool(override=override)):
            return gates.run_transfer_gate(_CFG, stage=stage, incoming=refs, seed_configs=configs, workers=2,
                                           out=tmp / f'{name}.json', smoke=False, root=tmp)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        control = run(tmp, 'control')
        assert control['passed'] is True, _failing(control)

        # A padded actor whose logits differ from its native twin fails the twin check alone.
        def unequal(job):
            if job.fn.__name__ != '_frozen_month' or job.kwargs['init_day'] != spring:
                return None
            result = _canned(job)
            result['twins'][-1]['logits_equal'] = False
            return result

        record = run(tmp, 'unequal', unequal)
        assert [name for name, _ in _failing(record)] == ['twin_logits'], _failing(record)
        assert 'agent_bat' in _check(record, 'twin_logits')['detail'] and 'twin' in _check(record, 'twin_logits')['detail']

        # A wrapper that bills 100.5 c from the plain path fails the reconciliation, and one that ran a
        # short month fails it too; an actor called fewer times than the month has intervals fails the twin check.
        def apart(job):
            if job.fn.__name__ == '_frozen_month' and job.kwargs['init_day'] == spring:
                result = _canned(job)
                result['plain_bill_c'] += _CFG.criteria.reconciliation_tolerance_c + 0.5
                return result

        record = run(tmp, 'apart', apart)
        assert [name for name, _ in _failing(record)] == ['reconciliation'], _failing(record)
        assert 'spring' in _check(record, 'reconciliation')['detail'] and 'apart' in _check(record, 'reconciliation')['detail']

        def edge(job):
            if job.fn.__name__ == '_frozen_month' and job.kwargs['init_day'] == spring:
                result = _canned(job)
                result['plain_bill_c'] += _CFG.criteria.reconciliation_tolerance_c
                return result

        assert run(tmp, 'edge', edge)['passed'] is True

        def short(job):
            if job.fn.__name__ == '_frozen_month' and job.kwargs['init_day'] == spring:
                result = _canned(job)
                result['plain_steps'] -= 1
                result['twins'][0]['calls'] -= 1
                return result

        record = run(tmp, 'short', short)
        assert [name for name, _ in _failing(record)] == ['reconciliation', 'twin_logits'], _failing(record)
        assert 'the paths ran' in _check(record, 'reconciliation')['detail']
        assert 'was called' in _check(record, 'twin_logits')['detail']

        # An incoming actor that is not its agent's native width stops the gate before any simulation.
        def no_jobs(jobs, workers):
            raise AssertionError('the gate must stop before any simulator runs')

        refs = _incoming(tmp, stage)
        wide = {**refs, 'agent_bat': dataclasses.replace(refs['agent_bat'], obs_dim=_NATIVE['agent_ls'])}
        record = run(tmp, 'wide', incoming=wide, pool=no_jobs)
        assert [name for name, _ in _failing(record)][:2] == ['native_widths', 'reconciliation'], _failing(record)
        assert 'agent_bat' in _check(record, 'native_widths')['detail'], _check(record, 'native_widths')

        # Seed configs whose init_actors are not the incoming actors fail the seed config check.
        (tmp / 'edited-configs').mkdir()
        configs = _seed_configs(tmp / 'edited-configs', stage, smoke=False, incoming=refs)
        edited = json.loads(configs[3].read_text(encoding='utf-8'))
        edited['algo_args']['train']['init_actors'][0]['sha256'] = '0' * 64
        configs[3].write_text(json.dumps(edited, indent=2), encoding='utf-8')
        record = run(tmp, 'edited', incoming=refs, configs=configs)
        assert [name for name, _ in _failing(record)] == ['seed_configs'], _failing(record)
        assert 'seed 3: its init_actors are not the incoming actors' in _check(record, 'seed_configs')['detail']


def test_frozen_month_reports_a_padded_actor_whose_logits_differ_from_its_twin():
    from types import SimpleNamespace
    stage = 'pair-workload-battery'
    learners = list(stage_learners(_CFG, stage))
    entries = [{'path': 'unused', 'sha256': '0' * 64, 'obs_dim': _NATIVE[agent]} for agent in learners]
    intervals = 3

    class _Actor:
        def act(self, obs, rnn_states, masks, available_actions=None, deterministic=True):
            return None

    def fake_validate(*, env_args, actors, recurrent_n, rnn_hidden_size, seed, event, output_dir, cases):
        (case,) = cases
        for _ in range(intervals):
            for actor in actors:
                actor.act(np.zeros((1, 43), dtype=np.float32), None, None)
        (Path(output_dir) / f'event-0-{case.name}.csv').write_text(
            'action/ls,action/dc,action/bat\n' + '1,1,2\n' * intervals, encoding='utf-8')
        month = {'name': case.name, 'init_day': case.init_day, 'steps': intervals, 'summary': {}}
        return SimpleNamespace(cases=(month,))

    def fake_twin_logits(padded, native, observations, *, native_dim, model):
        assert observations.shape == (intervals, 43), observations.shape
        wide = torch.tensor([[1.0, 2.0, 3.0]] * intervals)
        return wide, (wide if native_dim == _NATIVE['agent_ls'] else wide + 0.5)

    real_validate = gates.fmv.validate_fixed_months
    gates.fmv.validate_fixed_months = fake_validate
    try:
        with _patched('build_twin', lambda entry, **kwargs: (_Actor(), _Actor())), \
                _patched('twin_logits', fake_twin_logits), \
                _patched('_drive_plain', lambda env_args, init_day, applied: {'bill_c': 1.0, 'steps': len(applied)}):
            result = gates._frozen_month(_args(learners), 'winter', 0, learners=learners, entries=entries,
                                         algo='happo', algo_args=_algo_args())
    finally:
        gates.fmv.validate_fixed_months = real_validate
    twins = {twin['agent']: twin for twin in result['twins']}
    assert twins['agent_ls']['logits_equal'] is True and twins['agent_bat']['logits_equal'] is False, twins
    assert all(twin['calls'] == twin['observations'] == intervals for twin in twins.values())
    assert (twins['agent_ls']['sliced'], twins['agent_bat']['sliced']) == (False, True)
    assert result['plain_steps'] == intervals and result['plain_bill_c'] == 1.0


def test_reference_zero_is_exact_and_not_a_tolerance():
    class _Env:
        agents = ['agent_dc', 'agent_bat']

        def __init__(self, reward):
            self.reward = reward

        def reset(self, seed=None, options=None):
            pass

        def begin_step(self, actions):
            pass

        def step(self, actions):
            return None, None, [[self.reward], [self.reward]], [False, False], [{}], None

        def close(self):
            pass

    def run(reward):
        with _patched('make_pipeline_env', lambda env_args: _Env(reward)):
            return gates.reference_zero_month(_args(['agent_dc', 'agent_bat']), _JANUARY, max_steps=3)

    assert run(0.0) == {'steps': 3, 'nonzero_steps': 0, 'max_abs_reward': 0.0}
    assert run(-0.0)['nonzero_steps'] == 0
    assert run(1e-9) == {'steps': 3, 'nonzero_steps': 3, 'max_abs_reward': 1e-9}     # a tolerance would call it zero
    assert run(float('nan'))['nonzero_steps'] == 3 and run(float('nan'))['max_abs_reward'] == float('inf')


def test_gate_months_refuse_a_month_that_is_also_a_test_month():
    from types import SimpleNamespace
    months = _CFG.months

    def gate_months(test):
        return gates._gate_months(SimpleNamespace(months=SimpleNamespace(
            validation=months.validation, selection=months.selection, test=test)))

    validation, selection = gate_months(months.test)
    assert list(validation.values()) == list(months.validation) and list(selection.values()) == list(months.selection)
    for shared in (months.validation[0], months.selection[-1]):
        error = _expect(ValueError, lambda: gate_months((shared, *months.test[1:])))
        assert 'also a test month' in str(error), str(error)


def test_a_month_job_that_raised_or_returned_nothing_fails_its_check():
    summer, spring = _VALIDATION['summer'], _VALIDATION['spring']

    def broken(job):
        if job.fn is gates.reference_zero_month and job.kwargs['init_day'] == summer:
            return gates._Failed('RuntimeError: worker died')
        if job.fn is gates.reconcile_month and job.kwargs['init_day'] == spring:
            return gates._Failed('MemoryError: no room')
        return None

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        record = _canned_gate(tmp, 'battery', broken, 'broken')
        assert record['passed'] is False
        assert sorted(name for name, _ in _failing(record)) == ['reconciliation', 'reference_zero'], _failing(record)
        assert 'summer did not run: RuntimeError: worker died' in _check(record, 'reference_zero')['detail']
        assert 'spring did not run: MemoryError: no room' in _check(record, 'reconciliation')['detail']
        assert _check(record, 'reference_zero')['values']['months']['summer']['error'] == 'RuntimeError: worker died'

        # A job that never answered fails the same way, with no error text to give.
        (tmp / 'silent').mkdir()
        configs = _seed_configs(tmp / 'silent', 'prior-battery', smoke=False)
        pool = _canned_pool()

        def pool_dropping_one(jobs, workers):
            results = pool(jobs, workers)
            results.pop('reference_zero/summer')
            return results

        with _patched('_run_jobs', pool_dropping_one):
            record = gates.run_prior_gate(_CFG, prior='battery', seed_configs=configs, workers=2,
                                          out=tmp / 'silent.json', smoke=False)
        assert [name for name, _ in _failing(record)] == ['reference_zero'], _failing(record)
        assert 'summer did not run: no result' in _check(record, 'reference_zero')['detail']


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
