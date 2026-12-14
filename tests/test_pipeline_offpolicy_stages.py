"""Pair and joint stage checks for the off-policy algorithms, hasac and had3qn.

The off-policy runners count ``train.eval_interval`` in environment steps of their training loop
(163,840 in the thesis budget), where the on-policy runners count updates. Their warm-up records
differ too (D7):

- hasac holds its actors for ``actor_warmup_updates`` updates' worth of steps, so its validations at
  updates 10 and 20 are warm-up records ``models/warmup/event-1`` and ``event-2``, and its candidates
  are the other ten, as on-policy;
- had3qn has no warm-up: a warm-started run validates once before its first update, its one record
  ``models/warmup/event-1``, and all twelve scheduled validations of a pair or joint stage are
  candidates, so its ``models/last/last.json`` says 12 where hasac's says 10.

These tests drive the real stage code, ``run_stages`` over ``build_training_stages``, with the rig of
``tests/test_pipeline_pair_stages.py`` and ``tests/test_pipeline_stages.py``, imported unchanged: canned
seeds that write reports and ``last.json`` shaped like the runners' real output, a canned scorer and
the gate stubs. They pin that the warm-up check passes correct records and stops on a wrong figure, a
missing event or an extra event for both algorithms; that ``clean_exit`` accepts a seed whose
``last.json`` holds the algorithm's own last candidate event and rejects one that does not; and that the
on-policy schedule is unchanged. Nothing trains, simulates or needs wandb.

Run standalone: ``python3 tests/test_pipeline_offpolicy_stages.py``.
"""
import dataclasses
import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from tests.test_pipeline_pair_stages import FROZEN_C, _ctx_with_records, _pair_rig   # the rig, unchanged
from tests.test_pipeline_stages import CFG, _expect_stop, _report, _seed_config, _seed_plan
from pipeline import stages
from pipeline.config import (
    ON_POLICY_ALGORITHMS,
    _training_budget,
    expected_last_event,
    seed_config,
    stage_kind,
    stage_learners,
)
from pipeline.selection import warmup_updates_validated
from pipeline.stages import PipelineStop, build_training_stages, run_stages

STAGE = 'pair-workload-battery'
TRAINING_STAGES = ('prior-workload', 'prior-cooling', 'prior-battery', 'pair-workload-battery',
                   'pair-workload-cooling', 'pair-cooling-battery', 'joint')
# What a correct run of each algorithm writes in a pair stage of the thesis budget.
WARMUP_EVENTS = {'hasac': (1, 2), 'had3qn': (1,)}
LAST_EVENT = {'hasac': 10, 'had3qn': 12}
UPDATES_VALIDATED = {'hasac': [10, 20], 'had3qn': [0]}


def _plan(algo, *, warmup_events=None, bump=None, last_event=None):
    """Three pair seeds against the frozen incoming pair, each with the algorithm's warm-up records.

    ``bump`` maps a seed to ``{month: cents}`` added to every warm-up report of that seed. Seed 1 event 8
    beats the frozen pair and meets criteria a to c.
    """
    events = WARMUP_EVENTS[algo] if warmup_events is None else warmup_events
    last = LAST_EVENT[algo] if last_event is None else last_event

    def warm(seed):
        return {event: _report(event, FROZEN_C, bump=(bump or {}).get(seed)) for event in events}

    return {
        1: _seed_plan({7: _report(7, FROZEN_C - 500.0), 8: _report(8, FROZEN_C - 1000.0)}, 8, warmup=warm(1),
                      last_event=last),
        2: _seed_plan({6: _report(6, FROZEN_C - 800.0, demand_c=1500.0)}, 6, warmup=warm(2), last_event=last),
        3: _seed_plan({1: _report(1, FROZEN_C - 1000.0, clamp_in='winter')}, None, warmup=warm(3),
                      last_event=last),
    }


def _run_pair(rig, ctx, plan):
    """Run the first pair stage afresh on ``plan``: the seeds of any earlier attempt are removed first."""
    for seed_dir in rig.stage_dir(STAGE).glob('seed-*'):
        shutil.rmtree(seed_dir)
    rig.ws.set_plan(STAGE, plan)
    run_stages(ctx, build_training_stages(ctx), from_stage=None, until_stage=STAGE)


def _check_offpolicy_pair_stage(algo):
    other = 'had3qn' if algo == 'hasac' else 'hasac'
    with _pair_rig(algo=algo) as rig:
        ctx = _ctx_with_records(rig, through='prior-battery')
        run = lambda plan: (lambda: _run_pair(rig, ctx, plan))     # noqa: E731
        # A warm-up figure off by one cent more than the $1 tolerance stops, naming seed and month.
        error = _expect_stop(run(_plan(algo, bump={2: {'spring': 101.0}})), 'warm-up', 'seed 2', 'spring', '101.0 c')
        assert (error.stage, error.seed, error.month) == (STAGE, 2, 'spring')
        # A missing and an extra warm-up event stop, naming the schedule.
        expected = list(range(1, len(WARMUP_EVENTS[algo]) + 1))
        for events in (WARMUP_EVENTS[algo][:-1], WARMUP_EVENTS[algo] + (len(WARMUP_EVENTS[algo]) + 1,)):
            error = _expect_stop(run(_plan(algo, warmup_events=events)), 'the warm-up reports are for events',
                                 f'validates updates {UPDATES_VALIDATED[algo]}', f'expects events {expected}')
            assert error.stage == STAGE
        # A seed whose last.json holds the other algorithm's last event is unclean, before any judging.
        error = _expect_stop(run(_plan(algo, last_event=LAST_EVENT[other])), 'did not exit cleanly',
                             f'validation_event {LAST_EVENT[other]}', f'expected {LAST_EVENT[algo]}')
        assert error.stage == STAGE
        assert not (rig.stage_dir(STAGE) / 'selection.json').exists()
        # The correct records pass: clean seeds, the warm-up check, criteria and a selection record.
        _run_pair(rig, ctx, _plan(algo))
        record = rig.selection(STAGE)
        assert record['warmup']['reproduces'] is True
        assert record['warmup']['updates_validated'] == UPDATES_VALIDATED[algo]
        assert record['warmup']['seeds'] == {str(seed): {'events': list(WARMUP_EVENTS[algo]), 'reproduces': True}
                                             for seed in (1, 2, 3)}
        assert record['carry'] == 'headline' and (record['headline']['seed'], record['headline']['event']) == (1, 8)
        assert record['inputs']['algo'] == algo
        train = _seed_config(rig, STAGE, 1)['algo_args']['train']
        assert train['eval_interval'] == 163_840
        assert train['actor_warmup_updates'] == (20 if algo == 'hasac' else 0)
        for seed in (1, 2, 3):
            last = sorted(rig.stage_dir(STAGE).glob(f'seed-{seed}/harl/*/*/*/*/seed-*/models/last/last.json'))
            assert len(last) == 1 and f'"validation_event": {LAST_EVENT[algo]}' in last[0].read_text()


# --- Tests -----------------------------------------------------------------------------

def test_hasac_pair_stage_warmup_check_and_clean_exit():
    _check_offpolicy_pair_stage('hasac')


def test_had3qn_pair_stage_warmup_check_and_clean_exit():
    _check_offpolicy_pair_stage('had3qn')


def test_expected_last_event_counts_each_algorithms_candidates():
    """hasac's candidates leave out its warm-up records; had3qn has none to leave out; on-policy is unchanged."""
    for stage in TRAINING_STAGES:
        for smoke in (False, True):
            budget = _training_budget(CFG, stage, smoke)
            on_policy = budget.updates // budget.eval_every_updates - budget.warmup_updates // budget.eval_every_updates
            assert expected_last_event(CFG, stage=stage, smoke=smoke) == on_policy, (stage, smoke)
            for algo in ON_POLICY_ALGORITHMS + ('hasac',):
                assert expected_last_event(CFG, stage=stage, smoke=smoke, algo=algo) == on_policy, (algo, stage, smoke)
            assert expected_last_event(CFG, stage=stage, smoke=smoke, algo='had3qn') == \
                budget.updates // budget.eval_every_updates, (stage, smoke)
    assert expected_last_event(CFG, stage='joint', smoke=False, algo='hasac') == 10
    assert expected_last_event(CFG, stage='joint', smoke=False, algo='had3qn') == 12
    assert expected_last_event(CFG, stage='prior-battery', smoke=False, algo='had3qn') == 10
    # A changed budget moves both counts with it.
    changed = dataclasses.replace(CFG, budget=dataclasses.replace(
        CFG.budget, joint=dataclasses.replace(CFG.budget.joint, updates=130, warmup_updates=30, eval_every_updates=5)))
    assert expected_last_event(changed, stage='joint', smoke=False, algo='hasac') == 130 // 5 - 30 // 5
    assert expected_last_event(changed, stage='joint', smoke=False, algo='had3qn') == 130 // 5


def test_warmup_schedule_converts_environment_steps_with_the_seed_configs_own_factors():
    """Not a fixed 16,384: a budget of 8 threads x 512 steps and validation every 5 updates moves the schedule."""
    changed = dataclasses.replace(CFG, budget=dataclasses.replace(
        CFG.budget, pair=dataclasses.replace(CFG.budget.pair, n_rollout_threads=8, episode_length=512,
                                             eval_every_updates=5, warmup_updates=10)))
    for algo, expected in (('hasac', [5, 10]), ('had3qn', [0])):
        config = seed_config(changed, algo=algo, stage=STAGE, seed=1, learners=list(stage_learners(changed, STAGE)),
                             log_dir=Path('/tmp/x'), init_actors=_init(changed, STAGE))
        train = config['algo_args']['train']
        assert train['eval_interval'] == 5 * 512 * 8
        updates = stages._total_updates(config)
        assert updates == 120
        assert stages._warmup_updates_validated(STAGE, algo, train, updates) == expected, algo
    # An interval that is not a whole number of updates stops, naming the stage.
    train = dict(train, eval_interval=5 * 512 * 8 + 1)
    error = _expect_stop(lambda: stages._warmup_updates_validated(STAGE, 'hasac', train, 120),
                         'eval_interval 20481', 'not a whole number of updates of 4096 steps')
    assert error.stage == STAGE


def test_on_policy_warmup_schedule_is_unchanged():
    for algo in ON_POLICY_ALGORITHMS:
        for stage in ('pair-workload-battery', 'pair-cooling-battery', 'joint'):
            config = seed_config(CFG, algo=algo, stage=stage, seed=1, learners=list(stage_learners(CFG, stage)),
                                 log_dir=Path('/tmp/x'), init_actors=_init(CFG, stage))
            train = config['algo_args']['train']
            updates = stages._total_updates(config)
            assert stages._warmup_updates_validated(stage, algo, train, updates) == \
                warmup_updates_validated(updates, train['eval_interval'], train['actor_warmup_updates']) == [10, 20]
    # The off-policy budgets: hasac's records at updates 10 and 20, had3qn's one before its first update.
    for algo in ('hasac', 'had3qn'):
        for stage in ('pair-workload-battery', 'joint'):
            config = seed_config(CFG, algo=algo, stage=stage, seed=1, learners=list(stage_learners(CFG, stage)),
                                 log_dir=Path('/tmp/x'), init_actors=_init(CFG, stage))
            train = config['algo_args']['train']
            assert stages._warmup_updates_validated(stage, algo, train, stages._total_updates(config)) == \
                UPDATES_VALIDATED[algo], (algo, stage)


def _init(cfg, stage):
    """Placeholder ``init_actors`` entries for a pair or joint stage."""
    if stage_kind(stage) == 'prior':
        return None
    widths = {'agent_ls': 43, 'agent_dc': 29, 'agent_bat': 32}
    return [{'path': f'actors/{agent}.pt', 'sha256': 'a' * 64, 'obs_dim': widths[agent]}
            for agent in stage_learners(cfg, stage)]


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
