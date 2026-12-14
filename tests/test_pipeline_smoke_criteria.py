"""Smoke fix S2: in a smoke run criteria a to c are relaxed, so the pair and joint headline paths run.

The second lab smoke run went through the whole chain, but every pair stage and the joint stage ended "no
eligible winner", so a headline of a pair or joint stage never ran with trained actors: no replay and export of
a two or three learner winner, no new actor lineage, no joint arm in the final stage, no verdict for a present
joint arm. A smoke policy is barely trained, so it bills more than the frozen set it started from, raises the
demand charge and clamps, and criteria a to c could never all hold. A bug in those paths found after days of the
real run would force a restart, because any source change blocks a resume. The ruling these tests pin:

- ``stages.judge_team_criteria`` and ``stages.effective_team_terms`` are the one place that decides what criteria
  a to c are in a run. A real run gets the config's, byte for byte. A smoke run gets relaxed ones: ``a`` and ``b``
  hold whenever the result has months, and ``c`` asks only that every month is strictly eligible, which in smoke
  means no more than its gate readings being present. The winner is still chosen by the existing ordering (the
  lowest bill, then the tie-breaks), replay exactness and every transfer-gate check still run;
- every reader goes through that place: the pair and joint stages, the final stage's verdicts and the report. A
  source scan keeps a new reader from bypassing it;
- a smoke stage that picked winners under the relaxed gates writes ``SMOKE_GATES_NOTE`` too, ahead of it, once;
- a smoke stage that judged the criteria writes ``SMOKE_CRITERIA_NOTE`` into its record's overrides, so the
  report's Overrides section shows it, and the terminal, the verdicts and the report never claim that the real
  criteria were met. What the real criteria would have read stays in the criteria's ``detail`` under ``strict``;
- a real run is byte for byte what it was: the stage records, the verdicts, the report and the terminal of two
  canned real runs hash to what the code before this change produced.

The rig is the earlier tasks': Task 13's canned trainer, scorer and gate stubs, Task 14's final stage seams, and
Task 17's canned full runs. Nothing here trains, simulates or needs wandb, and no test opens a trace.
"""
import contextlib
import dataclasses
import hashlib
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from tests.test_pipeline_stages import (
    CFG,
    _joint_plan,
    _prior_plan,
    _report as _stage_report,
    _seed_plan,
    _summary,
)
from tests.test_pipeline_pair_stages import FROZEN_C, NO_WINNER
from tests.test_pipeline_final import _final_rig, _setup
from tests.test_pipeline_report import _assert_style, _full_run, _section
from tests.test_pipeline_smoke_mode import _rules
from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc.fixed_month_validation import ValidationResult
from harl.utils.validation_scalars import SOURCE_GATE_KEYS
from pipeline import final, stages
from pipeline.config import PRIORS, ROOT, pair_stage_name
from pipeline.final import FinalStage, final_arms
from pipeline.report import AIR_COOLED_DISCLOSURE, build_report
from pipeline.selection import team_criteria
from pipeline.stages import (
    SMOKE_CRITERIA_NOTE,
    SMOKE_GATES_NOTE,
    PairStage,
    build_training_stages,
    effective_team_terms,
    judge_team_criteria,
    note_relaxed_criteria,
    note_relaxed_gates,
    run_stages,
    strict_reading,
)

PAIRS = tuple(pair_stage_name(pair) for pair in CFG.pair_order)
FIRST_PAIR = PAIRS[0]
NOTE = 'smoke: criteria a to c relaxed, the best eligible winner goes forward'
GATES = 'smoke: the five hard validation gates are off, any candidate with its readings present is eligible'
BOTH = [GATES, NOTE]               # a smoke run's overrides once a stage has picked winners and judged its criteria
_MONTHS = {'winter': 0, 'spring': 90}


# --- Unit: the effective criteria -----------------------------------------------------------

def _result(bills, *, demand_c=1000.0, clamp=0.0, drop=()):
    """A validation result over ``_MONTHS`` whose months bill ``bills`` each, as the runner would report them."""
    summaries = {}
    for (name, _), bill in zip(_MONTHS.items(), bills):
        summary = _summary(bill, demand_c=demand_c, clamp_steps=clamp)
        for key in drop:
            summary.pop(key)
        summaries[name] = summary
    return stages._validation_result(_MONTHS, summaries)


def _comparators(base=1000.0, demand=100.0):
    return {name: base + 10.0 * i for i, name in enumerate(_MONTHS)}, dict.fromkeys(_MONTHS, demand)


def _judge(smoke, result, cfg=CFG):
    bill, demand = _comparators()
    return judge_team_criteria(cfg, smoke, result, comparator_month_c=bill, comparator_demand_c=demand,
                               rules=_rules(smoke))


def test_effective_criteria_are_the_configs_in_a_real_run_and_vacuous_in_smoke():
    # The terms: a real run's are the config's, never more months than scored; a smoke run's are vacuous.
    assert effective_team_terms(CFG, False, 4) == {'min_months_below': 3, 'demand_tolerance_c': 0.5}
    assert effective_team_terms(CFG, False, 2) == {'min_months_below': 2, 'demand_tolerance_c': 0.5}
    assert effective_team_terms(CFG, False, 1) == {'min_months_below': 1, 'demand_tolerance_c': 0.5}
    for months in (1, 2, 4):
        assert effective_team_terms(CFG, True, months) == {'min_months_below': 0, 'demand_tolerance_c': None,
                                                           'relaxed': True}
    # The config is what a real run reads, and a smoke run reads nothing from it.
    tight = dataclasses.replace(CFG, criteria=dataclasses.replace(CFG.criteria, team_min_months_below=2,
                                                                  team_demand_tolerance_c=7.0))
    assert effective_team_terms(tight, False, 4) == {'min_months_below': 2, 'demand_tolerance_c': 7.0}
    assert effective_team_terms(tight, True, 4) == effective_team_terms(CFG, True, 4)
    assert CFG.criteria.team_min_months_below == 3 and CFG.criteria.team_demand_tolerance_c == 0.5

    # A candidate above the comparator in every month, with a higher demand charge and clamp steps.
    worse = _result([1500.0, 1510.0], demand_c=5000.0, clamp=4.0)
    real = _judge(False, worse)
    assert (real.a, real.b, real.c, real.met, real.months_below) == (False, False, False, False, 0)
    bill, demand = _comparators()
    assert real == team_criteria(worse, comparator_month_c=bill, comparator_demand_c=demand, rules=_rules(False),
                                 min_months_below=2, demand_tolerance_c=0.5), 'a real run is team_criteria as is'
    assert 'relaxed' not in real.detail and strict_reading(real) == {'a': False, 'b': False, 'c': False, 'met': False}

    relaxed = _judge(True, worse)
    assert (relaxed.a, relaxed.b, relaxed.c, relaxed.met) == (True, True, True, True)
    assert relaxed.months_below == 0, 'the per-month facts are kept'
    assert relaxed.detail['relaxed'] is True
    assert (relaxed.detail['min_months_below'], relaxed.detail['demand_tolerance_c']) == (0, None)
    assert relaxed.detail['strict'] == {'a': False, 'b': False, 'c': False, 'met': False,
                                        'min_months_below': 2, 'demand_tolerance_c': 0.5}
    assert strict_reading(relaxed) == {'a': False, 'b': False, 'c': False, 'met': False}
    assert [relaxed.detail['months'][m]['below'] for m in _MONTHS] == [False, False]
    assert [relaxed.detail['months'][m]['demand_not_above'] for m in _MONTHS] == [False, False]

    # The same candidate that meets the real criteria meets the relaxed ones, with nothing recorded as lost.
    good = _result([900.0, 910.0], demand_c=100.0)
    assert _judge(False, good).met is True and _judge(True, good).met is True
    assert _judge(True, good).detail['strict']['met'] is True


def test_the_relaxed_criteria_still_need_strict_eligibility_and_months():
    # Strict eligibility is not relaxed: a month that never reported one of its gate readings fails c, and so
    # the winner never goes forward, whatever it bills.
    for key in SOURCE_GATE_KEYS:
        result = _result([1500.0, 1510.0], drop=(key,))
        outcome = _judge(True, result)
        assert (outcome.a, outcome.b, outcome.c, outcome.met) == (True, True, False, False), key
        assert outcome.detail['months']['winter']['strict_eligible'] is False, key
        assert _judge(False, result).c is False, key
    # One month of two missing a reading is enough.
    mixed = _result([1500.0, 1510.0])
    cases = list(mixed.cases)
    broken = dict(cases[1]['summary'])
    broken.pop(SOURCE_GATE_KEYS[0])
    cases[1] = {**cases[1], 'summary': broken}
    assert _judge(True, ValidationResult(event=0, cases=tuple(cases), aggregate=fmv._aggregate_cases(cases))).c is False
    # A result with no months is nothing to judge: nothing holds, relaxed or not.
    empty = ValidationResult(event=0, cases=(), aggregate={})
    for smoke in (False, True):
        outcome = judge_team_criteria(CFG, smoke, empty, comparator_month_c={}, comparator_demand_c={},
                                      rules=_rules(smoke))
        assert (outcome.a, outcome.b, outcome.c, outcome.met) == (False, False, False, False), smoke
    # The comparators must still name the months, in smoke as in a real run.
    bill, demand = _comparators()
    for smoke in (False, True):
        try:
            judge_team_criteria(CFG, smoke, _result([900.0, 910.0]), comparator_month_c={'winter': 1.0},
                                comparator_demand_c=demand, rules=_rules(smoke))
        except ValueError as error:
            assert 'comparator_month_c' in str(error)
        else:
            raise AssertionError('a comparator with the wrong months must be refused')


def test_the_note_is_written_in_smoke_once_and_never_in_a_real_run():
    for smoke in (False, True):
        with _final_rig(smoke=smoke) as rig:
            assert rig.ctx.overrides == []
            note_relaxed_criteria(rig.ctx)
            note_relaxed_criteria(rig.ctx)
            assert rig.ctx.overrides == ([NOTE] if smoke else []), smoke
            assert (NOTE in rig.stream.getvalue()) is smoke
            assert rig.stream.getvalue().count(NOTE) == (1 if smoke else 0)
    assert SMOKE_CRITERIA_NOTE == NOTE
    # The second note, for the relaxed gates, is written the same way and the two do not disturb each other.
    for smoke in (False, True):
        with _final_rig(smoke=smoke) as rig:
            note_relaxed_gates(rig.ctx)
            note_relaxed_gates(rig.ctx)
            assert rig.ctx.overrides == ([GATES] if smoke else []), smoke
            note_relaxed_criteria(rig.ctx)
            assert rig.ctx.overrides == (BOTH if smoke else []), smoke
            assert rig.stream.getvalue().count(GATES) == (1 if smoke else 0)
    assert SMOKE_GATES_NOTE == GATES


# --- Canned runs ----------------------------------------------------------------------------------

def _month(event, bill_c, *, demand_c=1000.0, clamp=0.0, drop=()):
    """A runner's validation report of the one smoke month, winter. The smoke rules let a clamp through, so the
    runner marks it eligible and saves its actors; a report without a gate reading is not eligible."""
    cases = [{'name': 'winter', 'init_day': 0, 'steps': fmv.month_steps(0),
              'summary': _summary(bill_c, demand_c=demand_c, clamp_steps=clamp)}]
    for key in drop:
        cases[0]['summary'].pop(key)
    return {'event': event, 'cases': cases, 'aggregate': fmv._aggregate_cases(cases), 'eligible': not drop}


def _smoke_priors():
    return {1: _seed_plan({1: _month(1, 89500.0), 2: _month(2, 89000.0)}, 2, last_event=2),
            2: _seed_plan({1: _month(1, 89600.0), 2: _month(2, 89200.0)}, 2, last_event=2),
            3: _seed_plan({1: _month(1, 89700.0), 2: _month(2, 89300.0)}, 2, last_event=2)}


def _smoke_team(*, drop=()):
    """Three smoke seeds that all bill above the frozen set, clamp, and (seeds 1 and 2) raise the demand charge.

    Seed 2 holds the lowest bill, at event 1. Every seed's warm-up report reproduces the frozen set.
    """
    warm = {1: _month(1, FROZEN_C)}
    return {
        1: _seed_plan({1: _month(1, FROZEN_C + 800.0, demand_c=1500.0, clamp=3.0, drop=drop),
                       2: _month(2, FROZEN_C + 400.0, demand_c=1500.0, clamp=3.0, drop=drop)}, 2, warmup=warm,
                      last_event=2),
        2: _seed_plan({1: _month(1, FROZEN_C + 150.0, demand_c=1500.0, clamp=3.0, drop=drop)}, 1, warmup=warm,
                      last_event=2),
        3: _seed_plan({1: _month(1, FROZEN_C + 900.0, clamp=3.0, drop=drop)}, 1, warmup=warm, last_event=2),
    }


def _real_team():
    """The same bills in a real run's four months, with no clamp and the frozen demand charge: only a fails."""
    warm = {event: _stage_report(event, FROZEN_C) for event in (1, 2)}
    return {
        1: _seed_plan({1: _stage_report(1, FROZEN_C + 800.0), 2: _stage_report(2, FROZEN_C + 400.0)}, 2, warmup=warm),
        2: _seed_plan({1: _stage_report(1, FROZEN_C + 150.0)}, 1, warmup=warm),
        3: _seed_plan({1: _stage_report(1, FROZEN_C + 900.0)}, 1, warmup=warm),
    }


@contextlib.contextmanager
def _run(*, smoke, team, through, final_stage=False, bases=None, demands=None):
    """A canned run of the real stages from the baselines through ``through``, then the final stage when asked.

    The CLI makes smoke imply ``--continue-on-unready-prior``, so a smoke context has it. Yields ``(rig, ctx)``.
    """
    with _final_rig(smoke=smoke) as rig:
        rig.ctx.continue_on_unready_prior = smoke
        rig.bases.update(bases or {})
        rig.demands.update(demands or {})
        for prior in PRIORS:
            rig.ws.set_plan(f'prior-{prior}', _smoke_priors() if smoke else _prior_plan())
        for name in PAIRS:
            rig.ws.set_plan(name, team)
        rig.ws.set_plan('joint', team)
        ctx = rig.ctx
        run_stages(ctx, build_training_stages(ctx), from_stage=None, until_stage=through)
        if final_stage:
            FinalStage().run(ctx)
        yield rig, ctx


def _table_row(out, banner, seed):
    block = out[out.index(banner):]
    for line in block.splitlines()[2:6]:
        cells = line.split()
        if cells and cells[0] == str(seed):
            return cells
    raise AssertionError(f'no row for seed {seed} under {banner}')


def _origins(refs):
    return {agent: (data['origin_stage'], data['seed'], data['event']) for agent, data in refs.items()}


# --- A smoke pair stage ----------------------------------------------------------------------------

def test_a_smoke_pair_stage_takes_the_best_eligible_winner_forward_and_a_real_one_still_carries_the_incoming_pair():
    with _run(smoke=True, team=_smoke_team(), through=PAIRS[1]) as (rig, ctx):
        record = rig.selection(FIRST_PAIR)
        assert record['smoke'] is True
        assert record['outcome'] == 'headline' and record['carry'] == 'headline'
        # The winner is still chosen by the existing ordering: the lowest bill of the seeds' own winners.
        assert (record['headline']['seed'], record['headline']['event']) == (2, 1), record['headline']
        assert [record['run_winners'][str(seed)]['event'] for seed in (1, 2, 3)] == [2, 1, 1]
        # Its two actors go forward as new actors that name this stage, seed and event.
        assert _origins(record['carried']) == {'agent_ls': (FIRST_PAIR, 2, 1), 'agent_bat': (FIRST_PAIR, 2, 1)}
        assert record['carried'] != record['incoming']
        assert record['replay'] == {'exact': True, 'checked': 3}
        assert record['selection_readout']['seed'] == 2 and record['selection_readout']['event'] == 1
        assert record['overrides'] == BOTH
        # Each seed's criteria are the relaxed ones, with the real reading kept under strict.
        for seed in ('1', '2', '3'):
            criteria = record['seeds'][seed]['criteria']
            assert (criteria['a'], criteria['b'], criteria['c'], criteria['met']) == (True, True, True, True), seed
            assert criteria['detail']['relaxed'] is True and criteria['months_below'] == 0
            assert criteria['detail']['strict']['a'] is False and criteria['detail']['strict']['c'] is False
            assert criteria['detail']['strict']['met'] is False
        assert record['seeds']['2']['criteria']['detail']['strict']['b'] is False
        assert record['seeds']['3']['criteria']['detail']['strict']['b'] is True
        assert [record['run_winners'][s]['met'] for s in ('1', '2', '3')] == [True, True, True]
        assert record['comparator']['min_months_below'] == 0 and record['comparator']['demand_tolerance_c'] is None
        assert record['comparator']['relaxed'] is True
        # The next stage starts from the carried actors, and its own headline goes forward again.
        second = rig.selection(PAIRS[1])
        assert second['incoming']['agent_ls'] == record['carried']['agent_ls']
        assert second['carry'] == 'headline' and second['overrides'] == BOTH
        assert _origins(second['carried']) == {'agent_ls': (PAIRS[1], 2, 1), 'agent_dc': (PAIRS[1], 2, 1)}
        # A resumed smoke run keeps writing the note: a finished stage folds its record's overrides back in.
        ctx.overrides.clear()
        assert PairStage(('workload', 'battery')).done(ctx) is True and ctx.overrides == BOTH

        out = rig.stream.getvalue()
        banner = '════ pair/workload-battery · happo · selection'
        assert _table_row(out, banner, 1)[-2:] == ['above', 'relaxed']
        assert _table_row(out, banner, 2)[-2:] == ['above', 'relaxed']
        assert _table_row(out, banner, 3)[-2:] == ['ok', 'relaxed']
        assert _table_row(out, banner, 2)[4] == '0/1'
        assert 'headline s2 e1 · criteria relaxed for smoke · replay exact 3/3' in out
        assert '  goes forward: workload v1 and battery v1, both from s2 e1\n' in out
        assert '  goes forward: workload v2 and cooling v1, both from s2 e1\n' in out
        assert out.count(NOTE) == 1
        assert 'criteria met' not in out, 'no claim that the real criteria were met'

    # The same bills in a real run: criterion a fails in every seed, so nothing is eligible and the incoming pair
    # goes forward, as it always did. No note, and the real terms in the comparator.
    with _run(smoke=False, team=_real_team(), through=PAIRS[1]) as (rig, ctx):
        record = rig.selection(FIRST_PAIR)
        assert record['smoke'] is False and record['overrides'] == []
        assert record['outcome'] == 'no eligible winner' and record['carry'] == 'incoming'
        assert record['carried'] == record['incoming'] and record['headline'] is None
        assert [record['run_winners'][s]['met'] for s in ('1', '2', '3')] == [False, False, False]
        assert [record['run_winners'][s]['a'] for s in ('1', '2', '3')] == [False, False, False]
        assert [record['run_winners'][s]['b'] for s in ('1', '2', '3')] == [True, True, True]
        assert record['comparator']['min_months_below'] == 3 and record['comparator']['demand_tolerance_c'] == 0.5
        assert 'relaxed' not in record['comparator']
        assert all('relaxed' not in record['seeds'][s]['criteria']['detail'] for s in ('1', '2', '3'))
        assert rig.ctx.overrides == [] and NOTE not in rig.stream.getvalue() and GATES not in rig.stream.getvalue()
        out = rig.stream.getvalue()
        assert 'no eligible winner: no seed meets criteria a to c against the frozen incoming pair' in out
        assert 'goes forward: workload prior and battery prior, the incoming pair unchanged' in out


def test_a_smoke_pair_stage_with_no_strictly_eligible_event_still_carries_the_incoming_pair():
    # Relaxing the criteria does not relax strict eligibility: with no gate reading in any month there is no winner.
    with _run(smoke=True, team=_smoke_team(drop=(SOURCE_GATE_KEYS[0],)), through=FIRST_PAIR) as (rig, ctx):
        record = rig.selection(FIRST_PAIR)
        assert record['outcome'] == 'no eligible winner' and record['carry'] == 'incoming'
        assert record['carried'] == record['incoming'] and record['headline'] is None
        assert record['run_winners'] == {} and record['replay'] == {'exact': True, 'checked': 0}
        assert record['overrides'] == BOTH, 'the stage still picked winners and judged its criteria relaxed'
        out = rig.stream.getvalue()
        assert ('no eligible winner: no seed has a strictly eligible event, and criteria a to c are relaxed '
                'in smoke') in out
        assert 'meets criteria a to c' not in out


# --- A smoke joint stage and the final stage ------------------------------------------------------------

def test_a_smoke_joint_stage_gets_a_headline_and_the_final_stage_scores_the_joint_arm():
    # The final scorer bills the joint arm above the chain trio and raises its demand charge, so the real criteria
    # fail in a and b on the rehearsal month.
    bases = {('joint', 'rehearsal'): 88000.0}
    demands = {('joint', 'rehearsal'): 1500.0}
    with _run(smoke=True, team=_smoke_team(), through='joint', bases=bases, demands=demands) as (rig, ctx):
        joint = rig.selection('joint')
        assert joint['outcome'] == 'headline' and joint['smoke'] is True
        assert (joint['headline']['seed'], joint['headline']['event']) == (2, 1)
        assert _origins(joint['headline_actors']) == {agent: ('joint', 2, 1)
                                                      for agent in ('agent_ls', 'agent_dc', 'agent_bat')}
        assert joint['overrides'] == BOTH and joint['replay'] == {'exact': True, 'checked': 3}
        assert joint['comparator']['min_months_below'] == 0 and joint['comparator']['relaxed'] is True
        for seed in ('1', '2', '3'):
            criteria = joint['seeds'][seed]['criteria']
            assert (criteria['a'], criteria['b'], criteria['c'], criteria['met']) == (True, True, True, True)
            assert criteria['detail']['strict']['met'] is False
        assert 'headline s2 e1 · criteria relaxed for smoke · replay exact 3/3' in rig.stream.getvalue()

        # The final stage's arms now hold the joint arm, in the rehearsal set only: no test month, no second set.
        arms = {arm.name: arm for arm in final_arms(ctx)}
        assert 'joint' in arms and arms['joint'].kind == 'joint'
        assert _origins({a: ref.to_json() for a, ref in arms['joint'].actors.items()}) == _origins(
            joint['headline_actors'])
        assert list(final._sets(ctx)) == ['rehearsal']

        FinalStage().run(ctx)
        verdict = rig.verdicts('rehearsal')
        assert verdict['smoke'] is True and verdict['set'] == 'rehearsal' and list(verdict['months']) == ['winter']
        assert 'joint' in verdict['arms'] and verdict['joint']['arm'] == 'joint'
        assert verdict['joint']['outcome'] == 'headline'
        assert verdict['overrides'] == BOTH
        criteria = verdict['joint']['criteria']
        assert (criteria['a'], criteria['b'], criteria['c'], criteria['met']) == (True, True, True, True)
        assert criteria['months_below'] == 0 and criteria['detail']['relaxed'] is True
        assert criteria['detail']['strict'] == {'a': False, 'b': False, 'c': True, 'met': False,
                                                'min_months_below': 1, 'demand_tolerance_c': 0.5}
        assert verdict['joint']['comparator']['min_months_below'] == 0
        assert verdict['joint']['comparator']['demand_tolerance_c'] is None
        assert verdict['joint']['comparator']['relaxed'] is True
        out = rig.stream.getvalue()
        assert 'rehearsal: joint criteria relaxed for smoke against the frozen chain trio, 0 months below' in out
        assert 'joint criteria a to c against' not in out and 'criteria met' not in out
        assert 'the joint arm is left out' not in out

    # A real run whose joint stage found no winner leaves the joint arm out, as it always did.
    with _run(smoke=False, team=_real_team(), through='joint', final_stage=True) as (rig, ctx):
        joint = rig.selection('joint')
        assert joint['outcome'] == 'no eligible winner' and joint['overrides'] == []
        assert 'joint' not in {arm.name for arm in final_arms(ctx)}
        for set_name in ('heldout', 'viewed'):
            verdict = rig.verdicts(set_name)
            assert verdict['overrides'] == [] and verdict['joint']['criteria'] is None
            assert verdict['joint']['comparator']['min_months_below'] == 3
            assert verdict['joint']['comparator']['demand_tolerance_c'] == 0.5
            assert 'relaxed' not in verdict['joint']['comparator']
        assert 'joint: no eligible winner, so the joint arm is left out' in rig.stream.getvalue()


def test_the_final_stage_notes_the_relaxation_in_its_own_verdicts():
    # Canned prior, pair and joint records none of which carries the note: the final stage's verdicts judge the
    # joint arm under the relaxed criteria, so they say so themselves.
    with _final_rig(smoke=True) as rig:
        _setup(rig)
        assert rig.ctx.overrides == []
        FinalStage().run(rig.ctx)
        verdict = rig.verdicts('rehearsal')
        assert verdict['overrides'] == BOTH
        assert verdict['joint']['criteria']['detail']['relaxed'] is True
        assert verdict['joint']['comparator']['min_months_below'] == 0
        assert verdict['joint']['comparator']['relaxed'] is True


def test_the_smoke_report_prints_the_relaxed_criteria_and_never_claims_the_real_ones():
    bases = {('joint', 'rehearsal'): 88000.0}
    demands = {('joint', 'rehearsal'): 1500.0}
    with _run(smoke=True, team=_smoke_team(), through='joint', final_stage=True, bases=bases,
              demands=demands) as (rig, ctx):
        text = build_report(ctx)
        _assert_style(text, 'the smoke report')
        # No sentence says the real criteria were met, and none says they were not judged against a real bar.
        for claim in ('meets criteria a to c', 'does not meet criteria a to c', 'criteria met', 'No seed met criteria'):
            assert claim not in text, claim
        # The Overrides section shows the note, once.
        _, overrides = _section(text, 'Overrides')
        assert f'- {NOTE}' in overrides and sum(NOTE in line for line in overrides) == 1
        # The relaxed gates are said too, once, ahead of the criteria, where the first stage that used them wrote it.
        assert f'- {GATES}' in overrides and sum(GATES in line for line in overrides) == 1
        assert [line for line in overrides if line.startswith('- ')] == [f'- {GATES}', f'- {NOTE}']
        outcome = '\n'.join(_section(text, 'Outcome')[1])
        assert 'override' in outcome and 'Read the Overrides section' in outcome
        # The joint headline, in the rehearsal section: what it is, and what the real criteria would have read.
        assert ('The joint headline is the best eligible winner under the relaxed smoke criteria against the frozen '
                'chain trio, with 0 of 1 months below. Under the real criteria a to c, it would fail a and b.') in text
        assert 'A smoke run does not judge criteria a and b.' in text
        # The per-seed table says so for every pair and joint row, and keeps the definition of the real criteria.
        winners = '\n'.join(_section(text, 'Per-seed winners')[1])
        assert 'a the one month bill is below it with enough months below' in winners
        assert 'This is a smoke run, so criteria a and b are not judged' in winners
        rows = [line for line in winners.splitlines() if line.startswith('| pair-') or line.startswith('| joint')]
        assert len(rows) == 12, rows
        assert all('smoke criteria relaxed, eligible' in row for row in rows), rows
        # The pair chain block names the headline each pair stage carried.
        pair = '\n'.join(_section(text, 'Pair chain')[1])
        assert pair.count('carried its headline.') == 3 and 'Headline: seed 2 event 1.' in pair

    # A smoke pair stage with nothing eligible says why, without claiming a real criterion failed.
    with _run(smoke=True, team=_smoke_team(drop=(SOURCE_GATE_KEYS[0],)), through=FIRST_PAIR) as (rig, ctx):
        pair = '\n'.join(_section(build_report(ctx), 'Pair chain')[1])
        assert 'No seed had a strictly eligible event, and a smoke run relaxes criteria a to c' in pair
        assert 'No seed met criteria a to c' not in pair


# --- Real runs are what they were -------------------------------------------------------------------

# SHA-256 of each normalized artifact of two canned real runs, taken from the code as it was before this change.
# Normalized: the workspace folder name, the HARL run folders' time stamps and every 64 digit hash are masked.
# Re-pinned in the final fix wave for ten artifacts, the pair and joint records and the reports: the canned scorer's
# frozen pair and frozen chain trio figures now equal the transfer-gate stub's, which the stages check to the cent.
# With the old canned figures and that check off, all 22 artifacts of the wave's code hashed to the earlier pins.
_OLD = {
    'meets': {
        'console': '647f014fea46017f0da27a759a5d9ffcb7f6eb0b6609f80706b9cec7b675aa58',
        'report': 'c96f45402650d68f564678859e6baa9280ce6d97b7b865cd7375a243b450d171',
        'stages/final/verdicts-heldout.json': 'c74202e2ba73b9cefbdcd8e18dab8340205b5e1f4d0a8ab6de9a2b8bcae464a7',
        'stages/final/verdicts-viewed.json': '93d80a0080fd461275ad7d0058ee79fbb655bc7b90c6ed37d3d8d350731d05e6',
        'stages/joint/selection.json': '455a9d246f08ef3eb12bb9064136978274decb2eea94240c6c628562f9cee6c9',
        'stages/pair-cooling-battery/selection.json':
            '57b1495bf458e03793fe54992b16e89222f730daa6d698f06627ca8291570a9b',
        'stages/pair-workload-battery/selection.json':
            'e76e9e80cd8f27eb1a64333a2fb3bc244adcf53e7a37fcc0506ac9ed0b4e2dee',
        'stages/pair-workload-cooling/selection.json':
            'ec2f9a936622e53a397ee70afee5451784003316438fbc3a91334f1bd272afb3',
        'stages/prior-battery/selection.json': '3e8847ddf23e100845d358260a55bc5bb6d8e08bad8a387c00181f2f3ac1c213',
        'stages/prior-cooling/selection.json': '3153222d831334885114ee297639d7a4c11feeda55e398f017af137b8f6e5e28',
        'stages/prior-workload/selection.json': 'ad5416e29dc5798cf292fe70fe59580c2f71f1eec8b5473ccb850c18a7e9e52a',
    },
    'carries': {
        'console': '00af7254c7fcdc8bf56e59171b29cf631c3471fc05e666708859d0a64f66319c',
        'report': '760db775644450b03a10038486f1d0282a9face058f12672638866639a52bfe9',
        'stages/final/verdicts-heldout.json': 'ef1b6bb8704f32af09d4aacd19b0652b09fae38a903743125a628783f97f023b',
        'stages/final/verdicts-viewed.json': '77524871163821ae852eeb16af92e405c521279ef984c731d4b0c339866272f5',
        'stages/joint/selection.json': 'afbc6aadba126178cbf970420ecbf41999b2dc695dfcc20d284317bf2bd14d7a',
        'stages/pair-cooling-battery/selection.json':
            'da49e0752f08526b1a8d71553429a8f67f377e743e0a6791d730887a84776a19',
        'stages/pair-workload-battery/selection.json':
            'e76e9e80cd8f27eb1a64333a2fb3bc244adcf53e7a37fcc0506ac9ed0b4e2dee',
        'stages/pair-workload-cooling/selection.json':
            'eda0f46597d18d8de82b41ee913f1d355c30fe9598df4192af7a7c7e1c4e28b7',
        'stages/prior-battery/selection.json': '3e8847ddf23e100845d358260a55bc5bb6d8e08bad8a387c00181f2f3ac1c213',
        'stages/prior-cooling/selection.json': '3153222d831334885114ee297639d7a4c11feeda55e398f017af137b8f6e5e28',
        'stages/prior-workload/selection.json': 'ad5416e29dc5798cf292fe70fe59580c2f71f1eec8b5473ccb850c18a7e9e52a',
    },
}
_REAL_VARIANTS = {
    'meets': {},                                       # every pair and the joint stage meet criteria a to c
    'carries': {'pairs': {'pair-workload-cooling': NO_WINNER}, 'joint_plan': _joint_plan(fail_all=True)},
}


def _normalized(text, workspace):
    text = text.replace(workspace, 'WS')
    text = re.sub(r'seed-\d{5}-\d{4}(?:-\d{2}){5}', 'seed-N-TS', text)
    return re.sub(r'[0-9a-f]{64}', 'SHA', text)


def _without_plant_disclosure(text):
    """The report as it was before it said how the facility is cooled, the one line the hashes below predate.

    The report now ends with a sentence picked from the run's cooling plant. It is pinned in
    ``test_pipeline_report.py``; leaving it out here keeps this test about what it was written for, that nothing else
    in a real run's report moved.
    """
    line = f'- {AIR_COOLED_DISCLOSURE}\n'
    assert text.count(line) == 1, 'the canned real run is the shipped air-cooled plant'
    return text.replace(line, '')


def _real_artifacts(**kwargs):
    """Every stage record, both verdicts, the report and the terminal of one canned real run, normalized."""
    with _full_run(**kwargs) as (rig, ctx):
        workspace = rig.ws.base.name
        stage_dir = ctx.algo_dir / 'stages'
        paths = sorted(stage_dir.glob('*/selection.json')) + sorted((stage_dir / 'final').glob('verdicts-*.json'))
        found = {path.relative_to(ctx.algo_dir).as_posix(): _normalized(path.read_text(encoding='utf-8'), workspace)
                 for path in paths}
        found['report'] = _normalized(_without_plant_disclosure(build_report(ctx)), workspace)
        found['console'] = _normalized(rig.stream.getvalue(), workspace)
        return found


def test_real_run_records_report_and_terminal_are_byte_identical_to_the_old_code():
    for variant, kwargs in _REAL_VARIANTS.items():
        found = _real_artifacts(**kwargs)
        assert sorted(found) == sorted(_OLD[variant]), (variant, sorted(found))
        for name, text in found.items():
            digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
            assert digest == _OLD[variant][name], f'{variant} {name} changed in a real run'
        # The new words never reach a real run.
        joined = '\n'.join(found.values())
        for word in ('relaxed', 'smoke:', NOTE):
            assert word not in joined, (variant, word)


# --- Every reader goes through the one place ------------------------------------------------------------

def test_no_reader_bypasses_the_effective_criteria():
    sources = {path.name: path.read_text(encoding='utf-8') for path in sorted((ROOT / 'pipeline').glob('*.py'))}
    calls = re.compile(r'(?<![\w.])team_criteria\(')
    holders = {name for name, text in sources.items() if calls.search(text)}
    assert holders == {'selection.py', 'stages.py'}, f'team_criteria is called outside the one place: {holders}'
    assert len(calls.findall(sources['stages.py'])) == 1, 'stages.py calls team_criteria in judge_team_criteria only'
    body = sources['stages.py'][sources['stages.py'].index('def judge_team_criteria('):]
    assert calls.search(body[:body.index('\ndef strict_reading(')]), 'the one call is inside judge_team_criteria'
    for term in ('team_min_months_below', 'team_demand_tolerance_c'):
        holders = {name for name, text in sources.items() if term in text}
        assert holders == {'config.py', 'stages.py'}, f'{term} is read outside the one place: {holders}'
    holders = {name for name, text in sources.items() if '_months_below_needed(' in text}
    assert holders == {'stages.py'}, holders
    # The readers named by the ruling use the helpers.
    assert 'judge_team_criteria(' in sources['final.py'] and 'effective_team_terms(' in sources['final.py']
    assert 'note_relaxed_criteria(' in sources['final.py']
    judge = sources['stages.py'][sources['stages.py'].index('def _judge_team('):]
    judge = judge[:judge.index('\ndef _criteria_entries(')]
    assert 'judge_team_criteria(' in judge and 'note_relaxed_criteria(' in judge and 'effective_team_terms(' in judge


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
