"""Selection for the pipeline's stages: run winners, the prior bar, team criteria and replay.

``pipeline/selection.py`` ranks a run's validation events under strict eligibility (D4),
judges a prior's winner against its bar, picks one winner across seeds, judges a pair or
joint winner against its frozen comparator (criteria a to c), checks that the warm-up
reports reproduce that comparator, and names every key where a replay differs.

Two tests reproduce locked A10 selections from read-only copies of the lab records: C1,
the cooling prior (seed 1 event 9, prior ready under a $736,045.88 ceiling), and C2, the
joint fine-tune (seed 1 event 4 at $743,549.15, meets criteria). Each fixture's SHA-256 is
checked against ``tests/fixtures/pipeline/SOURCES.json`` before it is read. The other
tests pin the strict rerank, the tie-break order, the export byte check, the bar's
boundary and its per-month strict eligibility, criteria a to c at their edges, the event
schedule and the replay lines, on small hand-built reports.
"""
import hashlib
import json
import math
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc.fixed_month_validation import ValidationResult
from harl.utils.validation_scalars import SOURCE_GATE_KEYS
from pipeline.config import StageBudget
from pipeline.selection import (
    ExportMismatch,
    RunWinner,
    across_seeds,
    candidate_events,
    check_export_matches_event,
    load_validation_report,
    prior_bar,
    replay_mismatches,
    team_criteria,
    warmup_reproduces,
    warmup_updates_validated,
    within_run,
)

_FIXTURES = _REPO_ROOT / 'tests' / 'fixtures' / 'pipeline'
_RECORDS = 'results/matched-evaluations/'
_RUNS = 'results/sustaindc/montreal/happo/'
_VALIDATION = ('winter', 'spring', 'summer', 'autumn')
_PRIOR_BAR_FRACTION = 0.001
# The configured validation months, label to init day, as pipeline.stages._stage_months gives them.
_MONTHS = {case.name: case.init_day for case in fmv.DEFAULT_CASES}
# The fixed-month rules the pipeline writes into every seed config (pipeline/config.py
# _validation_block): the four zero gates on, no cap on the battery refill.
_RULES = {
    'require_zero_queue_overflow': True,
    'require_zero_overdue_steps': True,
    'require_zero_thermal_clamp_steps': True,
    'require_zero_capacity_exceeded_steps': True,
    'max_terminal_soc_restore_grid_kwh': None,
}


# --- Fixtures -----------------------------------------------------------------

@lru_cache(maxsize=None)
def _sources():
    return json.loads((_FIXTURES / 'SOURCES.json').read_text(encoding='utf-8'))


def _lab(rel):
    """The path of a lab fixture, once its SHA-256 equals the one SOURCES.json holds."""
    path = _FIXTURES / 'lab' / rel
    expected = _sources()[rel]['sha256']
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise AssertionError(f'fixture {rel} hashes to {actual}, SOURCES.json says {expected}; '
                             'recopy it from the lab, never repair it in place')
    return path


def _fixture(name):
    return json.loads(_lab(_RECORDS + name).read_text(encoding='utf-8'))


def _reports(study, seed, kind):
    """Every fixture report in one run's ``candidates`` or ``warmup`` folder, in event order."""
    prefix = f'{_RUNS}a10-{study}-happo-s{seed}/'
    rels = [rel for rel in _sources() if rel.startswith(prefix) and f'/models/{kind}/event-' in rel]
    return sorted((load_validation_report(_lab(rel)) for rel in rels), key=lambda report: report.event)


def _c1_reports():
    return {seed: _reports('c1', seed, 'candidates') for seed in (1, 2, 3)}


def _a10_rules():
    """The rules C1 and C2 judged under, a9-step1's RULES, as the C2 transfer gate records them."""
    return _fixture('a10-c2-transfer-gate-seed102.json')['protocol_rules']


def _c0_validation_c():
    """C0's validation sum, read as ``c0_figures`` reads it at a10-c1-selection.py:123-150."""
    months = _fixture('a10-physics-baseline-seed102.json')['p3']['setpoints']['15']['months']
    return math.fsum(months[name]['bill_c'] for name in _VALIDATION)


def _noop_validation_c():
    noop = _fixture('a10-physics-baseline-seed102.json')['p1']['arms']['noop']
    return math.fsum(noop[name]['physics_c'] for name in _VALIDATION)


def _record_headline_bill_c(record):
    return record['headline']['validation']['adjusted_bill_sum_c']


def _record_ceiling_c(record):
    return record['c0']['prior_ready_max_c']


def _select_c1(reports_by_seed, *, rule_pairing_c, all_noop_c):
    """Each run's winner, the prior bar on each, then the headline among the winners that meet it."""
    rules = _a10_rules()
    winners, bars = [], {}
    for seed, reports in reports_by_seed.items():
        winner = within_run(seed, reports, rules, months=_MONTHS)
        if winner is not None:
            winners.append(winner)
            bars[seed] = prior_bar(winner, rule_pairing_c=rule_pairing_c, all_noop_c=all_noop_c,
                                   fraction=_PRIOR_BAR_FRACTION, rules=rules, months=_MONTHS)
    head = across_seeds(winners, lambda winner: bars[winner.seed].met)
    if head is None:
        return None
    return SimpleNamespace(seed=head.seed, event=head.event, bill_c=head.bill_c, bar=bars[head.seed])


# --- Hand-built reports ---------------------------------------------------------

def _month(case, bill_c, peak_kw, demand_c, clamp_steps, overrides, drop):
    """One validator month, as fmv builds it: every gate zero but the CRAC clamp, then ``overrides``
    set and ``drop`` removed, so a dropped source reading still leaves fmv's 0.0 copy behind."""
    summary = {
        'episode/tariff/cost/total_c': bill_c,
        'episode/tariff/cost/demand_increment_c': demand_c,
        'episode/terminal/soc_restore_grid_kwh': 0.0,
        'episode/terminal/soc_restore_cost_c': 0.0,
        'grid_peak_kw': peak_kw,
        **{key: 0.0 for key in SOURCE_GATE_KEYS},
        'episode/thermal/crac_clamp_steps': clamp_steps,
    }
    summary['episode/service/queue_overflow_forced_steps'] = summary['episode/workload/queue_overflow_forced_tasks']
    summary['episode/service/overdue_steps'] = summary['episode/sla/overdue_task_steps']
    summary['episode/thermal/clamp_steps'] = summary['episode/thermal/crac_clamp_steps']
    summary['episode/thermal/capacity_exceeded_steps'] = summary['episode/thermal/cooling_capacity_exceeded_steps']
    summary.update(overrides)
    for key in drop:
        summary.pop(key)
    return {'name': case.name, 'init_day': case.init_day, 'steps': fmv.month_steps(case.init_day), 'summary': summary}


def _report(event, bills_c, *, peaks_kw=(5000.0,) * 4, demands_c=(0.0,) * 4, clamps=(0.0,) * 4, overrides=None,
            drop=None):
    """A four-month report. ``overrides`` maps a month name to summary values it sets, and
    ``drop`` to the summary keys it leaves out."""
    overrides, drop = overrides or {}, drop or {}
    cases = tuple(_month(case, bill, peak, demand, clamp, overrides.get(case.name, {}), drop.get(case.name, ()))
                  for case, bill, peak, demand, clamp
                  in zip(fmv.DEFAULT_CASES, bills_c, peaks_kw, demands_c, clamps))
    return ValidationResult(event=event, cases=cases, aggregate=fmv._aggregate_cases(list(cases)))


# One forced queue overflow, as the source reading and as fmv's copy: an ineligible month with zero clamps.
_OVERFLOW = {'episode/workload/queue_overflow_forced_tasks': 1.0, 'episode/service/queue_overflow_forced_steps': 1.0}


def _winner(seed, event, bill_c, peak_kw):
    return RunWinner(seed=seed, event=event, bill_c=bill_c, max_peak_kw=peak_kw,
                     result=_report(event, [bill_c / 4] * 4, peaks_kw=(peak_kw,) * 4))


def _expect_mismatch(run, event, *names):
    try:
        check_export_matches_event(run, event)
    except ExportMismatch as error:
        for name in names:
            assert name in str(error), f'{name} is not named in: {error}'
        return str(error)
    raise AssertionError(f'event {event}: the byte check passed')


# --- Tests --------------------------------------------------------------------

def test_reproduces_c1_selection():
    record = _fixture('a10-c1-selection-seed102.json')
    reports_by_seed = _c1_reports()
    outcome = _select_c1(reports_by_seed, rule_pairing_c=_c0_validation_c(), all_noop_c=_noop_validation_c())
    assert (outcome.seed, outcome.event) == (1, 9)
    assert outcome.bill_c == _record_headline_bill_c(record)
    assert outcome.bar.ceiling_c == _record_ceiling_c(record)       # $736,045.88 in the record
    assert round(outcome.bar.ceiling_c / 100, 2) == 736045.88
    assert outcome.bar.met is True                                   # prior ready
    assert outcome.bar.reasons == ()
    assert (record['headline']['seed'], record['headline']['event'], record['outcome']) == (1, 9, 'prior ready')

    # Every candidate the record scored, judged alone: eligible or not, its bill and peak, prior ready or not.
    rules = _a10_rules()
    for seed, reports in reports_by_seed.items():
        entry = record['runs'][str(seed)]
        assert [report.event for report in reports] == entry['events_in_manifest']
        assert within_run(seed, reports, rules, months=_MONTHS).event == entry['winner_event']
        scored = {candidate['event']: candidate for candidate in entry['candidates']}
        for report in reports:
            recorded = scored[report.event]
            alone = within_run(seed, [report], rules, months=_MONTHS)
            assert (alone is not None) == recorded['runner_eligible']
            ready = alone is not None and prior_bar(
                alone, rule_pairing_c=_c0_validation_c(), all_noop_c=_noop_validation_c(),
                fraction=_PRIOR_BAR_FRACTION, rules=rules, months=_MONTHS).met
            assert ready == recorded['prior_ready'], (seed, report.event)
            if alone is not None:
                assert alone.bill_c == recorded['adjusted_bill_sum_c']
                assert alone.max_peak_kw == recorded['max_grid_peak_kw']


def test_warmup_events_never_candidates():
    assert candidate_events(120, 10, 20) == list(range(1, 11))
    assert warmup_updates_validated(120, 10, 20) == [10, 20]
    # A prior has no warm-up; a warm-up that ends between validations leaves the next one a candidate.
    assert candidate_events(100, 10, 0) == list(range(1, 11))
    assert warmup_updates_validated(100, 10, 0) == []
    assert candidate_events(120, 10, 15) == list(range(1, 12))
    assert warmup_updates_validated(120, 10, 15) == [10]
    # The last candidate event is the one the config's budget names.
    budget = StageBudget(updates=120, n_rollout_threads=16, episode_length=1024, eval_every_updates=10,
                         retain_top_k=5, warmup_updates=20)
    assert candidate_events(120, 10, 20)[-1] == budget.last_event


def test_reproduces_c2_selection():
    record = _fixture('a10-c2-selection-seed102.json')
    gate = _fixture('a10-c2-transfer-gate-seed102.json')
    baseline = _fixture('a10-physics-baseline-seed102.json')
    rules = gate['protocol_rules']
    comparator_month_c = {name: gate['months'][name]['frozen_trio']['adjusted_bill_c'] for name in _VALIDATION}
    # As a8_alone_demand reads it, a10-c2-transfer-gate.py:466-468.
    comparator_demand_c = {name: float(baseline['results']['p1_physics']['a8_alone'][name]['figures']['demand_c'])
                           for name in _VALIDATION}

    def judge(result):
        return team_criteria(result, comparator_month_c=comparator_month_c,
                             comparator_demand_c=comparator_demand_c, rules=rules)

    winners, judged = [], {}
    for seed in (1, 2, 3):
        entry = record['runs'][str(seed)]
        warmup = _reports('c2', seed, 'warmup')
        assert [report.event for report in warmup] == [1, 2]
        assert warmup_reproduces(warmup, comparator_month_c) is True
        reports = _reports('c2', seed, 'candidates')
        assert [report.event for report in reports] == entry['events_in_manifest']
        scored = {candidate['event']: candidate for candidate in entry['candidates']}
        for report in reports:
            outcome, recorded = judge(report), scored[report.event]
            assert {'a': outcome.a, 'b': outcome.b, 'c': outcome.c} == recorded['criteria'], (seed, report.event)
            assert outcome.met == recorded['meets_criteria']
            assert outcome.months_below == recorded['months_below_frozen_trio']
        winner = within_run(seed, reports, rules, months=_MONTHS)
        assert (None if winner is None else winner.event) == entry['winner_event']
        if winner is not None:
            winners.append(winner)
            judged[seed] = judge(winner.result)

    head = across_seeds(winners, lambda winner: judged[winner.seed].met)
    met = head is not None
    if head is None:  # C2's rule: with no winner meeting the criteria, the lowest-bill winner is the headline
        head = across_seeds(winners, lambda winner: True)
    assert ('meets criteria' if met else 'does not meet criteria') == record['outcome'] == 'meets criteria'
    headline = record['headline']
    assert (head.seed, head.event) == (headline['seed'], headline['event']) == (1, 4)
    assert head.bill_c == headline['validation']['adjusted_bill_sum_c']
    assert round(head.bill_c / 100, 2) == 743549.15
    criteria = judged[head.seed]
    assert {'a': criteria.a, 'b': criteria.b, 'c': criteria.c} == headline['validation']['criteria']
    assert criteria.detail['bill_c'] == headline['validation']['adjusted_bill_sum_c']
    assert criteria.detail['comparator_c'] == record['frozen_trio']['adjusted_bill_sum_c']
    for name in _VALIDATION:
        month, recorded = criteria.detail['months'][name], headline['validation']['months'][name]
        assert month['bill_c'] == recorded['adjusted_bill_c']
        assert month['comparator_c'] == recorded['frozen_trio_adjusted_bill_c']
        assert month['below'] is recorded['below_frozen_trio']
        assert month['demand_c'] == recorded['demand_c']
        assert month['comparator_demand_c'] == recorded['a8_alone_demand_c']

    # The warm-up rule's edges: within $1 passes, beyond it fails, and so does a month the comparator lacks.
    warmup = _reports('c2', 1, 'warmup')
    assert warmup_reproduces(warmup, {**comparator_month_c, 'summer': comparator_month_c['summer'] + 99.0})
    assert not warmup_reproduces(warmup, {**comparator_month_c, 'summer': comparator_month_c['summer'] + 101.0})
    assert not warmup_reproduces(warmup, {name: comparator_month_c[name] for name in _VALIDATION[:3]})


def test_strict_rerank_drops_winner_with_missing_key():
    best = _report(1, [100.0] * 4, drop={'summer': ('episode/thermal/crac_clamp_steps',)})
    runner_up = _report(2, [101.0] * 4)
    # fmv alone reads the missing reading as a pass, so it would keep event 1.
    assert fmv.eligible(best, _RULES) is True
    assert fmv.select_best([best, runner_up], _RULES).event == 1
    winner = within_run(7, [best, runner_up], _RULES, months=_MONTHS)
    assert (winner.seed, winner.event, winner.bill_c, winner.max_peak_kw) == (7, 2, 404.0, 5000.0)
    assert winner.result is runner_up
    assert within_run(7, [best], _RULES, months=_MONTHS) is None


def test_tie_break_order():
    # Within a run: equal bills fall to the lower maximum monthly peak, then the earlier event.
    higher_peak = _report(1, [100.0] * 4, peaks_kw=(5000.0, 5000.0, 5600.0, 5000.0))
    later = _report(4, [100.0] * 4, peaks_kw=(5000.0, 5500.0, 5000.0, 5000.0))
    earlier = _report(3, [100.0] * 4, peaks_kw=(5000.0, 5500.0, 5000.0, 5000.0))
    cheaper = _report(9, [99.0] * 4, peaks_kw=(6000.0,) * 4)
    assert within_run(1, [higher_peak, later, earlier], _RULES, months=_MONTHS).event == 3
    assert within_run(1, [higher_peak, later, earlier, cheaper], _RULES, months=_MONTHS).event == 9

    # Across seeds: the lowest bill, then the lower peak, then the lower seed, then the earlier event.
    # The expected winner is listed last each time, so a key that skips a field picks the wrong one.
    def pick(*winners):
        chosen = across_seeds(winners, lambda winner: True)
        return chosen.seed, chosen.event
    assert pick(_winner(1, 1, 400.0, 5000.0), _winner(3, 9, 399.0, 6000.0)) == (3, 9)
    assert pick(_winner(1, 1, 400.0, 5600.0), _winner(3, 9, 400.0, 5500.0)) == (3, 9)
    assert pick(_winner(3, 1, 400.0, 5500.0), _winner(2, 9, 400.0, 5500.0)) == (2, 9)
    assert pick(_winner(2, 5, 400.0, 5500.0), _winner(2, 4, 400.0, 5500.0)) == (2, 4)
    # Only winners that pass are ranked.
    cheapest, dearer = _winner(1, 1, 399.0, 5000.0), _winner(2, 1, 400.0, 5000.0)
    assert across_seeds([cheapest, dearer], lambda winner: winner.seed == 2) is dearer
    assert across_seeds([cheapest, dearer], lambda winner: False) is None
    assert across_seeds([], lambda winner: True) is None


def test_byte_check_rejects_a_changed_export():
    with tempfile.TemporaryDirectory() as tmp:
        def run_dir(name, event, exported):
            run = Path(tmp) / name
            event_dir = run / 'models' / 'candidates' / f'event-{event}'
            event_dir.mkdir(parents=True)
            for index in range(3):
                payload = bytes([index]) * 64 + b'-weights'
                (event_dir / f'actor_agent{index}.pt').write_bytes(payload)
                if index in exported:
                    (run / 'models' / f'actor_agent{index}.pt').write_bytes(payload)
            (run / 'models' / 'critic_agent.pt').write_bytes(b'the critic is not an actor')
            return run

        run = run_dir('same', 3, exported=(0, 1, 2))
        check_export_matches_event(run, 3)

        # One bit of one actor, same length: the byte check names that actor only.
        export = run / 'models' / 'actor_agent2.pt'
        changed = bytearray(export.read_bytes())
        changed[10] ^= 1
        export.write_bytes(bytes(changed))
        message = _expect_mismatch(run, 3, 'actor_agent2.pt')
        assert 'actor_agent0.pt' not in message and 'actor_agent1.pt' not in message

        # An actor the event saved but the run never exported, and an event that saved no actor.
        _expect_mismatch(run_dir('missing', 3, exported=(0, 2)), 3, 'actor_agent1.pt')
        _expect_mismatch(run_dir('other-event', 5, exported=(0, 1, 2)), 3, 'event 3')


def test_prior_bar_boundary():
    rule_pairing_c, all_noop_c = 73512421.96175177, 92165697.8753837
    ceiling_c = rule_pairing_c + _PRIOR_BAR_FRACTION * all_noop_c

    def bar(winner):
        return prior_bar(winner, rule_pairing_c=rule_pairing_c, all_noop_c=all_noop_c,
                         fraction=_PRIOR_BAR_FRACTION, rules=_RULES, months=_MONTHS)

    at = bar(_winner(1, 9, ceiling_c, 5000.0))
    assert (at.met, at.ceiling_c, at.reasons) == (True, ceiling_c, ())
    above = bar(_winner(1, 9, ceiling_c + 0.01, 5000.0))
    assert above.met is False and above.ceiling_c == ceiling_c and len(above.reasons) == 1

    # Below the ceiling, a month without its clamp reading misses the bar; fmv's 0.0 default does not save it.
    report = _report(9, [100.0] * 4, drop={'autumn': ('episode/thermal/clamp_steps',)})
    unread = bar(RunWinner(seed=1, event=9, bill_c=400.0, max_peak_kw=5000.0, result=report))
    assert unread.met is False and len(unread.reasons) == 1 and 'autumn' in unread.reasons[0]

    # Below the ceiling with zero clamps, one ineligible month misses the bar: each month is judged
    # under the rules, with no within_run filter before it. A missing source reading does too (D4).
    overflow = _report(9, [100.0] * 4, overrides={'spring': _OVERFLOW})
    ineligible = bar(RunWinner(seed=1, event=9, bill_c=400.0, max_peak_kw=5000.0, result=overflow))
    assert ineligible.met is False and len(ineligible.reasons) == 1 and 'spring' in ineligible.reasons[0]
    unreported = _report(9, [100.0] * 4, drop={'winter': ('episode/sla/overdue_task_steps',)})
    assert fmv.eligible(unreported, _RULES) is True
    strict = bar(RunWinner(seed=1, event=9, bill_c=400.0, max_peak_kw=5000.0, result=unreported))
    assert strict.met is False and len(strict.reasons) == 1 and 'winter' in strict.reasons[0]


def test_team_a_needs_three_of_four_months():
    comparator_month_c = {name: 100.0 for name in _VALIDATION}
    comparator_demand_c = {name: 10.0 for name in _VALIDATION}

    def judge(bills_c):
        return team_criteria(_report(1, bills_c, demands_c=(10.0,) * 4), comparator_month_c=comparator_month_c,
                             comparator_demand_c=comparator_demand_c, rules=_RULES)

    two = judge([50.0, 50.0, 100.5, 100.5])
    assert two.detail['bill_c'] < two.detail['comparator_c']          # below on the sum
    assert (two.months_below, two.a, two.b, two.c, two.met) == (2, False, True, True, False)
    summer, winter = two.detail['months']['summer'], two.detail['months']['winter']
    assert (summer['bill_c'], summer['comparator_c'], summer['below']) == (100.5, 100.0, False)
    assert (winter['bill_c'], winter['comparator_c'], winter['below']) == (50.0, 100.0, True)
    three = judge([50.0, 50.0, 50.0, 100.5])
    assert (three.months_below, three.a, three.met) == (3, True, True)
    above_on_sum = judge([99.0, 99.0, 99.0, 500.0])
    assert (above_on_sum.months_below, above_on_sum.a) == (3, False)


def test_team_b_half_cent():
    demand_c = 7513500.0
    comparator_month_c = {name: 100.0 for name in _VALIDATION}
    comparator_demand_c = {name: demand_c for name in _VALIDATION}

    def judge(spring_demand_c, **report_options):
        report = _report(1, [50.0] * 4, demands_c=(demand_c, spring_demand_c, demand_c, demand_c), **report_options)
        return team_criteria(report, comparator_month_c=comparator_month_c,
                             comparator_demand_c=comparator_demand_c, rules=_RULES)

    within = judge(demand_c + 0.5)
    assert (within.a, within.b, within.c, within.met) == (True, True, True, True)
    over = judge(demand_c + 0.51)
    assert (over.a, over.b, over.c, over.met) == (True, False, True, False)

    # Criterion c beside b: one ineligible month with zero clamps fails c alone, and so does a month
    # missing a source reading that fmv's 0.0 copy would pass (D4).
    overflow = judge(demand_c + 0.5, overrides={'summer': _OVERFLOW})
    assert (overflow.a, overflow.b, overflow.c, overflow.met) == (True, True, False, False)
    assert overflow.detail['months']['summer']['strict_eligible'] is False
    assert overflow.detail['months']['summer']['clamp_steps'] == 0.0
    unreported = judge(demand_c + 0.5, drop={'autumn': ('episode/sla/overdue_task_steps',)})
    assert (unreported.a, unreported.b, unreported.c, unreported.met) == (True, True, False, False)
    assert unreported.detail['months']['autumn']['strict_eligible'] is False


def test_replay_mismatch_names_the_key():
    rel = (f'{_RUNS}a10-c1-happo-s1/seed-00001-2026-11-30-10-31-41/models/candidates/event-9/validation.json')
    original = dict(load_validation_report(_lab(rel)).cases[0]['summary'])
    assert replay_mismatches(original, dict(original)) == []

    bill_key, peak_key = 'episode/tariff/cost/total_c', 'grid_peak_kw'
    replayed = dict(original)
    replayed[bill_key] = math.nextafter(original[bill_key], math.inf)   # one ulp: exact equality only
    replayed.pop(peak_key)
    replayed['episode/replay/extra'] = 0.0
    lines = replay_mismatches(original, replayed)
    assert len(lines) == 3
    for key in (bill_key, peak_key, 'episode/replay/extra'):
        assert sum(key in line for line in lines) == 1, (key, lines)

    # NaN equals nothing, not even NaN: a replay that reads NaN is never exact.
    nan_lines = replay_mismatches({'x': math.nan, 'y': 1.0}, {'x': math.nan, 'y': 1.0})
    assert len(nan_lines) == 1 and 'x' in nan_lines[0]


# --- Edges the first tests left open (Task 18 mutation checks) ----------------------

def test_export_check_names_an_extra_actor_and_an_event_with_no_actors():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / 'extra'
        event_dir = run / 'models' / 'candidates' / 'event-3'
        event_dir.mkdir(parents=True)
        for index in range(3):
            (event_dir / f'actor_agent{index}.pt').write_bytes(bytes([index]) * 64)
        for index in range(4):                  # one more actor exported than the event saved
            (run / 'models' / f'actor_agent{index}.pt').write_bytes(bytes([index]) * 64)
        message = _expect_mismatch(run, 3, 'actor_agent3.pt', 'is not one of event 3')
        assert 'actor_agent0.pt' not in message and 'actor_agent2.pt' not in message

        # An event that saved nothing and a run that exported nothing: no byte differs, and it still fails.
        empty = Path(tmp) / 'empty'
        (empty / 'models').mkdir(parents=True)
        _expect_mismatch(empty, 3, 'event 3 saved no actor_agent*.pt')


def test_prior_bar_and_criterion_c_ask_for_zero_clamps_beyond_the_rules():
    # Rules that do not gate on clamps: the month is strictly eligible, and only the zero-clamp
    # condition of the bar and of criterion c can fail it.
    relaxed = {**_RULES, 'require_zero_thermal_clamp_steps': False}
    clamped = _report(9, [100.0] * 4, clamps=(0.0, 0.0, 2.0, 0.0))
    comparator_month_c = {name: 150.0 for name in _VALIDATION}
    comparator_demand_c = {name: 10.0 for name in _VALIDATION}

    bar = prior_bar(RunWinner(seed=1, event=9, bill_c=400.0, max_peak_kw=5000.0, result=clamped),
                    rule_pairing_c=500.0, all_noop_c=1000.0, fraction=0.001, rules=relaxed, months=_MONTHS)
    assert bar.met is False and len(bar.reasons) == 1 and '2 clamp steps' in bar.reasons[0], bar.reasons

    outcome = team_criteria(clamped, comparator_month_c=comparator_month_c, comparator_demand_c=comparator_demand_c,
                            rules=relaxed)
    assert (outcome.a, outcome.b, outcome.c, outcome.met) == (True, True, False, False)
    assert outcome.detail['months']['summer']['strict_eligible'] is True
    assert outcome.detail['months']['summer']['clamp_steps'] == 2.0

    # A month whose clamp reading is missing fails criterion c although fmv reads it as 0.0.
    unread = _report(9, [100.0] * 4, drop={'autumn': ('episode/thermal/clamp_steps',)})
    assert fmv.eligible(unread, _RULES) is True
    outcome = team_criteria(unread, comparator_month_c=comparator_month_c, comparator_demand_c=comparator_demand_c,
                            rules=_RULES)
    assert (outcome.a, outcome.b, outcome.c) == (True, True, False)

    # The control: every clamp read and zero passes all three.
    clean = team_criteria(_report(9, [100.0] * 4), comparator_month_c=comparator_month_c,
                          comparator_demand_c=comparator_demand_c, rules=relaxed)
    assert (clean.a, clean.b, clean.c, clean.met) == (True, True, True, True)


def test_team_a_is_strictly_below_on_the_sum_and_on_each_month():
    comparator_month_c = {name: 100.0 for name in _VALIDATION}
    comparator_demand_c = {name: 10.0 for name in _VALIDATION}

    def judge(bills_c):
        return team_criteria(_report(1, bills_c, demands_c=(10.0,) * 4), comparator_month_c=comparator_month_c,
                             comparator_demand_c=comparator_demand_c, rules=_RULES)

    # Three months below and a sum exactly equal to the comparator's 400.0: not below on the sum.
    level = judge([50.0, 50.0, 50.0, 250.0])
    assert (level.months_below, level.detail['bill_c'], level.detail['comparator_c']) == (3, 400.0, 400.0)
    assert (level.a, level.met) == (False, False)
    # A month equal to its comparator is not below it: two below, two level, and the sum is under.
    equal = judge([50.0, 100.0, 50.0, 100.0])
    assert equal.detail['bill_c'] < equal.detail['comparator_c']
    assert [equal.detail['months'][name]['below'] for name in _VALIDATION] == [True, False, True, False]
    assert (equal.months_below, equal.a) == (2, False)


def test_warmup_reproduces_edges_and_the_schedule_and_report_refusals():
    comparator_month_c = {name: 200.0 for name in _VALIDATION}
    # Exactly the tolerance away passes, a hair more does not, and an explicit tolerance is honoured.
    edge = _report(1, [300.0] * 4)
    assert warmup_reproduces([edge], comparator_month_c) is True
    assert warmup_reproduces([_report(1, [300.5] * 4)], comparator_month_c) is False
    assert warmup_reproduces([edge], comparator_month_c, tolerance_c=99.0) is False
    # No report at all is not a reproduction.
    assert warmup_reproduces([], comparator_month_c) is False

    # A warm-up as long as the run leaves no update after it.
    assert candidate_events(10, 1, 9) == [1]
    _expect_value_error(lambda: candidate_events(10, 1, 10), 'leaves no update')
    _expect_value_error(lambda: warmup_updates_validated(10, 1, 10), 'leaves no update')

    # One event may report once.
    _expect_value_error(lambda: within_run(3, [_report(2, [100.0] * 4), _report(2, [90.0] * 4)], _RULES,
                                           months=_MONTHS),
                        'each event may report once')

    # Both comparators must name exactly the result's months: a missing and an extra one are refused.
    result = _report(1, [50.0] * 4, demands_c=(10.0,) * 4)
    full_demand = {name: 10.0 for name in _VALIDATION}
    short = {name: 100.0 for name in _VALIDATION[:3]}
    extra = {**comparator_month_c, 'winter-too': 100.0}
    for bad in (short, extra):
        _expect_value_error(lambda: team_criteria(result, comparator_month_c=bad, comparator_demand_c=full_demand,
                                                  rules=_RULES), 'comparator_month_c names')
        _expect_value_error(lambda: team_criteria(result, comparator_month_c=comparator_month_c,
                                                  comparator_demand_c=bad, rules=_RULES), 'comparator_demand_c names')


def _with_cases(report, cases):
    """``report`` with its months replaced by ``cases``."""
    return ValidationResult(event=report.event, cases=tuple(cases), aggregate=fmv._aggregate_cases(list(cases)))


def test_selection_fails_closed_on_a_report_that_is_not_the_configured_months():
    """A candidate report that misses a configured month, adds one, or moves one, is never judged.

    ``within_run`` stops with a ``ValueError`` naming the seed, the event and the months, and ``prior_bar`` is not
    met, with that reason. A report on exactly the configured months is judged as before.
    """
    full = _report(4, [100.0] * 4)
    assert within_run(2, [full], _RULES, months=_MONTHS).event == 4
    extra_case = dict(full.cases[0], name='january-again', init_day=31)
    moved = [dict(case) for case in full.cases]
    moved[2]['init_day'] = 212
    shapes = {
        'missing': (_with_cases(full, full.cases[:3]), "missing ['autumn']"),
        'extra': (_with_cases(full, [*full.cases, extra_case]), "extra ['january-again']"),
        'repeated': (_with_cases(full, [*full.cases, full.cases[1]]), "['spring'] report more than once"),
        'moved': (_with_cases(full, moved), 'init day differs for summer'),
    }
    for kind, (report, needle) in shapes.items():
        for reports in ([report], [_report(3, [90.0] * 4), report]):      # a good report never rescues a bad one
            try:
                within_run(2, reports, _RULES, months=_MONTHS)
            except ValueError as error:
                text = str(error)
                assert needle in text and 'seed 2' in text and 'event 4' in text, (kind, text)
                assert "the configured ['autumn', 'spring', 'summer', 'winter']" in text, (kind, text)
            else:
                raise AssertionError(f'{kind}: within_run judged a report on other months')
        bar = prior_bar(RunWinner(seed=2, event=4, bill_c=400.0, max_peak_kw=5000.0, result=report),
                        rule_pairing_c=1e9, all_noop_c=1e9, fraction=0.001, rules=_RULES, months=_MONTHS)
        assert bar.met is False and any(needle in reason for reason in bar.reasons), (kind, bar.reasons)
    # The configured set decides, not the report: three configured months refuse the four-month report.
    three = {name: _MONTHS[name] for name in ('winter', 'spring', 'summer')}
    _expect_value_error(lambda: within_run(2, [full], _RULES, months=three), "extra ['autumn']")
    bar = prior_bar(RunWinner(seed=2, event=4, bill_c=400.0, max_peak_kw=5000.0, result=full),
                    rule_pairing_c=1e9, all_noop_c=1e9, fraction=0.001, rules=_RULES, months=_MONTHS)
    assert bar.met is True and bar.reasons == ()


def _expect_value_error(call, text):
    try:
        call()
    except ValueError as error:
        assert text in str(error), f'{text!r} is not in: {error}'
        return
    raise AssertionError(f'ValueError with {text!r} was not raised')


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
