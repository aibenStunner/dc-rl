"""Smoke fix S1: a smoke run proves every stage's mechanics, so a barely trained policy must not stop it.

The first lab smoke run stopped at the cooling prior with "no seed has an eligible event". A smoke stage trains
a few hundred steps, so its policy sits at initialization, its deterministic action drives the setpoint to a
bound and every later step clamps. The validation rules asked for zero clamp steps, zero queue overflow, zero
overdue steps, zero capacity-exceeded steps and zero terminal backlog in every stage, smoke included, so no
candidate was eligible and ``--continue-on-unready-prior`` could not help, because that stop is at "no winners".

The ruling these tests pin:

- ``pipeline.config._validation_block`` sets the five ``_FMV_GATES`` rules to False in smoke and True in a real
  run, for the prior stages, the pair stages and the joint stage. Nothing else in the block changes except
  what the smoke budget already changes (the months). A real run is as it was;
- strict eligibility is untouched: a month that lacks one of the four ``SOURCE_GATE_KEYS``, or reads it as not
  finite, is ineligible under both the real and the smoke rules. Only the zero rules relax;
- ``train_pipeline.py`` builds the context with ``continue_on_unready_prior`` True in smoke even when the flag
  was not typed, and as typed in a real run. The printed resume command repeats the flag only when the person
  typed it, because a resume of a smoke run implies it anyway;
- a smoke prior stage over a clamped candidate takes its best winner forward and writes the
  ``continue-on-unready-prior`` override note, while a real run over the same canned records still stops with
  "no seed has an eligible event".

The stage tests reuse Task 11's canned rig (``tests/test_pipeline_stages.py``): the real stages run against a
canned trainer and a canned scorer, nothing trains or simulates, and nothing here imports wandb or opens a
trace. The CLI tests reuse Task 15's seams (``tests/test_train_pipeline_cli.py``).
"""
import io
import json
import math
import sys
import tempfile
from datetime import datetime
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc.fixed_month_validation import ValidationResult
from harl.utils.validation_scalars import SOURCE_GATE_KEYS, strict_eligible
import train_pipeline
from pipeline.config import _FMV_GATES, _training_budget, _validation_block, stage_kind
from pipeline.console import Console, read_seed_progress
from pipeline import stages
from pipeline.selection import prior_bar, within_run
from pipeline.stages import SMOKE_GATES_NOTE, PipelineStop, PriorStage
from tests.test_pipeline_config import ALL_STAGES, CFG, _diff, _seed
from tests.test_pipeline_stages import (
    _Rig,
    _expect_stop,
    _patched,
    _prior_plan,
    _report as _stage_report,
    _seed_config,
    _seed_plan,
    _summary,
    _workspace,
)
from tests.test_train_pipeline_cli import _LATER, _Spy, _command, _env, _expect_code

# One violation per hard gate, as the source reading and as the copy fmv's aggregate reads.
_VIOLATIONS = {
    'require_zero_queue_overflow': {'episode/workload/queue_overflow_forced_tasks': 2.0,
                                    'episode/service/queue_overflow_forced_steps': 2.0},
    'require_zero_overdue_steps': {'episode/sla/overdue_task_steps': 3.0,
                                   'episode/service/overdue_steps': 3.0},
    'require_zero_thermal_clamp_steps': {'episode/thermal/crac_clamp_steps': 5.0,
                                         'episode/thermal/clamp_steps': 5.0},
    'require_zero_capacity_exceeded_steps': {'episode/thermal/cooling_capacity_exceeded_steps': 4.0,
                                             'episode/thermal/capacity_exceeded_steps': 4.0},
    'require_zero_terminal_backlog': {fmv.TERMINAL_BACKLOG_KEY: 6.0},
}
_SMOKE_ARGS = ('--smoke', '--wandb-mode', 'disabled')
_REAL_ARGS = ('--wandb-mode', 'disabled')
_FLAG = '--continue-on-unready-prior'
_NO_ELIGIBLE = 'no seed has an eligible event'


# --- Helpers ---------------------------------------------------------------------

def _rules(smoke, stage='prior-cooling'):
    """The validation block a stage of this kind writes, for the real or the smoke budget."""
    return _validation_block(CFG, _training_budget(CFG, stage, smoke), smoke)


def _result(*, event=1, overrides=None, drop=(), months=(('winter', 0), ('spring', 90))):
    """A validation report as fmv builds it. ``overrides`` land in the first month, ``drop`` leaves the second.

    A dropped source reading leaves fmv's own 0.0 copy behind, so fmv alone would still call it eligible.
    """
    cases = []
    for index, (name, day) in enumerate(months):
        summary = _summary(100000.0 + 10.0 * index)
        if index == 0:
            summary.update(overrides or {})
        else:
            for key in drop:
                summary.pop(key)
        cases.append({'name': name, 'init_day': day, 'steps': fmv.month_steps(day), 'summary': summary})
    return ValidationResult(event=event, cases=tuple(cases), aggregate=fmv._aggregate_cases(cases))


def _everything():
    """Every hard-gate violation at once, as a barely trained smoke candidate reads."""
    return {key: value for readings in _VIOLATIONS.values() for key, value in readings.items()}


# --- The validation block ----------------------------------------------------------

def test_the_five_gates_are_on_in_a_real_run_and_off_in_smoke_for_every_stage():
    assert set(_VIOLATIONS) == set(_FMV_GATES), 'a new gate needs a violation here'
    assert len(_FMV_GATES) == 5
    kinds = set()
    for stage in ALL_STAGES:
        kinds.add(stage_kind(stage))
        for algo in ('happo', 'hasac'):
            real = _seed(algo=algo, stage=stage, smoke=False)['algo_args']['eval']['fixed_month_validation']
            smoke = _seed(algo=algo, stage=stage, smoke=True)['algo_args']['eval']['fixed_month_validation']
            for gate in _FMV_GATES:
                assert real[gate] is True, (stage, algo, gate, 'a real run must keep the gate')
                assert smoke[gate] is False, (stage, algo, gate, 'a smoke run must relax the gate')
    assert kinds == {'prior', 'pair', 'joint'}


def test_real_validation_block_is_as_it_was_and_smoke_differs_only_in_gates_and_months():
    expected_real = {
        'enabled': True, 'seed': 102, 'require_zero_queue_overflow': True, 'require_zero_overdue_steps': True,
        'require_zero_thermal_clamp_steps': True, 'require_zero_capacity_exceeded_steps': True,
        'require_zero_terminal_backlog': True, 'max_terminal_soc_restore_grid_kwh': None, 'retain_top_k': 5,
        'cases': [['winter', 0], ['spring', 90], ['summer', 181], ['autumn', 273]]}
    for stage in ALL_STAGES:
        real, smoke = _rules(False, stage), _rules(True, stage)
        assert real == expected_real, stage
        assert json.dumps(real, sort_keys=True) == json.dumps(expected_real, sort_keys=True), stage
        # The two blocks differ in the five gates and in the months, which the smoke budget already changed.
        changed = _diff(real, smoke)
        assert set(changed) == set(_FMV_GATES) | {'cases'}, (stage, sorted(changed))
        for gate in _FMV_GATES:
            assert changed[gate] == (True, False), (stage, gate)
        assert changed['cases'] == (real['cases'], [['winter', 0]]), stage
        # Everything else is shared: the seed, the switch, the refill cap and how many checkpoints are kept.
        for key in ('enabled', 'seed', 'max_terminal_soc_restore_grid_kwh', 'retain_top_k'):
            assert smoke[key] == real[key], (stage, key)
    # The real path through seed_config carries the very same blocks.
    for stage in ALL_STAGES:
        for smoke in (False, True):
            from_seed = _seed(stage=stage, smoke=smoke)['algo_args']['eval']['fixed_month_validation']
            assert from_seed == _rules(smoke, stage), (stage, smoke)


# --- Eligibility ---------------------------------------------------------------------

def test_a_violating_candidate_is_ineligible_in_a_real_run_and_eligible_in_smoke():
    real, smoke = _rules(False), _rules(True)
    clean = _result()
    assert strict_eligible(clean, real) is True and strict_eligible(clean, smoke) is True
    for gate, readings in _VIOLATIONS.items():
        bad = _result(overrides=readings)
        assert strict_eligible(bad, real) is False, f'{gate}: the real rules must refuse it'
        assert strict_eligible(bad, smoke) is True, f'{gate}: the smoke rules must accept it'
        # The violation is the only reason: with this one gate off, the real rules accept it too.
        assert strict_eligible(bad, {**real, gate: False}) is True, gate
    # Clamp steps and queue overflow together, then every violation together, as the lab run read.
    both = _result(overrides={**_VIOLATIONS['require_zero_thermal_clamp_steps'],
                              **_VIOLATIONS['require_zero_queue_overflow']})
    assert strict_eligible(both, real) is False and strict_eligible(both, smoke) is True
    everything = _result(overrides=_everything())
    assert strict_eligible(everything, real) is False and strict_eligible(everything, smoke) is True


def test_strict_eligibility_still_needs_every_gate_reading_in_both_modes():
    real, smoke = _rules(False), _rules(True)
    for key in SOURCE_GATE_KEYS:
        missing = _result(drop=(key,))
        # fmv alone cannot tell: its copy of the reading is 0.0, so the strict presence check is what refuses it.
        assert fmv.eligible(missing, real) is True and fmv.eligible(missing, smoke) is True, key
        assert strict_eligible(missing, real) is False, f'{key}: missing under the real rules'
        assert strict_eligible(missing, smoke) is False, f'{key}: missing under the smoke rules'
        # A violation in the first month does not make up for a missing reading in the second.
        rescued = _result(overrides=_everything(), drop=(key,))
        assert strict_eligible(rescued, real) is False and strict_eligible(rescued, smoke) is False, key
        # A reading that is not a finite number counts as missing.
        for bad in (math.nan, math.inf):
            unreadable = _result(overrides={key: bad})
            assert strict_eligible(unreadable, real) is False, (key, bad)
            assert strict_eligible(unreadable, smoke) is False, (key, bad)
    nothing = ValidationResult(event=1, cases=(), aggregate={})
    assert strict_eligible(nothing, real) is False and strict_eligible(nothing, smoke) is False


def test_selection_takes_a_clamped_candidate_in_smoke_and_the_bar_still_counts_the_clamps():
    real, smoke = _rules(False), _rules(True)
    clamped = _result(overrides={**_VIOLATIONS['require_zero_thermal_clamp_steps'],
                                 **_VIOLATIONS['require_zero_queue_overflow']})
    missing = _result(event=2, drop=('episode/thermal/crac_clamp_steps',))
    months = {'winter': 0, 'spring': 90}                     # the months _result reports
    assert within_run(1, [clamped], real, months=months) is None
    assert within_run(1, [missing], smoke, months=months) is None and within_run(1, [missing], real, months=months) is None
    winner = within_run(1, [clamped, missing], smoke, months=months)
    assert winner is not None and winner.seed == 1 and winner.event == 1
    # The bar is still computed, and the clamps still fail it: that is what the override note is for.
    bar = prior_bar(winner, rule_pairing_c=1e12, all_noop_c=1e12, fraction=0.001, rules=smoke, months=months)
    assert bar.met is False
    assert any('5 clamp steps' in reason for reason in bar.reasons), bar.reasons


# --- The command line ----------------------------------------------------------------

def test_the_context_continues_past_an_unready_prior_in_smoke_without_the_flag():
    with _env() as env:
        spy = _Spy(run=False)
        with _patched(train_pipeline, 'run_stages', spy):
            _expect_code(env, 0, '--run-id', 'smoke-bare', *_SMOKE_ARGS)
            _expect_code(env, 0, '--run-id', 'smoke-typed', *_SMOKE_ARGS, _FLAG)
            _expect_code(env, 0, '--run-id', 'real-bare', *_REAL_ARGS)
            _expect_code(env, 0, '--run-id', 'real-typed', *_REAL_ARGS, _FLAG)
        got = {call['run_root'].name: (call['smoke'], call['continue']) for call in spy.calls}
        assert got == {'smoke-bare': (True, True), 'smoke-typed': (True, True),
                       'real-bare': (False, False), 'real-typed': (False, True)}, got


def test_a_smoke_resume_command_never_gains_the_flag():
    # The command a person would paste is built from what they typed, so it never grows a flag.
    for typed in (False, True):
        for smoke in (False, True):
            argv = ['--config', 'thesis.yaml'] + (['--smoke'] if smoke else []) + ([_FLAG] if typed else [])
            args = train_pipeline._parse(train_pipeline._run_parser(), argv)
            command = train_pipeline._resume_command(args, 'run-1')
            assert (_FLAG in command.split()) is typed, (smoke, typed, command)
            assert command.endswith('--run-id run-1'), command

    # Every place the command prints one: an interrupt, a stop, and a bare rerun that resumes.
    with _env() as env:
        def interrupted(ctx, stage_list, *, from_stage, until_stage):
            raise KeyboardInterrupt

        def stops(ctx, stage_list, *, from_stage, until_stage):
            raise PipelineStop('prior-cooling', 'a canned stop')

        for typed in (False, True):
            extra = (_FLAG,) if typed else ()
            for name, seam, code in (('interrupt', interrupted, 130), ('stop', stops, 1)):
                run_id = f'{name}-{"typed" if typed else "bare"}'
                with _patched(train_pipeline, 'run_stages', seam):
                    out = _expect_code(env, code, '--run-id', run_id, *_SMOKE_ARGS, *extra)
                command = _command(env, run_id, '--smoke', '--wandb-mode', 'disabled', *extra)
                assert f'resume with: {command}\n' in out or f'Resume with: {command}\n' in out, out
                assert (_FLAG in out) is typed, (name, typed, out)

    # A bare rerun finds the unfinished run itself, and prints how to resume it.
    with _env() as env:
        spy = _Spy(run=False)
        with _patched(train_pipeline, 'run_stages', spy):
            _expect_code(env, 0, *_SMOKE_ARGS, '--until-stage', 'preflight')
            out = _expect_code(env, 0, *_SMOKE_ARGS, '--until-stage', 'preflight', now=lambda: _LATER)
        lines = [line.strip() for line in out.splitlines() if line.strip().startswith('resume command: ')]
        assert len(lines) == 1, out
        assert _FLAG not in lines[0].split(), lines[0]
        assert [call['continue'] for call in spy.calls] == [True, True]      # the rerun runs with it implied


# --- A smoke prior stage over canned records ------------------------------------------

def _clamped_report(event, bill_c, drop=(), *, months=1):
    """A smoke month's report: one validation month, with clamp steps, that the runner saved actors for.

    Under the smoke rules the runner marks it eligible, so it saves the event's actors. A real run reads the
    same record and refuses it, because the pipeline judges again with its own rules. ``drop`` removes source
    readings from the month, as a run whose environment never reported them would. ``months`` 4 keeps every
    validation month, the clamp still in winter, as a real run's report has them.
    """
    report = _stage_report(event, bill_c, clamp_in='winter')
    cases = report['cases'][:months]
    for key in drop:
        cases[0]['summary'].pop(key)
    report.update(cases=cases, aggregate=fmv._aggregate_cases(cases), eligible=True)
    return report


def _clamped_plan(last_event, drop=(), *, months=1):
    """Three seeds that all clamp in winter. Seed 2 holds the best bill, at event 2."""
    bills = ({1: 95000.0, 2: 93000.0}, {1: 94000.0, 2: 91000.0}, {1: 96000.0, 2: 92000.0})
    return {seed: _seed_plan({event: _clamped_report(event, bill, drop, months=months)
                              for event, bill in events.items()}, 2, last_event=last_event)
            for seed, events in zip((1, 2, 3), bills)}


def test_a_smoke_prior_takes_its_best_clamped_winner_forward_and_a_real_run_still_stops():
    # Smoke: the clamped candidates are eligible, the bar is not met, and the implied flag takes the best forward.
    with _workspace() as ws, _Rig(ws, smoke=True, continue_on_unready_prior=True) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _clamped_plan(last_event=2))
        rig.run(PriorStage('workload'))
        record = rig.selection('prior-workload')
        assert record['smoke'] is True and record['outcome'] == 'headline below the bar', record['outcome']
        assert record['bar_met'] is False
        assert (record['headline']['seed'], record['headline']['event']) == (2, 2), record['headline']
        assert record['bar']['ceiling_c'] > 0.0
        assert any('clamp steps' in reason for reason in record['seeds']['2']['bar']['reasons']), record['seeds']['2']
        # The stage that picks winners under the relaxed gates says so, then the unready prior note follows.
        assert len(rig.ctx.overrides) == 2 and rig.ctx.overrides[0] == SMOKE_GATES_NOTE, rig.ctx.overrides
        note = rig.ctx.overrides[1]
        assert note.startswith('continue-on-unready-prior:') and 'prior-workload' in note, note
        assert 'seed 2 event 2' in note and 'below its bar' in note, note
        assert record['overrides'] == rig.ctx.overrides
        assert all(record['seeds'][str(seed)]['winner'] is not None for seed in (1, 2, 3)), 'every seed has a winner'
        assert record['replay'] == {'exact': True, 'checked': 3}

    # Smoke without the flag in the context (a caller that built it by hand): the bar still stops it, and the stop
    # is about the bar, not about having no eligible event.
    with _workspace() as ws, _Rig(ws, smoke=True) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _clamped_plan(last_event=2))
        error = _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'no run winner meets the prior bar',
                             '--continue-on-unready-prior')
        assert _NO_ELIGIBLE not in str(error), error
        assert rig.ctx.overrides == [SMOKE_GATES_NOTE]

    # Strict eligibility is unchanged: a smoke run whose candidates never reported a gate reading still has no
    # eligible event, and the implied flag cannot take a prior that does not exist forward.
    for key in SOURCE_GATE_KEYS:
        with _workspace() as ws, _Rig(ws, smoke=True, continue_on_unready_prior=True) as rig:
            rig.baselines()
            ws.set_plan('prior-workload', _clamped_plan(last_event=2, drop=(key,)))
            _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', _NO_ELIGIBLE)
            assert rig.ctx.overrides == [SMOKE_GATES_NOTE], key
            assert not (rig.stage_dir('prior-workload') / 'selection.json').exists(), key

    # A real run over the same clamped candidates, on its four validation months, has no eligible event, with the
    # flag or without it.
    for flag in (False, True):
        with _workspace() as ws, _Rig(ws, continue_on_unready_prior=flag) as rig:
            rig.baselines()
            ws.set_plan('prior-workload', _clamped_plan(last_event=10, months=4))
            error = _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', _NO_ELIGIBLE)
            assert isinstance(error, PipelineStop)
            assert rig.ctx.overrides == []
            assert not (rig.stage_dir('prior-workload') / 'selection.json').exists()

    # A real run over the one-month smoke records judges none of them: they are not its month set.
    with _workspace() as ws, _Rig(ws, continue_on_unready_prior=True) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _clamped_plan(last_event=10))
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'a candidate report cannot be judged',
                     "missing ['autumn', 'spring', 'summer']")
        assert not (rig.stage_dir('prior-workload') / 'selection.json').exists()


# --- The live progress judges a seed by the stage's rules, and the records say the gates are off ---------------

_NOW = datetime(2026, 12, 9, 12, 0)


def _report_with(event, bill_c, readings=None, drop=(), *, months=1):
    """A one month smoke report, the readings of ``readings`` laid over its summary, ``drop`` removed from it.

    ``months`` 4 keeps every validation month, as a real run's report has them, with the readings in winter.
    """
    report = _stage_report(event, bill_c)
    cases = report['cases'][:months]
    cases[0]['summary'].update(readings or {})
    for key in drop:
        cases[0]['summary'].pop(key)
    report.update(cases=cases, aggregate=fmv._aggregate_cases(cases), eligible=True)
    return report


def _live_seed(base, seed, reports):
    """A seed folder in the layout ``read_seed_progress`` reads: HARL's run folder with one report per event."""
    seed_dir = base / f'seed-{seed}'
    run = seed_dir / 'sustaindc' / 'montreal' / 'happo' / 'exp' / f'seed-{seed:05d}-2026-12-09-10-00-00'
    for event, report in reports.items():
        folder = run / 'models' / 'candidates' / f'event-{event}'
        folder.mkdir(parents=True)
        (folder / 'validation.json').write_text(json.dumps(report), encoding='utf-8')
    return seed_dir


def _shown(progress):
    """The line the terminal draws for ``progress``, as a terminal gets it."""
    stream = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        Console(Path(tmp) / 'pipeline.log', stream=stream, is_tty=True).progress([progress])
    return stream.getvalue()


def test_the_live_progress_shows_a_clamped_event_as_eligible_in_smoke_and_not_eligible_in_a_real_run():
    clamp = _VIOLATIONS['require_zero_thermal_clamp_steps']
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        # A smoke run's reports hold its one month, and a real run's its four.
        clamped = _live_seed(base / 'a', 1, {1: _report_with(1, 95000.0, clamp), 2: _report_with(2, 93000.0, clamp)})
        clamped4 = _live_seed(base / 'a4', 1, {1: _report_with(1, 95000.0, clamp, months=4),
                                               2: _report_with(2, 93000.0, clamp, months=4)})
        real = read_seed_progress(clamped4, total_updates=4, now=_NOW, rules=_rules(False))
        smoke = read_seed_progress(clamped, total_updates=4, now=_NOW, rules=_rules(True))
        # Selection takes the lowest bill under smoke's rules and has no winner under a real run's.
        assert (smoke.last_event, smoke.eligible, smoke.reason) == (2, True, None), smoke
        assert (real.last_event, real.eligible, real.reason) == (2, False, '5 clamp steps'), real
        assert smoke.last_bill_c == 93000.0 and real.last_bill_c == 4 * 93000.0 + 60.0, (smoke, real)
        # Asking for no rules is asking for a real run's: the lines of a caller that knows nothing are unchanged.
        assert read_seed_progress(clamped4, total_updates=4, now=_NOW) == real
        # A real run's rules on one-month reports judge none of them, and say why.
        other = read_seed_progress(clamped, total_updates=4, now=_NOW, rules=_rules(False))
        assert other.eligible is False and "missing ['autumn', 'spring', 'summer']" in other.reason, other
        # What the terminal draws.
        assert 'not eligible' not in _shown(smoke) and _shown(smoke).rstrip().endswith('eligible'), _shown(smoke)
        assert _shown(real).rstrip().endswith('not eligible: 5 clamp steps'), _shown(real)

        # Each of the five gates, alone: eligible in smoke, ineligible in a real run, with its own reason.
        for gate, readings in _VIOLATIONS.items():
            one = _live_seed(base / gate, 1, {1: _report_with(1, 95000.0, readings)})
            one4 = _live_seed(base / f'{gate}-4', 1, {1: _report_with(1, 95000.0, readings, months=4)})
            assert read_seed_progress(one, total_updates=4, now=_NOW, rules=_rules(True)).eligible is True, gate
            real_one = read_seed_progress(one4, total_updates=4, now=_NOW, rules=_rules(False))
            assert real_one.eligible is False and real_one.reason not in (None, 'gate reading missing'), gate
            # A real run's own rules and the default give the same line for every gate, so a real run is as it was.
            assert real_one == read_seed_progress(one4, total_updates=4, now=_NOW), gate

        # Strict eligibility is not relaxed: a month with no gate reading is ineligible in both kinds of run, and in
        # smoke the reason is the missing reading, never a gate that is off.
        for key in SOURCE_GATE_KEYS:
            bare = _live_seed(base / key, 1, {1: _report_with(1, 95000.0, clamp, drop=(key,))})
            bare4 = _live_seed(base / f'{key}-4', 1, {1: _report_with(1, 95000.0, clamp, drop=(key,), months=4)})
            smoke_bare = read_seed_progress(bare, total_updates=4, now=_NOW, rules=_rules(True))
            assert (smoke_bare.eligible, smoke_bare.reason) == (False, 'gate reading missing'), (key, smoke_bare)
            assert read_seed_progress(bare4, total_updates=4, now=_NOW, rules=_rules(False)).eligible is False, key


def _prior_stage_calls(smoke):
    """Run the workload prior of a canned run with a spy on the live progress reader; return what it was asked and
    what it showed, with the seed config's rules each seed was asked about."""
    calls = []
    with _workspace() as ws, _Rig(ws, smoke=smoke, continue_on_unready_prior=smoke) as rig:
        rig.baselines()
        plan = _clamped_plan(last_event=2) if smoke else _prior_plan()
        ws.set_plan('prior-workload', {seed: dict(item, sleep_s=1) for seed, item in plan.items()})
        real_reader = stages.read_seed_progress

        def spy(seed_dir, **kwargs):
            shown = real_reader(seed_dir, **kwargs)
            calls.append((shown.seed, kwargs.get('rules'), shown))
            return shown

        with _patched(stages, 'read_seed_progress', spy):
            rig.run(PriorStage('workload'))
        configs = {seed: _seed_config(rig, 'prior-workload', seed)['algo_args']['eval']['fixed_month_validation']
                   for seed in (1, 2, 3)}
    return calls, configs


def test_the_training_stage_hands_the_live_progress_each_seed_configs_own_rules():
    for smoke in (True, False):
        calls, configs = _prior_stage_calls(smoke)
        assert calls and {seed for seed, _, _ in calls} == {1, 2, 3}, smoke
        for seed, rules, _ in calls:
            assert rules == configs[seed], (smoke, seed)
            assert all(rules[gate] is (not smoke) for gate in _FMV_GATES), (smoke, seed)
        last = {seed: shown for seed, _, shown in calls}       # the last look is after every seed has exited
        if smoke:      # every canned smoke candidate clamps, and selection takes it, so the terminal says eligible
            assert all(shown.eligible is True and shown.reason is None for shown in last.values()), last
        else:          # seed 3 of the real plan has only a clamped event, so the real gates refuse it
            assert (last[3].eligible, last[3].reason) == (False, '3 clamp steps'), last[3]
            assert last[1].eligible is True and last[2].eligible is True, last


def test_status_judges_a_stage_still_training_by_the_kind_of_run_it_is():
    clamp = _VIOLATIONS['require_zero_thermal_clamp_steps']
    for smoke in (True, False):
        with _workspace() as ws, _Rig(ws, smoke=smoke) as rig:
            stage_dir = rig.stage_dir('prior-workload')
            months = 1 if smoke else 4                          # the run's own validation months
            _live_seed(stage_dir, 1, {1: _report_with(1, 95000.0, clamp, months=months),
                                      2: _report_with(2, 93000.0, clamp, months=months)})
            stream = io.StringIO()
            view = Console(ws.base / 'status.log', stream=stream, is_tty=True)
            train_pipeline._seed_progress(rig.ctx, view, lambda: _NOW)
            drawn = stream.getvalue()
            if smoke:
                assert 'e2 ' in drawn and 'not eligible' not in drawn and 'eligible' in drawn, drawn
            else:
                assert 'not eligible: 5 clamp steps' in drawn, drawn


def test_a_smoke_stage_that_picks_winners_writes_the_gates_note_once_and_a_real_one_never():
    assert SMOKE_GATES_NOTE == ('smoke: the five hard validation gates are off, any candidate with its readings '
                                'present is eligible')
    with _workspace() as ws, _Rig(ws, smoke=True, continue_on_unready_prior=True) as rig:
        rig.baselines()
        assert rig.ctx.overrides == []
        for prior in ('workload', 'cooling'):
            ws.set_plan(f'prior-{prior}', _clamped_plan(last_event=2))
            rig.run(PriorStage(prior))
        workload, cooling = rig.selection('prior-workload'), rig.selection('prior-cooling')
        assert workload['overrides'][0] == SMOKE_GATES_NOTE and workload['overrides'].count(SMOKE_GATES_NOTE) == 1
        assert cooling['overrides'].count(SMOKE_GATES_NOTE) == 1 and cooling['overrides'][0] == SMOKE_GATES_NOTE
        assert rig.ctx.overrides.count(SMOKE_GATES_NOTE) == 1
        assert rig.stream.getvalue().count(SMOKE_GATES_NOTE) == 1, 'said once'
        # A resumed run keeps writing it: a finished stage folds its record's overrides back in.
        rig.ctx.overrides.clear()
        assert PriorStage('workload').done(rig.ctx) is True and rig.ctx.overrides[0] == SMOKE_GATES_NOTE
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _prior_plan())
        rig.run(PriorStage('workload'))
        assert rig.selection('prior-workload')['overrides'] == [] and rig.ctx.overrides == []
        assert 'smoke:' not in rig.stream.getvalue()


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
