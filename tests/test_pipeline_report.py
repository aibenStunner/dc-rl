"""The report and the cross-algorithm comparison of the training pipeline.

``pipeline/report.py`` turns the verified records the stages wrote into ``<algo>/report.md`` and, across
algorithms, into one comparison. These tests pin what would mislead a reader of the thesis if it were wrong:

- the unseen workload trace and the previously viewed months are two sections with two labels, each fed by
  its own verdict, and the viewed months are never called held out in the viewed section;
- the report keeps the style rules: no em or en dash anywhere, no parentheses in prose or table cells;
- money is formatted from cents by ``console.format_usd`` and never by hand;
- the pair chain section gives the configured order, the actors each stage received and left with, and
  says which stages carried their inputs;
- ``compare`` ranks the algorithms it can verify, keeps the opt-in algorithms in their own table, and
  names every algorithm it cannot rank instead of ranking it;
- a smoke run reports no test set, a stage that has not run is "not run yet" and never an error, a record
  that does not verify stops the report naming it, and building the report writes nothing.

The rig is Task 13's, 13a's and 14's, imported from their test modules: a canned run directory under
``results/pipeline-smoke/``, the canned trainer and scorer, the gate stubs, and the final stage's seams.
Every run in these tests is the real stages run over that rig, so the records the report reads have the
shapes the stages write, not shapes written by hand here. The held-out trace is never named in this file:
its name is read from the config, and every test runs under ``_watch_opens``, which refuses to open the
real file.
"""
import contextlib
import dataclasses
import json
import os
import re
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from tests.test_pipeline_stages import (    # Task 13's rig: none of these names is collected as a test
    CFG,
    _expect_stop,
    _joint_plan,
    _patched,
    _prior_plan,
    _seed_plan,
    _summary,
    assert_raises,
    gate_frozen_label,
)
from tests.test_pipeline_pair_stages import NO_WINNER, _ctx, _flip_byte        # Task 13a's rig
from tests.test_pipeline_final import _final_rig, _snapshot, _watch_opens, _workspace      # Task 14's rig
from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.utils.validation_scalars import SOURCE_GATE_KEYS
from pipeline import report, stages
from envs.sourced_cooling_plant import resolve_cooling_plant
from pipeline.config import (ALGORITHM_GROUPS, ENV_YAML, OFF_POLICY_GROUPS, PRIORS, ROOT, THESIS_YAML,
                             pair_stage_name, parse_pipeline_config)
from pipeline.console import format_usd
from pipeline.final import FinalStage, _CHAIN_TRIO
from pipeline.records import Manifest, read_record, sha256_file, write_record
from pipeline.report import DISCLOSURES, ReportStage, build_report, compare, write_report
from pipeline.stages import PipelineStop, build_training_stages, run_stages
from pipeline.tracking import PipelineTracker

HELD_OUT_NAME = CFG.traces.heldout                          # taken from the canned config, never typed here
HELD_OUT_STEM = Path(HELD_OUT_NAME).stem
TEST_MONTHS = ('march', 'june', 'september', 'december')
SECTIONS = ('Outcome', 'Held-out trace', 'Previously viewed months', 'Validation months', 'Selection months',
            'Per-seed winners', 'Pair chain', 'Gates', 'Overrides', 'Disclosures')
VIEWED_LABEL = 'previously viewed, not held out'
HELDOUT_LABEL = 'unseen workload trace'
PAIRS = tuple(pair_stage_name(pair) for pair in CFG.pair_order)
STAGES = tuple(f'prior-{prior}' for prior in CFG.prior_order) + PAIRS + ('joint',)


# --- Building canned runs -------------------------------------------------------------------------

def _run_chain(rig, *, pairs=None, joint_plan=None, prior_plan=None, through='joint', final_stage=True):
    """Run the real stages over the canned rig: baselines, priors, pair stages and the joint stage, then final."""
    ctx = _ctx(rig, pairs=pairs)
    if prior_plan is not None:
        for prior in PRIORS:
            rig.ws.set_plan(f'prior-{prior}', prior_plan)
    if joint_plan is not None:
        rig.ws.set_plan('joint', joint_plan)
    run_stages(ctx, build_training_stages(ctx), from_stage=None, until_stage=through)
    if final_stage:
        FinalStage().run(ctx)
    return ctx


@contextlib.contextmanager
def _full_run(*, pairs=None, joint_plan=None, prior_plan=None, through='joint', final_stage=True, cfg=CFG,
              seed_overrides=(), continue_unready=False, bases=None, plain_gaps=None):
    """A canned run through the final stage. Yields ``(rig, ctx)``."""
    with _final_rig(cfg=cfg) as rig:
        rig.ctx.overrides.extend(seed_overrides)
        rig.ctx.continue_on_unready_prior = continue_unready
        rig.bases.update(bases or {})
        rig.plain_gap_c.update(plain_gaps or {})
        ctx = _run_chain(rig, pairs=pairs, joint_plan=joint_plan, prior_plan=prior_plan, through=through,
                         final_stage=final_stage)
        yield rig, ctx


def _smoke_report(event, bill_c, *, demand_c=1000.0, clamp=0.0, unread=False):
    """A validation report of the one smoke month, winter, in the runner's JSON.

    A smoke run relaxes the five hard gates, so a clamping month is still eligible and the runner saves its actors.
    What stays strict is that every gate reading is there: ``unread`` leaves one out, as an environment that never
    reported it would, so the month is not eligible in a smoke run either and the runner saves no actors for it.
    """
    cases = [{'name': 'winter', 'init_day': 0, 'steps': fmv.month_steps(0),
              'summary': _summary(bill_c, demand_c=demand_c, clamp_steps=clamp)}]
    if unread:
        del cases[0]['summary'][SOURCE_GATE_KEYS[0]]
    return {'event': event, 'cases': cases, 'aggregate': fmv._aggregate_cases(cases), 'eligible': not unread}


def _smoke_prior_plan():
    # Seed 3 has no strictly eligible event: it never reported a gate reading, and in smoke that is what makes an
    # event ineligible. A clamp no longer does.
    return {1: _seed_plan({1: _smoke_report(1, 89500.0), 2: _smoke_report(2, 89000.0)}, 2, last_event=2),
            2: _seed_plan({1: _smoke_report(1, 89600.0), 2: _smoke_report(2, 89200.0)}, 2, last_event=2),
            3: _seed_plan({1: _smoke_report(1, 89000.0, unread=True)}, None, last_event=2)}


def _smoke_team_plan(frozen=100000.0, *, no_winner=False):
    warm = {1: _smoke_report(1, frozen)}
    if no_winner:         # no seed has a strictly eligible event, which is the only way a smoke stage has no winner
        return {seed: _seed_plan({1: _smoke_report(1, frozen + 500.0 + 10.0 * seed, unread=True)}, 1, warmup=warm,
                                 last_event=2)
                for seed in (1, 2, 3)}
    return {1: _seed_plan({1: _smoke_report(1, frozen - 500.0), 2: _smoke_report(2, frozen - 1000.0)}, 2,
                          warmup=warm, last_event=2),
            2: _seed_plan({1: _smoke_report(1, frozen + 300.0)}, 1, warmup=warm, last_event=2),
            3: _seed_plan({1: _smoke_report(1, frozen - 400.0, unread=True)}, None, warmup=warm, last_event=2)}


REFILL_KEY = 'episode/terminal/soc_restore_cost_c'


def _with_refill_cost(rig, cents):
    """Give every scored month a battery refill cost, so its adjusted bill is ``cents`` above its raw bill.

    The canned months refill for nothing, which would let a report that showed the raw bill pass. Every score but a
    replay gets it from the rig's scorer, and every report of every stage's plan gets it in the plan, so each
    replay, which copies the plan's own report, still matches exactly.
    """
    real = rig._summary_for
    rig.restore_extra_c += cents        # the transfer-gate stub's frozen figures, which the frozen scores must equal

    def summary_for(request):
        summary = dict(real(request))
        if not request['label'].startswith('replay ') and not gate_frozen_label(request):
            summary[REFILL_KEY] = summary.get(REFILL_KEY, 0.0) + cents
        return summary

    rig._summary_for = summary_for
    done = set()                                    # the plans share report objects between seeds, so add once
    for stage in rig.ws.plan['stages'].values():
        for seed in stage['seeds'].values():
            for group in ('events', 'warmup'):
                for report in seed[group].values():
                    if id(report) in done:
                        continue
                    done.add(id(report))
                    for case in report['cases']:
                        case['summary'][REFILL_KEY] = case['summary'].get(REFILL_KEY, 0.0) + cents
                    report['aggregate'] = fmv._aggregate_cases(report['cases'])
    rig.ws.plan_path.write_text(json.dumps(rig.ws.plan), encoding='utf-8')


def _tweak_scores(rig, *, peaks=None, ineligible=()):
    """Change what the canned scorer reports for some final months.

    ``peaks`` maps ``(arm, set, month)`` to a grid peak in kW. ``ineligible`` lists the ``(arm, set, month)`` the scorer
    reports as not strictly eligible, which it does by rewriting that month's out record before the stage reads it.
    """
    peaks = peaks or {}
    real_summary = rig._summary_for

    def summary_for(request):
        summary = dict(real_summary(request))
        if request['label'].startswith('final '):
            _, arm, set_name, month = request['label'].split()
            if (arm, set_name, month) in peaks:
                summary['grid_peak_kw'] = peaks[(arm, set_name, month)]
        return summary

    rig._summary_for = summary_for
    real_scorer = rig.ctx.scorer

    def scorer(requests, outs, *, workers):
        real_scorer(requests, outs, workers=workers)
        for out in map(Path, outs):
            data = json.loads(out.read_text(encoding='utf-8'))
            parts = data['label'].split()
            if parts[0] == 'final' and tuple(parts[1:]) in ineligible:
                data['strict_eligible'] = False
                os.chmod(out, 0o644)
                out.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n', encoding='utf-8')
                os.chmod(out, 0o444)

    rig.ctx.scorer = scorer


@contextlib.contextmanager
def _smoke_run(*, workspace=None, joint_no_winner=False):
    """A canned smoke run: every stage on the one smoke month, then the final stage's rehearsal."""
    with contextlib.ExitStack() as stack:
        ws = workspace if workspace is not None else stack.enter_context(_workspace())
        with _final_rig(smoke=True, workspace=ws) as rig:
            for prior in PRIORS:
                ws.set_plan(f'prior-{prior}', _smoke_prior_plan())
            for name in PAIRS:
                ws.set_plan(name, _smoke_team_plan())
            ws.set_plan('joint', _smoke_team_plan(no_winner=joint_no_winner))
            run_stages(rig.ctx, build_training_stages(rig.ctx), from_stage=None, until_stage='joint')
            FinalStage().run(rig.ctx)
            yield rig, rig.ctx


def _clone_algo(ws, source, algo, *, delta_c, trace_sha256=None, viewed=True):
    """File the final verdicts of ``algo``, an opt-in algorithm, beside the run of ``source``.

    The real pair stage cannot run an opt-in algorithm yet: its seed config has no ``actor_warmup_updates``,
    which the stage's warm-up check reads. ``compare`` reads only a manifest and the two verdicts, so these are
    ``source``'s authentic verdicts with the joint arm's bill moved by ``delta_c`` and filed under ``algo``'s own
    manifest.
    """
    algo_dir = ws.run_root / algo
    final_dir = algo_dir / 'stages' / 'final'
    final_dir.mkdir(parents=True)
    manifest = Manifest.load_or_create(algo_dir / 'manifest.json')
    for set_name in ('heldout', 'viewed')[:2 if viewed else 1]:
        verdict = read_record(ws.run_root / source / 'stages' / 'final' / f'verdicts-{set_name}.json', allow_smoke=False)
        verdict['algo'] = algo
        if trace_sha256 is not None and 'trace_sha256' in verdict:
            verdict['trace_sha256'] = trace_sha256
        joint = verdict['arms']['joint']
        for key in ('bill_c', 'adjusted_bill_c'):
            joint[key] += delta_c
            for month in joint['months'].values():
                month[key] += delta_c / len(joint['months'])
        path = final_dir / f'verdicts-{set_name}.json'
        digest = write_record(path, verdict, smoke=False)
        manifest.register(path.relative_to(ws.run_root).as_posix(), digest)
    manifest.save()


# --- Reading a report ------------------------------------------------------------------------------

def _headings(text):
    return [line for line in text.splitlines() if line.startswith('#')]


def _section(text, name):
    """``(heading line, body lines)`` of the ``## `` section called ``name``. The body runs to the next ``## ``."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith('## ')]
    (first,) = [i for i in starts if lines[i][3:].startswith(name)]
    later = [i for i in starts if i > first]
    return lines[first], lines[first + 1:(later[0] if later else len(lines))]


def _body_to_next_heading(text, name):
    """The lines under the ``name`` heading up to the next heading of any level."""
    lines = text.splitlines()
    (first,) = [i for i, line in enumerate(lines) if line.startswith('## ') and line[3:].startswith(name)]
    body = []
    for line in lines[first + 1:]:
        if line.startswith('#'):
            break
        body.append(line)
    return body


def _cells(line):
    assert line.startswith('|') and line.endswith('|'), line
    return [cell.strip() for cell in re.split(r'(?<!\\)\|', line[1:-1])]


def _tables(lines):
    """Every pipe table in ``lines`` as ``(headers, [row dict])``. Every row must be as wide as its header."""
    tables, block = [], []
    for line in list(lines) + ['']:
        if line.startswith('|'):
            block.append(line)
            continue
        if block:
            headers = _cells(block[0])
            assert all(re.fullmatch(r':?-{3,}:?', cell) for cell in _cells(block[1])), block[1]
            rows = []
            for row in block[2:]:
                cells = _cells(row)
                assert len(cells) == len(headers), f'a row of {len(cells)} cells under {headers}: {row}'
                rows.append(dict(zip(headers, cells)))
            tables.append((headers, rows))
            block = []
    return tables


def _only_table(lines):
    (headers, rows), = _tables(lines)
    return headers, rows


def _by_arm(rows):
    """Rows keyed by the first word of the Arm cell, so ``prior-workload s2 e4`` is ``prior-workload``."""
    return {row['Arm'].split()[0]: row for row in rows}


def _assert_style(text, where):
    """No em or en dash anywhere, and no parentheses in a prose line or a table cell."""
    assert '—' not in text and '–' not in text, f'{where}: a dash'
    fenced = False
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith('```'):
            fenced = not fenced
            continue
        if fenced or line.startswith('#'):
            continue
        if line.startswith('|'):
            cells = _cells(line)
            if all(re.fullmatch(r':?-{3,}:?', cell) for cell in cells):
                continue
            for cell in cells:
                assert '(' not in cell and ')' not in cell, f'{where} line {number}: parentheses in a cell: {line}'
        else:
            assert '(' not in line and ')' not in line, f'{where} line {number}: parentheses in prose: {line}'


def _verdict_total(verdict, arm):
    return math_fsum(month['adjusted_bill_c'] for month in verdict['arms'][arm]['months'].values())


def math_fsum(values):
    import math
    return math.fsum(values)


def _assert_trio_sentence_names_its_set(outcome, heldout):
    """The only sentence that gives the chain's effect on the test set starts by naming that set, so it cannot be
    read as a validation figure, even straight after a paragraph of best validation figures."""
    chain, priors = _verdict_total(heldout, 'frozen-chain-trio'), _verdict_total(heldout, 'frozen-priors-trio')
    assert chain != priors, 'the canned trios must differ for this check to mean anything'
    (paragraph,) = [p for p in outcome.split('\n\n') if 'the frozen-priors trio bills' in p]
    assert paragraph.startswith(f'On the {HELDOUT_LABEL}, the frozen chain trio bills {_usd(chain)} and the '
                                f'frozen-priors trio bills {_usd(priors)}, so the pair chain changed the bill by '
                                f'{_usd(chain - priors, signed=True)}.'), paragraph


def _usd(cents, **kwargs):
    return format_usd(cents, **kwargs)


def _yes(flag):
    return 'yes' if flag else 'no'


def _ordered(months):
    """A ``{month: listing or day}`` mapping's names in calendar order, by init day."""
    def day(item):
        value = item[1]
        return value['init_day'] if isinstance(value, dict) else value
    return [name for name, _ in sorted(months.items(), key=day)]


# --- Tests -----------------------------------------------------------------------------------------

def test_report_labels_heldout_and_viewed_separately():
    with _full_run() as (rig, ctx):
        text = build_report(ctx)
        headings = [line for line in text.splitlines() if line.startswith('## ')]
        assert len(headings) == len(SECTIONS) and all(
            heading[3:].startswith(name) for heading, name in zip(headings, SECTIONS)), headings
        assert text.splitlines()[0].startswith('# ')

        heldout_heading, heldout = _section(text, 'Held-out trace')
        viewed_heading, viewed = _section(text, 'Previously viewed months')
        assert HELDOUT_LABEL in heldout_heading and VIEWED_LABEL not in heldout_heading
        assert VIEWED_LABEL in viewed_heading and HELDOUT_LABEL not in viewed_heading
        assert text.count(VIEWED_LABEL) == 1, 'the viewed label appears once, in its heading'
        assert not any('previously viewed' in line for line in heldout)

        # Each section is fed by its own verdict: all-noop bills 99000 a month on the viewed set and 100000 on
        # the held-out one, so a swap shows in the all-noop row.
        figures = {}
        for set_name, body in (('heldout', heldout), ('viewed', viewed)):
            verdict = rig.verdicts(set_name)
            headers, rows = _tables(body)[0]
            arms = _by_arm(rows)
            assert headers[0] == 'Arm' and headers[1:5] == [name.capitalize() for name in TEST_MONTHS], headers
            assert 'Four months' in headers
            assert list(arms) == ['all-noop', 'all-rule', 'prior-workload', 'prior-cooling', 'prior-battery',
                                  'frozen-priors-trio', 'frozen-chain-trio', 'joint']
            for arm, row in arms.items():
                months = verdict['arms'][arm]['months']
                assert [row[name.capitalize()] for name in TEST_MONTHS] == [
                    _usd(months[name]['adjusted_bill_c']) for name in TEST_MONTHS], (set_name, arm)
                assert row['Four months'] == _usd(_verdict_total(verdict, arm)), (set_name, arm)
            figures[set_name] = arms['all-noop']['Four months']
        assert figures == {'heldout': '$4,000.60', 'viewed': '$3,960.60'}, figures
        assert '$3,960.60' not in '\n'.join(heldout) and '$4,000.60' not in '\n'.join(viewed)

        # The unseen trace's SHA-256, as recorded, is printed. Its file name never is.
        assert rig.verdicts('heldout')['trace_sha256'] in '\n'.join(heldout)
        assert HELD_OUT_NAME not in text and HELD_OUT_STEM not in text


def test_report_never_calls_viewed_months_held_out():
    with _full_run() as (rig, ctx):
        for variant, text in (('real', build_report(ctx)),):
            heading, _ = _section(text, 'Previously viewed months')
            assert VIEWED_LABEL in heading, variant
            body = _body_to_next_heading(text, 'Previously viewed months')
            assert body and not any(line.startswith('#') for line in body)
            lowered = '\n'.join(body).lower()
            assert 'held out' not in lowered and 'held-out' not in lowered, variant
            _, whole = _section(text, 'Previously viewed months')
            assert not any(line.startswith('#') for line in whole), 'the viewed section has no sub-heading'
            for line in text.splitlines():
                if 'previously viewed' in line.lower() and not line.startswith('#'):
                    assert 'held out' not in line.lower() and 'held-out' not in line.lower(), line
            headers, _rows = _only_table([line for line in body if line.startswith('|')][:10])
            assert not any('held' in header.lower() for header in headers)
    with _smoke_run() as (rig, ctx):
        text = build_report(ctx)
        body = _body_to_next_heading(text, 'Previously viewed months')
        assert body and 'held out' not in '\n'.join(body).lower() and 'held-out' not in '\n'.join(body).lower()


def test_report_style():
    seeded = 'a note (with parentheses) — and a dash – in it'      # record text is cleaned, not trusted
    with _full_run(pairs={'pair-workload-cooling': NO_WINNER}, seed_overrides=(seeded,)) as (rig, ctx):
        full = build_report(ctx)
        _assert_style(full, 'a full run')
        assert 'a note' in full and 'with parentheses' in full, 'the seeded override is still shown'
        assert len(_tables(full.splitlines())) >= 8, 'the style check saw the report tables'
        # One report line, whole, to prove the checker would see a parenthesis in a table cell or in prose.
        for broken in (full.replace('| Arm |', '| Arm (x) |', 1), full + '\nan aside (like this)\n',
                       full.replace('## Gates', '## Gates — here\nand – there', 1)):
            assert_raises(AssertionError, _assert_style, broken, 'a broken report')

        # The comparison obeys the same rules, whatever its rows hold.
        text = compare(rig.ws.base, rig.ws.run_root.name)
        _assert_style(text, 'compare')
    with _smoke_run() as (rig, ctx):
        _assert_style(build_report(ctx), 'a smoke run')
    with _full_run(through='prior-cooling', final_stage=False) as (rig, ctx):
        _assert_style(build_report(ctx), 'a partial run')


def test_money_from_cents():
    # The marker rides on every string ``format_usd`` returns, so a dollar written any other way has no marker.
    mark = '⁣'
    calls = []

    def marked(cents, *, signed=False):
        calls.append((cents, signed))
        return mark + format_usd(cents, signed=signed)

    # Cents that a float written by hand gets wrong: 1.5 c is $0.02 and not $0.01, 2.5 c is $0.03, half a cent
    # is $0.01, and a seven digit figure ending in half a cent rounds up, not down to the even cent.
    assert [format_usd(cents) for cents in (0.5, 1.5, 2.5, 1234567.5, 9876543.0)] == [
        '$0.01', '$0.02', '$0.03', '$12,345.68', '$98,765.43']
    assert f'{1.5 / 100:.2f}' == '0.01' and f'{1234567.5 / 100:,.2f}' == '12,345.67', 'the cents expose a float bug'

    bases = {('all-noop', 'heldout'): 123456.375, ('joint', 'heldout'): 123453.375, ('all-rule', 'heldout'): 223456.375,
             ('frozen-chain-trio', 'heldout'): 123457.5, ('all-noop', 'viewed'): 345678.125,
             ('joint', 'viewed'): 345676.5}
    with _full_run(bases=bases) as (rig, ctx):
        with _patched(report, 'format_usd', marked):
            text = build_report(ctx)
        amounts = list(re.finditer(r'[-+]?\$[\d,]+\.\d\d', text))
        assert len(amounts) > 150 and calls, 'the report shows its money'
        loose = [text[max(0, m.start() - 12):m.end()] for m in amounts if text[m.start() - 1] != mark]
        assert not loose, f'dollars not made by format_usd: {loose[:3]}'
        assert any(signed for _, signed in calls), 'signed differences go through format_usd too'

        plain = build_report(ctx).replace(mark, '')
        heldout = rig.verdicts('heldout')
        noop = _verdict_total(heldout, 'all-noop')          # 4 x 123456.375 + 60 = 493885.5 c
        joint = _verdict_total(heldout, 'joint')            # 4 x 123453.375 + 60 = 493873.5 c
        assert (noop, joint) == (493885.5, 493873.5)
        assert _usd(noop) == '$4,938.86' and f'{noop / 100:,.2f}' == '4,938.85', 'half a cent rounds up, not down'
        assert '$4,938.86' in plain and '4,938.85' not in plain
        assert _usd(joint - noop, signed=True) == '-$0.12'
        assert f'{abs(joint - noop) / 100:.2f}' == '0.12'
        # The seven digit sum of the all-rule arm and the half cent in the viewed difference.
        assert _usd(_verdict_total(heldout, 'all-rule')) in plain
        viewed = rig.verdicts('viewed')
        gap = _verdict_total(viewed, 'joint') - _verdict_total(viewed, 'all-noop')
        assert _usd(gap) in plain or _usd(gap, signed=True) in plain or _usd(-gap) in plain

    # No dollar sign is written in the module's code. Docstrings are skipped, strings that build a dollar
    # figure are not, so a hand-made float dollar cannot hide in an f-string.
    import ast
    source = Path(report.__file__).read_text(encoding='utf-8')
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add(id(first.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            assert '$' not in node.value, f'report.py writes a dollar sign itself: {node.value!r}'
    assert not any('$' in item for item in DISCLOSURES)
    assert 'format_usd' in source and ':.2f' not in source and 'round(' not in source


def test_compare_refuses_missing_final():
    with _workspace() as ws:
        with _final_rig(workspace=ws, algo='happo') as rig:
            rig.bases[('joint', 'heldout')] = 85000.0
            _run_chain(rig)
        with _final_rig(workspace=ws, algo='mappo') as rig:            # the chain ran, the final stage did not
            _run_chain(rig, final_stage=False)
        with _final_rig(workspace=ws, algo='hatrpo') as rig:           # a final stage whose verdict was changed
            _run_chain(rig)
        verdict = ws.run_root / 'hatrpo' / 'stages' / 'final' / 'verdicts-heldout.json'
        _flip_byte(verdict)
        with _final_rig(workspace=ws, algo='haa2c') as rig:            # both verdicts fine, an earlier record changed
            _run_chain(rig)
        _flip_byte(ws.run_root / 'haa2c' / 'stages' / 'prior-workload' / 'selection.json')

        before = _snapshot(ws.base)
        text = compare(ws.base, 'run')
        assert _snapshot(ws.base) == before, 'compare is read only'
        _assert_style(text, 'compare')

        discrete = _tables(_section(text, 'Discrete algorithms')[1])
        assert len(discrete) == 1
        _, rows = discrete[0]
        assert [row['Algorithm'] for row in rows] == ['happo'] and rows[0]['Rank'] == '1'
        assert 'mappo' not in '\n'.join(line for line in text.splitlines() if line.startswith('|'))
        assert 'hatrpo' not in '\n'.join(line for line in text.splitlines() if line.startswith('|'))

        not_ranked = '\n'.join(_section(text, 'Not ranked')[1])
        mappo = next(line for line in not_ranked.splitlines() if line.startswith('- mappo'))
        assert 'final stage' in mappo and 'missing' in mappo, mappo
        hatrpo = next(line for line in not_ranked.splitlines() if line.startswith('- hatrpo'))
        assert 'verdicts-heldout.json' in hatrpo and 'does not verify' in hatrpo, hatrpo
        haa2c = next(line for line in not_ranked.splitlines() if line.startswith('- haa2c'))
        assert 'haa2c/stages/prior-workload/selection.json' in haa2c and 'does not verify' in haa2c, haa2c
        assert 'haa2c' not in '\n'.join(line for line in text.splitlines() if line.startswith('|'))

    # With nothing to rank, there is nothing to say: the command stops, naming each algorithm.
    with _workspace() as ws:
        with _final_rig(workspace=ws, algo='mappo') as rig:
            _run_chain(rig, final_stage=False)
        error = _expect_stop(lambda: compare(ws.base, 'run'), 'mappo', 'final stage')
        assert error.stage == 'compare'
        _expect_stop(lambda: compare(ws.base, 'no-such-run'), 'no-such-run')
        for bad in ('', '..', 'a/b', '.'):
            assert_raises(PipelineStop, compare, ws.base, bad)
    # A smoke run has no held-out set, so there is nothing to compare.
    with _workspace() as ws:
        with _smoke_run(workspace=ws):
            pass
        error = _expect_stop(lambda: compare(ws.base, 'run'), 'smoke', 'no held-out set')
        assert error.stage == 'compare'


def test_compare_separates_continuous_table():
    with _workspace() as ws:
        for algo, joint_base in (('happo', 85500.0), ('mappo', 85000.0), ('haa2c', 86500.0)):
            with _final_rig(workspace=ws, algo=algo) as rig:
                rig.bases[('joint', 'heldout')] = joint_base
                _run_chain(rig)
        with _final_rig(workspace=ws, algo='hatrpo') as rig:            # no eligible joint winner at all
            _run_chain(rig, joint_plan=_joint_plan(fail_all=True))
        for algo, delta_c in (('haddpg', -8000.0), ('matd3', -4000.0)):     # both bill less than every discrete joint
            _clone_algo(ws, 'happo', algo, delta_c=delta_c)

        before = _snapshot(ws.base)
        text = compare(ws.base, 'run')
        assert _snapshot(ws.base) == before

        discrete_heading, discrete_body = _section(text, 'Discrete algorithms')
        optin_heading, optin_body = _section(text, 'Opt-in algorithms')
        (_, discrete), = _tables(discrete_body)
        (_, optin), = _tables(optin_body)
        # Ranked by the joint headline's four-month bill on the unseen trace, lowest first. Ranks restart per table.
        assert [row['Algorithm'] for row in discrete] == ['mappo', 'happo', 'haa2c', 'hatrpo']
        assert [row['Rank'] for row in discrete] == ['1', '2', '3', 'no eligible joint']
        assert [row['Algorithm'] for row in optin] == ['haddpg', 'matd3']
        assert [row['Rank'] for row in optin] == ['1', '2']
        assert not {row['Algorithm'] for row in discrete} & {'haddpg', 'matd3', 'maddpg', 'hatd3'}
        assert not {row['Algorithm'] for row in optin} & {'happo', 'mappo', 'haa2c', 'hatrpo', 'hasac', 'had3qn'}

        for algo in ('mappo', 'happo', 'haddpg'):
            verdict = read_record(ws.run_root / algo / 'stages' / 'final' / 'verdicts-heldout.json', allow_smoke=False)
            row = next(r for r in discrete + optin if r['Algorithm'] == algo)
            assert row['Joint four months'] == _usd(_verdict_total(verdict, 'joint'))
            assert row['Versus all-noop'] == _usd(
                _verdict_total(verdict, 'joint') - _verdict_total(verdict, 'all-noop'), signed=True)
            assert row['All-noop'] == _usd(_verdict_total(verdict, 'all-noop'))
            assert row['All-rule'] == _usd(_verdict_total(verdict, 'all-rule'))
            assert row['Frozen chain trio'] == _usd(_verdict_total(verdict, 'frozen-chain-trio'))
            assert row['Joint headline'] == 'seed {seed} event {event}'.format(**verdict['joint']['headline'])
        lost = next(r for r in discrete if r['Algorithm'] == 'hatrpo')
        assert lost['Joint four months'] == 'none' and lost['Joint headline'] == 'none' and lost['Versus all-noop'] == 'none'
        assert lost['All-noop'] == _usd(4 * 100000.0 + 60.0)
        assert 'not ranked against the discrete' in '\n'.join(optin_body).lower() or \
            'never ranked against the discrete' in '\n'.join(optin_body).lower() or \
            'ranked among themselves' in '\n'.join(optin_body).lower()
        assert 'Not ranked' not in text or '- ' not in '\n'.join(_section(text, 'Not ranked')[1])


def _stage_block(text, stage):
    """The lines under the ``### <stage>`` heading in the Pair chain section."""
    _, body = _section(text, 'Pair chain')
    first = body.index(f'### {stage}')
    block = []
    for line in body[first + 1:]:
        if line.startswith('#'):
            break
        block.append(line)
    return block


def test_pair_chain_section():
    with _full_run(pairs={'pair-workload-cooling': NO_WINNER}) as (rig, ctx):
        text = build_report(ctx)
        _, body = _section(text, 'Pair chain')
        assert 'Configured order: pair-workload-battery, pair-workload-cooling, pair-cooling-battery.' in body
        headers, rows = _only_table([line for line in body if line.startswith('|')])
        assert headers == ['Order', 'Stage', 'Outcome', 'Carried']
        assert [(row['Order'], row['Stage'], row['Carried']) for row in rows] == [
            ('1', 'pair-workload-battery', 'its headline'), ('2', 'pair-workload-cooling', 'its inputs'),
            ('3', 'pair-cooling-battery', 'its headline')]
        assert [row['Outcome'] for row in rows] == ['headline', 'no eligible winner', 'headline']
        stage_headings = [line[4:] for line in body if line.startswith('### ')]
        assert stage_headings[:3] == list(PAIRS), 'one block per stage, in the configured order'

        wb = _stage_block(text, 'pair-workload-battery')
        assert 'pair-workload-battery carried its headline.' in wb and not any('carried its inputs' in l for l in wb)
        assert ('Received: workload prior from prior-workload seed 2 event 4, '
                'battery prior from prior-battery seed 2 event 4.') in wb
        assert ('Left with: workload v1 from pair-workload-battery seed 1 event 8, '
                'battery v1 from pair-workload-battery seed 1 event 8.') in wb

        wc = _stage_block(text, 'pair-workload-cooling')
        assert 'pair-workload-cooling carried its inputs.' in wc and not any('carried its headline' in l for l in wc)
        received = ('workload v1 from pair-workload-battery seed 1 event 8, '
                    'cooling prior from prior-cooling seed 2 event 4')
        assert f'Received: {received}.' in wc
        assert f'Left with: {received}.' in wc, 'a stage that carried its inputs leaves with what it received'

        cb = _stage_block(text, 'pair-cooling-battery')
        assert 'pair-cooling-battery carried its headline.' in cb
        assert ('Received: cooling prior from prior-cooling seed 2 event 4, '
                'battery v1 from pair-workload-battery seed 1 event 8.') in cb
        assert ('Left with: cooling v1 from pair-cooling-battery seed 1 event 8, '
                'battery v2 from pair-cooling-battery seed 1 event 8.') in cb

        # Every line is the record's: each stage's actors, seed and event come from its own selection record.
        for stage in PAIRS:
            record = rig.selection(stage)
            block = '\n'.join(_stage_block(text, stage))
            for key in ('incoming', 'carried'):
                for ref in record[key].values():
                    assert f'from {ref["origin_stage"]} seed {ref["seed"]} event {ref["event"]}' in block
            assert (f'{stage} carried its ' + ('headline' if record['carry'] == 'headline' else 'inputs')
                    + '.') in block
        assert 'judged on the validation months only' in '\n'.join(body)
        assert 'frozen chain trio against the frozen-priors trio' in '\n'.join(body)
        trios = '\n'.join(_stage_block(text, 'Frozen trios')) if '### Frozen trios' in body else ''
        assert 'Frozen-priors trio' in trios and 'Frozen chain trio' in trios and 'differ' in trios

    # Another configured order: the section follows the config, not the shipped list.
    custom = dataclasses.replace(CFG, pair_order=(('cooling', 'battery'), ('workload', 'cooling'),
                                                  ('workload', 'battery')))
    with _full_run(cfg=custom, pairs={'pair-workload-cooling': NO_WINNER}) as (rig, ctx):
        text = build_report(ctx)
        _, body = _section(text, 'Pair chain')
        assert 'Configured order: pair-cooling-battery, pair-workload-cooling, pair-workload-battery.' in body
        _, rows = _only_table([line for line in body if line.startswith('|')])
        assert [(row['Order'], row['Stage'], row['Carried']) for row in rows] == [
            ('1', 'pair-cooling-battery', 'its headline'), ('2', 'pair-workload-cooling', 'its inputs'),
            ('3', 'pair-workload-battery', 'its headline')]
        assert [line[4:] for line in body if line.startswith('### ')][:3] == [
            'pair-cooling-battery', 'pair-workload-cooling', 'pair-workload-battery']
        first = _stage_block(text, 'pair-cooling-battery')
        assert ('Received: cooling prior from prior-cooling seed 2 event 4, '
                'battery prior from prior-battery seed 2 event 4.') in first
        last = _stage_block(text, 'pair-workload-battery')
        assert ('Received: workload prior from prior-workload seed 2 event 4, '
                'battery v1 from pair-cooling-battery seed 1 event 8.') in last
        assert 'pair-workload-cooling carried its inputs.' in _stage_block(text, 'pair-workload-cooling')

    # A pair stage that has not run is not an error. It says so.
    with _full_run(through='pair-workload-battery', final_stage=False) as (rig, ctx):
        text = build_report(ctx)
        assert 'pair-workload-battery carried its headline.' in _stage_block(text, 'pair-workload-battery')
        for stage in PAIRS[1:]:
            assert 'Not run yet.' in _stage_block(text, stage)


AIR_COOLED = ('The facility is air-cooled: air-cooled chillers with a dry-cooler water economizer, from the sourced '
              'plant in envs/sourced_cooling_plant.py. It evaporates no water, so cooling water use is zero and the '
              'water metrics read 0 by design.')
WATER_COOLED = ('The facility is water-cooled: water-cooled chillers with an open cooling tower and a tower '
                'water-side economizer, from the plant in envs/water_cooled_plant.py. Makeup water is reported as '
                'dc_water_usage and in the water metrics. Winter water use is overstated, because evaporation is all '
                'latent heat and no freeze protection is modelled. The limits of the plant are in '
                'sphinx/usage/water_cooled_plant.rst.')
LEGACY_COOLING = ("The facility uses SustainDC's original cooling model, not the sourced plant. Its cooling water "
                  "use reads 0 because the model's water estimate is an unsourced placeholder that nothing calls.")
PLANT_SENTENCES = {'dry_cooler': AIR_COOLED, 'cooling_tower': WATER_COOLED, 'legacy': LEGACY_COOLING}
OFF_POLICY_STEPS = ('An off-policy seed consumes 0.6% more environment steps than an on-policy seed in a prior stage '
                    'and 0.5% more in a pair or joint stage, 1,648,400 and 1,976,080 steps, because the off-policy '
                    'runners take 10,000 extra random-fill steps.')
_ABSENT = object()


@contextlib.contextmanager
def _plant_rig(plant, *, algo='happo', smoke=False, budget=None, env_name=None):
    """A canned rig, no stage run, over a config that may name an environment yaml of its own.

    ``plant`` None keeps the shipped environment yaml. Any other ``plant`` writes a copy of the shipped yaml with its
    ``cooling_plant`` block set to ``plant``, or removed when ``plant`` is ``_ABSENT``, and names it in the config.
    ``budget``, when given, replaces the config's budget. ``env_name`` with ``plant`` None names a yaml that is not
    there. The yaml sits in the rig's workspace under ``results/pipeline-smoke/``, which the rig removes on exit.
    """
    env = yaml.safe_load((ROOT / ENV_YAML).read_text(encoding='utf-8'))
    if plant is _ABSENT:
        del env['cooling_plant']
    elif plant is not None:
        env['cooling_plant'] = plant
    with _workspace() as ws:
        cfg = CFG
        if plant is not None or env_name is not None:
            name = env_name or 'environment-under-test.yaml'
            if plant is not None:
                (ws.base / name).write_text(yaml.safe_dump(env), encoding='utf-8')
            cfg = dataclasses.replace(cfg, env_config=(ws.base / name).relative_to(ROOT).as_posix())
        if budget is not None:
            cfg = dataclasses.replace(cfg, budget=budget)
        with _final_rig(workspace=ws, algo=algo, smoke=smoke, cfg=cfg) as rig:
            yield rig


def _disclosure_lines(text):
    _, body = _section(text, 'Disclosures')
    assert all(line.startswith('- ') for line in body if line)
    return [line[2:] for line in body if line]


def _assert_plant_sentence(rig, wanted):
    """The report holds the plant sentence ``wanted`` once and neither of the other two."""
    lines = _disclosure_lines(build_report(rig.ctx))
    for kind, sentence in PLANT_SENTENCES.items():
        assert lines.count(sentence) == (1 if kind == wanted else 0), (kind, wanted)
    assert [line for line in lines if line.startswith('The facility')] == [PLANT_SENTENCES[wanted]]
    assert lines[:len(DISCLOSURES)] == list(DISCLOSURES), 'the fixed disclosures come first, in order'
    return lines


def _off_policy_lines(text):
    return [line for line in _disclosure_lines(text) if line.startswith('An off-policy seed consumes')]


def test_report_section_order_and_disclosures():
    assert isinstance(DISCLOSURES, tuple) and len(DISCLOSURES) == 11 and all(isinstance(t, str) for t in DISCLOSURES)
    joined = ' '.join(DISCLOSURES)
    for phrase in ('calibrated in A10', 'A8 battery', '5000 kW', 'A9 step 2', 'C2', '5500 kW',
                   'setpoint hold', 'joint R', 'frozen battery', 'seeded wrapper', 'happo and mappo', 'PPO',
                   'hatrpo', 'does not drive its policy step', 'unseen load only', 'configured order',
                   'partners change along the chain', 'first meet in the joint stage',
                   'validation months only', 'frozen chain trio against the frozen-priors trio',
                   'The rule floor of 5000 kW, the 15 °C cooling rule and the learner floor were picked on the '
                   'training trace',
                   'They stay fixed on the held-out trace, which is part of what the test measures',
                   'With one learner, happo and mappo both reduce to PPO. Under the shared settings',
                   'their priors differ only in the yaml keys those settings leave alone'):
        assert phrase in joined, phrase
    # The plant sentence and the step count depend on the run, so they are not in the fixed tuple.
    assert 'air-cooled' not in joined and 'off-policy' not in joined
    for item in tuple(DISCLOSURES) + tuple(PLANT_SENTENCES.values()) + (OFF_POLICY_STEPS,):
        assert item.endswith('.') and '—' not in item and '–' not in item and '(' not in item and '$' not in item
        assert not any(line != line.strip() for line in item.splitlines())
    assert report.AIR_COOLED_DISCLOSURE == AIR_COOLED
    assert report.WATER_COOLED_DISCLOSURE == WATER_COOLED
    assert report.LEGACY_COOLING_DISCLOSURE == LEGACY_COOLING
    with _full_run() as (rig, ctx):
        text = build_report(ctx)
        _, body = _section(text, 'Disclosures')
        # The shipped config is the sourced air-cooled plant and the canned rig runs happo: the fixed items and
        # the air-cooled sentence, and no off-policy step count.
        assert [line for line in body if line] == [f'- {item}' for item in list(DISCLOSURES) + [AIR_COOLED]]
        assert 'Both bill sources' not in text, 'only one bill source is shown for a frozen pair'
        assert text.endswith('\n') and not text.endswith('\n\n')


def test_air_cooled_disclosure_matches_the_shipped_environment():
    """The pipeline environment is the sourced air-cooled plant, and a report on it says so, with no water."""
    env = yaml.safe_load((ROOT / ENV_YAML).read_text(encoding='utf-8'))
    plant = resolve_cooling_plant(env['cooling_plant'])
    assert plant['model'] == 'sourced' and plant['heat_rejection'] == 'dry_cooler', plant
    with _plant_rig(None) as rig:
        assert rig.ctx.cfg.env_config == ENV_YAML
        _assert_plant_sentence(rig, 'dry_cooler')


def test_disclosure_for_a_sourced_dry_cooler_plant():
    for plant in ({'model': 'sourced', 'server_airflow': 'ashrae_2011_upper', 'sizing_hvac': 'plant'},
                  {'model': 'sourced', 'heat_rejection': 'dry_cooler'}):
        with _plant_rig(plant) as rig:
            assert rig.ctx.cfg.env_config != ENV_YAML
            _assert_plant_sentence(rig, 'dry_cooler')


def test_disclosure_for_a_cooling_tower_plant():
    """A config whose environment sets the cooling tower prints the water-cooled sentence, not the air-cooled one."""
    plant = {'model': 'sourced', 'server_airflow': 'ashrae_2011_upper', 'sizing_hvac': 'plant',
             'heat_rejection': 'cooling_tower', 'cycles_of_concentration': 4.0}
    with _plant_rig(plant) as rig:
        lines = _assert_plant_sentence(rig, 'cooling_tower')
        assert 'evaporates no water' not in ' '.join(lines)
    plant['cycles_of_concentration'] = 3.0
    with _plant_rig(plant) as rig:
        _assert_plant_sentence(rig, 'cooling_tower')


def test_disclosure_for_the_legacy_cooling_model():
    with _plant_rig({'model': 'legacy'}) as rig:
        _assert_plant_sentence(rig, 'legacy')
    with _plant_rig(_ABSENT) as rig:                 # no cooling_plant block: the resolver's default, the legacy model
        assert 'cooling_plant' not in yaml.safe_load((ROOT / rig.ctx.cfg.env_config).read_text(encoding='utf-8'))
        _assert_plant_sentence(rig, 'legacy')


def test_plant_disclosure_follows_a_smoke_run_too():
    with _plant_rig({'model': 'sourced', 'heat_rejection': 'cooling_tower'}, smoke=True) as rig:
        assert rig.ctx.smoke
        _assert_plant_sentence(rig, 'cooling_tower')


def _record_plant(rig, plant):
    """Set or remove the ``cooling_plant`` block of the rig's ``run.json``, as a run created before the block was."""
    path = rig.ws.run_root / 'run.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    data.pop('cooling_plant', None)
    if plant is not _ABSENT:
        data['cooling_plant'] = plant
    os.chmod(path, 0o644)
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def test_plant_disclosure_follows_the_block_run_json_recorded():
    """The plant run.json recorded when the run was created wins over the environment yaml as it reads today.

    A run.json written before the block existed falls back to resolving the run's environment yaml.
    """
    tower = resolve_cooling_plant({'model': 'sourced', 'heat_rejection': 'cooling_tower'})
    with _plant_rig(None) as rig:                                # the shipped yaml is the dry cooler
        _record_plant(rig, tower)
        _assert_plant_sentence(rig, 'cooling_tower')
        _record_plant(rig, resolve_cooling_plant({'model': 'legacy'}))
        _assert_plant_sentence(rig, 'legacy')
        _record_plant(rig, _ABSENT)
        _assert_plant_sentence(rig, 'dry_cooler')
        _record_plant(rig, {'model': 'sourced', 'heat_rejection': 'steam'})
        _expect_stop(lambda: build_report(rig.ctx), 'run.json', 'heat_rejection')
    with _plant_rig({'model': 'sourced', 'heat_rejection': 'cooling_tower'}) as rig:
        _record_plant(rig, resolve_cooling_plant({'model': 'sourced', 'heat_rejection': 'dry_cooler'}))
        _assert_plant_sentence(rig, 'dry_cooler')


def test_report_stops_when_the_cooling_plant_cannot_be_read():
    """A report never guesses how the facility is cooled: an unreadable or invalid plant stops it, naming the file."""
    with _plant_rig({'model': 'legacy', 'heat_rejection': 'cooling_tower'}) as rig:
        _expect_stop(lambda: build_report(rig.ctx), 'environment-under-test.yaml', "needs cooling_plant.model 'sourced'")
    with _plant_rig({'model': 'sourced', 'heat_rejection': 'steam'}) as rig:
        _expect_stop(lambda: build_report(rig.ctx), 'environment-under-test.yaml', 'heat_rejection')
    with _plant_rig(None, env_name='no-such-environment.yaml') as rig:
        _expect_stop(lambda: build_report(rig.ctx), 'no-such-environment.yaml')


def test_off_policy_step_disclosure_is_for_off_policy_runs_only():
    with _plant_rig(None, algo='happo') as rig:
        assert _off_policy_lines(build_report(rig.ctx)) == []
    for algo in ('hasac', 'had3qn', 'maddpg'):
        with _plant_rig(None, algo=algo) as rig:
            assert _off_policy_lines(build_report(rig.ctx)) == [OFF_POLICY_STEPS], algo
            lines = _disclosure_lines(build_report(rig.ctx))
            assert lines == list(DISCLOSURES) + [AIR_COOLED, OFF_POLICY_STEPS]


def test_off_policy_step_disclosure_matches_the_budget_and_the_yamls():
    """The step counts and percentages of the shipped sentence follow from the shipped budget and the six yamls."""
    cfg = parse_pipeline_config(yaml.safe_load((ROOT / THESIS_YAML).read_text(encoding='utf-8')))
    off_policy = sorted(name for name, group in ALGORITHM_GROUPS.items() if group in OFF_POLICY_GROUPS)
    assert off_policy == ['had3qn', 'haddpg', 'hasac', 'hatd3', 'maddpg', 'matd3']
    fills = {yaml.safe_load((ROOT / 'harl' / 'configs' / 'algos_cfgs' / f'{name}.yaml').read_text(
        encoding='utf-8'))['train']['warmup_steps'] for name in off_policy}
    assert len(fills) == 1, f'the six off-policy yamls disagree on warmup_steps: {sorted(fills)}'
    fill = fills.pop()

    def steps(budget):
        return budget.updates * budget.episode_length * budget.n_rollout_threads

    assert steps(cfg.budget.pair) == steps(cfg.budget.joint), 'the shipped sentence says pair or joint with one figure'
    for budget in (cfg.budget.prior, cfg.budget.pair, cfg.budget.joint):
        # The runner fills the buffer with warmup_steps // n_rollout_threads loop steps of n_rollout_threads each.
        assert fill % budget.n_rollout_threads == 0, 'the random fill is not a whole number of loop steps'
    prior, pair = steps(cfg.budget.prior), steps(cfg.budget.pair)
    assert OFF_POLICY_STEPS == (
        f'An off-policy seed consumes {round(100 * fill / prior, 1)}% more environment steps than an on-policy seed '
        f'in a prior stage and {round(100 * fill / pair, 1)}% more in a pair or joint stage, '
        f'{prior + fill:,} and {pair + fill:,} steps, because the off-policy runners take {fill:,} extra '
        'random-fill steps.')
    for algo in off_policy:
        with _plant_rig(None, algo=algo) as rig:
            assert rig.ctx.cfg.budget == cfg.budget
            assert _off_policy_lines(build_report(rig.ctx)) == [OFF_POLICY_STEPS], algo


def test_off_policy_step_counts_follow_the_run_budget():
    """A changed budget changes the figures, and a pair budget unlike the joint one is told apart."""
    base = CFG.budget
    same = dataclasses.replace(base, prior=dataclasses.replace(base.prior, updates=110),
                               pair=dataclasses.replace(base.pair, updates=140),
                               joint=dataclasses.replace(base.joint, updates=140))
    with _plant_rig(None, algo='hasac', budget=same) as rig:
        # 110 x 1024 x 16 = 1,802,240 and 140 x 1024 x 16 = 2,293,760, each plus the 10,000 random fill.
        assert _off_policy_lines(build_report(rig.ctx)) == [
            'An off-policy seed consumes 0.6% more environment steps than an on-policy seed in a prior stage and '
            '0.4% more in a pair or joint stage, 1,812,240 and 2,303,760 steps, because the off-policy runners take '
            '10,000 extra random-fill steps.']
    apart = dataclasses.replace(same, joint=dataclasses.replace(base.joint, updates=130))
    with _plant_rig(None, algo='hasac', budget=apart) as rig:
        # 130 x 1024 x 16 = 2,129,920.
        assert _off_policy_lines(build_report(rig.ctx)) == [
            'An off-policy seed consumes 0.6% more environment steps than an on-policy seed in a prior stage, '
            '0.4% more in a pair stage and 0.5% more in a joint stage, 1,812,240, 2,303,760 and 2,139,920 steps, '
            'because the off-policy runners take 10,000 extra random-fill steps.']


def test_off_policy_step_counts_of_a_smoke_run_are_the_smoke_figures():
    """A smoke seed trains on the smoke budget and fills the buffer from the smoke schedule, so it says those."""
    smoke = CFG.smoke
    batch_size = yaml.safe_load((ROOT / 'harl' / 'configs' / 'algos_cfgs' / 'hasac.yaml').read_text(
        encoding='utf-8'))['algo']['batch_size']
    unit = smoke.episode_length * smoke.n_rollout_threads
    fill = -(-batch_size // unit) * unit
    prior = smoke.updates * unit
    pair = smoke.pair_updates * unit
    assert smoke.pair_updates == smoke.joint_updates, 'the sentence below says pair or joint'
    with _plant_rig(None, algo='hasac', smoke=True) as rig:
        assert _off_policy_lines(build_report(rig.ctx)) == [
            f'An off-policy seed consumes {100 * fill / prior:.1f}% more environment steps than an on-policy seed '
            f'in a prior stage and {100 * fill / pair:.1f}% more in a pair or joint stage, '
            f'{prior + fill:,} and {pair + fill:,} steps, because the off-policy runners take {fill:,} extra '
            'random-fill steps.']
        assert OFF_POLICY_STEPS not in _disclosure_lines(build_report(rig.ctx))


def test_report_validation_and_selection_tables_follow_the_records():
    with _full_run(pairs={'pair-workload-cooling': NO_WINNER}) as (rig, ctx):
        text = build_report(ctx)
        base = read_record(ctx.run_root / 'shared' / 'baselines' / 'record.json', allow_smoke=False)
        priors = {p: rig.selection(f'prior-{p}') for p in PRIORS}
        pairs = {s: rig.selection(s) for s in PAIRS}
        joint = rig.selection('joint')
        for name, label, order in (('Validation months', 'validation', ('winter', 'spring', 'summer', 'autumn')),
                                   ('Selection months', 'selection', ('february', 'may', 'august', 'november'))):
            _, body = _section(text, name)
            headers, rows = _only_table(body)
            assert headers == ['Arm', 'Source'] + [m.capitalize() for m in order] + ['Four months', 'Versus all-noop']
            arms = {row['Arm']: row for row in rows}
            noop = base['arms']['all-noop']['months']
            noop_total = math_fsum(noop[m]['adjusted_bill_c'] for m in order)
            assert arms['all-noop']['Source'] == 'shared baselines record'
            assert [arms['all-noop'][m.capitalize()] for m in order] == [_usd(noop[m]['adjusted_bill_c']) for m in order]
            assert arms['all-noop']['Four months'] == _usd(noop_total)
            assert arms['all-noop']['Versus all-noop'] == _usd(0.0, signed=True)
            rule = base['arms']['all-rule']['months']
            assert arms['all-rule']['Four months'] == _usd(math_fsum(rule[m]['adjusted_bill_c'] for m in order))
            assert arms['all-rule']['Versus all-noop'] == _usd(
                math_fsum(rule[m]['adjusted_bill_c'] for m in order) - noop_total, signed=True)

            # Each prior's headline row is the headline seed's own figures, named by seed and event.
            for prior, record in priors.items():
                seed, event = record['headline']['seed'], record['headline']['event']
                row = arms[f'prior-{prior} s{seed} e{event}']
                assert row['Source'] == 'selection record'
                listing = (record['seeds'][str(seed)]['winner']['months'] if label == 'validation'
                           else record['selection_readout']['months'])
                assert [row[m.capitalize()] for m in order] == [_usd(listing[m]['adjusted_bill_c']) for m in order]
            # A pair stage with a headline has a row, the stage that carried its inputs says so, and each pair
            # stage's frozen incoming pair is the scored frozen set.
            wb = pairs['pair-workload-battery']
            seed, event = wb['headline']['seed'], wb['headline']['event']
            row = arms[f'pair-workload-battery s{seed} e{event}']
            listing = (wb['seeds'][str(seed)]['winner']['months'] if label == 'validation'
                       else wb['selection_readout']['months'])
            assert [row[m.capitalize()] for m in order] == [_usd(listing[m]['adjusted_bill_c']) for m in order]
            frozen = wb['frozen']['frozen-pair'][label]
            row = arms['pair-workload-battery frozen incoming pair']
            assert row['Source'] == 'scored frozen set'
            assert [row[m.capitalize()] for m in order] == [_usd(frozen[m]['adjusted_bill_c']) for m in order]
            nowin = arms['pair-workload-cooling headline']
            assert nowin['Source'] == 'no eligible winner, carried its inputs'
            assert [nowin[m.capitalize()] for m in order] == ['none'] * 4 and nowin['Four months'] == 'none'
            # The joint stage: both frozen trios, the joint headline.
            chain = joint['frozen']['frozen-chain-trio'][label]
            assert [arms['frozen-chain-trio'][m.capitalize()] for m in order] == [
                _usd(chain[m]['adjusted_bill_c']) for m in order]
            assert 'frozen-priors-trio' in arms
            seed, event = joint['headline']['seed'], joint['headline']['event']
            assert f'joint s{seed} e{event}' in arms
        _, body = _section(text, 'Validation months')
        assert 'Winter is January, spring is April, summer is July and autumn is October.' in body


def test_report_gates_and_per_seed_winners():
    with _full_run(pairs={'pair-workload-cooling': NO_WINNER}) as (rig, ctx):
        text = build_report(ctx)
        _, body = _section(text, 'Gates')
        headers, rows = _only_table(body)
        assert [row['Stage'] for row in rows] == list(STAGES)
        for row in rows:
            stage = row['Stage']
            path = ctx.algo_dir / 'stages' / stage / ('gate.json' if stage.startswith('prior-') else 'transfer-gate.json')
            gate = read_record(path, allow_smoke=False)
            assert row['Gate'] == ('prior gate' if stage.startswith('prior-') else 'transfer gate')
            assert row['Outcome'] == ('passed' if gate['passed'] else 'failed')
            passed = sum(1 for check in gate['checks'] if check['passed'])
            assert row['Checks passed'] == f'{passed} of {len(gate["checks"])}'
        by_stage = {row['Stage']: row for row in rows}
        assert by_stage['prior-workload']['Warm-up reproduces'] == 'not applicable'
        assert by_stage['joint']['Warm-up reproduces'] == 'yes'
        assert 'frozen incoming' in by_stage['pair-workload-battery']['Notes']

        _, body = _section(text, 'Per-seed winners')
        headers, rows = _tables(body)[0]
        assert headers == ['Stage', 'Seed', 'Event', 'Four months', 'Largest peak', 'Result', 'Headline']
        assert [(row['Stage'], row['Seed']) for row in rows] == [(s, str(n)) for s in STAGES for n in (1, 2, 3)]
        for row in rows:
            record = rig.selection(row['Stage'])
            entry = record['seeds'][row['Seed']]
            if entry['winner'] is None:
                assert row['Event'] == 'no eligible event' and row['Four months'] == 'none'
                assert row['Headline'] == 'no'
                continue
            assert row['Event'] == str(entry['winner']['event'])
            assert row['Four months'] == _usd(entry['winner']['bill_c'])
            assert row['Largest peak'] == f'{entry["winner"]["max_peak_kw"]:,.0f} kW'
            chosen = record['headline'] is not None and record['headline']['seed'] == int(row['Seed'])
            assert row['Headline'] == ('yes' if chosen else 'no')
        pair = {(row['Seed']): row for row in rows if row['Stage'] == 'pair-workload-cooling'}
        assert pair['1']['Result'].startswith('criteria not met') and 'failed a' in pair['1']['Result']
        assert pair['2']['Result'].startswith('criteria not met') and 'failed b' in pair['2']['Result']
        assert all(row['Headline'] == 'no' for row in pair.values()), 'no headline when no seed meets criteria a to c'
        prior = next(row for row in rows if row['Stage'] == 'prior-workload' and row['Seed'] == '2')
        assert prior['Result'] == 'bar met' and prior['Headline'] == 'yes'
        text_body = '\n'.join(body)
        assert 'replay exact' in text_body


def test_heldout_and_viewed_blocks_follow_the_verdicts():
    gaps = {('all-rule', 'heldout', 'march'): 40.0, ('all-noop', 'heldout', 'june'): 25.0}      # inside the 100 c tolerance
    with _full_run(plain_gaps=gaps) as (rig, ctx):
        text = build_report(ctx)
        for set_name, name in (('heldout', 'Held-out trace'), ('viewed', 'Previously viewed months')):
            verdict = rig.verdicts(set_name)
            _, body = _section(text, name)
            tables = _tables(body)
            headers, rows = tables[0]
            arms = _by_arm(rows)
            noop = _verdict_total(verdict, 'all-noop')
            for arm, row in arms.items():
                entry = verdict['arms'][arm]
                assert row['Versus all-noop'] == _usd(_verdict_total(verdict, arm) - noop, signed=True)
                assert row['Largest peak'] == f'{entry["max_peak_kw"]:,.0f} kW'
                assert row['Eligible'] == ('yes' if entry['strict_eligible'] else 'no')
            assert arms['prior-workload']['Arm'] == 'prior-workload s{seed} e{event}'.format(
                **verdict['priors']['workload']['headline'])
            assert arms['joint']['Arm'] == 'joint s{seed} e{event}'.format(**verdict['joint']['headline'])

            # Joint criteria a to c, month by month, against the frozen chain trio on the same set.
            headers, rows = tables[1]
            assert headers == ['Month', 'Joint', 'Frozen chain trio', 'Below', 'Demand charge not above']
            detail = verdict['joint']['criteria']['detail']['months']
            assert [row['Month'] for row in rows] == [m.capitalize() for m in _ordered(verdict['months'])]
            for row in rows:
                month = detail[row['Month'].lower()]
                assert row['Joint'] == _usd(month['bill_c']) and row['Frozen chain trio'] == _usd(month['comparator_c'])
                assert row['Below'] == ('yes' if month['below'] else 'no')
                assert row['Demand charge not above'] == ('yes' if month['demand_not_above'] else 'no')
            # Each prior's bar on the same set.
            headers, rows = tables[2]
            assert headers == ['Prior', 'Four months', 'Rule pairing', 'Ceiling', 'Bar']
            for row in rows:
                bar = verdict['priors'][row['Prior']]
                assert row['Four months'] == _usd(bar['bill_c']) and row['Ceiling'] == _usd(bar['ceiling_c'])
                assert row['Rule pairing'] == f'{bar["rule_pairing_arm"]} {_usd(bar["rule_pairing_c"])}'
                assert row['Bar'] == ('met' if bar['met'] else 'not met')
            body_text = '\n'.join(body)
            worst = max(item['gap_c'] for months in verdict['crosscheck'].values() for item in months.values())
            tolerance = next(iter(next(iter(verdict['crosscheck'].values())).values()))['tolerance_c']
            assert (f'largest gap {_usd(worst)}' in body_text and f'tolerance {_usd(tolerance)}' in body_text
                    and 'plain simulator path' in body_text)
            assert 'reproduced the shared arms on every month' in body_text and 'rule arms' not in body_text
            assert worst == (40.0 if set_name == 'heldout' else 0.0)
        outcome = '\n'.join(_section(text, 'Outcome')[1])
        heldout = rig.verdicts('heldout')
        joint, chain = _verdict_total(heldout, 'joint'), _verdict_total(heldout, 'frozen-chain-trio')
        headline = heldout['joint']['headline']
        assert HELDOUT_LABEL in outcome and f'seed {headline["seed"]} event {headline["event"]}' in outcome
        assert f'bills {_usd(joint)} over the four test months' in outcome
        assert '$3,440.60' in outcome and '$40.00 less than the frozen chain trio' in outcome
        assert '$560.00 less than all-noop' in outcome and '$160.00 less than all-rule' in outcome
        assert 'meets criteria a to c' in outcome
        priors = _usd(_verdict_total(heldout, 'frozen-priors-trio'))
        assert f'the frozen-priors trio bills {priors}' in outcome
        assert 'the pair chain changed the bill by -$40.00' in outcome
        assert chain == 348060.0
        _assert_trio_sentence_names_its_set(outcome, heldout)
        viewed = rig.verdicts('viewed')
        joint_v, noop_v = _verdict_total(viewed, 'joint'), _verdict_total(viewed, 'all-noop')
        gap = joint_v - noop_v
        assert gap != 0, 'the canned viewed joint must differ from all-noop for this check to mean anything'
        assert (f'On the previously viewed months the same joint headline bills {_usd(joint_v)}, '
                f'{_usd(abs(gap))} {"less" if gap < 0 else "more"} than all-noop.') in outcome


def test_report_joint_without_eligible_winner():
    with _full_run(joint_plan=_joint_plan(fail_all=True)) as (rig, ctx):
        text = build_report(ctx)
        heldout = rig.verdicts('heldout')
        assert heldout['joint']['outcome'] == 'no eligible winner' and heldout['joint']['best_validation']
        best = heldout['joint']['best_validation']
        for name in ('Outcome', 'Held-out trace'):
            body = '\n'.join(_section(text, name)[1])
            assert 'no eligible winner' in body and 'no joint arm' in body, name
            assert f'seed {best["seed"]} event {best["event"]}' in body
            assert _usd(best['bill_c']) in body
            assert f'{best["seed"]} event {best["event"]}, four months {_usd(best["bill_c"])}' in body, name
        _assert_trio_sentence_names_its_set('\n'.join(_section(text, 'Outcome')[1]), heldout)
        assert 'on the same months' not in text, 'a trio sentence with no set is read as a validation figure'
        _, rows = _tables(_section(text, 'Held-out trace')[1])[0]
        assert 'joint' not in [row['Arm'].split()[0] for row in rows]
        assert [t for t in _tables(_section(text, 'Held-out trace')[1])[1:] if t[0][:1] == ['Month']] == []
        validation = {row['Arm']: row for row in _only_table(_section(text, 'Validation months')[1])[1]}
        assert validation['joint headline']['Source'] == 'no eligible winner'
        assert validation['joint headline']['Four months'] == 'none'
        compared = compare(rig.ws.base, rig.ws.run_root.name)
        (_, rows), = _tables(_section(compared, 'Discrete algorithms')[1])
        assert [(row['Algorithm'], row['Rank']) for row in rows] == [('happo', 'no eligible joint')]


def test_report_equal_trios_are_said_once():
    every_pair = {name: NO_WINNER for name in PAIRS}
    with _full_run(pairs=every_pair) as (rig, ctx):
        text = build_report(ctx)
        heldout = rig.verdicts('heldout')
        assert 'frozen-priors-trio' not in heldout['arms'] and heldout['arms']['frozen-chain-trio']['same_as']
        outcome = '\n'.join(_section(text, 'Outcome')[1])
        assert 'same three actors' in outcome and 'scored once' in outcome
        assert 'the frozen-priors trio bills' not in outcome
        _, rows = _tables(_section(text, 'Held-out trace')[1])[0]
        assert 'frozen-priors-trio' not in [row['Arm'].split()[0] for row in rows]
        _, body = _section(text, 'Pair chain')
        table = _only_table([line for line in body if line.startswith('|')])[1]
        assert [row['Carried'] for row in table] == ['its inputs'] * 3
        assert 'are the same actors' in '\n'.join(_stage_block(text, 'Frozen trios'))


def test_report_overrides_section():
    note = 'continue-on-unready-prior: prior-workload took seed 2 event 4 forward below its bar'
    with _full_run(prior_plan=_prior_plan(unready=True), continue_unready=True) as (rig, ctx):
        text = build_report(ctx)
        _, body = _section(text, 'Overrides')
        assert any(line.startswith('- continue-on-unready-prior: prior-workload took seed') for line in body), body
        assert not any('No overrides' in line for line in body)
        recorded = set()
        for stage in STAGES:
            recorded.update(rig.selection(stage)['overrides'])
        recorded.update(rig.verdicts('heldout')['overrides'])
        assert {line[2:] for line in body if line.startswith('- ')} == recorded and recorded
        # The prior did not meet its bar, and the report says so beside the override.
        _, rows = _tables(_section(text, 'Per-seed winners')[1])[0]
        assert any(row['Result'].startswith('bar not met, above the ceiling by $') for row in rows)
        assert 'Read the Overrides section' in '\n'.join(_section(text, 'Outcome')[1])
    with _full_run() as (rig, ctx):
        _, body = _section(build_report(ctx), 'Overrides')
        assert [line for line in body if line] == ['No overrides were used.']
    assert note.startswith('continue-on-unready-prior')


def test_smoke_report_shows_no_test_set():
    with _smoke_run() as (rig, ctx):
        text = build_report(ctx)
        assert rig.ctx.smoke is True
        for name in TEST_MONTHS:
            assert name not in text.lower(), f'a smoke report names the test month {name}'
        for name in ('Held-out trace', 'Previously viewed months'):
            body = '\n'.join(_section(text, name)[1])
            assert 'A smoke run scores no test set.' in body, name
        assert 'smoke rehearsal, not a test set' in text.lower()
        assert 'smoke run' in '\n'.join(_section(text, 'Outcome')[1]).lower()
        verdict = rig.verdicts('rehearsal')
        # The rehearsal figures sit only under their label, in the held-out section.
        label_at = next(i for i, line in enumerate(text.splitlines()) if 'smoke rehearsal, not a test set' in line.lower())
        _, rows = _tables(text.splitlines()[label_at:])[0]
        arms = _by_arm(rows)
        assert arms['all-noop']['Winter'] == _usd(verdict['arms']['all-noop']['months']['winter']['adjusted_bill_c'])
        rehearsal_figure = _usd(_verdict_total(verdict, 'frozen-chain-trio'))
        assert text.count(rehearsal_figure) >= 1
        assert 'trace_sha256' not in text and HELD_OUT_NAME not in text and HELD_OUT_STEM not in text
        assert not any(_usd(_verdict_total(verdict, arm)) in '\n'.join(_section(text, 'Previously viewed months')[1])
                       for arm in verdict['arms'])
        outcome = '\n'.join(_section(text, 'Outcome')[1]).lower()
        assert 'unseen workload trace' not in outcome or 'no result' in outcome or 'scored no' in outcome


def test_smoke_report_says_one_month_and_labels_its_rehearsal():
    with _smoke_run(joint_no_winner=True) as (rig, ctx):
        text = build_report(ctx)
        lines = text.splitlines()
        assert 'four month' not in text.lower() and 'four test months' not in text.lower(), 'a smoke run has one month'
        headers, _ = _only_table(_section(text, 'Validation months')[1])
        assert 'One month' in headers and 'Four months' not in headers
        (stage_headers, _), = _tables(_section(text, 'Per-seed winners')[1])
        assert stage_headers == ['Stage', 'Seed', 'Event', 'One month', 'Largest peak', 'Result', 'Headline']
        prose = '\n'.join(_section(text, 'Per-seed winners')[1])
        assert 'when its one month bill is at or below its ceiling' in prose
        assert 'a the one month bill is below it' in prose
        # The rehearsal's joint has no winner here, which in smoke means no seed has a strictly eligible event: a smoke
        # joint with any eligible event takes it forward under the relaxed criteria, so a smoke joint with no arm has
        # no best validation figure either, and the report says that in words and invents no figure.
        assert rig.verdicts('rehearsal')['joint']['best_validation'] is None
        assert ('The joint stage found no eligible winner, so there is no joint arm. '
                'No seed produced an eligible joint event.') in text
        # The one month wording of a best validation figure, which only a record that holds one can print.
        figure = {'joint': {'best_validation': {'seed': 2, 'event': 3, 'bill_c': 123456.0, 'max_peak_kw': 5000.0}}}
        assert f'event 3, one month {_usd(123456.0)}, largest peak' in report._best_validation_text(figure, 1)
        # The rehearsal sits under a sub-heading of its own, after the note and before its first figure.
        heading = '### Smoke rehearsal, not a test set'
        assert lines.count(heading) == 1 and [h for h in _headings(text) if h.startswith('###') and 'ehearsal' in h] == [heading]
        at = lines.index(heading)
        note_at = lines.index('A smoke run scores no test set.')
        first_table = next(i for i, line in enumerate(lines) if line.startswith('|'))
        held_at = lines.index(next(h for h in lines if h.startswith('## Held-out trace')))
        viewed_at = lines.index(next(h for h in lines if h.startswith('## Previously viewed months')))
        assert held_at < note_at < at < first_table < viewed_at
        assert not [line for line in _body_to_next_heading(text, 'Previously viewed months') if line.startswith('|')]
        smoke_outcome = '\n'.join(_section(text, 'Outcome')[1])
        assert 'trio bills' not in smoke_outcome and '$' not in smoke_outcome, 'a smoke Outcome gives no figure'
    with _full_run() as (rig, ctx):
        text = build_report(ctx)
        assert '### Smoke rehearsal' not in text and 'Four months' in text and 'four month bill' in text
        assert 'One month' not in text


def test_report_refuses_a_verdict_filed_under_the_wrong_set():
    with _full_run() as (rig, ctx):
        final_dir = ctx.algo_dir / 'stages' / 'final'
        heldout, viewed = final_dir / 'verdicts-heldout.json', final_dir / 'verdicts-viewed.json'
        assert read_record(viewed, allow_smoke=False)['set'] == 'viewed'
        os.chmod(viewed, 0o644)
        viewed.write_bytes(heldout.read_bytes())        # a held-out verdict filed as the viewed one, and registered
        os.chmod(viewed, 0o444)
        ctx.manifest._records['happo/stages/final/verdicts-viewed.json'] = sha256_file(viewed)
        error = _expect_stop(lambda: build_report(ctx), 'happo/stages/final/verdicts-viewed.json')
        assert "'heldout'" in str(error) and "'viewed'" in str(error), error


def test_report_title_line_cleans_the_run_id():
    with _full_run() as (rig, ctx):
        plain = build_report(ctx)
        old_root, old_algo_dir = ctx.run_root, ctx.algo_dir
        odd = old_root.parent / 'run (2) \u2014 test'
        os.rename(old_root, odd)
        try:
            ctx.run_root, ctx.algo_dir = odd, odd / ctx.algo
            text = build_report(ctx)
        finally:
            os.rename(odd, old_root)
            ctx.run_root, ctx.algo_dir = old_root, old_algo_dir
        assert text.splitlines()[2] == 'Run run 2, test, seeds 1, 2 and 3.', text.splitlines()[2]
        _assert_style(text, 'a run id with a parenthesis and a dash')
        assert text.splitlines()[:2] == plain.splitlines()[:2] and plain.splitlines()[2].startswith('Run ')


def test_report_and_baselines_stage_share_one_month_record_check():
    calls = []
    real = stages._check_baseline_months

    def spy(ctx, stage, record):
        calls.append(stage)
        return real(ctx, stage, record)

    with _full_run() as (rig, ctx):
        with _patched(stages, '_check_baseline_months', spy):
            build_report(ctx)
            assert calls == ['report'], 'the report checks the baselines month records through the stages helper'
            stages._read_baselines(ctx)
            assert calls == ['report', 'baselines']
        month = ctx.run_root / 'shared' / 'baselines' / 'all-noop-0.json'
        _flip_byte(month)
        report_error = _expect_stop(lambda: build_report(ctx), 'shared/baselines/all-noop-0.json', 'sha256 is')
        stage_error = _expect_stop(lambda: stages._read_baselines(ctx), 'shared/baselines/all-noop-0.json', 'sha256 is')
        tail = 'month records no longer match the baselines record: '
        assert tail in str(report_error) and tail in str(stage_error)
        assert (report_error.stage, stage_error.stage) == ('report', 'baselines'), 'each caller names its own stage'
        os.chmod(month, 0o644)
        _flip_byte(month)
        os.chmod(month, 0o444)
        gone = ctx.run_root / 'shared' / 'baselines' / 'all-rule-0.json'
        os.chmod(gone, 0o644)
        gone.unlink()
        _expect_stop(lambda: build_report(ctx), 'shared/baselines/all-rule-0.json: missing')
        _expect_stop(lambda: stages._read_baselines(ctx), 'shared/baselines/all-rule-0.json: missing')


def test_report_is_read_only_and_never_runs_a_stage():
    with _full_run() as (rig, ctx):
        before = _snapshot(ctx.run_root)
        console_before = rig.stream.getvalue()
        explode = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('the report ran a stage'))
        with contextlib.ExitStack() as stack:
            for cls in (stages.BaselinesStage, stages.PriorStage, stages.PairStage, stages.JointStage, FinalStage):
                for method in ('run', 'done'):
                    stack.enter_context(_patched(cls, method, explode))
            text = build_report(ctx)
            assert ReportStage().done(ctx) is False
        assert text and _snapshot(ctx.run_root) == before and rig.stream.getvalue() == console_before
        assert not (ctx.algo_dir / 'report.md').exists()
        with _watch_opens() as opened:
            compare(rig.ws.base, rig.ws.run_root.name)
            build_report(ctx)
        assert not [name for name in opened if os.path.abspath(name).startswith(str(ROOT / 'data'))]
        assert not any(Path(name).name == HELD_OUT_NAME for name in opened)
        assert HELD_OUT_NAME not in Path(report.__file__).read_text(encoding='utf-8')
        assert HELD_OUT_NAME not in Path(__file__).read_text(encoding='utf-8')
        assert HELD_OUT_STEM not in Path(report.__file__).read_text(encoding='utf-8')


class _SpyTracker(PipelineTracker):
    """The disabled tracker, recording each call."""

    def __init__(self, inner, *, fail_on=None):
        super().__init__(inner.mode, inner.project, inner.entity, inner.group, inner.tb_dir, inner.console)
        self.calls, self.fail_on = [], fail_on

    def start_run(self, name, job_type, config):
        self.calls.append(('start_run', name, job_type, dict(config)))
        return super().start_run(name, job_type, config)

    def log_scalars(self, handle, step, scalars):
        self.calls.append(('log_scalars', step, dict(scalars)))
        return super().log_scalars(handle, step, scalars)

    def log_table(self, handle, key, headers, rows):
        self.calls.append(('log_table', key, list(headers), [list(row) for row in rows]))
        if self.fail_on == 'log_table':
            raise RuntimeError('the tracker failed here')
        return super().log_table(handle, key, headers, rows)

    def finish(self, handle):
        self.calls.append(('finish',))
        return super().finish(handle)


def test_report_stage_writes_report_and_summary_run():
    with _full_run() as (rig, ctx):
        stage = ReportStage()
        assert stage.name == 'report'
        path = ctx.algo_dir / 'report.md'
        assert not path.exists() and stage.done(ctx) is False
        spy = _SpyTracker(ctx.tracker)
        ctx.tracker = spy
        replaced = []
        real_replace = os.replace
        with _patched(os, 'replace', lambda a, b, *rest: (replaced.append((Path(a), Path(b))), real_replace(a, b, *rest))[1]):
            stage.run(ctx)
        text = build_report(ctx)
        assert path.read_text(encoding='utf-8') == text and stage.done(ctx) is True
        assert (path.stat().st_mode & 0o777) == 0o644
        assert [dest for _, dest in replaced if dest == path] == [path], 'one atomic replace onto the report'
        assert all(source.parent == path.parent and source != path for source, dest in replaced if dest == path)
        assert not [p for p in ctx.algo_dir.iterdir() if p.name.endswith('.tmp')], 'no temporary file is left'
        assert 'report' in rig.stream.getvalue()

        kinds = [call[0] for call in spy.calls]
        assert kinds[0] == 'start_run' and kinds[-1] == 'finish' and kinds.count('start_run') == kinds.count('finish') == 1
        _, name, job_type, config = spy.calls[0]
        assert name == 'pipeline-happo' and job_type == 'pipeline'
        assert config == {'algo': 'happo', 'run_id': ctx.run_root.name, 'smoke': False}
        tables = [call for call in spy.calls if call[0] == 'log_table']
        assert tables, 'headline figures go to the summary run as tables'
        heldout = next(call for call in tables if call[1] == 'heldout')
        assert heldout[2] == ['Arm', 'Four months', 'Versus all-noop']
        verdict = rig.verdicts('heldout')
        joint_row = next(row for row in heldout[3] if row[0].startswith('joint'))
        assert joint_row[1] == _usd(_verdict_total(verdict, 'joint'))
        scalars = {tag: value for call in spy.calls if call[0] == 'log_scalars' for tag, value in call[2].items()}
        assert scalars['report/heldout/joint/total/adjusted_bill_usd'] == _verdict_total(verdict, 'joint') / 100.0
        assert scalars['report/heldout/all-noop/march/adjusted_bill_usd'] == verdict['arms']['all-noop']['months'][
            'march']['adjusted_bill_c'] / 100.0
        assert path.exists() and write_report(ctx) == path, 'write_report returns the path'

        # A changed report is not done, and run writes it again. A tracker that fails still closes its run.
        path.write_text(text + 'x', encoding='utf-8')
        assert stage.done(ctx) is False
        failing = _SpyTracker(ctx.tracker, fail_on='log_table')
        ctx.tracker = failing
        assert_raises(RuntimeError, stage.run, ctx)
        assert failing.calls[-1] == ('finish',) and path.read_text(encoding='utf-8') == text
        ctx.tracker = _SpyTracker(ctx.tracker)
        assert stage.done(ctx) is True

    # A report is done only while it still equals what the records say: the run moves on, it is not done.
    with _final_rig() as rig:
        ctx = _ctx(rig)
        run_stages(ctx, build_training_stages(ctx), from_stage=None, until_stage='prior-cooling')
        ReportStage().run(ctx)
        assert ReportStage().done(ctx) is True
        run_stages(ctx, build_training_stages(ctx), from_stage=None, until_stage='joint')
        assert ReportStage().done(ctx) is False
        ReportStage().run(ctx)
        assert ReportStage().done(ctx) is True


def test_report_not_run_yet_and_unverified_records():
    # A run that has only begun is not an error. Every section that needs a later stage says so.
    with _full_run(through='prior-workload', final_stage=False) as (rig, ctx):
        text = build_report(ctx)
        for name in ('Held-out trace', 'Previously viewed months'):
            assert 'not run yet' in '\n'.join(_section(text, name)[1]).lower(), name
        assert 'final stage has not run yet' in '\n'.join(_section(text, 'Outcome')[1]).lower()
        assert 'Not run yet.' in _stage_block(text, 'pair-workload-battery')
        _, rows = _tables(_section(text, 'Per-seed winners')[1])[0]
        stage_rows = {row['Stage']: row for row in rows if row['Seed'] in ('1', 'not run yet')}
        assert stage_rows['prior-cooling']['Event'] == 'not run yet' and stage_rows['joint']['Event'] == 'not run yet'
        _, rows = _only_table(_section(text, 'Gates')[1])
        assert [row['Outcome'] for row in rows] == ['passed'] + ['not run yet'] * 6
        validation = {row['Arm']: row for row in _only_table(_section(text, 'Validation months')[1])[1]}
        assert validation['prior-cooling']['Source'] == 'not run yet'
        assert validation['all-noop']['Four months'] != 'none'
        # A record that does not verify stops the report, naming it.
        ReportStage().run(ctx)
        record = ctx.algo_dir / 'stages' / 'prior-workload' / 'selection.json'
        _flip_byte(record)
        error = _expect_stop(lambda: build_report(ctx), 'stages/prior-workload/selection.json')
        assert 'verify' in str(error)
        _expect_stop(lambda: ReportStage().done(ctx), 'stages/prior-workload/selection.json')
        _expect_stop(lambda: write_report(ctx), 'stages/prior-workload/selection.json')
    with _full_run() as (rig, ctx):
        _flip_byte(ctx.algo_dir / 'stages' / 'final' / 'verdicts-viewed.json')
        _expect_stop(lambda: build_report(ctx), 'verdicts-viewed.json')
    # Nothing has run at all: the report still builds, and says so.
    with _final_rig() as rig:
        text = build_report(rig.ctx)
        assert text.count('not run yet') + text.count('Not run yet') >= 8
        _assert_style(text, 'an empty run')
    # A smoke record in a real run is refused, not shown.
    with _workspace() as ws:
        with _smoke_run(workspace=ws) as (smoke_rig, smoke_ctx):
            smoke_text = build_report(smoke_ctx)
            assert 'smoke run' in smoke_text.lower()
            real = dataclasses.replace(smoke_ctx, smoke=False)
            assert_raises(PipelineStop, build_report, real)


def test_report_stops_on_a_changed_or_missing_record():
    with _full_run() as (rig, ctx):
        run_root = ctx.run_root
        # A month record the baselines list changed: the baselines figures cannot be trusted.
        month = run_root / 'shared' / 'baselines' / 'all-noop-0.json'
        _flip_byte(month)
        _expect_stop(lambda: build_report(ctx), 'shared/baselines/all-noop-0.json')
        os.chmod(month, 0o644)
        _flip_byte(month)                                       # the same single bit flips back
        assert build_report(ctx)
        # A record that is present and not registered counts as not run yet, as the stages count it.
        ctx.manifest._records.pop('happo/stages/final/verdicts-viewed.json')
        text = build_report(ctx)
        assert 'Not run yet. The final stage scores the same months once on the training trace.' in text
        # A registered record that is gone is an error, never "not run yet".
        gate = ctx.algo_dir / 'stages' / 'pair-workload-battery' / 'transfer-gate.json'
        os.chmod(gate, 0o644)
        gate.unlink()
        error = _expect_stop(lambda: build_report(ctx), 'stages/pair-workload-battery/transfer-gate.json')
        assert 'registered but missing' in str(error)


def test_report_stops_when_frozen_figures_disagree_with_the_transfer_gate():
    """A pair or joint record whose scored frozen figures and transfer gate figures differ by a cent stops the report.

    The stages refuse to write such a record, so this one comes from a stage run with that check switched off, as a
    record written before the check existed would be. A record whose two copies agree reports as before.
    """
    for arm, stage, month in (('frozen-pair', 'pair-workload-battery', 'summer'),
                              ('frozen-chain-trio', 'joint', 'winter')):
        with _final_rig() as rig:
            real = rig._summary_for

            def shifted(request, real=real, arm=arm, month=month):
                summary = dict(real(request))
                if request['label'] == f'{arm} {month}':
                    summary['episode/tariff/cost/total_c'] += 1.0
                return summary

            rig._summary_for = shifted
            with _patched(stages, 'check_frozen_figures', lambda *args, **kwargs: None):
                ctx = _run_chain(rig, final_stage=False)
            error = _expect_stop(lambda: build_report(ctx), stage, arm, month, 'bill_c', 'transfer gate')
            assert error.stage == 'report' and 'a cent' in str(error), str(error)
    with _final_rig() as rig:
        assert 'Validation months' in build_report(_run_chain(rig, final_stage=False))


def test_report_stops_on_a_registered_selection_that_is_gone():
    with _full_run(through='prior-workload', final_stage=False) as (rig, ctx):
        selection = ctx.algo_dir / 'stages' / 'prior-workload' / 'selection.json'
        assert 'prior-workload' in build_report(ctx)
        os.chmod(selection, 0o644)
        selection.unlink()
        error = _expect_stop(lambda: build_report(ctx), 'stages/prior-workload/selection.json', 'registered but missing')
        assert error.stage == 'report'
        ctx.manifest._records.pop('happo/stages/prior-workload/selection.json')      # unregistered, it is not run yet
        assert 'Not run yet' in build_report(ctx)


def test_report_shows_priors_taken_from_another_run():
    with _workspace() as ws:
        with _final_rig(workspace=ws, algo='happo') as rig:
            _run_chain(rig, final_stage=False)
        with _final_rig(workspace=ws, algo='mappo') as rig:
            rig.ctx.priors_from = ws.run_root / 'happo'
            ctx = _run_chain(rig, final_stage=False)
            text = build_report(ctx)
            _assert_style(text, 'a run with borrowed priors')
            _, rows = _only_table(_section(text, 'Gates')[1])
            by_stage = {row['Stage']: row for row in rows}
            same = (f'prior taken from run {ws.run_root.name}, algorithm happo. Its config is the same as this '
                    "run's. Its physics source files are the same as this run's")
            for prior in PRIORS:
                row = by_stage[f'prior-{prior}']
                assert (row['Outcome'], row['Checks passed'], row['Notes']) == (
                    'passed', 'recorded in the source run', same), row
            assert by_stage['joint']['Notes'].endswith('replay exact') and by_stage['joint']['Outcome'] == 'passed'
            validation = {row['Arm']: row for row in _only_table(_section(text, 'Validation months')[1])[1]}
            record = read_record(ws.run_root / 'happo' / 'stages' / 'prior-workload' / 'selection.json',
                                 allow_smoke=False)
            seed, event = record['headline']['seed'], record['headline']['event']
            assert f'prior-workload s{seed} e{event}' in validation, 'the figures come from the source run'
            _, body = _section(text, 'Pair chain')
            assert ('Received: workload prior from prior-workload seed 2 event 4, '
                    'battery prior from prior-battery seed 2 event 4.') in body


def test_report_says_when_borrowed_priors_differ_in_config_or_physics():
    """The Gates notes say in plain words when the source run's config or physics differ from this run's."""
    with _workspace() as ws:
        with _final_rig(workspace=ws, algo='happo') as rig:
            _run_chain(rig, final_stage=False)
        with _final_rig(workspace=ws, algo='mappo') as rig:
            rig.ctx.priors_from = ws.run_root / 'happo'
            ctx = _run_chain(rig, final_stage=False)
            frozen = {**rig.digests, 'envs/dc_gym.py': 'e' * 64, 'utils/extra.py': 'e' * 64}
            ctx.manifest.set_inputs('source_digests', frozen)
            ctx.cfg = dataclasses.replace(ctx.cfg, scenario_seed=ctx.cfg.scenario_seed + 1)
            _, rows = _only_table(_section(build_report(ctx), 'Gates')[1])
            row = {row['Stage']: row for row in rows}['prior-workload']
            assert row['Notes'] == (f'prior taken from run {ws.run_root.name}, algorithm happo. Its config differs '
                                    "from this run's. Its physics source files differ from this run's in 2 files: "
                                    'envs/dc_gym.py, utils/extra.py'), row


def test_report_borrowed_priors_that_are_not_there_read_as_not_run_yet():
    with _workspace() as ws:
        with _final_rig(workspace=ws, algo='mappo') as rig:
            rig.ctx.priors_from = ws.run_root / 'no-such-run'      # no manifest there, so no prior selection
            text = build_report(rig.ctx)
            _, rows = _only_table(_section(text, 'Gates')[1])
            by_stage = {row['Stage']: row for row in rows}
            for prior in PRIORS:
                assert by_stage[f'prior-{prior}']['Outcome'] == 'not run yet', prior
            assert 'Not run yet' in text and _assert_style(text, 'borrowed priors that are missing') is None


def test_compare_names_every_reason_and_checks_the_trace():
    with _workspace() as ws:
        with _final_rig(workspace=ws, algo='happo') as rig:
            _run_chain(rig)
        _clone_algo(ws, 'happo', 'haa2c', delta_c=-50.0, viewed=False)      # a final stage that filed one verdict of two
        (ws.run_root / 'hasac').mkdir()                          # a folder with no manifest
        (ws.run_root / 'mystery').mkdir()                        # not an algorithm the pipeline knows
        before = _snapshot(ws.base)
        text = compare(ws.base, 'run')
        assert _snapshot(ws.base) == before, 'compare creates no manifest for a folder that has none'
        _assert_style(text, 'compare')
        not_ranked = {line.split(':')[0][2:]: line for line in _section(text, 'Not ranked')[1] if line.startswith('- ')}
        assert list(not_ranked) == ['haa2c', 'hasac', 'mystery']
        assert 'final stage is missing' in not_ranked['haa2c'] and 'verdicts-viewed.json' in not_ranked['haa2c']
        (_, ranked), = _tables(_section(text, 'Discrete algorithms')[1])
        assert [row['Algorithm'] for row in ranked] == ['happo']
        assert 'manifest.json is missing' in not_ranked['hasac']
        assert 'not an algorithm the pipeline knows' in not_ranked['mystery']
        # Two algorithms scored on different unseen traces cannot share a ranking.
        _clone_algo(ws, 'happo', 'haddpg', delta_c=-100.0, trace_sha256='f' * 64)
        _expect_stop(lambda: compare(ws.base, 'run'), 'different unseen traces')


def test_report_shows_the_adjusted_bill_not_the_raw_one():
    refill = 40.0                                   # per month, inside the 100 c warm-up tolerance
    with _final_rig() as rig:
        ctx = _ctx(rig)
        _with_refill_cost(rig, refill)
        run_stages(ctx, build_training_stages(ctx), from_stage=None, until_stage='joint')
        FinalStage().run(ctx)
        text = build_report(ctx)
        base = read_record(ctx.run_root / 'shared' / 'baselines' / 'record.json', allow_smoke=False)

        def adjusted(month):
            assert month['adjusted_bill_c'] == month['bill_c'] + refill, 'the rig gives every month its refill cost'
            return _usd(month['adjusted_bill_c'])

        for set_name, name in (('heldout', 'Held-out trace'), ('viewed', 'Previously viewed months')):
            verdict = rig.verdicts(set_name)
            arms = _by_arm(_tables(_section(text, name)[1])[0][1])
            for arm, row in arms.items():
                entry = verdict['arms'][arm]
                assert [row[m.capitalize()] for m in TEST_MONTHS] == [adjusted(entry['months'][m]) for m in TEST_MONTHS]
                assert row['Four months'] == _usd(entry['adjusted_bill_c']) != _usd(entry['bill_c'])
            joint, chain = verdict['arms']['joint'], verdict['arms'][_CHAIN_TRIO]
            assert arms['joint']['Versus all-noop'] == _usd(
                joint['adjusted_bill_c'] - verdict['arms']['all-noop']['adjusted_bill_c'], signed=True)
            bar = _tables(_section(text, name)[1])[2][1][0]
            prior = verdict['priors']['workload']
            assert bar['Four months'] == _usd(prior['bill_c']) and prior['bill_c'] == verdict['arms'][
                'prior-workload']['adjusted_bill_c']
        heldout = rig.verdicts('heldout')
        outcome = '\n'.join(_section(text, 'Outcome')[1])
        joint = heldout['arms']['joint']['adjusted_bill_c']
        assert f'bills {_usd(joint)} over the four test months' in outcome
        assert _usd(heldout['arms']['joint']['bill_c']) not in outcome
        detail = heldout['joint']['criteria']['detail']['months']
        criteria = _tables(_section(text, 'Held-out trace')[1])[1][1]
        assert [row['Joint'] for row in criteria] == [_usd(detail[m]['bill_c']) for m in TEST_MONTHS], \
            'the criteria table shows the adjusted month bills the criteria were judged on'

        for which, title, order in (('validation', 'Validation months', ('winter', 'spring', 'summer', 'autumn')),
                                    ('selection', 'Selection months', ('february', 'may', 'august', 'november'))):
            rows = {row['Arm']: row for row in _only_table(_section(text, title)[1])[1]}
            noop_total = math_fsum(base['arms']['all-noop']['months'][m]['adjusted_bill_c'] for m in order)
            for arm in ('all-noop', 'all-rule'):
                months = base['arms'][arm]['months']
                assert [rows[arm][m.capitalize()] for m in order] == [adjusted(months[m]) for m in order]
                total = math_fsum(months[m]['adjusted_bill_c'] for m in order)
                assert rows[arm]['Four months'] == _usd(total)
                assert rows[arm]['Versus all-noop'] == _usd(total - noop_total, signed=True)
            for stage in STAGES:
                record = rig.selection(stage)
                seed, event = record['headline']['seed'], record['headline']['event']
                listing = (record['seeds'][str(seed)]['winner']['months'] if which == 'validation'
                           else record['selection_readout']['months'])
                row = rows[f'{stage} s{seed} e{event}']
                assert [row[m.capitalize()] for m in order] == [adjusted(listing[m]) for m in order], (which, stage)
                total = math_fsum(listing[m]['adjusted_bill_c'] for m in order)
                assert row['Four months'] == _usd(total) and row['Versus all-noop'] == _usd(total - noop_total, signed=True)
                frozen = record.get('frozen', {}).get('frozen-pair')
                if frozen:
                    row = rows[f'{stage} frozen incoming pair']
                    assert [row[m.capitalize()] for m in order] == [adjusted(frozen[which][m]) for m in order]
        winners = _tables(_section(text, 'Per-seed winners')[1])[0][1]
        for row in winners:
            winner = rig.selection(row['Stage'])['seeds'].get(row['Seed'], {}).get('winner')
            if winner is not None:
                assert row['Four months'] == _usd(math_fsum(m['adjusted_bill_c'] for m in winner['months'].values()))

        # The comparison shows the same adjusted figures.
        row = _tables(_section(compare(rig.ws.base, rig.ws.run_root.name), 'Discrete algorithms')[1])[0][1][0]
        assert row['Joint four months'] == _usd(joint) and row['All-noop'] == _usd(
            heldout['arms']['all-noop']['adjusted_bill_c'])
        assert row['Frozen chain trio'] == _usd(heldout['arms'][_CHAIN_TRIO]['adjusted_bill_c'])


def test_report_shows_peaks_and_eligibility_as_recorded():
    peaks = {('joint', 'heldout', 'june'): 5321.0, ('joint', 'heldout', 'march'): 5100.0,
             ('all-noop', 'heldout', 'march'): 5900.0, ('all-noop', 'heldout', 'december'): 5400.0}
    ineligible = [('prior-cooling', 'heldout', 'june'), ('joint', 'viewed', 'march')]
    with _final_rig() as rig:
        ctx = _ctx(rig)
        _tweak_scores(rig, peaks=peaks, ineligible=ineligible)
        run_stages(ctx, build_training_stages(ctx), from_stage=None, until_stage='joint')
        FinalStage().run(ctx)
        text = build_report(ctx)
        for set_name, name in (('heldout', 'Held-out trace'), ('viewed', 'Previously viewed months')):
            verdict = rig.verdicts(set_name)
            arms = _by_arm(_tables(_section(text, name)[1])[0][1])
            for arm, row in arms.items():
                months = verdict['arms'][arm]['months']
                assert row['Largest peak'] == f'{max(m["grid_peak_kw"] for m in months.values()):,.0f} kW', (set_name, arm)
                assert row['Eligible'] == _yes(all(m['strict_eligible'] for m in months.values())), (set_name, arm)
        heldout = _by_arm(_tables(_section(text, 'Held-out trace')[1])[0][1])
        viewed = _by_arm(_tables(_section(text, 'Previously viewed months')[1])[0][1])
        assert (heldout['joint']['Largest peak'], heldout['all-noop']['Largest peak']) == ('5,321 kW', '5,900 kW')
        assert [arm for arm, row in heldout.items() if row['Eligible'] == 'no'] == ['prior-cooling']
        assert [arm for arm, row in viewed.items() if row['Eligible'] == 'no'] == ['joint']
        assert viewed['joint']['Largest peak'] == '5,000 kW', 'the peaks changed only the held-out set'


def test_report_source_and_tests_name_no_trace_file():
    source = Path(report.__file__).read_text(encoding='utf-8')
    assert HELD_OUT_NAME not in source and HELD_OUT_STEM not in source
    own = Path(__file__).read_text(encoding='utf-8')
    assert HELD_OUT_NAME not in own and HELD_OUT_STEM not in own
    assert 'open(' not in source.replace('.open(', '').replace('read_text', ''), 'the report opens no file by hand'


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
