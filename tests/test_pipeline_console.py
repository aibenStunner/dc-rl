"""Console for the pipeline: banners, gate lines, per-seed progress, tables, and the log.

``pipeline/console.py`` is what the one-command pipeline prints to the terminal and to
``pipeline.log``. These tests pin the formats of the spec's terminal sketch, the cents to
dollars display rule, the print cadence of the live progress block, the log's timestamps and
absence of ANSI codes, and the reading of one seed's progress from its log and its latest
validation report.

The seed log fixture, ``tests/fixtures/pipeline/seed_log_sample.txt``, is lines 41 to 117 of a
real local HAPPO runner log, copied byte for byte. Its per-update lines are the ones
``harl/common/base_logger.py`` prints. The validation reports are the read-only lab copies
under ``tests/fixtures/pipeline/lab/``, each checked against ``SOURCES.json`` before it is
used. Two tests edit a copy of a report in a scratch directory to reach a state no real
report holds, a missing gate reading and several failed gates at once; those copies are not
fixtures.
"""
import hashlib
import importlib.util
import io
import json
import math
import re
import sys
import tempfile
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
import pipeline.config as pipeline_config
from pipeline.config import _FMV_GATES
from pipeline.console import Console, SeedProgress, _check_gates, format_usd, read_seed_progress

_FIXTURES = _REPO_ROOT / 'tests' / 'fixtures' / 'pipeline'
_SAMPLE_LOG = _FIXTURES / 'seed_log_sample.txt'
_RUNS = 'results/sustaindc/montreal/happo/'
_C1_S2 = _RUNS + 'a10-c1-happo-s2/seed-00002-2026-11-30-10-31-41/models/candidates/event-{}/validation.json'
_C2_S1 = _RUNS + 'a10-c2-happo-s1/seed-00001-2026-12-01-10-08-56/models/candidates/event-{}/validation.json'
_ISO_LINE = re.compile(r'^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d) (.*)$')
_BANNER_WIDTH = 69

# The last per-update line of the sample log, restated here as plain numbers so the expected
# timing is worked out independently of the parser: update 6 of 12, 98304 steps, FPS 326.
_SAMPLE_UPDATE, _SAMPLE_TOTAL, _SAMPLE_STEPS, _SAMPLE_FPS = 6, 12, 98304, 326


# --- Fixtures -----------------------------------------------------------------

@lru_cache(maxsize=None)
def _sources():
    return json.loads((_FIXTURES / 'SOURCES.json').read_text(encoding='utf-8'))


def _lab(rel):
    """The bytes of a lab fixture, once its SHA-256 equals the one SOURCES.json holds."""
    path = _FIXTURES / 'lab' / rel
    expected = _sources()[rel]['sha256']
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise AssertionError(f'fixture {rel} hashes to {actual}, SOURCES.json says {expected}; '
                             'recopy it from the lab, never repair it in place')
    return data


def _make_seed(tmp, seed, *, log=True, events=()):
    """A seed directory in the layout ``read_seed_progress`` reads.

    ``seed-N/train.log`` holds the runner's output. The HARL run directory sits below it, at
    the depth HARL's own results layout gives, with one ``models/candidates/event-N`` folder
    per ``(event, fixture path)`` pair in ``events``.
    """
    seed_dir = tmp / f'seed-{seed}'
    seed_dir.mkdir(parents=True)
    if log:
        (seed_dir / 'train.log').write_bytes(_SAMPLE_LOG.read_bytes())
    run = seed_dir / 'sustaindc' / 'montreal-discrete' / 'happo' / 'exp' / f'seed-{seed:05d}-2026-12-09-10-00-00'
    for event, rel in events:
        target = run / 'models' / 'candidates' / f'event-{event}'
        target.mkdir(parents=True)
        (target / 'validation.json').write_bytes(_lab(rel.format(event)))
    return seed_dir


def _raw_bill_c(rel):
    """The four-month restoration-adjusted bill of a report, worked out from the raw JSON."""
    report = json.loads(_lab(rel))
    return math.fsum(case['summary']['episode/tariff/cost/total_c']
                     + case['summary']['episode/terminal/soc_restore_cost_c']
                     for case in report['cases'])


def _eta_text(eta):
    """The sketch's ETA, ``Thu 14:02``, with English day names whatever the locale."""
    return f"{('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')[eta.weekday()]} {eta:%H:%M}"


def _line(seed, update, total, minutes, eta, event, bill_c, eligible, reason):
    return SeedProgress(seed=seed, update=update, total_updates=total, min_per_update=minutes,
                        eta=eta, last_event=event, last_bill_c=bill_c, eligible=eligible,
                        reason=reason)


# --- Tests --------------------------------------------------------------------

def test_banner_and_check_lines():
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        buffer = io.StringIO()
        console = Console(tmp / 'pipeline.log', stream=buffer, is_tty=False)
        console.banner('prior/cooling', 'happo', 'gate')
        console.check(True, 'reference reward exactly 0 in 8/8 months')
        lines = buffer.getvalue().splitlines()
        assert lines[0].startswith('════ prior/cooling · happo · gate '), lines[0]
        assert lines[1] == '  ✓ reference reward exactly 0 in 8/8 months', lines[1]

        # The banner is the sketch's width, filled with the double rule.
        head = '════ prior/cooling · happo · gate '
        assert lines[0] == head + '═' * (_BANNER_WIDTH - len(head)), lines[0]
        assert len(lines[0]) == _BANNER_WIDTH
        # A stage name too long for the width still ends in a rule, never a bare space.
        buffer.truncate(0)
        buffer.seek(0)
        console.banner('pair/workload-cooling-and-a-very-long-stage-name-indeed-yes', 'happo', 'selection')
        long_banner = buffer.getvalue().splitlines()[0]
        assert long_banner.endswith(' ═══'), long_banner

        buffer.truncate(0)
        buffer.seek(0)
        console.check(False, 'wrapper bill equals plain path, largest gap $12.30')
        console.info('replay exact 3/3')
        console.error('seed 2 exited with code 1')
        assert buffer.getvalue().splitlines() == [
            '  ✗ wrapper bill equals plain path, largest gap $12.30',
            '  replay exact 3/3',
            '  ERROR: seed 2 exited with code 1',
        ], buffer.getvalue()

        # The selection table of the sketch: each column as wide as its widest cell, two
        # spaces between columns, no trailing spaces, and a short row's last cell runs on
        # across the remaining columns without widening its own.
        buffer.truncate(0)
        buffer.seek(0)
        console.table(['seed', 'event', '4-month bill', 'vs rule', 'max peak', 'bar'], [
            ['1', '9', '$736,045.88', '+$12.30', '5000 kW', 'met'],
            ['2', '7', '$736,100.00', '+$1,234.50', '5000 kW', 'met'],
            ['3', '-', 'no eligible event'],
        ])
        assert buffer.getvalue().splitlines() == [
            '  seed  event  4-month bill  vs rule     max peak  bar',
            '  1     9      $736,045.88   +$12.30     5000 kW   met',
            '  2     7      $736,100.00   +$1,234.50  5000 kW   met',
            '  3     -      no eligible event',
        ], buffer.getvalue()
        assert all(line == line.rstrip() for line in buffer.getvalue().splitlines())
        try:
            console.table(['a', 'b'], [['1', '2', '3']])
        except ValueError:
            pass
        else:
            raise AssertionError('a row wider than the header must be refused')
        try:
            console.table([], [])
        except ValueError:
            pass
        else:
            raise AssertionError('a table with no columns must be refused')


def test_format_usd_from_cents():
    assert format_usd(73602399.0) == '$736,023.99'
    assert format_usd(89977.0, signed=True) == '+$899.77'
    assert format_usd(-1230.0, signed=True) == '-$12.30'
    # A negative amount always carries its sign; the flag only adds the plus.
    assert format_usd(-1230.0) == '-$12.30'
    assert format_usd(1230.0) == '$12.30'
    assert format_usd(5.0) == '$0.05'
    assert format_usd(100.0) == '$1.00'
    assert format_usd(0.0) == '$0.00'
    assert format_usd(18131609.957003398) == '$181,316.10'
    assert format_usd(99999999.5, signed=True) == '+$1,000,000.00'
    # Rounding to the whole cent is half away from zero, not to even, and it is exact on
    # the float as given: the largest float below half a cent stays 0.
    assert format_usd(0.5) == '$0.01'
    assert format_usd(1.5) == '$0.02'
    assert format_usd(2.5) == '$0.03'
    assert format_usd(-0.5) == '-$0.01'
    assert format_usd(-2.5, signed=True) == '-$0.03'
    assert format_usd(0.49999999999999994) == '$0.00'
    assert format_usd(99.5) == '$1.00'
    # An amount that rounds to zero has no direction, so it shows no sign at all.
    assert format_usd(-0.4) == '$0.00'
    assert format_usd(-0.4, signed=True) == '$0.00'
    assert format_usd(0.0, signed=True) == '$0.00'
    assert format_usd(0.4, signed=True) == '$0.00'
    for bad in (float('nan'), float('inf'), float('-inf')):
        try:
            format_usd(bad)
        except ValueError:
            continue
        raise AssertionError(f'{bad} is not an amount of money')


def test_log_has_timestamps_and_no_ansi():
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        log = tmp / 'run' / 'algo' / 'pipeline.log'    # its folders do not exist yet
        tty = io.StringIO()
        console = Console(log, stream=tty, is_tty=True)
        console.banner('prior/cooling', 'happo', 'train')
        console.info('\x1b[31mred\x1b[0m alert')
        first = [_line(1, 9, 100, 13.2, None, 3, 73602399.0, True, None)]
        console.progress(first)
        # Update 10 crosses a multiple of 10: the block is drawn again over the first one
        # and also written to the log. The first one was only drawn.
        console.progress([_line(1, 10, 100, 13.2, None, 3, 73602399.0, True, None)])
        console.error('boom \x1b]0;window title\x07done')
        console.info('first line\nsecond line')

        on_screen = tty.getvalue()
        assert '\x1b[31mred' in on_screen, 'a terminal keeps the caller\'s own colours'
        assert '\x1b[1A\r\x1b[J' in on_screen, 'progress redraws in place on a terminal'
        assert 'update   9/100' in on_screen

        text = log.read_text(encoding='utf-8')
        assert '\x1b' not in text and '\r' not in text, repr(text)
        stamped = [_ISO_LINE.match(line) for line in text.splitlines()]
        assert all(stamped), text
        now = datetime.now().astimezone()
        for match in stamped:
            when = datetime.fromisoformat(match.group(1))
            assert when.tzinfo is not None
            assert abs((now - when).total_seconds()) < 120, match.group(1)
        head = '════ prior/cooling · happo · train '
        assert [match.group(2) for match in stamped] == [
            head + '═' * (_BANNER_WIDTH - len(head)),
            '  red alert',
            '  s1  update  10/100  13.2 min/update  ETA -  e3 $736,023.99  eligible',
            '  ERROR: boom done',
            '  first line',
            '  second line',
        ], text

        # Output that is not a terminal carries no escape codes on the stream either.
        piped = io.StringIO()
        plain = Console(log, stream=piped, is_tty=False)
        plain.info('\x1b[1;32mgreen\x1b[0m done')
        assert piped.getvalue() == '  green done\n', repr(piped.getvalue())

        # A stream that cannot show the rules and ticks gets '?' in their place and the run
        # goes on; the log is UTF-8 whatever the stream is and keeps them.
        class Ascii(io.StringIO):
            def write(self, text):
                text.encode('ascii')
                return super().write(text)

        narrow = Ascii()
        Console(tmp / 'narrow.log', stream=narrow, is_tty=False).check(True, 'ok')
        assert narrow.getvalue() == '  ? ok\n', repr(narrow.getvalue())
        assert (tmp / 'narrow.log').read_text(encoding='utf-8').endswith(' ' + '  ✓ ok\n')

        # A second console on the same file adds to it: a resumed run keeps its history.
        again = log.read_text(encoding='utf-8').splitlines()
        assert len(again) == len(stamped) + 1 and again[:len(stamped)] == text.splitlines()
        assert _ISO_LINE.match(again[-1]).group(2) == '  green done'


def test_non_tty_prints_on_multiples_of_10():
    def block(first, second):
        return [_line(1, first, 100, 13.2, None, 1, 73602399.0, True, None),
                _line(2, second, 100, 13.4, None, 1, 73602399.0, True, None)]

    def printed(console_stream):
        return sum(1 for line in console_stream.getvalue().splitlines() if 'update' in line)

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        out = io.StringIO()
        console = Console(tmp / 'pipeline.log', stream=out, is_tty=False)

        def log_lines():
            path = tmp / 'pipeline.log'
            if not path.exists():
                return 0
            return sum(1 for line in path.read_text(encoding='utf-8').splitlines() if 'update' in line)

        # Updates 0 to 9 print nothing, and nothing is logged either.
        for first, second in ((0, 0), (3, 4), (9, 9)):
            console.progress(block(first, second))
        assert out.getvalue() == '' and log_lines() == 0

        steps = [
            ((10, 9), 2),     # seed 1 reaches 10: the whole block prints, both seeds
            ((11, 9), 2),     # nothing new
            ((12, 14), 4),    # seed 2 crosses 10
            ((19, 19), 4),    # nothing new
            ((20, 19), 6),    # seed 1 crosses 20
            ((31, 19), 8),    # seed 1 skipped 30 between two looks and still crosses it
            ((31, 19), 8),    # the same look again prints nothing
            ((2, 19), 8),     # seed 1 restarted from scratch: no print on the way down
            ((9, 19), 8),
            ((10, 19), 10),   # and it crosses 10 again
            ((20, 20), 12),   # both seeds cross 20 in one look
            ((20, 20), 12),   # and neither crosses it again at the next look
        ]
        for (first, second), expected in steps:
            console.progress(block(first, second))
            assert printed(out) == expected, ((first, second), printed(out), expected)
        assert log_lines() == printed(out), 'the log holds the blocks the screen printed'
        # The block that printed shows both seeds.
        last = out.getvalue().splitlines()[-2:]
        assert last[0].startswith('  s1  update  20/100') and last[1].startswith('  s2  update  20/100'), last
        before = out.getvalue()
        console.progress([])
        assert out.getvalue() == before, 'an empty look prints nothing'

        # A terminal draws every look, in place, and logs only what a pipe would have printed.
        screen = io.StringIO()
        live = Console(tmp / 'live.log', stream=screen, is_tty=True)
        live.progress(block(3, 4))
        assert printed(screen) == 2
        assert '\x1b[' not in screen.getvalue(), 'the first draw has nothing to overwrite'
        live.progress(block(4, 5))
        assert printed(screen) == 4 and screen.getvalue().count('\x1b[2A\r\x1b[J') == 1
        # Another line takes the cursor below the block, so the next block must not climb over it.
        live.check(True, 'something else')
        live.progress(block(5, 6))
        assert screen.getvalue().count('\x1b[2A\r\x1b[J') == 1
        live.progress(block(6, 7))
        assert screen.getvalue().count('\x1b[2A\r\x1b[J') == 2

        def live_logged():
            return sum(1 for line in (tmp / 'live.log').read_text(encoding='utf-8').splitlines()
                       if ' update ' in line)

        assert live_logged() == 0
        live.progress(block(10, 7))
        assert live_logged() == 2

        # With no is_tty given the stream is asked: a stream that answers isatty() is a
        # terminal and a StringIO is not.
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        asked, quiet = Terminal(), io.StringIO()
        for stream in (asked, quiet):
            auto = Console(tmp / 'auto.log', stream=stream)
            auto.progress(block(3, 4))
            auto.progress(block(4, 5))
        assert printed(asked) == 4 and asked.getvalue().count('\x1b[2A\r\x1b[J') == 1
        assert quiet.getvalue() == ''


def test_read_seed_progress_from_fixture_log():
    now = datetime(2026, 12, 9, 9, 0, 0)
    seconds = _SAMPLE_STEPS / (_SAMPLE_FPS + 0.5) / _SAMPLE_UPDATE   # one update, from the line

    # The sample really is a runner log: its last update line is the one restated above.
    last_update = [line for line in _SAMPLE_LOG.read_text(encoding='utf-8').splitlines()
                   if ' updates ' in line][-1]
    assert (f'updates {_SAMPLE_UPDATE}/{_SAMPLE_TOTAL} episodes, total num timesteps '
            f'{_SAMPLE_STEPS}/196608, FPS {_SAMPLE_FPS}.') in last_update, last_update

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)

        # The log alone: timing and ETA, and nothing about validation yet.
        bare = _make_seed(tmp / 'a', 2)
        progress = read_seed_progress(bare, total_updates=12, now=now)
        assert (progress.seed, progress.update, progress.total_updates) == (2, 6, 12), progress
        assert math.isclose(progress.min_per_update, seconds / 60, rel_tol=1e-9), progress.min_per_update
        expected_eta = now + timedelta(seconds=(12 - 6) * seconds)
        assert abs(progress.eta - expected_eta) < timedelta(milliseconds=1), (progress.eta, expected_eta)
        assert (progress.last_event, progress.last_bill_c, progress.eligible, progress.reason) == \
            (None, None, None, None), progress

        # The caller's budget decides the total; at that many updates the run is done, no ETA.
        done = read_seed_progress(bare, total_updates=6, now=now)
        assert (done.update, done.total_updates, done.eta) == (6, 6, None), done
        assert math.isclose(done.min_per_update, seconds / 60, rel_tol=1e-9)
        # A line cut off mid-write at the end of the log is not an update.
        with (bare / 'train.log').open('a', encoding='utf-8') as handle:
            handle.write('Env sustaindc Task montreal-discrete Algo happo Exp x updates 7/12 episodes, '
                         'total num timesteps 114688/196608, FPS 32')
        assert read_seed_progress(bare, total_updates=12, now=now).update == 6

        # A runner that reports FPS 0 has no pace to give, and the update still counts.
        zero = tmp / 'f' / 'seed-5'
        zero.mkdir(parents=True)
        (zero / 'train.log').write_text(
            'Env sustaindc Task t Algo happo Exp x updates 1/12 episodes, total num timesteps '
            '16384/196608, FPS 0.\n', encoding='utf-8')
        progress = read_seed_progress(zero, total_updates=12, now=now)
        assert (progress.update, progress.min_per_update, progress.eta) == (1, None, None), progress

        # With events 4 and 9 ineligible, event 10 is the only eligible one and the one shown.
        both = _make_seed(tmp / 'b', 2, events=((4, _C1_S2), (9, _C1_S2), (10, _C1_S2)))
        warm = both / 'sustaindc' / 'montreal-discrete' / 'happo' / 'exp' / 'seed-00002-2026-12-09-10-00-00' \
            / 'models' / 'warmup' / 'event-50'
        warm.mkdir(parents=True)
        (warm / 'validation.json').write_bytes(_lab(_C1_S2.format(4)))     # a warm-up is never a candidate
        progress = read_seed_progress(both, total_updates=12, now=now)
        assert progress.last_event == 10, progress
        assert progress.eligible is True and progress.reason is None, progress
        assert math.isclose(progress.last_bill_c, _raw_bill_c(_C1_S2.format(10)), rel_tol=1e-12), progress
        assert format_usd(progress.last_bill_c) == format_usd(_raw_bill_c(_C1_S2.format(10)))
        # Rules whose cases are another month set: no report is judged, and the line says why.
        from pipeline import console as console_module
        three = {**console_module._RULES, 'cases': [['winter', 0], ['spring', 90], ['summer', 181]]}
        progress = read_seed_progress(both, total_updates=12, now=now, rules=three)
        assert progress.eligible is False and progress.last_event == 10, progress
        assert "extra ['autumn']" in progress.reason, progress.reason

        # An event that fails a gate is ineligible and says why.
        failing = _make_seed(tmp / 'c', 2, events=((4, _C1_S2), (9, _C1_S2)))
        progress = read_seed_progress(failing, total_updates=12, now=now)
        assert progress.last_event == 9 and progress.eligible is False, progress
        assert progress.reason == '1 clamp step', progress.reason
        assert math.isclose(progress.last_bill_c, _raw_bill_c(_C1_S2.format(9)), rel_tol=1e-12)

        # When no report is eligible the newest one shows, with its own reason. C2 seed 1 events
        # 1 to 3 fail with 4, 11 and 22 clamp steps, and event 1 has the lowest bill, so
        # neither the oldest nor the cheapest can pass for the newest.
        bills = {event: _raw_bill_c(_C2_S1.format(event)) for event in (1, 2, 3)}
        assert min(bills, key=bills.get) == 1
        none_eligible = _make_seed(tmp / 'g', 1, events=((1, _C2_S1), (2, _C2_S1), (3, _C2_S1)))
        progress = read_seed_progress(none_eligible, total_updates=12, now=now)
        assert (progress.last_event, progress.eligible, progress.reason) == (3, False, '22 clamp steps'), progress
        assert math.isclose(progress.last_bill_c, bills[3], rel_tol=1e-12), progress

        # The runner deletes the folder of every eligible event outside its top retain_top_k and
        # keeps every ineligible report. C1 seed 2 with retain_top_k 3, after event 10: the
        # eligible events 5, 6, 7, 8 and 10 rank 7, 8, 6, 10, 5 by bill, so 5 and 10 are gone,
        # the newest event 10 with them. On disk stay 4 and 9, which are ineligible, and 6, 7
        # and 8. The line shows event 7, the best eligible event so far. It must not show 9,
        # the newest report on disk, 8, the newest eligible one, or 4, 5 or 6 for being old.
        eligible_bills = {event: _raw_bill_c(_C1_S2.format(event)) for event in (5, 6, 7, 8, 10)}
        ranked = sorted(eligible_bills, key=eligible_bills.get)
        assert ranked == [7, 8, 6, 10, 5], ranked
        pruned = _make_seed(tmp / 'h', 2, events=tuple((event, _C1_S2) for event in (4, 6, 7, 8, 9)))
        progress = read_seed_progress(pruned, total_updates=12, now=now)
        assert (progress.last_event, progress.eligible, progress.reason) == (7, True, None), progress
        assert math.isclose(progress.last_bill_c, eligible_bills[7], rel_tol=1e-12), progress
        screen = io.StringIO()
        Console(tmp / 'pruned.log', stream=screen, is_tty=True).progress([progress])
        assert screen.getvalue().splitlines()[0].endswith(
            f'e7 {format_usd(eligible_bills[7])}  eligible'), screen.getvalue()

        # A report being written while it is read is skipped; the previous event shows.
        partial = _make_seed(tmp / 'd', 2, events=((10, _C1_S2),))
        run = next(partial.rglob('candidates'))
        (run / 'event-11').mkdir()
        (run / 'event-11' / 'validation.json').write_bytes(_lab(_C1_S2.format(10))[:900])
        progress = read_seed_progress(partial, total_updates=12, now=now)
        assert progress.last_event == 10 and progress.eligible is True, progress
        # A folder that is not event-<N> is not an event, whatever it holds. These hold event 7,
        # which has a lower bill than event 10 and would win if it were counted.
        for decoy in ('event-', 'event-latest', 'event-12x'):
            (run / decoy).mkdir()
            (run / decoy / 'validation.json').write_bytes(_lab(_C1_S2.format(7)))
        progress = read_seed_progress(partial, total_updates=12, now=now)
        assert progress.last_event == 10 and progress.eligible is True, progress

        # No log yet, or no folder yet: the seed has not started.
        quiet = tmp / 'e' / 'seed-3'
        quiet.mkdir(parents=True)
        for missing in (quiet, tmp / 'e' / 'seed-4'):
            progress = read_seed_progress(missing, total_updates=12, now=now)
            assert (progress.update, progress.total_updates, progress.min_per_update, progress.eta,
                    progress.last_event, progress.eligible) == (0, 12, None, None, None, None), progress
        assert read_seed_progress(tmp / 'e' / 'seed-4', total_updates=12, now=now).seed == 4
        for name in ('not-a-seed', 'seed-1.aborted-20261209', 'seed-'):
            try:
                read_seed_progress(tmp / 'e' / name, total_updates=12, now=now)
            except ValueError:
                continue
            raise AssertionError(f'{name} is not a seed-N folder and must be refused')


def test_ineligible_line_names_the_reason():
    now = datetime(2026, 12, 9, 9, 0, 0)
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        console = Console(tmp / 'pipeline.log', stream=out, is_tty=False)

        # The sketch's training block, one line per seed.
        console.progress([
            _line(1, 37, 100, 13.2, datetime(2026, 12, 10, 14, 2), 3, 73602399.0, True, None),
            _line(2, 36, 100, 13.4, datetime(2026, 12, 10, 14, 20), 3, 73601150.0, True, None),
            _line(3, 37, 100, 13.1, datetime(2026, 12, 10, 13, 58), 3, 73700105.0, False, '2 clamp steps'),
            _line(4, 10, 100, 13.1, datetime(2026, 12, 10, 13, 58), 3, 73700105.0, False,
                  '1 clamp step, 3 overdue steps'),
        ])
        assert out.getvalue().splitlines() == [
            '  s1  update  37/100  13.2 min/update  ETA Thu 14:02  e3 $736,023.99  eligible',
            '  s2  update  36/100  13.4 min/update  ETA Thu 14:20  e3 $736,011.50  eligible',
            '  s3  update  37/100  13.1 min/update  ETA Thu 13:58  e3 $737,001.05  not eligible: 2 clamp steps',
            '  s4  update  10/100  13.1 min/update  ETA Thu 13:58  e3 $737,001.05  '
            'not eligible: 1 clamp step, 3 overdue steps',
        ], out.getvalue()

        # The reason comes from the report itself: a real report that failed its clamp gate.
        seed_dir = _make_seed(tmp / 'run', 2, events=((9, _C1_S2),))
        real = read_seed_progress(seed_dir, total_updates=12, now=now)
        assert (real.eligible, real.reason) == (False, '1 clamp step'), real
        c2 = _make_seed(tmp / 'run2', 1, events=((3, _C2_S1),))
        many = read_seed_progress(c2, total_updates=12, now=now)
        assert (many.eligible, many.reason) == (False, '22 clamp steps'), many
        screen = io.StringIO()
        Console(tmp / 'real.log', stream=screen, is_tty=True).progress([real])
        assert screen.getvalue().splitlines() == [
            f'  s2  update  6/12  {real.min_per_update:.1f} min/update  ETA {_eta_text(real.eta)}  '
            f'e9 {format_usd(real.last_bill_c)}  not eligible: 1 clamp step'
        ], screen.getvalue()

        # Several failed gates are all named, in the order the validator checks them, and the
        # counts are the four months added up. These reports are edited copies, not fixtures.
        def edited(name, change):
            report = json.loads(_lab(_C1_S2.format(10)))
            change(report)
            seed = _make_seed(tmp / name, 2, events=((10, _C1_S2),))
            (next(seed.rglob('event-10')) / 'validation.json').write_text(json.dumps(report), encoding='utf-8')
            return read_seed_progress(seed, total_updates=12, now=now)

        named = edited('run3', lambda report: report['aggregate'].update({
            'episode/service/queue_overflow_forced_steps': 1.0,
            'episode/service/overdue_steps': 3.0,
            'episode/thermal/clamp_steps': 2.0,
            'episode/thermal/capacity_exceeded_steps': 1.0,
            'episode/service/terminal_backlog_tasks': 4937406.0,
        }))
        assert named.eligible is False, named
        assert named.reason == ('1 queue overflow step, 3 overdue steps, 2 clamp steps, '
                                '1 capacity step, 4,937,406 backlog tasks'), named.reason
        fraction = edited('run5', lambda report: report['aggregate'].update(
            {'episode/thermal/clamp_steps': 2.5}))
        assert fraction.reason == '2.5 clamp steps', fraction

        # The runner's own flag is not trusted: a month that never reported a gate reading is
        # not eligible, whatever the file says, and the line says so.
        def drop_reading(report):
            assert report['eligible'] is True
            del report['cases'][1]['summary']['episode/thermal/crac_clamp_steps']

        missing = edited('run4', drop_reading)
        assert (missing.eligible, missing.reason) == (False, 'gate reading missing'), missing

        # The reasons name every gate the pipeline turns on, and a new gate must be named too.
        _check_gates(_FMV_GATES)
        try:
            _check_gates(tuple(_FMV_GATES) + ('require_zero_something_new',))
        except RuntimeError:
            pass
        else:
            raise AssertionError('a gate with no reading to name must be refused')
        # The module checks the pipeline's own gate list when it is imported. A fresh copy,
        # loaded under another name while the list holds one more gate, must refuse to load.
        def load_copy():
            spec = importlib.util.spec_from_file_location('pipeline._console_probe',
                                                          _REPO_ROOT / 'pipeline' / 'console.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module        # a dataclass looks its own module up here
            try:
                spec.loader.exec_module(module)
            finally:
                del sys.modules[spec.name]

        load_copy()                                # the real list: loads
        real_gates = pipeline_config._FMV_GATES
        pipeline_config._FMV_GATES = tuple(real_gates) + ('require_zero_something_new',)
        try:
            load_copy()
        except RuntimeError:
            pass
        else:
            raise AssertionError('the module must refuse a pipeline gate it has no reading for')
        finally:
            pipeline_config._FMV_GATES = real_gates

        # Columns line up when the cells differ in width; unstarted and finished seeds still print.
        screen = io.StringIO()
        Console(tmp / 'format.log', stream=screen, is_tty=True).progress([
            _line(1, 5, 100, 9.8, datetime(2026, 12, 10, 14, 2), 10, 73602399.0, True, None),
            _line(2, 0, 100, None, None, None, None, None, None),
            _line(3, 100, 100, 13.1, None, 100, 73602399.0, True, None),
            _line(4, 40, 100, 13.1, None, 4, 73602399.0, False, None),
        ])
        assert screen.getvalue().splitlines() == [
            '  s1  update   5/100  9.8 min/update   ETA Thu 14:02  e10 $736,023.99   eligible',
            '  s2  update   0/100  -                ETA -          no validation yet',
            '  s3  update 100/100  13.1 min/update  ETA done       e100 $736,023.99  eligible',
            '  s4  update  40/100  13.1 min/update  ETA -          e4 $736,023.99    not eligible',
        ], screen.getvalue()


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
