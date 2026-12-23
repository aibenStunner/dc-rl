"""Job-level workload plan, Task 14: the job workload docs carry the fixed copy.

The looping disclosure must read word for word as the pipeline report prints it, the job page must state the server
scope, and the workload page must document all three sources. Line wrapping and reStructuredText literal backticks
do not count as a difference.

Run: ``$PY tests/test_job_docs.py`` from ``dc-rl/``.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests._harness import run_module_tests
from pipeline.report import JOB_GENERATOR_DISCLOSURE, JOB_LOOPING_DISCLOSURE

_USAGE = _ROOT / 'sphinx' / 'usage'
SERVER_SCOPE = ("Job workloads model air-cooled servers, cooled by room air through CRAH units and the servers' own "
                "fans, on either plant (`dry_cooler` or `cooling_tower`). Liquid-cooled (direct-to-chip) servers are "
                "out of scope: the simulator has no server-side liquid cooling model.")


def _read(page):
    return (_USAGE / page).read_text(encoding='utf-8')


def _flat(text):
    """``text`` with backticks dropped and every run of whitespace one space, so wrapping and literals compare."""
    return ' '.join(text.replace('`', '').split())


def test_the_docs_carry_the_looping_disclosure_verbatim():
    for page in ('jobworkload.rst', 'pipeline.rst'):
        assert _flat(JOB_LOOPING_DISCLOSURE) in _flat(_read(page)), page


def test_the_docs_carry_the_generator_disclosure_verbatim():
    for page in ('jobworkload.rst', 'pipeline.rst'):
        assert _flat(JOB_GENERATOR_DISCLOSURE) in _flat(_read(page)), page


def test_the_job_page_states_the_server_scope():
    assert _flat(SERVER_SCOPE) in _flat(_read('jobworkload.rst'))


def test_customworkload_documents_all_three_sources():
    text = _read('customworkload.rst')
    assert all(source in text for source in ('utilization', 'job_trace', 'job_generator'))
    assert 'jobworkload' in text, 'the workload page must point to the job page'


def test_the_job_page_is_in_the_usage_toctree():
    toctree = _read('index.rst')
    assert 'jobworkload' in toctree


def test_the_job_page_says_a_holding_agent_can_fail_the_zero_gates_on_a_busy_trace():
    text = _flat(_read('jobworkload.rst'))
    assert 'whatever the agent does' not in text
    assert ('Only held jobs count, so an agent that never holds cannot fail the pipeline\'s zero gates, however busy '
            'the trace. Once an agent holds, a full pool can keep its held jobs, and the arrivals the guard holds '
            'behind them, waiting past their latest start, and they count as overdue.') in text


def test_the_docs_state_the_preflight_check_of_the_job_traces():
    rule = ('traces.train must be the training portion the dataset manifest records, and traces.heldout must be '
            'named like one of the dataset\'s held-out portions, <dataset_id>-h-<12 hex digits>.csv.gz. Preflight '
            'checks both names before any training and never opens the held-out file.')
    for page in ('jobworkload.rst', 'pipeline.rst'):
        assert rule in _flat(_read(page)), page


def test_the_job_page_states_the_bisected_search_and_where_it_can_differ():
    text = _flat(_read('jobworkload.rst'))
    assert 'by trying one count at a time' not in text
    assert ('The capped searches bisect the count. A defer tries holding none, then all, then halves the gap between '
            'a count that meets the cap and one that does not; a drain does the same from the other end. N jobs cost '
            'at most 2 + ⌈log₂ N⌉ dry runs. When holding one more job never raises facility power, this finds the '
            'fewest holds and the most releases that meet the cap. A hold can free units that a larger waiting job '
            'then takes, so power need not fall with the count; there the search still returns a count that meets '
            'the cap beside one that does not, or an end, but not always the fewest or the most.') in text


def test_the_docs_never_use_em_or_en_dashes():
    for page in ('jobworkload.rst', 'customworkload.rst', 'pipeline.rst'):
        text = _read(page)
        assert '\u2014' not in text and '\u2013' not in text, page


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
