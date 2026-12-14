"""The final stage of the training pipeline: the test months, scored once.

``pipeline/final.py`` scores the surviving arms on March, June, September and December, first on the
held-out trace and then on the training trace, crosschecks the rule arms through the plain simulator
and writes the verdicts. The test months are spent once it has run, so these tests pin what would
cost the thesis its test set if it were wrong:

- the held-out set is built and scored before the viewed set, and only after the held-out trace's
  SHA-256 equals the one ``run.json`` recorded;
- the arms are exactly all-noop, all-rule, each prior headline, the two frozen trios, scored once when
  they are the same actors, and the joint headline only when the joint stage has an eligible winner.
  No pair headline is an arm;
- a record that is written is never scored again, the lock is never removed, and ``done`` writes nothing;
- the stage refuses when any registered record fails to verify, and when a smoke record meets a real run;
- all-noop and all-rule are scored once per run id, so a second algorithm reuses them;
- the crosscheck holds every rule-arm month within $1 of the plain simulator or stops, naming the arm,
  set and month, and the plain path is driven by the partner rules with no wrapper;
- the verdicts judge the joint headline against the frozen chain trio, never the frozen-priors trio,
  and each prior's bar against the all-noop sum of the same set;
- a smoke run rehearses on January of the training trace, writes no test-month figure, and never
  opens the held-out trace. Before the final stage, no file of a smoke run names it.

The rig is Task 13's and Task 13a's, imported from their test modules: the workspace under
``results/pipeline-smoke/``, the canned trainer, the gate stubs on ``pipeline.stages`` and a disabled
tracker. On top of it, ``_FinalRig`` replaces the final stage's own seams on ``pipeline.final``:

- ``WORKLOAD_DIR`` points at a temporary folder, so the held-out SHA-256 check hashes a stand-in file
  of the configured name, never the real trace;
- ``_run_jobs`` runs the crosscheck months in process, and ``plain_rule_month`` returns canned bills,
  so no simulator month runs. One test drives the real ``plain_rule_month`` against a stub simulator;
- the canned scorer lays records out as ``score_parallel`` does, a request record under ``score/`` and
  an out that names its SHA-256, so the stage's resume checks run against the real layout.

Every test runs under ``_watch_opens``, which records each path the test process opens through
``open``, ``io.open``, ``Path.open``, ``Path.read_bytes`` or ``os.open``, and raises before the real
held-out trace under ``data/Workload`` could be opened. Python 3.10's ``pathlib`` opens through
``pathlib._NormalAccessor.open``, bound to ``io.open`` when pathlib is imported, so patching ``io.open``
alone would miss ``Path`` reads; the watcher patches the accessor as well. Nothing trains or needs
wandb, and every seed process a test starts has exited when ``wait_for_seeds`` returns; the rig checks
that and kills only a seed whose command line names its own workspace.
"""
import builtins
import contextlib
import dataclasses
import hashlib
import io
import json
import math
import os
import pathlib
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from tests.test_pipeline_stages import (    # Task 13's rig: none of these names is collected as a test
    AGENTS,
    CFG,
    PRIOR_OF,
    VALIDATION,
    _expect_stop,
    _patched,
    _seed_plan,
    _summary,
    assert_raises,
)
from tests.test_pipeline_pair_stages import _PairRig, _PairWorkspace, _live_seeds     # Task 13a's rig
from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.envs.sustaindc import pipeline_env
from harl.envs.sustaindc.partner_rules import NOOP_ACTIONS, battery_greedy_action, cooling_tracking_action
from pipeline import final, gates, stages
from pipeline.config import PRIORS, ROOT, THESIS_YAML, Partners, expected_last_event, pipeline_env_args
from pipeline.final import FinalStage, crosscheck_rule_arms, final_arms, final_requests, final_verdicts
from pipeline.lineage import ActorRef
from pipeline.records import read_record, sha256_file, write_record
from pipeline.stages import PipelineStop, build_training_stages, run_stages

HELD_OUT_NAME = CFG.traces.heldout                          # taken from the canned config, never typed here
HELD_OUT_STEM = Path(HELD_OUT_NAME).stem
REAL_HELD_OUT = os.path.abspath(ROOT / 'data' / 'Workload' / HELD_OUT_NAME)    # compared as text, never touched
TEST = dict(zip(('march', 'june', 'september', 'december'), CFG.months.test))
REHEARSAL = {'winter': 0}
SETS = ('heldout', 'viewed')
FULL_ARMS = ['all-noop', 'all-rule', 'prior-workload', 'prior-cooling', 'prior-battery', 'frozen-priors-trio',
             'frozen-chain-trio', 'joint']
# The canned scorer's bill for each final arm in its first month; each later month adds 10 c.
BASE_C = {'all-noop': 100000.0, 'all-rule': 90000.0, 'prior-workload': 89000.0, 'prior-cooling': 89100.0,
          'prior-battery': 89200.0, 'frozen-priors-trio': 88000.0, 'frozen-chain-trio': 87000.0, 'joint': 86000.0}
NOOP_OFF_HELDOUT_C = 99000.0          # all-noop on every set but the held-out one, so the noop sums differ by set


# --- Watching opens ---------------------------------------------------------------------

class _RealHeldOutOpened(AssertionError):
    """Raised by the watcher before the real held-out trace could be opened."""


@contextlib.contextmanager
def _watch_opens():
    """Record every path this process opens, and refuse the real held-out trace before it opens.

    Patches ``builtins.open``, ``io.open``, ``os.open`` and pathlib's accessor, which Python 3.10's
    ``Path.open``, ``read_bytes`` and ``read_text`` call. ``os.open`` is patched too, because the lock
    and every atomic record write go through it, and a low-level open of the trace would otherwise
    pass unseen. The real trace is recognised by its absolute path as text, so the check never
    touches the file.
    """
    opened = []

    def note(file):
        if isinstance(file, (str, bytes, os.PathLike)):
            name = os.fsdecode(os.fspath(file))
            opened.append(name)
            if os.path.abspath(name) == REAL_HELD_OUT:
                raise _RealHeldOutOpened(f'the real held-out trace was about to be opened: {name}')

    def guard(real):
        def guarded(file, *args, **kwargs):
            note(file)
            return real(file, *args, **kwargs)
        return guarded

    accessor = pathlib._NormalAccessor
    # The accessor's ``open`` is a builtin, or the staticmethod an enclosing watch put there. Reading it back
    # through the class unwraps a staticmethod, and setting that function back would make it a bound method of
    # the accessor, shifting every ``Path.open`` argument by one once a nested watch exits. So the stored
    # object itself is what gets restored.
    stored = accessor.__dict__['open']
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(builtins, 'open', guard(builtins.open)))
        stack.enter_context(_patched(io, 'open', guard(io.open)))
        stack.enter_context(_patched(os, 'open', guard(os.open)))
        accessor.open = staticmethod(guard(accessor.open))
        stack.callback(setattr, accessor, 'open', stored)
        yield opened


# --- Rig -----------------------------------------------------------------------------------

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _FinalRig(_PairRig):
    """Task 13a's rig plus the final stage's seams, a ``run.json`` and a stand-in held-out trace.

    ``bases`` maps ``(arm, set)`` to that arm's first-month bill on that set and ``demands`` to its
    demand charge. ``plain_gap_c`` maps ``(arm, set, month)`` to cents the canned plain path adds.
    ``crash_after`` makes the next scorer call write that many outs and then raise, as an
    orchestrator dying mid-call would. ``bad_request_sha`` names outs the scorer writes with a request
    SHA-256 that is not their request record's.
    """

    def __init__(self, workspace, **kwargs):
        super().__init__(workspace, **kwargs)
        self.months = REHEARSAL if self.smoke else TEST
        self.label_of = {day: label for label, day in self.months.items()}
        self.bases, self.demands, self.plain_gap_c = {}, {}, {}
        self.plain_steps_short = {}          # ``(arm, set, month)`` to the intervals the canned plain path leaves out
        self.plain_calls, self.existing_handed = [], []
        self.crash_after = None
        self.bad_request_sha = set()
        self.workload_dir = workspace.base / 'workload'
        self.workload_dir.mkdir(exist_ok=True)
        self.heldout_bytes = b'a stand-in for the held-out trace, written by the tests\n'
        if not self.smoke:
            (self.workload_dir / HELD_OUT_NAME).write_bytes(self.heldout_bytes)
            if not (workspace.run_root / 'run.json').exists():
                self.write_run_json()

    def __enter__(self):
        super().__enter__()
        for name, value in (('WORKLOAD_DIR', self.workload_dir), ('_run_jobs', self.run_jobs),
                            ('plain_rule_month', self.plain_month)):
            self._stack.enter_context(_patched(final, name, value))
        return self

    def write_run_json(self, *, heldout_sha=None, config_text=False, drop_heldout=False):
        """``run.json`` as Task 16 writes it: the trace SHA-256s by role, with the file each names."""
        traces = {'train': {'file': CFG.traces.train, 'sha256': _sha(b'train')},
                  'heldout': {'file': HELD_OUT_NAME, 'sha256': heldout_sha or _sha(self.heldout_bytes)}}
        if drop_heldout:
            del traces['heldout']
        data = {'trace_sha256': traces}
        if config_text:
            data['config_text'] = (ROOT / THESIS_YAML).read_text(encoding='utf-8')
        path = self.ws.run_root / 'run.json'
        if path.exists():
            os.chmod(path, 0o644)
        path.write_text(json.dumps(data, indent=2), encoding='utf-8')

    # -- canned figures

    def final_bill(self, arm, set_name, label):
        default = NOOP_OFF_HELDOUT_C if arm == 'all-noop' and set_name != 'heldout' else BASE_C.get(arm, 91000.0)
        return self.bases.get((arm, set_name), default) + 10.0 * list(self.months).index(label)

    def _summary_for(self, request):
        if request['label'].startswith('final '):
            _, arm, set_name, label = request['label'].split()
            return _summary(self.final_bill(arm, set_name, label), demand_c=self.demands.get((arm, set_name), 1000.0))
        return super()._summary_for(request)

    def scorer(self, requests, outs, *, workers):
        """Score as ``score_parallel`` lays records out: ``score/<stem>.request.json``, then the out naming it."""
        self.scorer_calls.append([dict(request) for request in requests])
        for count, (request, out) in enumerate(zip(requests, outs)):
            if self.crash_after is not None and count == self.crash_after:
                self.crash_after = None
                raise RuntimeError('the canned scorer stops here, as a dying orchestrator would')
            out = Path(out)
            if out.exists():
                self.existing_handed.append(out)
                continue
            request_path = out.parent / 'score' / f'{out.stem}.request.json'
            request_path.parent.mkdir(parents=True, exist_ok=True)
            if not request_path.exists():
                write_record(request_path, request, smoke=request['smoke'])
            digest = '0' * 64 if out in self.bad_request_sha else sha256_file(request_path)
            write_record(out, {'request_sha256': digest, 'label': request['label'], 'case': request['case'],
                               'summary': self._summary_for(request), 'strict_eligible': True},
                         smoke=request['smoke'])

    def plain_month(self, env_args, init_day):
        """The canned plain path: the scorer's bill for the same arm, set and month, plus ``plain_gap_c``."""
        block = env_args['pipeline_lockstep']
        assert block['learners'] == [], 'only rule and noop arms are crosschecked'
        modes = [block['partners'][agent] for agent in AGENTS]
        arm = 'all-noop' if set(modes) == {'noop'} else 'all-rule' if set(modes) == {'rule'} else 'mix-' + '-'.join(modes)
        if env_args['workload_file'] == HELD_OUT_NAME:
            set_name = 'heldout'
        else:
            set_name = 'rehearsal' if self.smoke else 'viewed'
        label = self.label_of[init_day]
        self.plain_calls.append((arm, set_name, label))
        bill = self.final_bill(arm, set_name, label) + self.plain_gap_c.get((arm, set_name, label), 0.0)
        steps = fmv.month_steps(init_day) - self.plain_steps_short.get((arm, set_name, label), 0)
        return {'steps': steps, 'bill_c': bill, 'off_noop_steps': {}}

    @staticmethod
    def run_jobs(jobs, workers):
        """``gates._run_jobs`` in process: a job that raises becomes ``_Failed``, as in the spawn pool."""
        results = {}
        for job in jobs:
            try:
                results[job.key] = job.fn(**job.kwargs)
            except Exception as error:            # noqa: BLE001 - recorded as a failed job, as the pool does
                results[job.key] = gates._Failed(f'{type(error).__name__}: {error}')
        return results

    # -- canned input records

    def joint_record(self, end, *, outcome='headline'):
        """Register a joint selection record that started from ``end``; with a headline, three new joint actors."""
        refs = ({agent: self.ws.ref(agent, 'joint', seed=1, event=3) for agent in AGENTS}
                if outcome == 'headline' else None)
        months = {label: {'bill_c': 100000.0 + 10.0 * i} for i, label in enumerate(VALIDATION)}
        seeds = {
            '1': {'winner': {'event': 4, 'bill_c': 400500.0, 'max_peak_kw': 5100.0, 'months': months},
                  'criteria': {'a': False, 'b': True, 'c': True, 'met': False, 'months_below': 1}},
            '2': {'winner': {'event': 2, 'bill_c': 400300.0, 'max_peak_kw': 5200.0, 'months': months},
                  'criteria': {'a': False, 'b': True, 'c': True, 'met': False, 'months_below': 2}},
            '3': {'winner': None, 'criteria': None},
        }
        if outcome == 'headline':
            seeds['1'] = {'winner': {'event': 3, 'bill_c': 399000.0, 'max_peak_kw': 5000.0, 'months': months},
                          'criteria': {'a': True, 'b': True, 'c': True, 'met': True, 'months_below': 4}}
        self.register('joint', {
            'stage': 'joint', 'kind': 'joint-selection', 'outcome': outcome, 'overrides': [],
            'inputs': stages._normalized(stages._inputs(self.ctx)),
            'incoming': {agent: ref.to_json() for agent, ref in end.items()},
            'headline': {'seed': 1, 'event': 3, 'bill_c': 399000.0, 'max_peak_kw': 5000.0} if refs else None,
            'headline_actors': {agent: ref.to_json() for agent, ref in refs.items()} if refs else None,
            'comparator': {'source': 'transfer-gate', 'bill_c': {label: 100000.0 + 10.0 * i
                                                                 for i, label in enumerate(VALIDATION)}},
            'seeds': seeds})
        return refs

    # -- reading back

    def final_dir(self, *, shared=False):
        return self.ws.run_root / 'shared' / 'final' if shared else self.algo_dir / 'stages' / 'final'

    def verdicts(self, set_name):
        return read_record(self.final_dir() / f'verdicts-{set_name}.json', allow_smoke=self.smoke)

    def final_requests_made(self):
        return [request for call in self.scorer_calls for request in call if request['label'].startswith('final ')]


@contextlib.contextmanager
def _workspace():
    workspace = _PairWorkspace()
    try:
        yield workspace
    finally:
        for launch in _live_seeds(workspace):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(launch['pgid'], signal.SIGKILL)
        workspace.close()


@contextlib.contextmanager
def _final_rig(*, smoke=False, workspace=None, algo='happo', cfg=CFG):
    """A ``_FinalRig`` under ``_watch_opens``, over a workspace of its own unless one is given."""
    with contextlib.ExitStack() as stack:
        ws = workspace if workspace is not None else stack.enter_context(_workspace())
        with _FinalRig(ws, algo=algo, smoke=smoke, cfg=cfg) as rig, _watch_opens():
            yield rig
        left = _live_seeds(ws)
        assert not left, f'seed processes left running: {left}'


def _setup(rig, *, identical=False, joint='headline'):
    """Canned prior, pair and joint records; returns ``(priors, end of the chain, joint refs or None)``."""
    priors, end = rig.chain(identical=identical)
    return priors, end, rig.joint_record(end, outcome=joint)


def _smoke_ctx(rig):
    """The context of a smoke rig whose canned chain and joint record are filed, filed once."""
    if not getattr(rig, '_smoke_filed', False):
        assert rig.smoke
        _setup(rig)
        rig._smoke_filed = True
    return rig.ctx


def _files(root):
    return sorted(path for path in Path(root).rglob('*') if path.is_file())


def _snapshot(root, *, skip=()):
    """Every file's SHA-256, modification time and mode, and every directory, under ``root``."""
    files = {path.relative_to(root).as_posix(): (sha256_file(path), path.stat().st_mtime_ns, path.stat().st_mode)
             for path in _files(root) if path.name not in skip}
    dirs = sorted(path.relative_to(root).as_posix() for path in Path(root).rglob('*') if path.is_dir())
    return files, dirs


def _walk(value):
    """Every ``(key, value)`` pair inside a JSON value, at any depth."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)


def _smoke_report(event, bill_c, *, demand_c=1000.0):
    """A validation report of the one smoke month, winter, in the runner's JSON."""
    cases = [{'name': 'winter', 'init_day': 0, 'steps': fmv.month_steps(0),
              'summary': _summary(bill_c, demand_c=demand_c)}]
    return {'event': event, 'cases': cases, 'aggregate': fmv._aggregate_cases(cases), 'eligible': True}


# --- Tests ---------------------------------------------------------------------------------

def test_heldout_scored_before_viewed():
    with _final_rig() as rig:
        _setup(rig)
        CTX = rig.ctx
        sets = [path.name.split('-')[-2] for _, path in final_requests(CTX, final_arms(CTX))]
        assert sets == sorted(sets, key=lambda s: s != 'heldout')
        assert sets.count('heldout') == sets.count('viewed') == len(FULL_ARMS) * 4 and len(sets) == 64

        for request, path in final_requests(CTX, final_arms(CTX)):
            set_name = path.name.split('-')[-2]
            trace = HELD_OUT_NAME if set_name == 'heldout' else CFG.traces.train
            assert request['env_args']['workload_file'] == trace, path.name
            assert request['case'] == [path.stem.split('-')[-1], TEST[path.stem.split('-')[-1]]]
            assert request['seed'] == CFG.scenario_seed and request['smoke'] is False

        # The run scores the held-out set alone, then the viewed set, and crosschecks in the same order. The
        # held-out trace is read once, for its SHA-256, by this process.
        with _watch_opens() as opened:
            FinalStage().run(CTX)
        calls = [call for call in rig.scorer_calls if call and call[0]['label'].startswith('final ')]
        assert [{request['label'].split()[2] for request in call} for call in calls] == [{'heldout'}, {'viewed'}]
        assert [len(call) for call in calls] == [32, 32]
        assert [set_name for _, set_name, _ in rig.plain_calls] == ['heldout'] * 8 + ['viewed'] * 8
        assert [Path(name).name for name in opened].count(HELD_OUT_NAME) == 1
        assert (rig.final_dir() / 'final.lock').exists() and FinalStage().done(CTX)

    # A held-out trace that is not the recorded one refuses before any request, lock or score.
    for change in ({'heldout_sha': 'f' * 64}, {'drop_heldout': True}):
        with _final_rig() as rig:
            _setup(rig)
            rig.write_run_json(**change)
            _expect_stop(lambda: final_requests(rig.ctx, final_arms(rig.ctx)), 'final', 'SHA-256')
            _expect_stop(lambda: FinalStage().run(rig.ctx), 'SHA-256')
            assert rig.scorer_calls == [] and rig.plain_calls == []
            assert not (rig.final_dir() / 'final.lock').exists()


def test_smoke_final_never_opens_heldout_trace():
    with _final_rig(smoke=True) as rig:
        # The watcher sees every route a file is opened by, or this test would prove nothing.
        probe = rig.ws.base / 'probe.txt'
        probe.write_text('probe', encoding='utf-8')
        with _watch_opens() as seen:
            open(probe, encoding='utf-8').close()
            io.open(probe, encoding='utf-8').close()
            probe.read_bytes()
            probe.read_text(encoding='utf-8')
            with probe.open('rb'):
                pass
            os.close(os.open(probe, os.O_RDONLY))
        assert seen.count(str(probe)) == 6, seen

        with _watch_opens() as opened:
            FinalStage().run(_smoke_ctx(rig))
        assert any(Path(name).name == 'verdicts-rehearsal.json' for name in opened)     # the stage ran under watch
        assert not any(HELD_OUT_STEM in str(path) for path in opened)
        assert rig.verdicts('rehearsal')['trace'] == CFG.traces.train
        assert list(rig.workload_dir.iterdir()) == []                          # no stand-in was needed either


def test_identical_trios_scored_once():
    with _final_rig() as rig:
        _setup(rig, identical=True)
        arms = final_arms(rig.ctx)
        names = [arm.name for arm in arms]
        assert names == [name for name in FULL_ARMS if name != 'frozen-priors-trio']
        chain = next(arm for arm in arms if arm.name == 'frozen-chain-trio')
        assert chain.same_as == 'frozen-priors-trio'
        assert all(ref.origin_stage.startswith('prior-') for ref in chain.actors.values())

        FinalStage().run(rig.ctx)
        trio = [request for request in rig.final_requests_made() if request['label'].split()[1].startswith('frozen-')]
        assert len(trio) == 8 and {request['label'].split()[1] for request in trio} == {'frozen-chain-trio'}
        assert not list(rig.final_dir().glob('frozen-priors-trio-*'))
        assert len(list(rig.final_dir().glob('frozen-chain-trio-*.json'))) == 8
        for set_name in SETS:
            entry = rig.verdicts(set_name)['arms']
            assert 'frozen-priors-trio' not in entry and entry['frozen-chain-trio']['same_as'] == 'frozen-priors-trio'

    with _final_rig() as rig:                         # different actors: both trios, each scored once
        _setup(rig, identical=False)
        FinalStage().run(rig.ctx)
        trio = [request['label'].split()[1] for request in rig.final_requests_made()
                if request['label'].split()[1].startswith('frozen-')]
        assert sorted(trio) == ['frozen-chain-trio'] * 8 + ['frozen-priors-trio'] * 8
        assert rig.verdicts('heldout')['arms']['frozen-chain-trio']['same_as'] is None


def test_no_pair_arm_in_final():
    with _final_rig() as rig:
        _, end, _ = _setup(rig, identical=False)      # every pair stage carried a headline
        assert {ref.origin_stage for ref in end.values()} == {'pair-workload-cooling', 'pair-cooling-battery'}
        arms = final_arms(rig.ctx)
        assert [arm.name for arm in arms] == FULL_ARMS
        FinalStage().run(rig.ctx)

        requests = rig.final_requests_made()
        assert len(requests) == 64
        assert {len(request['env_args']['pipeline_lockstep']['learners']) for request in requests} == {0, 1, 3}
        for request in requests:
            learners = request['env_args']['pipeline_lockstep']['learners']
            if len(learners) == 1:                     # a prior headline, beside its configured partners
                arm = request['label'].split()[1]
                assert arm == f'prior-{PRIOR_OF[learners[0]]}'
                assert request['env_args']['pipeline_lockstep']['partners'] == {
                    agent: CFG.partners[PRIOR_OF[agent]] for agent in AGENTS if agent != learners[0]}
        names = [path.name for root in (rig.final_dir(), rig.final_dir(shared=True)) for path in _files(root)]
        assert names and not any(name.startswith('pair-') or '-pair-' in name for name in names)
        for set_name in SETS:
            assert list(rig.verdicts(set_name)['arms']) == sorted(FULL_ARMS)
        for arm in arms:
            if arm.kind == 'prior':
                assert [ref.origin_stage for ref in arm.actors.values()] == [arm.name]


def test_final_team_comparator_is_chain_trio():
    with _final_rig() as rig:
        _setup(rig, identical=False)
        # On the held-out set the joint headline beats the chain trio and loses to the priors trio, whose
        # demand charge is also lower. On the viewed set it loses to the chain trio.
        rig.bases.update({('frozen-chain-trio', 'heldout'): 87000.0, ('frozen-priors-trio', 'heldout'): 85000.0,
                          ('joint', 'heldout'): 86000.0, ('frozen-chain-trio', 'viewed'): 85500.0,
                          ('frozen-priors-trio', 'viewed'): 88000.0, ('joint', 'viewed'): 86000.0})
        rig.demands[('frozen-priors-trio', 'heldout')] = 900.0
        FinalStage().run(rig.ctx)

        heldout, viewed = rig.verdicts('heldout'), rig.verdicts('viewed')
        for verdicts, base in ((heldout, 87000.0), (viewed, 85500.0)):
            comparator = verdicts['joint']['comparator']
            chain = verdicts['arms']['frozen-chain-trio']['months']
            assert comparator['arm'] == 'frozen-chain-trio'
            assert comparator['bill_c'] == {label: chain[label]['adjusted_bill_c'] for label in TEST}
            assert comparator['bill_c'] == {label: base + 10.0 * i for i, label in enumerate(TEST)}
            assert comparator['demand_c'] == {label: 1000.0 for label in TEST}
            assert comparator['min_months_below'] == 3 and comparator['demand_tolerance_c'] == 0.5
        criteria = heldout['joint']['criteria']
        assert heldout['joint']['arm'] == 'joint' and criteria['met'] is True and criteria['months_below'] == 4
        assert (criteria['a'], criteria['b'], criteria['c']) == (True, True, True)
        assert criteria['detail']['comparator_c'] == math.fsum(87000.0 + 10.0 * i for i in range(4))
        assert viewed['joint']['criteria']['met'] is False and viewed['joint']['criteria']['a'] is False
        assert viewed['joint']['criteria']['months_below'] == 0


def test_final_refuses_when_a_record_fails_verification():
    # A registered record the final stage never reads itself, one byte changed: verify_all refuses.
    with _final_rig() as rig:
        _setup(rig)
        gate = rig.stage_dir('prior-workload') / 'gate.json'
        gate.parent.mkdir(parents=True, exist_ok=True)
        digest = write_record(gate, {'kind': 'prior-gate', 'passed': True}, smoke=False)
        rig.manifest.register(gate.relative_to(rig.ws.run_root).as_posix(), digest)
        rig.manifest.save()
        os.chmod(gate, 0o644)
        gate.write_bytes(gate.read_bytes().replace(b'true', b'TRUE', 1))
        error = _expect_stop(lambda: FinalStage().run(rig.ctx), 'happo/stages/prior-workload/gate.json')
        assert error.stage == 'final'
        assert rig.scorer_calls == [] and rig.plain_calls == []
        assert not rig.final_dir().exists()

    # A smoke record as input to a real run, and a real record as input to a smoke run.
    for smoke in (False, True):
        with _final_rig(smoke=smoke) as rig:
            _, end = rig.chain(identical=False)
            rig.smoke = not smoke                      # the joint record is filed with the other flag
            rig.joint_record(end)
            rig.smoke = smoke
            _expect_stop(lambda: FinalStage().run(rig.ctx), 'joint', 'smoke')
            assert rig.scorer_calls == [] and not rig.final_dir().exists()

    # After a whole run, a written test record changed by one byte: done and run both refuse, and nothing is
    # scored again.
    with _final_rig() as rig:
        _setup(rig)
        FinalStage().run(rig.ctx)
        calls = len(rig.scorer_calls)
        record = rig.final_dir() / 'prior-battery-heldout-june.json'
        os.chmod(record, 0o644)
        record.write_bytes(record.read_bytes().replace(b'"label"', b'"Label"', 1))
        _expect_stop(lambda: FinalStage().done(rig.ctx), 'prior-battery-heldout-june.json')
        _expect_stop(lambda: FinalStage().run(rig.ctx), 'prior-battery-heldout-june.json')
        assert len(rig.scorer_calls) == calls


def test_source_change_while_final_runs_writes_no_record():
    """A file edited while the final stage scores stops it before its first record, naming the file.

    The crosscheck and verdict records carry the inputs the stage started with, so nothing is written on inputs it
    did not run on. Restoring the file lets the resume finish, from the months already scored.
    """
    with _final_rig() as rig:
        _setup(rig)
        ctx = rig.ctx
        real = rig._summary_for

        def summary_for(request):
            if request['label'].startswith('final '):
                rig.digests['harl/example.py'] = 'c' * 64
            return real(request)

        rig._summary_for = summary_for
        _expect_stop(lambda: FinalStage().run(ctx), 'final', 'harl/example.py', 'while the stage ran')
        final_dir = rig.final_dir()
        written = [path for path in (*final_dir.glob('verdicts-*.json'), *final_dir.rglob('crosscheck*.json'))]
        assert not [path for path in written if ctx.manifest.sha256_of(path.relative_to(rig.ws.run_root).as_posix())]
        assert not list(final_dir.glob('verdicts-*.json'))
        rig.digests['harl/example.py'] = 'b' * 64
        rig._summary_for = real
        FinalStage().run(ctx)
        assert rig.verdicts('heldout')['inputs']['source_digests'] == rig.digests


def test_written_record_never_rescored():
    with _final_rig() as rig:
        _setup(rig)
        ctx = rig.ctx
        pairs = final_requests(ctx, final_arms(ctx))
        first = [out for _, out in pairs[:5]]                     # held-out all-noop's four months, then all-rule's
        bad = first[2]
        rig.crash_after, rig.bad_request_sha = 5, {bad}
        _expect_stop(lambda: FinalStage().run(ctx), 'scoring failed')
        lock = rig.final_dir() / 'final.lock'
        assert lock.exists() and all(out.exists() for out in first)
        assert all(ctx.manifest.sha256_of(out.relative_to(rig.ws.run_root).as_posix()) is None for out in first)
        kept = {out: (sha256_file(out), out.stat().st_mtime_ns) for out in first if out != bad}

        # An out written from another request is never scored again: the resume refuses, naming it.
        calls = len(rig.scorer_calls)
        _expect_stop(lambda: FinalStage().run(ctx), bad.name, 'never scored again')
        assert len(rig.scorer_calls) == calls
        assert 'resum' in rig.stream.getvalue()

        # A person sets it aside. The resume scores only what does not exist and keeps the four written outs.
        os.rename(bad, bad.with_name(bad.name + '.set-aside'))
        FinalStage().run(ctx)
        later = [request['label'] for call in rig.scorer_calls[calls:] for request in call]
        assert rig.existing_handed == []
        for out in kept:
            assert f'final {out.stem.replace("-heldout-", " heldout ").rsplit("-", 0)[0]}' not in later
            label = 'final ' + ' '.join(out.stem.rsplit('-', 2))
            assert label not in later, label
            assert (sha256_file(out), out.stat().st_mtime_ns) == kept[out]
            assert ctx.manifest.sha256_of(out.relative_to(rig.ws.run_root).as_posix()) == kept[out][0]
        assert 'final ' + ' '.join(bad.stem.rsplit('-', 2)) in later
        assert len(later) == 64 - len(kept)

        # The lock stays, done holds, and done writes nothing at all.
        assert lock.exists()
        before = _snapshot(rig.ws.run_root)
        log_before = rig.stream.getvalue()
        assert FinalStage().done(ctx) is True
        assert _snapshot(rig.ws.run_root) == before and rig.stream.getvalue() == log_before

        # Run again: every record exists, so nothing is scored, crosschecked or rewritten.
        calls, plain = len(rig.scorer_calls), len(rig.plain_calls)
        quiet = _snapshot(rig.ws.run_root, skip=('pipeline.log',))
        FinalStage().run(ctx)
        assert (len(rig.scorer_calls), len(rig.plain_calls)) == (calls, plain)
        assert _snapshot(rig.ws.run_root, skip=('pipeline.log',)) == quiet
        run_stages(ctx, [FinalStage()], from_stage=None, until_stage=None)
        assert 'final: done, skipped' in rig.stream.getvalue()
        assert lock.exists() and len(rig.scorer_calls) == calls


def test_joint_excluded_without_eligible_winner():
    with _final_rig() as rig:
        _setup(rig, joint='no eligible winner')
        arms = final_arms(rig.ctx)
        assert [arm.name for arm in arms] == [name for name in FULL_ARMS if name != 'joint']
        FinalStage().run(rig.ctx)
        assert not any(request['label'].split()[1] == 'joint' for request in rig.final_requests_made())
        assert len(rig.final_requests_made()) == 7 * 4 * 2
        assert not list(rig.final_dir().glob('joint-*'))
        for set_name in SETS:
            joint = rig.verdicts(set_name)['joint']
            assert joint['arm'] is None and joint['outcome'] == 'no eligible winner' and joint['criteria'] is None
            best = joint['best_validation']
            assert (best['seed'], best['event'], best['bill_c']) == (2, 2, 400300.0)
            assert joint['comparator']['arm'] == 'frozen-chain-trio'
            assert 'joint' not in rig.verdicts(set_name)['arms']
        assert 'no eligible winner' in rig.stream.getvalue()


def test_shared_arms_scored_once_across_algos():
    with _workspace() as ws:
        with _final_rig(workspace=ws, algo='happo') as first:
            _setup(first)
            FinalStage().run(first.ctx)
            shared = {path: (sha256_file(path), path.stat().st_mtime_ns) for path in _files(first.final_dir(shared=True))}
            first_arms = {request['label'].split()[1] for request in first.final_requests_made()}
            assert {'all-noop', 'all-rule'} <= first_arms
            assert len(first.plain_calls) == 16
        scored = [path for path in shared if path.parent.name == 'final' and not path.name.startswith('crosscheck-')]
        assert sorted({path.name.rsplit('-', 2)[0] for path in scored}) == ['all-noop', 'all-rule']
        assert len(scored) == 2 * 2 * 4 and not list((ws.run_root / 'happo' / 'stages' / 'final').glob('all-*'))

        with _final_rig(workspace=ws, algo='mappo') as second:
            _setup(second)
            FinalStage().run(second.ctx)
            arms = {request['label'].split()[1] for request in second.final_requests_made()}
            assert arms == set(FULL_ARMS) - {'all-noop', 'all-rule'}
            assert second.plain_calls == []
            for path, (digest, mtime) in shared.items():
                assert (sha256_file(path), path.stat().st_mtime_ns) == (digest, mtime), path
                assert second.manifest.sha256_of(path.relative_to(ws.run_root).as_posix()) == digest, path
            noop = second.verdicts('heldout')['arms']['all-noop']['months']['march']
            assert noop['file'] == 'shared/final/all-noop-heldout-march.json'
            assert second.verdicts('heldout')['algo'] == 'mappo' and FinalStage().done(second.ctx)
        assert {path: (sha256_file(path), path.stat().st_mtime_ns) for path in shared} == shared


def test_crosscheck_within_one_dollar_or_stop():
    # The plain path itself, against a stub simulator: every agent follows its partner rule or noop, read at
    # the moments the wrapper reads them, and no wrapper is built.
    class _Stub:
        built = []

        def __init__(self, config):
            _Stub.built.append(self)
            self.config, self.log, self.index = config, [], 0
            self.price_m = SimpleNamespace(state=SimpleNamespace(running_peak_kw=4000.0))
            self.soc = 0.5
            self.bat_env = SimpleNamespace(get_battery_soc=lambda: self.soc)
            self.dc_env = SimpleNamespace(raw_curr_stpt=18.0)
            self.ls_env = SimpleNamespace(peak_cap_action=lambda context: 0 if context['dc'] == 1 else 2)
            self.pv_kwh = 25.0
            self.pv_m = SimpleNamespace(get_current_ac_kwh=lambda: self.pv_kwh)
            self.dc_info = {'dc_total_power_kW': 0.0}

        def reset(self, seed=None, options=None):
            self.reset_args = (seed, options)

        def _workload_peak_context(self, dc_action):
            self.log.append(('context', dc_action))
            return {'dc': dc_action}

        def begin_step(self, actions):
            self.log.append(('begin', dict(actions), self.price_m.state.running_peak_kw, self.soc))
            # What changes in begin_step tells a read after it from a read before it.
            self.price_m.state.running_peak_kw += 1.0
            self.soc += 0.001
            self.dc_info = {'dc_total_power_kW': 3000.0 + 3000.0 * (self.index % 3 == 0)}
            self.pv_kwh = 25.0 + self.index % 2

        def step(self, actions):
            self.log.append(('step', dict(actions), self.dc_info['dc_total_power_kW'], self.pv_kwh * 4))
            self.dc_env.raw_curr_stpt += {0: -1.0, 1: 0.0, 2: 1.0}[actions['agent_dc']]
            self.soc = min(1.0, max(0.0, self.soc + {0: 0.05, 1: -0.2, 2: 0.0}[actions['agent_bat']]))
            bill = 100.0 + self.index
            self.index += 1
            return {}, {}, {'agent_ls': False}, {'agent_ls': False}, {'agent_ls': {'total_price_cost_this_step_c': bill}}

    def refuse(*args, **kwargs):
        raise AssertionError('the plain crosscheck built the pipeline wrapper')

    steps = fmv.month_steps(0)
    for modes in ({'agent_ls': 'rule', 'agent_dc': 'rule', 'agent_bat': 'rule'},
                  {'agent_ls': 'noop', 'agent_dc': 'noop', 'agent_bat': 'noop'}):
        env_args = pipeline_env_args(CFG, learners=[], partners=modes, workload_file=CFG.traces.train, smoke=False)
        _Stub.built = []
        with _patched(final, 'SustainDC', _Stub), _patched(final, 'EnvConfig', lambda args: args), \
                _patched(pipeline_env, 'make_pipeline_env', refuse), _patched(gates, 'make_pipeline_env', refuse):
            result = final.plain_rule_month(env_args, 0)
        (sim,) = _Stub.built
        assert 'pipeline_lockstep' not in sim.config and sim.config['episode_start_policy'] == 'calendar_month'
        assert sim.reset_args == (CFG.scenario_seed, {'init_day': 0, 'init_hour': 0})
        assert result['steps'] == steps and result['bill_c'] == math.fsum(100.0 + i for i in range(steps))
        begins = [entry for entry in sim.log if entry[0] == 'begin']
        moves = [entry for entry in sim.log if entry[0] == 'step']
        assert len(begins) == len(moves) == steps
        setpoint = 18.0
        for index, (begin, move) in enumerate(zip(begins, moves)):
            actions = move[1]
            if modes['agent_dc'] == 'noop':
                assert actions == dict(NOOP_ACTIONS) and begin[1] == {'agent_ls': 1, 'agent_dc': 1}
                continue
            dc = cooling_tracking_action(setpoint, CFG.rules.cooling_setpoint_c)
            assert actions['agent_dc'] == dc and actions['agent_ls'] == (0 if dc == 1 else 2)
            expected_bat = battery_greedy_action(running_peak_kw=begin[2], soc=begin[3], load_kw=move[2], pv_kw=move[3])
            assert actions['agent_bat'] == expected_bat, index
            setpoint += {0: -1.0, 1: 0.0, 2: 1.0}[dc]
        if modes['agent_dc'] == 'rule':
            assert [entry[1] for entry in sim.log if entry[0] == 'context'][:4] == [0, 0, 0, 1]
            assert {move[1]['agent_bat'] for move in moves} == {0, 1, 2}     # every battery branch was taken
            assert result['off_noop_steps']['agent_bat'] > 0
        else:
            assert not any(entry[0] == 'context' for entry in sim.log)

    # Every rule-arm month within 100 c passes, exactly 100 c included, on both sets, held-out first.
    with _final_rig() as rig:
        _setup(rig)
        rig.plain_gap_c[('all-rule', 'heldout', 'march')] = 100.0
        rig.plain_gap_c[('all-noop', 'viewed', 'december')] = -100.0
        FinalStage().run(rig.ctx)
        assert len(rig.plain_calls) == 16 and [call[1] for call in rig.plain_calls[:8]] == ['heldout'] * 8
        record = read_record(rig.final_dir(shared=True) / 'crosscheck-all-rule-heldout-march.json', allow_smoke=False)
        assert (record['gap_c'], record['tolerance_c'], record['passed']) == (100.0, 100.0, True)
        assert record['case'] == ['march', 59] and record['arm'] == 'all-rule' and record['set'] == 'heldout'
        assert record['score']['file'] == 'shared/final/all-rule-heldout-march.json'
        assert record['plain']['steps'] == record['expected_steps'] == fmv.month_steps(59)
        checks = crosscheck_rule_arms(rig.ctx)
        assert list(checks) == list(SETS) and all(list(checks[s]) == ['all-noop', 'all-rule'] for s in SETS)
        assert all(list(checks[s][arm]) == list(TEST) for s in SETS for arm in checks[s])
        assert len(rig.plain_calls) == 16                              # written crosschecks are never rerun
        assert rig.verdicts('heldout')['crosscheck']['all-rule']['march']['gap_c'] == 100.0

    # 101 c stops the stage, naming the arm, set and month, before any verdict. A rerun stops again without
    # rerunning the plain path or scoring anything.
    with _final_rig() as rig:
        _setup(rig)
        rig.plain_gap_c[('all-rule', 'viewed', 'june')] = 101.0
        error = _expect_stop(lambda: FinalStage().run(rig.ctx), 'all-rule', 'viewed', '101.0')
        assert (error.stage, error.month) == ('final', 'june')
        record = read_record(rig.final_dir(shared=True) / 'crosscheck-all-rule-viewed-june.json', allow_smoke=False)
        assert record['passed'] is False and record['gap_c'] == 101.0
        assert not list(rig.final_dir().glob('verdicts-*'))
        calls, plain = len(rig.scorer_calls), len(rig.plain_calls)
        _expect_stop(lambda: FinalStage().run(rig.ctx), 'all-rule', 'viewed')
        assert (len(rig.scorer_calls), len(rig.plain_calls)) == (calls, plain)


def test_final_bar_takes_noop_sum_from_the_same_set():
    with _final_rig() as rig:
        _setup(rig)
        rig.bases.update({('all-noop', 'heldout'): 100000.0, ('all-noop', 'viewed'): 50000.0,
                          ('prior-workload', 'heldout'): 90090.0, ('prior-workload', 'viewed'): 90090.0})
        FinalStage().run(rig.ctx)
        heldout, viewed = rig.verdicts('heldout')['priors'], rig.verdicts('viewed')['priors']
        assert sorted(heldout) == sorted(PRIORS) == sorted(viewed)      # records sort their keys, so the order is lost
        noop = {'heldout': 400060.0, 'viewed': 200060.0}
        for set_name, bars in (('heldout', heldout), ('viewed', viewed)):
            bar = bars['workload']
            assert bar['all_noop_c'] == noop[set_name], set_name
            assert bar['rule_pairing_arm'] == 'all-rule' and bar['rule_pairing_c'] == 360060.0
            assert abs(bar['ceiling_c'] - (360060.0 + 0.001 * noop[set_name])) < 1e-6
            assert bar['bill_c'] == 360420.0 and bar['fraction'] == CFG.criteria.prior_bar_noop_fraction
            assert (bar['headline']['seed'], bar['headline']['event']) == (1, 1)
            for other in ('cooling', 'battery'):
                assert bars[other]['all_noop_c'] == noop[set_name] and bars[other]['met'] is True
        # 360420 c is under the held-out ceiling of 360460.06 c and over the viewed one of 360260.06 c.
        assert heldout['workload']['met'] is True and heldout['workload']['reasons'] == []
        assert viewed['workload']['met'] is False and 'above the ceiling' in viewed['workload']['reasons'][0]


def test_smoke_writes_no_test_month_record():
    with _final_rig(smoke=True) as rig:
        FinalStage().run(_smoke_ctx(rig))
        records = [path for root in (rig.final_dir(), rig.final_dir(shared=True)) for path in _files(root)
                   if path.suffix == '.json']
        assert len(records) == 8 * 2 + 2 + 1                           # outs and requests, crosschecks, verdicts
        for path in records:
            record = json.loads(path.read_text(encoding='utf-8'))
            assert record['smoke'] is True, path
            pairs = list(_walk(record))
            assert all(value == ['winter', 0] for key, value in pairs if key == 'case'), path
            assert all(value == 0 for key, value in pairs if key == 'init_day'), path
            assert all(value == {'winter': 0} for key, value in pairs if key == 'months' and
                       isinstance(value, dict) and all(isinstance(v, int) for v in value.values())), path
            text = path.read_text(encoding='utf-8')
            assert not any(f'"{label}"' in text for label in TEST), path
        outs = [path for path in records if path.parent.name == 'final' and not path.name.startswith(
            ('crosscheck-', 'verdicts-'))]
        assert len(outs) == 8 and all(path.name.endswith('-rehearsal-winter.json') for path in outs)
        assert [path.name for path in _files(rig.final_dir()) if path.name.startswith('verdicts-')] == [
            'verdicts-rehearsal.json']
        verdicts = rig.verdicts('rehearsal')
        assert (verdicts['set'], verdicts['months'], verdicts['headline_set']) == ('rehearsal', {'winter': 0}, False)
        assert {set_name for _, set_name, _ in rig.plain_calls} == {'rehearsal'} and len(rig.plain_calls) == 2
        assert all(request['case'] == ['winter', 0] and request['env_args']['workload_file'] == CFG.traces.train
                   for request in rig.final_requests_made())
        assert FinalStage().done(rig.ctx)


def test_no_record_before_final_names_heldout_trace():
    with _final_rig(smoke=True) as rig:
        rig.write_run_json(config_text=True)          # run.json holds the frozen config, which names the trace
        last = expected_last_event(CFG, stage='prior-workload', smoke=True)
        assert last == 2 == expected_last_event(CFG, stage='pair-workload-battery', smoke=True) == \
            expected_last_event(CFG, stage='joint', smoke=True)
        for prior in PRIORS:
            rig.ws.set_plan(f'prior-{prior}', {
                seed: _seed_plan({1: _smoke_report(1, 89500.0 + seed), 2: _smoke_report(2, 89000.0 + seed)}, 2,
                                 last_event=last) for seed in CFG.seeds})
        team = {seed: _seed_plan({1: _smoke_report(1, 99500.0 + seed), 2: _smoke_report(2, 99000.0 + seed)}, 2,
                                 warmup={1: _smoke_report(1, 100000.0)}, last_event=last) for seed in CFG.seeds}
        for stage in ('pair-workload-battery', 'pair-workload-cooling', 'pair-cooling-battery', 'joint'):
            rig.ws.set_plan(stage, team)

        stage_list = [*build_training_stages(rig.ctx), FinalStage()]
        assert [stage.name for stage in stage_list][-2:] == ['joint', 'final']
        with _watch_opens() as opened:
            run_stages(rig.ctx, stage_list, from_stage=None, until_stage=None)
        assert all(stage.done(rig.ctx) for stage in stage_list)
        joint = read_record(rig.stage_dir('joint') / 'selection.json', allow_smoke=True)
        assert joint['outcome'] == 'headline' and joint['smoke'] is True
        assert [arm.name for arm in final_arms(rig.ctx)] == FULL_ARMS
        assert rig.verdicts('rehearsal')['joint']['criteria']['met'] in (True, False)

        files = _files(rig.ws.run_root)
        named = [path for path in files if HELD_OUT_STEM.encode() in path.read_bytes()]
        assert named == [rig.ws.run_root / 'run.json'], named
        assert len(files) > 150, len(files)
        kinds = {path.parent.name for path in files}
        assert {'baselines', 'replay', 'readout', 'frozen', 'final', 'configs', 'score'} <= kinds, kinds
        assert not any(HELD_OUT_STEM in name for name in opened)


# --- Added beyond the contract tests: what a crash leaves, a config the stage cannot judge, run.json ---------

def test_resume_after_a_crash_between_the_lock_and_the_first_record():
    with _final_rig() as rig:
        _setup(rig)
        ctx = rig.ctx
        outs = [out for _, out in final_requests(ctx, final_arms(ctx))]
        lock = rig.final_dir() / 'final.lock'

        # The scorer dies on its first month: the lock exists and not one record does.
        rig.crash_after = 0
        _expect_stop(lambda: FinalStage().run(ctx), 'scoring failed')
        assert lock.exists() and not any(out.exists() for out in outs)
        assert not list(rig.final_dir().glob('verdicts-*')) and rig.plain_calls == []
        assert FinalStage().done(ctx) is False

        # A death between creating the lock and writing its body leaves it empty. It counts all the same.
        os.chmod(lock, 0o644)
        lock.write_bytes(b'')
        os.chmod(lock, 0o444)
        calls = len(rig.scorer_calls)
        FinalStage().run(ctx)
        later = [request['label'] for call in rig.scorer_calls[calls:] for request in call]
        assert len(later) == 64 and rig.existing_handed == []          # nothing had been seen, so all of it is scored
        assert 'resum' in rig.stream.getvalue()
        assert lock.exists() and lock.stat().st_size == 0              # never rewritten and never removed
        assert FinalStage().done(ctx) is True

    # A stop after the scoring, at the crosscheck, leaves the lock too, and a rerun rescores nothing.
    with _final_rig() as rig:
        _setup(rig)
        rig.plain_gap_c[('all-noop', 'heldout', 'march')] = 150.0
        _expect_stop(lambda: FinalStage().run(rig.ctx), 'all-noop', 'heldout', 'march')
        lock = rig.final_dir() / 'final.lock'
        assert lock.exists() and json.loads(lock.read_text(encoding='utf-8'))['algo'] == 'happo'
        calls = len(rig.scorer_calls)
        _expect_stop(lambda: FinalStage().run(rig.ctx), 'all-noop', 'heldout', 'march')
        assert len(rig.scorer_calls) == calls and lock.exists()


MIX = 'mix-noop-rule-rule'          # the baselines stage's name for workload noop beside rule cooling and battery


def _noop_workload_cfg():
    """Workload partner noop. The workload prior pairs with all-rule, the cooling and battery priors with MIX."""
    return dataclasses.replace(CFG, partners=Partners(workload='noop', cooling='rule', battery='rule'))


def _sum_c(base, *, months=4):
    return math.fsum(base + 10.0 * i for i in range(months))


def test_noop_partner_rule_pairings_are_shared_arms_scored_once():
    cfg = _noop_workload_cfg()
    modes = {'agent_ls': 'noop', 'agent_dc': 'rule', 'agent_bat': 'rule'}
    fraction = CFG.criteria.prior_bar_noop_fraction
    # The mixed pairing's bill differs by set, and from all-rule's, so a bar that read the wrong pairing or the
    # wrong set shows in rule_pairing_c and in which priors meet it.
    noop = {'heldout': _sum_c(100000.0), 'viewed': _sum_c(99000.0)}
    mixed = {'heldout': _sum_c(90500.0), 'viewed': _sum_c(80000.0)}
    rule = _sum_c(90000.0)
    with _workspace() as ws:
        with _final_rig(workspace=ws, algo='happo', cfg=cfg) as first:
            _setup(first)
            arms = final_arms(first.ctx)
            assert [arm.name for arm in arms] == FULL_ARMS[:2] + [MIX] + FULL_ARMS[2:]   # one arm for two priors
            arm = arms[2]
            assert (arm.kind, arm.learners, dict(arm.actors), dict(arm.partners)) == ('shared', (), {}, modes)

            first.bases.update({(MIX, 'heldout'): 90500.0, (MIX, 'viewed'): 80000.0})
            first.plain_gap_c[(MIX, 'heldout', 'march')] = 100.0          # exactly the tolerance passes
            FinalStage().run(first.ctx)
            assert 'rule pairings: ' + MIX in first.stream.getvalue()

            # Its requests have the shape the baselines stage gives an arm: no learners, every agent at its mode.
            requests = [request for request in first.final_requests_made() if request['label'].split()[1] == MIX]
            assert len(requests) == 8 and len(first.final_requests_made()) == 9 * 8
            for request in requests:
                trace = HELD_OUT_NAME if request['label'].split()[2] == 'heldout' else CFG.traces.train
                assert request['actors'] == [] and request['env_args'] == pipeline_env_args(
                    cfg, learners=[], partners=modes, workload_file=trace, smoke=False)

            # It lives with all-noop and all-rule, once per run id, and is crosschecked with them.
            shared_dir = first.final_dir(shared=True)
            assert len(list(shared_dir.glob(f'{MIX}-*.json'))) == 8
            assert len(list((shared_dir / 'score').glob(f'{MIX}-*.request.json'))) == 8
            assert len(list(shared_dir.glob(f'crosscheck-{MIX}-*.json'))) == 8
            assert not list(first.final_dir().glob('mix-*')) and not list(first.final_dir().glob('crosscheck-*'))
            assert len(first.plain_calls) == 3 * 8 and [call[1] for call in first.plain_calls[:12]] == ['heldout'] * 12
            assert {call[0] for call in first.plain_calls} == {'all-noop', 'all-rule', MIX}
            check = read_record(shared_dir / f'crosscheck-{MIX}-heldout-march.json', allow_smoke=False)
            assert (check['arm'], check['gap_c'], check['passed']) == (MIX, 100.0, True)

            # Each prior is judged against its own pairing, on the set of the verdict.
            for set_name in SETS:
                verdict = first.verdicts(set_name)
                assert sorted(verdict['arms']) == sorted([*FULL_ARMS, MIX])
                assert verdict['arms'][MIX]['kind'] == 'shared'
                assert verdict['arms'][MIX]['months']['march']['file'] == f'shared/final/{MIX}-{set_name}-march.json'
                assert sorted(verdict['crosscheck']) == ['all-noop', 'all-rule', MIX]
                bars = verdict['priors']
                assert {prior: bars[prior]['rule_pairing_arm'] for prior in PRIORS} == {
                    'workload': 'all-rule', 'cooling': MIX, 'battery': MIX}
                pairing = {'workload': rule, 'cooling': mixed[set_name], 'battery': mixed[set_name]}
                for prior, pairing_c in pairing.items():
                    assert bars[prior]['rule_pairing_c'] == pairing_c, (set_name, prior)
                    assert bars[prior]['all_noop_c'] == noop[set_name], (set_name, prior)
                    assert abs(bars[prior]['ceiling_c'] - (pairing_c + fraction * noop[set_name])) < 1e-6
            heldout, viewed = (first.verdicts(name)['priors'] for name in SETS)
            assert all(bar['met'] for bar in heldout.values())
            # On the viewed set the cooling and battery bills (356,460 c and 356,860 c) are over their pairing's
            # ceiling of about 320,456 c, and the workload bill is under all-rule's of about 360,456 c.
            met = {prior: viewed[prior]['met'] for prior in PRIORS}
            assert met == {'workload': True, 'cooling': False, 'battery': False}
            assert 'above the ceiling' in viewed['cooling']['reasons'][0]
            assert first.verdicts('heldout')['crosscheck'][MIX]['march']['gap_c'] == 100.0
            shared = {path: (sha256_file(path), path.stat().st_mtime_ns) for path in _files(shared_dir)}

        # A second algorithm of the run id finds the mixed arm as it finds all-noop and all-rule: it scores its own
        # arms, crosschecks nothing and leaves every shared record as it was, and its verdict uses them.
        with _final_rig(workspace=ws, algo='mappo', cfg=cfg) as second:
            _setup(second)
            FinalStage().run(second.ctx)
            scored = {request['label'].split()[1] for request in second.final_requests_made()}
            assert scored == set(FULL_ARMS) - {'all-noop', 'all-rule'} and second.plain_calls == []
            for path, (digest, mtime) in shared.items():
                assert (sha256_file(path), path.stat().st_mtime_ns) == (digest, mtime), path
                assert second.manifest.sha256_of(path.relative_to(ws.run_root).as_posix()) == digest, path
            for set_name in SETS:
                bar = second.verdicts(set_name)['priors']['cooling']
                assert (bar['rule_pairing_arm'], bar['rule_pairing_c']) == (MIX, mixed[set_name])
            assert FinalStage().done(second.ctx)


def test_each_distinct_rule_pairing_gets_its_own_shared_arm():
    # Workload and cooling partners are noop: the three priors pair with three different mixed arms.
    cfg = dataclasses.replace(CFG, partners=Partners(workload='noop', cooling='noop', battery='rule'))
    names = {'workload': 'mix-rule-noop-rule', 'cooling': 'mix-noop-rule-rule', 'battery': 'mix-noop-noop-rule'}
    with _final_rig(cfg=cfg) as rig:
        _setup(rig)
        arms = final_arms(rig.ctx)
        assert [arm.name for arm in arms] == ['all-noop', 'all-rule', *names.values(), *FULL_ARMS[2:]]
        assert [dict(arm.partners) for arm in arms[2:5]] == [
            {'agent_ls': 'rule', 'agent_dc': 'noop', 'agent_bat': 'rule'},
            {'agent_ls': 'noop', 'agent_dc': 'rule', 'agent_bat': 'rule'},
            {'agent_ls': 'noop', 'agent_dc': 'noop', 'agent_bat': 'rule'}]
        FinalStage().run(rig.ctx)
        assert len(rig.plain_calls) == 5 * 8
        for set_name in SETS:
            bars = rig.verdicts(set_name)['priors']
            assert {prior: bars[prior]['rule_pairing_arm'] for prior in PRIORS} == names
            months = rig.verdicts(set_name)['arms']
            for prior in PRIORS:
                assert bars[prior]['rule_pairing_c'] == months[names[prior]]['adjusted_bill_c']
        # Nothing but the five shared arms is scored without actors.
        bare = {request['label'].split()[1] for request in rig.final_requests_made()
                if not request['env_args']['pipeline_lockstep']['learners']}
        assert bare == {'all-noop', 'all-rule', *names.values()}


def test_shipped_config_arm_list_is_unchanged_by_rule_pairings():
    assert {CFG.partners[prior] for prior in PRIORS} == {'rule'}            # the shipped partners are all rules
    shipped = [('all-noop', 'shared'), ('all-rule', 'shared'), ('prior-workload', 'prior'),
               ('prior-cooling', 'prior'), ('prior-battery', 'prior'), ('frozen-priors-trio', 'trio'),
               ('frozen-chain-trio', 'trio'), ('joint', 'joint')]
    for identical in (False, True):
        with _final_rig() as rig:
            _setup(rig, identical=identical)
            arms = final_arms(rig.ctx)
            expected = [pair for pair in shipped if not (identical and pair[0] == 'frozen-priors-trio')]
            assert [(arm.name, arm.kind) for arm in arms] == expected
            assert [arm.name for arm in arms if arm.kind == 'shared'] == ['all-noop', 'all-rule']
            assert len(final_requests(rig.ctx, arms)) == len(expected) * 4 * 2
            FinalStage().run(rig.ctx)
            assert 'rule pairings' not in rig.stream.getvalue()
            assert not any(request['label'].split()[1].startswith('mix-') for request in rig.final_requests_made())
            assert not any(path.name.startswith(('mix-', 'crosscheck-mix-')) for root in (
                rig.final_dir(), rig.final_dir(shared=True)) for path in _files(root))
            assert len(rig.plain_calls) == 2 * 8
            for set_name in SETS:
                bars = rig.verdicts(set_name)['priors']
                assert {bars[prior]['rule_pairing_arm'] for prior in PRIORS} == {'all-rule'}
                assert sorted(rig.verdicts(set_name)['crosscheck']) == ['all-noop', 'all-rule']


def test_crosscheck_gap_on_a_mixed_arm_stops_the_final_stage():
    cfg = _noop_workload_cfg()
    with _final_rig(cfg=cfg) as rig:
        _setup(rig)
        rig.plain_gap_c[(MIX, 'viewed', 'june')] = 101.0
        error = _expect_stop(lambda: FinalStage().run(rig.ctx), MIX, 'viewed', 'june', '101.0')
        assert (error.stage, error.month) == ('final', 'june')
        record = read_record(rig.final_dir(shared=True) / f'crosscheck-{MIX}-viewed-june.json', allow_smoke=False)
        assert (record['arm'], record['set'], record['passed'], record['gap_c']) == (MIX, 'viewed', False, 101.0)
        # The mixed arm was crosschecked for every month before the stop, held-out first, and no verdict exists.
        assert len(list(rig.final_dir(shared=True).glob(f'crosscheck-{MIX}-*.json'))) == 8
        assert len(rig.plain_calls) == 3 * 8 and [call[1] for call in rig.plain_calls[:12]] == ['heldout'] * 12
        assert not list(rig.final_dir().glob('verdicts-*'))
        calls, plain = len(rig.scorer_calls), len(rig.plain_calls)
        _expect_stop(lambda: FinalStage().run(rig.ctx), MIX, 'viewed', 'june')
        assert (len(rig.scorer_calls), len(rig.plain_calls)) == (calls, plain)
        _expect_stop(lambda: final_verdicts(rig.ctx, 'viewed'), MIX, 'viewed', 'has not passed')

    # A gap of exactly the tolerance, below the scored bill and on the held-out set, passes.
    with _final_rig(cfg=cfg) as rig:
        _setup(rig)
        rig.plain_gap_c[(MIX, 'heldout', 'december')] = -100.0
        FinalStage().run(rig.ctx)
        record = read_record(rig.final_dir(shared=True) / f'crosscheck-{MIX}-heldout-december.json', allow_smoke=False)
        assert (record['gap_c'], record['passed']) == (100.0, True)


def test_runjson_must_name_the_configured_heldout_file():
    with _final_rig() as rig:
        _setup(rig)
        path = rig.ws.run_root / 'run.json'
        entry = {'file': 'another_trace.csv', 'sha256': _sha(rig.heldout_bytes)}
        os.chmod(path, 0o644)
        path.write_text(json.dumps({'trace_sha256': {'train': {'file': CFG.traces.train, 'sha256': _sha(b'train')},
                                                     'heldout': entry}}), encoding='utf-8')
        built = []

        def counting(*args, **kwargs):
            built.append(kwargs.get('label'))
            return stages._request.__wrapped__(*args, **kwargs)

        counting.__wrapped__ = stages._request
        with _patched(stages, '_request', counting):             # no request is built before the SHA-256 holds
            _expect_stop(lambda: FinalStage().run(rig.ctx), 'another_trace.csv', HELD_OUT_NAME, 'SHA-256')
            _expect_stop(lambda: final_requests(rig.ctx, final_arms(rig.ctx)), 'another_trace.csv')
        assert built == [] and rig.scorer_calls == [] and not (rig.final_dir() / 'final.lock').exists()

        path.write_text('{not json', encoding='utf-8')
        _expect_stop(lambda: FinalStage().run(rig.ctx), 'run.json')
        os.remove(path)
        _expect_stop(lambda: FinalStage().run(rig.ctx), 'run.json')
        assert rig.scorer_calls == [] and rig.plain_calls == []


def test_final_verdicts_are_written_once_and_need_passed_crosschecks():
    with _final_rig() as rig:
        _setup(rig)
        rig.plain_gap_c[('all-rule', 'viewed', 'june')] = 101.0
        _expect_stop(lambda: FinalStage().run(rig.ctx), 'all-rule', 'viewed', 'june')
        # Every verdict reads the crosschecks of its own set: the held-out set passed, the viewed one did not.
        error = _expect_stop(lambda: final_verdicts(rig.ctx, 'viewed'), 'has not passed', 'no verdict')
        assert error.stage == 'final' and error.month in TEST
        assert not (rig.final_dir() / 'verdicts-viewed.json').exists()
        assert_raises(ValueError, lambda: final_verdicts(rig.ctx, 'rehearsal'))

        verdict = final_verdicts(rig.ctx, 'heldout')
        path = rig.final_dir() / 'verdicts-heldout.json'
        before = (sha256_file(path), path.stat().st_mtime_ns)
        assert verdict == rig.verdicts('heldout') and verdict['headline_set'] is True
        assert rig.ctx.manifest.sha256_of(path.relative_to(rig.ws.run_root).as_posix()) == before[0]
        assert final_verdicts(rig.ctx, 'heldout') == verdict
        assert (sha256_file(path), path.stat().st_mtime_ns) == before          # written once, never rewritten
        assert not os.access(path, os.W_OK)


# --- Edges the first tests left open (Task 18 mutation checks) ------------------------------

def test_a_short_plain_month_fails_the_crosscheck_and_done_needs_the_lock():
    # The bill matches to the cent, but the plain path ran one interval short of the month: that is not a pass.
    with _final_rig() as rig:
        _setup(rig)
        rig.plain_steps_short[('all-rule', 'viewed', 'june')] = 1
        error = _expect_stop(lambda: FinalStage().run(rig.ctx), 'all-rule', 'viewed', 'intervals')
        assert (error.stage, error.month) == ('final', 'june')
        record = read_record(rig.final_dir(shared=True) / 'crosscheck-all-rule-viewed-june.json', allow_smoke=False)
        assert record['passed'] is False and record['gap_c'] == 0.0
        assert record['plain']['steps'] == record['expected_steps'] - 1
        assert not list(rig.final_dir().glob('verdicts-*'))

    # Every record is filed and registered, but only the lock says the stage began: without it, not done.
    with _final_rig() as rig:
        _setup(rig)
        FinalStage().run(rig.ctx)
        lock = rig.final_dir() / 'final.lock'
        assert lock.exists() and FinalStage().done(rig.ctx) is True
        lock.unlink()
        assert FinalStage().done(rig.ctx) is False


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
