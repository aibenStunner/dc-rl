"""Stages of the training pipeline: baselines, prior stages and the joint stage.

``pipeline/stages.py`` is the orchestration core. Each stage judges from verified records whether it
is already done, and knows how to run itself from its gate to its selection record. These tests
pin the behaviour that costs a run if it is wrong:

- a stage whose record verifies is skipped, and one whose inputs changed stops, naming the input;
- an unready prior stops the pipeline before the pair stages, and ``--continue-on-unready-prior``
  writes its override into every later record;
- a joint stage starts from the actors the pair chain ends on, in simulator order, and scores the
  frozen-priors trio only when it differs from the frozen chain trio;
- the baselines include every pair stage's reference pairing, deduplicated by action map, chart at
  the validation steps and run once per run id;
- ``--priors-from`` refuses another actor family;
- a record written but never registered is moved aside, never deleted, and the stage reruns.

Nothing here trains, simulates or needs wandb, and every test is offline:

- Seeds are the real ``pipeline.seed_wrapper`` around a tiny ``canned_train.py`` written into the
  test's temporary folder. It runs ``tests/fixtures/pipeline/fake_train.py`` in process, which builds
  HARL's run directory, then adds the validation reports and actor files the test's plan names.
- ``PipelineContext.scorer`` is a canned scorer that writes score records, so no month is run.
- THE GATE SEAM: ``pipeline.stages`` calls ``run_prior_gate`` and ``run_transfer_gate`` by their
  module-level names, so the tests replace those two names on ``pipeline.stages`` with stubs that
  write a gate record of the real shape. No test runs a real gate. The same seam, on the module,
  also holds ``source_digests``, ``POLL_S`` and ``log_baseline_run``.
- The tracker is ``PipelineTracker`` in ``disabled`` mode with a temporary ``tb_dir``.

Run folders sit under ``results/pipeline-smoke/``, which is gitignored, because an actor reference
names its file relative to the dc-rl root. Every test removes its own folder with ``shutil``. Every
child a test starts has exited by the time ``wait_for_seeds`` returns, and the one test that names a
live pid only has the launcher probe it with signal 0.
"""
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import shutil
import socket
import sys
import textwrap
import uuid
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from harl.envs.sustaindc import fixed_month_validation as fmv
from harl.utils.validation_scalars import SOURCE_GATE_KEYS
from pipeline import stages
from pipeline.config import ROOT, THESIS_YAML, expected_last_event, load_pipeline_config
from pipeline.config import EntropySchedule, FrozenMap, stage_names
from pipeline.config import source_digests as real_source_digests
from pipeline.console import Console
from pipeline.lineage import ActorRef
from pipeline.records import Manifest, read_record, sha256_file, write_record
from pipeline.stages import (
    BaselinesStage,
    InputMismatch,
    JointStage,
    PipelineContext,
    PipelineStop,
    PriorFamilyMismatch,
    PriorStage,
    run_stages,
)
from pipeline.tracking import PipelineTracker

_REAL_LOG_BASELINE_RUN = stages.log_baseline_run       # captured before any rig replaces it

CFG = load_pipeline_config(ROOT / THESIS_YAML)
FAKE_TRAIN = _REPO_ROOT / 'tests' / 'fixtures' / 'pipeline' / 'fake_train.py'
HELD_OUT = Path(CFG.traces.heldout).stem
VALIDATION = {'winter': 0, 'spring': 90, 'summer': 181, 'autumn': 273}
SELECTION = {'february': 31, 'may': 120, 'august': 212, 'november': 304}
LABELS = tuple(VALIDATION)
NATIVE = {'agent_ls': 43, 'agent_dc': 29, 'agent_bat': 32}
AGENTS = tuple(NATIVE)
PRIOR_OF = {'agent_ls': 'workload', 'agent_dc': 'cooling', 'agent_bat': 'battery'}
SMOKE_BASE = ROOT / 'results' / 'pipeline-smoke'

_CANNED_TRAIN = textwrap.dedent('''
    import argparse, json, os, runpy, sys, time
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--fake', required=True)
    parser.add_argument('--load_config', required=True)
    args, _ = parser.parse_known_args()
    config = json.load(open(args.load_config))
    seed = int(config['algo_args']['seed']['seed'])
    log_dir = Path(config['algo_args']['logger']['log_dir'])
    stage = log_dir.parent.parent.name
    plan = json.load(open(args.plan))['stages'][stage]['seeds'][str(seed)]
    time.sleep(plan.get('sleep_s', 0))
    os.environ['FAKE_EVENT'] = str(plan['last_event'])
    os.environ['FAKE_MANIFEST'] = '1'
    os.environ['FAKE_EXIT'] = str(plan.get('exit_code', 0))
    sys.argv = [args.fake, '--load_config', args.load_config]
    code = 0
    try:
        runpy.run_path(args.fake, run_name='__main__')
    except SystemExit as stop:
        code = stop.code or 0
    runs = sorted(log_dir.glob('*/*/*/*/seed-*'))
    assert len(runs) == 1, runs
    models = runs[0] / 'models'
    learners = len(config['env_args']['pipeline_lockstep']['learners'])

    def actor(event, index):
        return f'actor|{seed}|{event}|{index}'.encode()

    for event, report in plan.get('events', {}).items():
        folder = models / 'candidates' / f'event-{event}'
        folder.mkdir(parents=True)
        (folder / 'validation.json').write_text(json.dumps(report))
        if report['eligible']:
            for index in range(learners):
                (folder / f'actor_agent{index}.pt').write_bytes(actor(event, index))
    if plan.get('export') is not None:
        for index in range(learners):
            (models / f'actor_agent{index}.pt').write_bytes(actor(plan['export'], index))
    for event, report in plan.get('warmup', {}).items():
        folder = models / 'warmup' / f'event-{event}'
        folder.mkdir(parents=True)
        (folder / 'validation.json').write_text(json.dumps(report))
    sys.exit(code)
''')


# --- Helpers ---------------------------------------------------------------------

def assert_raises(exc_type, fn, *args, **kwargs):
    """Fail unless ``fn(*args, **kwargs)`` raises ``exc_type``; return the error."""
    try:
        fn(*args, **kwargs)
    except exc_type as error:
        return error
    raise AssertionError(f'expected {exc_type.__name__} from {getattr(fn, "__name__", fn)}')


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _actor_bytes(seed, event, index):
    return f'actor|{seed}|{event}|{index}'.encode()


def _summary(bill_c, *, peak_kw=5000.0, demand_c=1000.0, clamp_steps=0.0, restore_c=0.0):
    """One validator month's summary as fmv builds it: every gate zero but the CRAC clamp.

    ``restore_c`` is the battery refill cost, which the adjusted bill adds to the raw bill.
    """
    summary = {
        'episode/tariff/cost/total_c': bill_c,
        'episode/tariff/cost/demand_increment_c': demand_c,
        'episode/terminal/soc_restore_grid_kwh': 0.0,
        'episode/terminal/soc_restore_cost_c': restore_c,
        'grid_peak_kw': peak_kw,
        **{key: 0.0 for key in SOURCE_GATE_KEYS},
        'episode/thermal/crac_clamp_steps': clamp_steps,
        fmv.TERMINAL_BACKLOG_KEY: 0.0,
    }
    summary['episode/service/queue_overflow_forced_steps'] = summary['episode/workload/queue_overflow_forced_tasks']
    summary['episode/service/overdue_steps'] = summary['episode/sla/overdue_task_steps']
    summary['episode/thermal/clamp_steps'] = summary['episode/thermal/crac_clamp_steps']
    summary['episode/thermal/capacity_exceeded_steps'] = summary['episode/thermal/cooling_capacity_exceeded_steps']
    return summary


def gate_frozen_label(request):
    """Whether a score request is the frozen pair or the frozen chain trio on a validation month, the figures a
    pair stage or the joint stage checks against its transfer gate."""
    return request['label'].split()[0] in ('frozen-pair', 'frozen-chain-trio') and request['case'][0] in VALIDATION


def _month_bills(base_c):
    """Four validation-month bills, each ten cents above the one before."""
    return [base_c + 10.0 * index for index in range(4)]


def _report(event, base_c, *, eligible=True, clamp_in=None, demand_c=1000.0, bump=None):
    """A validation report in the runner's JSON, with the aggregate fmv would compute."""
    cases = []
    for index, (name, day) in enumerate(VALIDATION.items()):
        bill_c = base_c + 10.0 * index + (bump or {}).get(name, 0.0)
        clamp = 3.0 if clamp_in == name else 0.0
        cases.append({'name': name, 'init_day': day, 'steps': fmv.month_steps(day),
                      'summary': _summary(bill_c, demand_c=demand_c, clamp_steps=clamp)})
    return {'event': event, 'cases': cases, 'aggregate': fmv._aggregate_cases(cases),
            'eligible': eligible and clamp_in is None}


def _seed_plan(events, export, *, warmup=None, last_event=10, exit_code=0):
    """One seed's canned run: ``events`` maps an event number to its report, ``export`` is the exported event."""
    return {'events': {str(event): report for event, report in events.items()}, 'export': export,
            'warmup': {str(event): report for event, report in (warmup or {}).items()},
            'last_event': last_event, 'exit_code': exit_code}


def _arm_base_c(arm):
    """The canned scorer's bill for a baseline arm, so the prior bar is known: noop 100000, rule 90000."""
    return {'all-noop': 100000.0, 'all-rule': 90000.0}.get(arm, 95000.0)


def _prior_plan(*, unready=False, no_winner=False):
    """Three seeds of a prior. Ready: seed 2 event 4 wins at 89000 a month. Unready: every winner is over the bar."""
    if no_winner:
        return {seed: _seed_plan({1: _report(1, 89000.0, clamp_in='winter')}, None) for seed in (1, 2, 3)}
    # Each seed's last event is its best, so the runner's export and within_run's winner agree.
    bills = ({2: 95500.0, 5: 95000.0}, {3: 95500.0, 4: 95000.0}) if unready else \
        ({2: 91000.0, 5: 90500.0}, {3: 89500.0, 4: 89000.0})
    return {
        1: _seed_plan({event: _report(event, bill) for event, bill in bills[0].items()}, 5),
        2: _seed_plan({event: _report(event, bill) for event, bill in bills[1].items()}, 4),
        3: _seed_plan({1: _report(1, 89000.0, clamp_in='winter')}, None),
    }


def _joint_plan(*, base_c=99000.0, fail_all=False, warmup_bump=None, warmup_events=(1, 2)):
    """Joint seeds against a frozen chain trio that bills 100000 a month and 1000 c of demand.

    Seed 1 beats it. Seed 2 bills less but raises demand to 1500 c, so criterion b fails. Seed 3 bills more.
    """
    frozen = 100000.0
    low = frozen + 500.0 if fail_all else base_c
    warm = {event: _report(event, frozen, bump=warmup_bump if event == 2 else None) for event in warmup_events}
    return {
        1: _seed_plan({1: _report(1, low), 2: _report(2, low + 200.0)}, 1, warmup=warm),
        2: _seed_plan({1: _report(1, low + 300.0, demand_c=1500.0)}, 1, warmup=warm),
        3: _seed_plan({1: _report(1, frozen + 500.0)}, 1, warmup=warm),
    }


@contextlib.contextmanager
def _patched(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


class _Halt(Exception):
    """Raised by the transfer-gate stub, to stop a joint run once its seed configs exist."""


class _Workspace:
    """A temporary run folder under ``results/pipeline-smoke/``, removed on exit."""

    def __init__(self):
        self.created_base = not SMOKE_BASE.exists()
        SMOKE_BASE.mkdir(parents=True, exist_ok=True)
        self.base = SMOKE_BASE / f'test-stages-{uuid.uuid4().hex[:8]}'
        self.run_root = self.base / 'run'
        self.run_root.mkdir(parents=True)
        self.trainer_script = self.base / 'canned_train.py'
        self.trainer_script.write_text(_CANNED_TRAIN, encoding='utf-8')
        self.plan_path = self.base / 'plan.json'
        self.plan = {'stages': {}}
        self.actor_count = 0

    def set_plan(self, stage, seeds):
        self.plan['stages'][stage] = {'seeds': {str(seed): plan for seed, plan in seeds.items()}}
        self.plan_path.write_text(json.dumps(self.plan), encoding='utf-8')

    def ref(self, agent, stage, *, seed, event):
        """A new actor file under the dc-rl root and the ``ActorRef`` that names it."""
        self.actor_count += 1
        path = self.base / 'actors' / f'{stage}-{agent}-{self.actor_count}.pt'
        path.parent.mkdir(exist_ok=True)
        data = f'{stage}|{agent}|{seed}|{event}|{self.actor_count}'.encode()
        path.write_bytes(data)
        return ActorRef(agent=agent, path=path.relative_to(ROOT).as_posix(), sha256=_sha(data),
                        obs_dim=NATIVE[agent], origin_stage=stage, seed=seed, event=event)

    def close(self):
        shutil.rmtree(self.base, ignore_errors=False)
        if self.created_base:
            with contextlib.suppress(OSError):
                SMOKE_BASE.rmdir()            # non-recursive: only an empty folder goes


@contextlib.contextmanager
def _workspace():
    workspace = _Workspace()
    try:
        yield workspace
    finally:
        workspace.close()


class _Rig:
    """One algorithm's context over a workspace, with every seam of ``pipeline.stages`` replaced."""

    def __init__(self, workspace, algo='happo', *, smoke=False, continue_on_unready_prior=False, priors_from=None):
        self.ws, self.algo, self.smoke = workspace, algo, smoke
        self.algo_dir = workspace.run_root / algo
        self.algo_dir.mkdir(parents=True, exist_ok=True)
        self.stream = io.StringIO()
        self.console = Console(self.algo_dir / 'pipeline.log', stream=self.stream, is_tty=False)
        self.tracker = PipelineTracker('disabled', 'test-project', None, workspace.run_root.name,
                                       workspace.base / 'tb', self.console)
        self.manifest = Manifest.load_or_create(self.algo_dir / 'manifest.json')
        self.digests = {'pipeline/stages.py': 'a' * 64, 'harl/example.py': 'b' * 64}
        self.scorer_calls, self.gate_calls, self.chart_calls = [], [], []
        self.replay_changes = {}
        self.frozen_base_c = 100000.0
        self.restore_extra_c = 0.0           # the battery refill cost that sits in adjusted_bill_c but not in bill_c
        self.halt_transfer_gate = False
        self.fail_gate = False
        self.wrong_pins = False
        self.ctx = PipelineContext(
            run_root=workspace.run_root, algo_dir=self.algo_dir, cfg=CFG, algo=algo, console=self.console,
            tracker=self.tracker, manifest=self.manifest, smoke=smoke, workers=2,
            continue_on_unready_prior=continue_on_unready_prior, priors_from=priors_from,
            trainer=(sys.executable, str(workspace.trainer_script), '--plan', str(workspace.plan_path),
                     '--fake', str(FAKE_TRAIN)),
            scorer=self.scorer)
        self._stack = contextlib.ExitStack()

    def __enter__(self):
        for name, value in (('run_prior_gate', self.prior_gate), ('run_transfer_gate', self.transfer_gate),
                            ('source_digests', lambda root, cfg: dict(self.digests)), ('POLL_S', 0.2),
                            ('log_baseline_run', self.log_baseline_run)):
            self._stack.enter_context(_patched(stages, name, value))
        return self

    def __exit__(self, *exc):
        self._stack.close()
        return False

    # -- seams

    def log_baseline_run(self, tracker, **kwargs):
        self.chart_calls.append(kwargs)

    def prior_gate(self, cfg, *, prior, seed_configs, workers, out, smoke, root=ROOT):
        self.gate_calls.append({'stage': f'prior-{prior}', 'seed_configs': dict(seed_configs)})
        passed = not self.fail_gate
        return self._write_gate(out, smoke, {
            'kind': 'prior-gate', 'stage': f'prior-{prior}', 'passed': passed,
            'checks': [{'name': 'reference_zero', 'passed': passed, 'values': {},
                        'detail': 'reward is exactly 0.0' if passed else 'reward is 0.5 in january'}],
            'seed_config_sha256': self._pins(seed_configs)})

    def _pins(self, seed_configs):
        return {str(seed): '0' * 64 if self.wrong_pins else sha256_file(path) for seed, path in seed_configs.items()}

    def transfer_gate(self, cfg, *, stage, incoming, seed_configs, workers, out, smoke, root=ROOT):
        self.gate_calls.append({'stage': stage, 'incoming': dict(incoming), 'seed_configs': dict(seed_configs)})
        if self.halt_transfer_gate:
            raise _Halt(stage)
        frozen = {label: {'init_day': day, 'steps': fmv.month_steps(day), 'bill_c': self.frozen_base_c + 10.0 * i,
                          'adjusted_bill_c': self.frozen_base_c + 10.0 * i + self.restore_extra_c, 'demand_c': 1000.0,
                          'grid_peak_kw': 5000.0, 'strict_eligible': True}
                  for i, (label, day) in enumerate(VALIDATION.items())}
        return self._write_gate(out, smoke, {
            'kind': 'transfer-gate', 'stage': stage, 'passed': True,
            'checks': [{'name': 'reconciliation', 'passed': True, 'values': {}, 'detail': 'equals the plain path'}],
            'seed_config_sha256': {str(seed): sha256_file(path) for seed, path in seed_configs.items()},
            'incoming': {agent: ref.to_json() for agent, ref in incoming.items()}, 'frozen_incoming': frozen})

    @staticmethod
    def _write_gate(out, smoke, payload):
        Path(out).parent.mkdir(parents=True, exist_ok=True)      # the real gate makes its own directory
        digest = write_record(out, payload, smoke=smoke)
        return read_record(out, expected_sha256=digest, allow_smoke=smoke)

    def scorer(self, requests, outs, *, workers):
        """Write one score record per request, never scoring a month. An existing out is kept."""
        self.scorer_calls.append([dict(request) for request in requests])
        for request, out in zip(requests, outs):
            out = Path(out)
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            write_record(out, {'request_sha256': '0' * 64, 'label': request['label'], 'case': request['case'],
                               'summary': self._summary_for(request), 'strict_eligible': True},
                         smoke=request['smoke'])

    def _summary_for(self, request):
        label, name = request['label'], request['case'][0]
        if label.startswith('replay '):
            _, stage, seed, event, _ = label.split()
            seed, event = int(seed[1:]), int(event[1:])
            original = self.ws.plan['stages'][stage]['seeds'][str(seed)]['events'][str(event)]
            summary = dict(next(case['summary'] for case in original['cases'] if case['name'] == name))
            summary.update(self.replay_changes.get((seed, event, name), {}))
            return summary
        if gate_frozen_label(request):
            # The frozen pair and the frozen chain trio on a validation month: the transfer-gate stub's own figures,
            # because the stage stops when the scorer and the gate disagree by a cent.
            index = list(VALIDATION).index(name)
            return _summary(self.frozen_base_c + 10.0 * index, restore_c=self.restore_extra_c)
        arm = label.split()[1] if label.startswith('baseline ') else None
        base = _arm_base_c(arm) if arm else 97000.0
        index = list(VALIDATION).index(name) if name in VALIDATION else 5
        return _summary(base + 10.0 * index)

    # -- running

    def labels(self, prefix):
        return [request['label'] for call in self.scorer_calls for request in call
                if request['label'].startswith(prefix)]

    def run(self, *stage_list, until=None):
        run_stages(self.ctx, list(stage_list), from_stage=None, until_stage=until)

    def baselines(self):
        self.run(BaselinesStage())

    def stage_dir(self, stage):
        return self.algo_dir / 'stages' / stage

    def selection(self, stage):
        return read_record(self.stage_dir(stage) / 'selection.json', allow_smoke=self.smoke)

    def register(self, stage, payload):
        """File a canned selection record for ``stage`` and register it, as the stage would."""
        path = self.stage_dir(stage) / 'selection.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = write_record(path, payload, smoke=self.smoke)
        self.manifest.register(path.relative_to(self.ws.run_root).as_posix(), digest)
        self.manifest.save()

    def chain(self, *, identical):
        """Canned prior and pair records. ``identical``: every pair carried its inputs. Returns the end of the chain."""
        priors = {agent: self.ws.ref(agent, f'prior-{PRIOR_OF[agent]}', seed=1, event=1) for agent in AGENTS}
        for agent, ref in priors.items():
            self.register(f'prior-{PRIOR_OF[agent]}', {'stage': f'prior-{PRIOR_OF[agent]}',
                                                       'headline_actor': ref.to_json(), 'overrides': []})
        end = dict(priors)
        for stage, pair in (('pair-workload-battery', ('agent_ls', 'agent_bat')),
                            ('pair-workload-cooling', ('agent_ls', 'agent_dc')),
                            ('pair-cooling-battery', ('agent_dc', 'agent_bat'))):
            incoming = {agent: end[agent] for agent in pair}
            if identical:
                carried, carry = dict(incoming), 'incoming'
            else:
                carried = {agent: self.ws.ref(agent, stage, seed=2, event=6) for agent in pair}
                carry = 'headline'
            self.register(stage, {'stage': stage, 'carry': carry, 'incoming': {a: r.to_json() for a, r in incoming.items()},
                                  'carried': {a: r.to_json() for a, r in carried.items()}, 'overrides': []})
            end.update(carried)
        return priors, end


def _expect_stop(fn, *needles, kind=PipelineStop):
    """Run ``fn``, expect ``kind`` whose message holds every needle; return the error."""
    error = assert_raises(kind, fn)
    for needle in needles:
        assert needle in str(error), f'{needle!r} is not named in: {error}'
    return error


def _assert_no_heldout(root):
    """No record, config or log under ``root`` names the held-out trace (D5)."""
    scanned = 0
    for path in Path(root).rglob('*'):
        if path.is_file() and path.suffix != '.pt':
            assert HELD_OUT not in path.read_text(encoding='utf-8', errors='replace'), f'{path} names the held-out trace'
            scanned += 1
    assert scanned > 20, f'only {scanned} files scanned'


def _seed_config(rig, stage, seed):
    return json.loads((rig.algo_dir / 'configs' / f'{stage}-seed-{seed}.json').read_text(encoding='utf-8'))


def _ready_prior(rig, prior='workload', plan=None):
    stage = f'prior-{prior}'
    rig.ws.set_plan(stage, plan or _prior_plan())
    rig.run(PriorStage(prior))
    return stage


# --- Tests -----------------------------------------------------------------------

def test_stage_skipped_when_record_verifies():
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        stage = _ready_prior(rig)
        record = rig.selection(stage)

        # Seed 2 event 4 is the lowest bill among the winners that meet the bar; seed 3 had no eligible event.
        assert record['stage'] == stage and record['overrides'] == [] and record['smoke'] is False
        assert (record['headline']['seed'], record['headline']['event']) == (2, 4)
        assert record['outcome'] == 'headline' and record['bar_met'] is True
        ref = ActorRef.from_json(record['headline_actor'])
        assert (ref.agent, ref.origin_stage, ref.seed, ref.event, ref.obs_dim) == ('agent_ls', stage, 2, 4, 43)
        assert ref.sha256 == _sha(_actor_bytes(2, 4, 0))
        assert (ROOT / ref.path).read_bytes() == _actor_bytes(2, 4, 0)
        assert [record['seeds'][str(seed)]['winner'] is not None for seed in (1, 2, 3)] == [True, True, False]
        assert record['seeds']['1']['winner']['event'] == 5
        assert record['replay']['exact'] is True and record['replay']['checked'] == 2
        assert record['inputs']['source_digests'] == rig.digests and record['inputs']['algo'] == 'happo'
        assert record['bar']['all_noop_c'] == 400060.0 and record['bar']['rule_pairing_c'] == 360060.0
        assert abs(record['bar']['ceiling_c'] - 360460.06) < 1e-6
        assert len(rig.gate_calls) == 1 and sorted(rig.gate_calls[0]['seed_configs']) == [1, 2, 3]
        for seed in (1, 2, 3):                                # each seed config trains one learner from scratch
            config = _seed_config(rig, stage, seed)
            assert config['algo_args']['seed']['seed'] == seed and config['env_args']['workload_file'].endswith('_1.csv')
            assert 'init_actors' not in config['algo_args']['train']
            assert set(config['algo_args']['logger']['pipeline_reference_lines']) == {
                'all-noop', 'all-rule', 'reference-pairing'}
        rel = (rig.stage_dir(stage) / 'selection.json').relative_to(ws.run_root).as_posix()
        assert rig.manifest.sha256_of(rel) == sha256_file(rig.stage_dir(stage) / 'selection.json')

        # A second pass finds the verified record and neither launches a seed nor scores a month.
        calls_before = len(rig.scorer_calls)
        stage_obj = PriorStage('workload')
        assert stage_obj.done(rig.ctx) is True
        quiet = dataclasses.replace(rig.ctx, trainer=(sys.executable, '-c', 'raise SystemExit(9)'))
        run_stages(quiet, [stage_obj], from_stage=None, until_stage=None)
        assert len(rig.scorer_calls) == calls_before and len(rig.gate_calls) == 1
        assert 'done' in rig.stream.getvalue()
        assert not list(rig.stage_dir(stage).glob('*.aborted-*'))
        _assert_no_heldout(ws.run_root)


def test_stage_stops_on_input_mismatch():
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        _ready_prior(rig)
        stage = PriorStage('workload')
        assert stage.done(rig.ctx) is True

        rig.digests['harl/example.py'] = 'c' * 64             # one source file changed
        error = _expect_stop(lambda: stage.done(rig.ctx), 'prior-workload', 'harl/example.py', 'source_digests',
                             kind=InputMismatch)
        assert isinstance(error, PipelineStop) and error.input == 'source_digests'
        _expect_stop(lambda: run_stages(rig.ctx, [stage], from_stage=None, until_stage=None), 'harl/example.py',
                     kind=InputMismatch)
        rig.digests['harl/example.py'] = 'b' * 64
        rig.digests['harl/added.py'] = 'd' * 64               # a file the record never saw
        _expect_stop(lambda: stage.done(rig.ctx), 'harl/added.py', kind=InputMismatch)
        del rig.digests['harl/added.py']
        assert stage.done(rig.ctx) is True

        other = dataclasses.replace(CFG, workers=CFG.workers + 1)
        changed = dataclasses.replace(rig.ctx, cfg=other)     # the frozen config differs
        error = _expect_stop(lambda: stage.done(changed), 'config_sha256', kind=InputMismatch)
        assert error.input == 'config_sha256'

        # The shared baselines record is held to the same inputs.
        _expect_stop(lambda: BaselinesStage().done(changed), 'config_sha256', kind=InputMismatch)


def test_custom_env_yaml_edit_stops_the_next_invocation():
    """I1: a config with an environment yaml of its own. The real source digests follow that yaml and the files it
    names, so after the baselines record an edit to the yaml, or to a data file it names, stops the next invocation
    with ``InputMismatch`` naming the file. The yaml and its dc_config json sit in the workspace."""
    with _workspace() as ws, _Rig(ws) as rig:
        folder = ws.base / 'env'
        folder.mkdir()
        dc_config = folder / 'dc_config.json'
        dc_config.write_bytes((ROOT / 'utils' / 'dc_config.json').read_bytes())
        env_text = (ROOT / CFG.env_config).read_text(encoding='utf-8')
        shipped = 'dc_config_file: "dc_config.json"'
        assert env_text.count(shipped) == 1
        env_yaml = folder / 'custom_env.yaml'
        env_yaml.write_text(env_text.replace(shipped, f'dc_config_file: "../{dc_config.relative_to(ROOT).as_posix()}"'),
                            encoding='utf-8')
        env_rel, dc_rel = env_yaml.relative_to(ROOT).as_posix(), dc_config.relative_to(ROOT).as_posix()
        rig.ctx.cfg = dataclasses.replace(CFG, env_config=env_rel)
        with _patched(stages, 'source_digests', real_source_digests):
            rig.baselines()
            record = read_record(ws.run_root / 'shared' / 'baselines' / 'record.json', allow_smoke=False)
            digests = record['inputs']['source_digests']
            assert env_rel in digests and dc_rel in digests, sorted(digests)[:5]
            assert CFG.env_config not in digests, 'only the environment yaml the config names is hashed'
            assert BaselinesStage().done(rig.ctx) is True

            original = env_yaml.read_bytes()
            env_yaml.write_bytes(original + b'# edited after the baselines record\n')
            error = _expect_stop(lambda: rig.run(BaselinesStage()), 'baselines', env_rel, kind=InputMismatch)
            assert error.input == 'source_digests'
            env_yaml.write_bytes(original)
            assert BaselinesStage().done(rig.ctx) is True

            dc_config.write_bytes(dc_config.read_bytes() + b'\n')
            error = _expect_stop(lambda: rig.run(BaselinesStage()), 'baselines', dc_rel, kind=InputMismatch)
            assert error.input == 'source_digests' and env_rel not in str(error)


def test_prior_stage_stops_on_source_drift_between_invocations():
    """Sources that change after the baselines record stop PriorStage.run before its gate or any seed starts.

    The guard is ``_read_baselines``'s input check inside ``PriorStage.run``. Restoring the sources lets the same
    stage run.
    """
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _prior_plan())
        scored = len(rig.scorer_calls)                             # the baselines' own scoring
        rig.digests['harl/example.py'] = 'c' * 64                 # a source edited between two invocations
        error = _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'harl/example.py',
                             kind=InputMismatch)
        assert error.input == 'source_digests' and error.stage == 'prior-workload'
        stage_dir = rig.stage_dir('prior-workload')
        assert rig.gate_calls == [] and len(rig.scorer_calls) == scored
        assert not list(stage_dir.glob('seed-*')) and not (stage_dir / 'selection.json').exists()
        # Called directly, not through run_stages, the stage stops the same way.
        _expect_stop(lambda: PriorStage('workload').run(rig.ctx), 'prior-workload', 'harl/example.py',
                     kind=InputMismatch)
        assert rig.gate_calls == []
        rig.digests['harl/example.py'] = 'b' * 64
        rig.run(PriorStage('workload'))
        assert (stage_dir / 'selection.json').exists() and len(rig.gate_calls) == 1


def _edit_source_when(rig, prefix):
    """Change a source digest the first time the scorer is asked for a label starting with ``prefix``: a file
    edited while the stage runs."""
    real = rig._summary_for

    def summary_for(request):
        if request['label'].startswith(prefix):
            rig.digests['harl/example.py'] = 'c' * 64
        return real(request)

    rig._summary_for = summary_for


def test_source_change_while_a_stage_runs_writes_no_record():
    """The digests a stage starts with are the ones its record carries, and a change before the write stops it.

    The stop names the file and writes no record, so nothing claims inputs it did not run on. Restoring the file
    lets the stage run again.
    """
    with _workspace() as ws, _Rig(ws) as rig:
        _edit_source_when(rig, 'baseline ')
        error = _expect_stop(rig.baselines, 'baselines', 'harl/example.py', 'while the stage ran')
        assert not isinstance(error, InputMismatch)
        record = ws.run_root / 'shared' / 'baselines' / 'record.json'
        assert not record.exists() and rig.manifest.sha256_of('shared/baselines/record.json') is None

    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _prior_plan())
        _edit_source_when(rig, 'replay ')                          # the replays come after training
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'harl/example.py',
                     'while the stage ran', 'no record was written')
        assert not (rig.stage_dir('prior-workload') / 'selection.json').exists()
        assert rig.manifest.sha256_of('happo/stages/prior-workload/selection.json') is None
        rig.digests['harl/example.py'] = 'b' * 64                 # restored: the stage runs, from its own seeds
        rig._summary_for = _Rig._summary_for.__get__(rig)
        rig.run(PriorStage('workload'))
        record = rig.selection('prior-workload')
        assert record['inputs']['source_digests'] == rig.digests


def test_unready_prior_stops_before_pair_stages():
    class _NextStage:
        name = 'pair-workload-battery'
        ran = False

        def done(self, ctx):
            return False

        def run(self, ctx):
            type(self).ran = True

    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _prior_plan(unready=True))
        error = _expect_stop(lambda: rig.run(PriorStage('workload'), _NextStage()), 'prior-workload', 'bar',
                             '--continue-on-unready-prior')
        assert 'seed 1' in str(error) and 'ceiling' in str(error)
        assert not _NextStage.ran, 'the pair stage must not start behind an unready prior'
        assert not (rig.stage_dir('prior-workload') / 'selection.json').exists()
        assert rig.ctx.overrides == []

    # A gate that fails stops before any seed starts, naming the check.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        rig.fail_gate = True
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'gate', 'reference_zero')
        assert not (rig.stage_dir('prior-workload') / 'seed-1').exists()

    # A gate that pinned other seed configs than the ones on disk stops the stage before any seed starts, and is
    # not registered, so the next attempt runs it again.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        rig.wrong_pins = True
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'pinned seed configs')
        assert not (rig.stage_dir('prior-workload') / 'seed-1').exists()
        assert rig.manifest.sha256_of('happo/stages/prior-workload/gate.json') is None
        rig.wrong_pins = False
        ws.set_plan('prior-workload', _prior_plan())
        rig.run(PriorStage('workload'))
        assert len(rig.gate_calls) == 2 and rig.manifest.sha256_of('happo/stages/prior-workload/gate.json')

    # A seed config that differs from the one a passed gate pinned is never overwritten. With no passed gate it
    # is moved aside and written again. The W&B group is part of the config, so a new group changes it.
    def regrouped(rig, group):
        tracker = PipelineTracker('disabled', 'test-project', None, group, rig.ws.base / 'tb', rig.console)
        return dataclasses.replace(rig.ctx, tracker=tracker)

    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        plan = _prior_plan()
        plan[3] = _seed_plan({1: _report(1, 89000.0)}, None, exit_code=3)     # the stage stops after its gate passed
        ws.set_plan('prior-workload', plan)
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'seed 3', 'exit code 3')
        _expect_stop(lambda: run_stages(regrouped(rig, 'another-group'), [PriorStage('workload')],
                                        from_stage=None, until_stage=None),
                     'prior-workload', 'seed 1', 'differs from the config its gate pinned')
        assert len(rig.gate_calls) == 1

    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        rig.fail_gate = True
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'gate')
        rig.fail_gate = False
        ws.set_plan('prior-workload', _prior_plan())
        run_stages(regrouped(rig, 'another-group'), [PriorStage('workload')], from_stage=None, until_stage=None)
        configs = rig.algo_dir / 'configs'
        assert len(list(configs.glob('prior-workload-seed-?.json.aborted-*'))) == 3
        assert _seed_config(rig, 'prior-workload', 1)['algo_args']['logger']['wandb']['group'] == 'another-group'

    # The orchestrator failing while seeds run never leaves a seed writing behind it.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', {seed: dict(plan, sleep_s=60) for seed, plan in _prior_plan().items()})

        def broken(*args, **kwargs):
            raise RuntimeError('the console broke')

        launched = []
        try:
            with _patched(stages, 'read_seed_progress', broken):
                assert_raises(RuntimeError, rig.run, PriorStage('workload'))
            launched = [json.loads(path.read_text(encoding='utf-8'))
                        for path in sorted(rig.stage_dir('prior-workload').glob('seed-?/launch.json'))]
            assert len(launched) == 3
            assert not [launch['pid'] for launch in launched if _alive(launch['pid'])], 'a seed was left running'
        finally:
            for launch in launched:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(launch['pgid'], 9)

    # A replay that differs from the run's own report stops, naming the seed, the month and the key.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _prior_plan())
        rig.replay_changes[(2, 4, 'summer')] = {'grid_peak_kw': 5001.0}
        error = _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'seed 2', 'summer',
                             'grid_peak_kw')
        assert not (rig.stage_dir('prior-workload') / 'selection.json').exists()

    # A seed that does not exit cleanly stops the stage, naming the seed.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        plan = _prior_plan()
        plan[3] = _seed_plan({1: _report(1, 89000.0)}, None, exit_code=3)
        ws.set_plan('prior-workload', plan)
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'seed 3', 'exit code 3')
        assert not (rig.stage_dir('prior-workload') / 'selection.json').exists()

    # A seed still running on this host stops the stage and is never signalled.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _prior_plan())
        seed_dir = rig.stage_dir('prior-workload') / 'seed-2'
        seed_dir.mkdir(parents=True)
        (seed_dir / 'launch.json').write_text(json.dumps({
            'seed': 2, 'pid': os.getpid(), 'pgid': os.getpgid(0), 'host': socket.gethostname()}), encoding='utf-8')
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'seed 2', 'still running')

    # A seed dir that finished on the wrong final event is moved aside and trained again, never kept.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', {seed: dict(plan, last_event=9) for seed, plan in _prior_plan().items()})
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'did not exit cleanly')
        ws.set_plan('prior-workload', _prior_plan())
        rig.run(PriorStage('workload'))
        stage_dir = rig.stage_dir('prior-workload')
        assert len(list(stage_dir.glob('seed-?.*'))) == 3, sorted(path.name for path in stage_dir.iterdir())
        assert (stage_dir / 'selection.json').exists()
        assert expected_last_event(CFG, stage='prior-workload', smoke=False) == 10   # the plan's last event

    # A winner whose actor file is not on disk cannot be named, and the stop names the seed and the event.
    with _workspace() as ws:
        bare = ws.base / 'run-without-actors'
        (bare / 'models' / 'candidates' / 'event-4').mkdir(parents=True)
        winner = stages.RunWinner(seed=2, event=4, bill_c=1.0, max_peak_kw=1.0, result=None)
        _expect_stop(lambda: stages._refs('prior-workload', ['agent_ls'], bare, winner),
                     'prior-workload', 'seed 2', 'event 4')

    # A seed another host launched is never probed from here: the stage stops, naming the seed and the host.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _prior_plan())
        seed_dir = rig.stage_dir('prior-workload') / 'seed-3'
        seed_dir.mkdir(parents=True)
        (seed_dir / 'launch.json').write_text(json.dumps({
            'seed': 3, 'pid': 1, 'pgid': 1, 'host': 'some-other-host.invalid'}), encoding='utf-8')
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'seed 3', 'some-other-host.invalid')

    # A joint stage with no pair records names the stage whose record is missing.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        _expect_stop(lambda: rig.run(JointStage()), 'joint', 'prior-workload', 'does not exist')

    # A prior record that names another stage's actor breaks the lineage, and the joint stage stops naming it.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        for agent in AGENTS:
            origin = 'prior-cooling' if agent == 'agent_bat' else f'prior-{PRIOR_OF[agent]}'
            ref = ws.ref(agent, origin, seed=1, event=1)
            rig.register(f'prior-{PRIOR_OF[agent]}', {'stage': f'prior-{PRIOR_OF[agent]}',
                                                      'headline_actor': ref.to_json(), 'overrides': []})
        _expect_stop(lambda: rig.run(JointStage()), 'joint', 'prior-battery', 'headline_actor')


def test_finished_seed_launched_with_another_config_is_moved_aside_and_retrained():
    """A seed folder that exited cleanly is kept only when its launch.json names the seed config pinned today.

    A clean folder whose ``config_sha256`` differs from the pinned config, or that names none, is moved aside whole
    and trained again, as an unclean folder is. A matching clean folder is kept and never launched again.
    """
    for change in ({'config_sha256': 'f' * 64}, None):
        with _workspace() as ws, _Rig(ws) as rig:
            rig.baselines()
            plan = _prior_plan()
            plan[3] = _seed_plan({1: _report(1, 89000.0)}, None, exit_code=3)
            ws.set_plan('prior-workload', plan)
            _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'seed 3', 'exit code 3')
            stage_dir = rig.stage_dir('prior-workload')
            launch = stage_dir / 'seed-1' / 'launch.json'
            data = json.loads(launch.read_text(encoding='utf-8'))
            pinned = data['config_sha256']
            if change is None:
                del data['config_sha256']
            else:
                data.update(change)
            os.chmod(launch, 0o644)
            launch.write_text(json.dumps(data), encoding='utf-8')
            kept = (stage_dir / 'seed-2' / 'launch.json').read_bytes()

            ws.set_plan('prior-workload', _prior_plan())
            rig.run(PriorStage('workload'))
            assert len(list(stage_dir.glob('seed-1.aborted-*'))) == 1, sorted(p.name for p in stage_dir.iterdir())
            assert not list(stage_dir.glob('seed-2.aborted-*')), 'a matching clean seed was moved aside'
            assert (stage_dir / 'seed-2' / 'launch.json').read_bytes() == kept, 'a matching clean seed was relaunched'
            assert json.loads((stage_dir / 'seed-1' / 'launch.json').read_text(encoding='utf-8'))['config_sha256'] \
                == pinned
            assert (stage_dir / 'selection.json').exists()
            assert 'seed 1: launched with another seed config' in rig.stream.getvalue(), rig.stream.getvalue()


def test_override_written_into_later_records():
    with _workspace() as ws, _Rig(ws, continue_on_unready_prior=True) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _prior_plan(unready=True))
        rig.run(PriorStage('workload'))                       # continues past its own missed bar
        assert len(rig.ctx.overrides) == 1 and 'prior-workload' in rig.ctx.overrides[0]
        first = rig.selection('prior-workload')
        assert first['bar_met'] is False and first['outcome'] == 'headline below the bar'
        assert first['overrides'] == rig.ctx.overrides

        _ready_prior(rig, 'cooling')                          # a later stage writes the same override
        later = rig.selection('prior-cooling')
        assert later['overrides'] == rig.ctx.overrides and later['bar_met'] is True
        assert 'continue-on-unready-prior' in later['overrides'][0]

        # A resumed run carries the override from a record it skips.
        fresh = dataclasses.replace(rig.ctx, overrides=[])
        assert PriorStage('workload').done(fresh) is True
        assert fresh.overrides == rig.ctx.overrides

    # The shared baselines record carries the overrides the run holds when it writes it, as every stage record does.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.ctx.overrides.append('continue-on-unready-prior: carried from an earlier invocation')
        rig.baselines()
        shared = read_record(ws.run_root / 'shared' / 'baselines' / 'record.json', allow_smoke=False)
        assert shared['overrides'] == ['continue-on-unready-prior: carried from an earlier invocation']

    # The override cannot carry what does not exist: with no eligible event in any seed it still stops.
    with _workspace() as ws, _Rig(ws, continue_on_unready_prior=True) as rig:
        rig.baselines()
        ws.set_plan('prior-workload', _prior_plan(no_winner=True))
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'no seed has an eligible')
        assert rig.ctx.overrides == []


def test_joint_init_actors_are_the_chain_end_actors():
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        priors, end = rig.chain(identical=False)
        rig.halt_transfer_gate = True
        assert_raises(_Halt, rig.run, JointStage())
        expected = [end[agent].init_entry() for agent in AGENTS]      # simulator order: ls, dc, bat
        assert [entry['obs_dim'] for entry in expected] == [43, 29, 32]
        assert len({entry['sha256'] for entry in expected}) == 3
        for seed in (1, 2, 3):
            config = _seed_config(rig, 'joint', seed)
            assert config['algo_args']['train']['init_actors'] == expected
            assert config['env_args']['pipeline_lockstep']['learners'] == list(AGENTS)
        call = rig.gate_calls[0]
        assert list(call['incoming']) == list(AGENTS)
        assert [call['incoming'][agent] for agent in AGENTS] == [end[agent] for agent in AGENTS]
        assert all(call['incoming'][agent].origin_stage.startswith('pair-') for agent in AGENTS)
        assert call['incoming']['agent_bat'].origin_stage == 'pair-cooling-battery'
        assert call['incoming']['agent_ls'].origin_stage == 'pair-workload-cooling'
        _assert_no_heldout(ws.run_root)

    # A chain actor whose file was edited after its record stops the stage before any gate or seed.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        priors, end = rig.chain(identical=False)
        (ROOT / end['agent_dc'].path).write_bytes(b'edited')
        _expect_stop(lambda: rig.run(JointStage()), 'joint', 'agent_dc')
        assert rig.gate_calls == []

    # A joint stage no seed of which meets criteria a to c is recorded as no eligible winner, and is done.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        rig.chain(identical=True)
        ws.set_plan('joint', _joint_plan(fail_all=True))
        rig.run(JointStage())
        record = rig.selection('joint')
        assert record['outcome'] == 'no eligible winner' and record['headline'] is None
        assert record['headline_actors'] is None and record['overrides'] == []
        assert all(seed['criteria']['met'] is False for seed in record['seeds'].values())
        assert record['replay']['exact'] is True and record['replay']['checked'] == 3
        assert rig.labels('readout') == [], 'no headline, so no selection-month readout'
        assert JointStage().done(rig.ctx) is True


def test_joint_scores_priors_trio_once_when_identical():
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        priors, end = rig.chain(identical=True)               # every pair stage carried its inputs
        ws.set_plan('joint', _joint_plan())
        rig.run(JointStage())
        assert priors == end
        assert rig.labels('frozen-priors-trio') == [], 'the same actors are scored once'
        assert len(rig.labels('frozen-chain-trio')) == 8      # four validation and four selection months
        record = rig.selection('joint')
        assert record['same_actors'] is True
        assert record['frozen']['frozen-priors-trio'] == {
            'same_as': 'frozen-chain-trio', 'actors': {a: r.to_json() for a, r in priors.items()}}
        assert sorted(record['frozen']['frozen-chain-trio']['validation']) == sorted(LABELS)   # records sort their keys

        # Criteria a to c against the gate's frozen chain trio: seed 1 meets them, seed 2 raises demand and
        # seed 3 bills more.
        assert record['comparator']['bill_c'] == {label: 100000.0 + 10.0 * i for i, label in enumerate(LABELS)}
        assert [record['seeds'][str(seed)]['criteria']['met'] for seed in (1, 2, 3)] == [True, False, False]
        assert [record['seeds'][str(seed)]['criteria']['b'] for seed in (1, 2, 3)] == [True, False, True]
        assert (record['headline']['seed'], record['headline']['event']) == (1, 1)
        assert record['outcome'] == 'headline'
        headline = {agent: ActorRef.from_json(data) for agent, data in record['headline_actors'].items()}
        assert sorted(headline) == sorted(AGENTS)
        for index, agent in enumerate(AGENTS):                # one seed, one event, simulator order
            ref = headline[agent]
            assert (ref.origin_stage, ref.seed, ref.event, ref.agent) == ('joint', 1, 1, agent)
            assert ref.sha256 == _sha(_actor_bytes(1, 1, index)) and ref.obs_dim == NATIVE[agent]
        assert record['warmup']['seeds']['1']['events'] == [1, 2] and record['warmup']['reproduces'] is True
        assert record['incoming'] == {a: r.to_json() for a, r in end.items()}
        assert len(record['selection_readout']['months']) == 4 and rig.labels('readout')
        assert record['replay']['exact'] is True and record['replay']['checked'] == 3
        chart = _seed_config(rig, 'joint', 1)['algo_args']['logger']['pipeline_reference_lines']
        assert set(chart) == {'all-noop', 'all-rule', 'frozen-chain-trio'}
        scored = [request for call in rig.scorer_calls for request in call
                  if request['label'].startswith('frozen-chain-trio')]
        assert all(request['actors'] == [end[agent].init_entry() for agent in AGENTS] for request in scored)
        assert JointStage().done(rig.ctx) is True

        # The lineage folds to another actor today, though every file still verifies: the stage is not done.
        real_fold = stages.incoming_actors

        def moved_on(read, order, stage, learners):
            folded = real_fold(read, order, stage, learners)
            return {**folded, 'agent_bat': dataclasses.replace(folded['agent_bat'], event=folded['agent_bat'].event + 1)}

        with _patched(stages, 'incoming_actors', moved_on):
            _expect_stop(lambda: JointStage().done(rig.ctx), 'joint', 'incoming', kind=InputMismatch)

        (ROOT / end['agent_dc'].path).write_bytes(b'edited')   # the record's incoming no longer verifies
        _expect_stop(lambda: JointStage().done(rig.ctx), 'joint', 'incoming', kind=InputMismatch)
        _assert_no_heldout(ws.run_root)

    # Criteria ask for the config's months below, never more than the months scored: a smoke run scores two.
    assert stages._months_below_needed(CFG, 4) == CFG.criteria.team_min_months_below == 3
    assert stages._months_below_needed(CFG, 2) == 2 and stages._months_below_needed(CFG, 1) == 1

    # When a pair stage trained new actors, the two trios differ and both are scored.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        rig.chain(identical=False)
        rig.halt_transfer_gate = True
        assert_raises(_Halt, rig.run, JointStage())
        assert len(rig.labels('frozen-chain-trio')) == 8 and len(rig.labels('frozen-priors-trio')) == 8

    # A warm-up report that does not reproduce the frozen chain trio stops the stage, naming seed and month.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        rig.chain(identical=True)
        ws.set_plan('joint', _joint_plan(warmup_bump={'summer': 500.0}))
        _expect_stop(lambda: rig.run(JointStage()), 'joint', 'warm-up', 'seed 1', 'summer')
        assert not (rig.stage_dir('joint') / 'selection.json').exists()

    # Warm-up reports for fewer events than the schedule validates stop the stage, naming the seed.
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        rig.chain(identical=True)
        ws.set_plan('joint', _joint_plan(warmup_events=(1,)))
        _expect_stop(lambda: rig.run(JointStage()), 'joint', 'warm-up', 'seed 1', 'expects events [1, 2]')
        assert not (rig.stage_dir('joint') / 'selection.json').exists()


def test_baselines_include_pair_reference_pairings():
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        record = read_record(ws.run_root / 'shared' / 'baselines' / 'record.json', allow_smoke=False)
        assert len(record['arms']) == 8, sorted(record['arms'])
        # Every agent is noop or rule, so the eight arms are the eight action maps.
        maps = {tuple(arm['modes'][agent] for agent in AGENTS) for arm in record['arms'].values()}
        assert len(maps) == 8 and all(mode in ('noop', 'rule') for key in maps for mode in key)
        files = sorted((ws.run_root / 'shared' / 'baselines').glob('*-[0-9]*.json'))
        assert len(files) == 64, len(files)                  # eight arms, eight validation and selection months
        assert len(rig.scorer_calls) == 1 and len(rig.scorer_calls[0]) == 64
        assert record['months']['validation'] == VALIDATION and record['months']['selection'] == SELECTION

        pairings = record['pairings']
        assert pairings['all-noop'] == 'all-noop' and pairings['all-rule'] == 'all-rule'
        for prior in ('workload', 'cooling', 'battery'):       # with rule partners the rule pairing is all-rule
            assert pairings[f'prior-{prior}']['rule'] == 'all-rule'
        reference = {name: record['arms'][pairings[name]['reference']]['modes'] for name in pairings
                     if name.startswith(('prior-', 'pair-'))}
        assert reference['prior-workload'] == {'agent_ls': 'noop', 'agent_dc': 'rule', 'agent_bat': 'rule'}
        assert reference['pair-workload-battery'] == {'agent_ls': 'noop', 'agent_dc': 'rule', 'agent_bat': 'noop'}
        assert reference['pair-workload-cooling'] == {'agent_ls': 'noop', 'agent_dc': 'noop', 'agent_bat': 'rule'}
        assert reference['pair-cooling-battery'] == {'agent_ls': 'rule', 'agent_dc': 'noop', 'agent_bat': 'noop'}
        assert len({pairings[name]['reference'] for name in pairings if name.startswith('pair-')}) == 3

        month = record['arms']['all-rule']['months']['winter']
        assert month['file'] == 'shared/baselines/all-rule-0.json' and month['sha256'] == sha256_file(ws.run_root / month['file'])
        assert record['arms']['all-noop']['validation_adjusted_bill_c'] == 400060.0
        assert rig.manifest.sha256_of('shared/baselines/record.json') == sha256_file(
            ws.run_root / 'shared' / 'baselines' / 'record.json')
        assert BaselinesStage().done(rig.ctx) is True
        _assert_no_heldout(ws.run_root)


def test_priors_from_refuses_another_family():
    with _workspace() as ws:
        other_dir = ws.run_root / 'other'
        other_dir.mkdir(parents=True)
        other_manifest = Manifest.load_or_create(other_dir / 'manifest.json')
        ref = ws.ref('agent_ls', 'prior-workload', seed=2, event=4)

        def file_record(actor_class):
            """The prior-workload selection of another algorithm's run, registered in its own manifest."""
            path = other_dir / 'stages' / 'prior-workload' / 'selection.json'
            if path.exists():
                path.chmod(0o644)
                path.unlink()
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = write_record(path, {'stage': 'prior-workload', 'algo': 'other', 'actor_class': actor_class,
                                         'headline_actor': ref.to_json(), 'overrides': []}, smoke=False)
            other_manifest._records['other/stages/prior-workload/selection.json'] = digest
            other_manifest.save()

        with _Rig(ws, priors_from=other_dir) as rig:
            # happo's actor is a StochasticPolicy: a record from a Q-network family is refused.
            file_record('DuelingQNet')
            error = _expect_stop(lambda: PriorStage('workload').done(rig.ctx), 'prior-workload', 'DuelingQNet',
                                 'StochasticPolicy', kind=PriorFamilyMismatch)
            assert isinstance(error, PipelineStop)
            assert rig.gate_calls == [] and not rig.stage_dir('prior-workload').exists()

            # The same family is accepted without training: another policy-gradient algorithm's prior.
            file_record('StochasticPolicy')
            stage = PriorStage('workload')
            assert stage.done(rig.ctx) is True
            run_stages(rig.ctx, [stage], from_stage=None, until_stage=None)
            assert rig.gate_calls == [] and rig.scorer_calls == []

            # A record that does not verify against the other run's manifest is refused, not trusted.
            path = other_dir / 'stages' / 'prior-workload' / 'selection.json'
            path.chmod(0o644)
            path.write_bytes(path.read_bytes() + b' ')
            _expect_stop(lambda: PriorStage('workload').done(rig.ctx), 'prior-workload', 'sha256')


def test_priors_from_discloses_whether_config_and_physics_match():
    """A prior taken with --priors-from carries the source run id and whether its config and physics are this run's.

    Physics is the source digests of envs/, utils/, harl/envs/, sustaindc_env.py, the environment yaml and its data
    files. Disclosure only: a difference never refuses the prior.
    """
    with _workspace() as ws:
        other_dir = ws.run_root / 'other'
        other_dir.mkdir(parents=True)
        other_manifest = Manifest.load_or_create(other_dir / 'manifest.json')
        ref = ws.ref('agent_ls', 'prior-workload', seed=2, event=4)

        def file_record(inputs):
            path = other_dir / 'stages' / 'prior-workload' / 'selection.json'
            if path.exists():
                path.chmod(0o644)
                path.unlink()
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = write_record(path, {'stage': 'prior-workload', 'algo': 'other', 'actor_class': 'StochasticPolicy',
                                         'headline_actor': ref.to_json(), 'overrides': [], 'inputs': inputs},
                                  smoke=False)
            other_manifest._records['other/stages/prior-workload/selection.json'] = digest
            other_manifest.save()

        with _Rig(ws, priors_from=other_dir) as rig:
            rig.digests.update({'envs/dc_gym.py': 'c' * 64, CFG.env_config: 'd' * 64})
            ours = stages._config_sha256(CFG)
            file_record({'config_sha256': ours, 'source_digests': dict(rig.digests), 'algo': 'other'})
            found = stages.read_selection(rig.ctx, 'prior-workload')['priors_from']
            assert found == {'run_id': ws.run_root.name, 'algo': 'other', 'config_sha256_equal': True,
                             'physics_equal': True, 'physics_differ': []}, found

            # A pipeline file that differs is not physics. A physics file and the config that differ are named.
            file_record({'config_sha256': ours, 'algo': 'other',
                         'source_digests': {**rig.digests, 'pipeline/stages.py': 'e' * 64}})
            assert stages.read_selection(rig.ctx, 'prior-workload')['priors_from']['physics_equal'] is True
            file_record({'config_sha256': 'f' * 64, 'algo': 'other',
                         'source_digests': {**rig.digests, 'envs/dc_gym.py': 'e' * 64, 'utils/extra.py': 'e' * 64}})
            found = stages.read_selection(rig.ctx, 'prior-workload')['priors_from']
            assert found == {'run_id': ws.run_root.name, 'algo': 'other', 'config_sha256_equal': False,
                             'physics_equal': False, 'physics_differ': ['envs/dc_gym.py', 'utils/extra.py']}, found
            # The prior is still taken: the stage is done, and nothing trains.
            assert PriorStage('workload').done(rig.ctx) is True and rig.gate_calls == []

            # This run's side is the manifest's frozen digests when preflight recorded them.
            rig.manifest.set_inputs('source_digests', {**rig.digests, 'envs/dc_gym.py': 'e' * 64,
                                                       'utils/extra.py': 'e' * 64})
            assert stages.read_selection(rig.ctx, 'prior-workload')['priors_from']['physics_equal'] is True

            # A record with no inputs to compare reads as differing, never as the same.
            file_record({})
            found = stages.read_selection(rig.ctx, 'prior-workload')['priors_from']
            assert (found['config_sha256_equal'], found['physics_equal']) == (False, False), found


def test_baseline_runs_log_at_validation_steps():
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        steps = [163840 * k for k in range(1, 13)]
        assert steps[-1] == 1966080
        assert [call['name'] for call in rig.chart_calls] == ['baseline-noop', 'baseline-rule']
        for call in rig.chart_calls:
            assert call['steps'] == steps, call['steps']
        noop, rule = rig.chart_calls
        assert noop['training_reward_zero'] is True and rule['training_reward_zero'] is False
        # The charts carry the learners' names: validation/<month>/bill_usd and validation/total/bill_usd.
        assert noop['scores']['validation/total/bill_usd'] == 400060.0 / 100.0
        assert rule['scores']['validation/total/bill_usd'] == 360060.0 / 100.0
        assert 'validation/winter/bill_usd' in noop['scores'] and noop['scores']['validation/eligible'] == 1.0
        assert all(name.startswith('validation/') for name in noop['scores'])

        # A smoke run charts at its own tiny steps and scores its one validation month plus one selection month.
        assert stages._validation_steps(CFG, True) == [128, 256, 384]
        smoke_ctx = dataclasses.replace(rig.ctx, smoke=True)
        assert stages._stage_months(smoke_ctx) == ({'winter': 0}, {'february': 31})

    # The tracker's own runs: a disabled tracker writes both baseline curves to TensorBoard only.
    with _workspace() as ws:
        with _Rig(ws) as rig, _patched(stages, 'log_baseline_run', _REAL_LOG_BASELINE_RUN):
            rig.baselines()
            assert sorted(path.name for path in (ws.base / 'tb').iterdir()) == ['baseline-noop', 'baseline-rule']
            assert any((ws.base / 'tb' / 'baseline-noop').iterdir())


def test_baselines_run_once_per_run_id():
    with _workspace() as ws:
        with _Rig(ws, 'happo') as first:
            first.baselines()
            record_path = ws.run_root / 'shared' / 'baselines' / 'record.json'
            digest = sha256_file(record_path)
            assert len(first.scorer_calls) == 1 and len(first.chart_calls) == 2
        with _Rig(ws, 'mappo') as second:
            assert BaselinesStage().done(second.ctx) is True   # the shared record is read, not rewritten
            second.baselines()
            assert second.scorer_calls == [] and second.chart_calls == []
            assert sha256_file(record_path) == digest
            assert second.manifest.sha256_of('shared/baselines/record.json') == digest
            assert not list(record_path.parent.glob('record.json.aborted-*'))

            # A shared month record that no longer matches the record's listing stops the second algorithm.
            month = record_path.parent / 'all-noop-0.json'
            month.chmod(0o644)
            month.write_bytes(month.read_bytes() + b' ')
            _expect_stop(lambda: BaselinesStage().done(second.ctx), 'baselines', 'all-noop-0.json')


def test_unregistered_record_moved_aside_and_rerun():
    with _workspace() as ws:
        with _Rig(ws) as rig:
            rig.baselines()
            stage = _ready_prior(rig)
            selection = rig.stage_dir(stage) / 'selection.json'
            first_bytes = selection.read_bytes()

        # A crash between the write and the registration leaves the records on disk and out of the manifest.
        (ws.run_root / 'happo' / 'manifest.json').unlink()
        with _Rig(ws) as again:
            assert again.manifest.sha256_of('happo/stages/prior-workload/selection.json') is None
            assert PriorStage('workload').done(again.ctx) is False
            again.baselines()                                  # the shared record is accepted and registered
            assert again.scorer_calls == []
            ws.set_plan(stage, _prior_plan())
            again.run(PriorStage('workload'))

            moved = sorted(again.stage_dir(stage).glob('selection.json.aborted-*'))
            assert len(moved) == 1, moved
            assert moved[0].read_bytes() == first_bytes        # moved, never deleted
            gate_moved = sorted(again.stage_dir(stage).glob('gate.json.aborted-*'))
            assert len(gate_moved) == 1
            rel = selection.relative_to(ws.run_root).as_posix()
            assert again.manifest.sha256_of(rel) == sha256_file(selection)
            assert PriorStage('workload').done(again.ctx) is True
            assert len(again.gate_calls) == 1                  # the moved gate ran again, the finished seeds did not
            assert not list(again.stage_dir(stage).glob('seed-*.aborted-*'))


# --- Edges the first tests left open (Task 18 mutation checks) ------------------------------

def test_a_registered_record_is_never_rewritten_and_a_real_record_is_refused_in_a_smoke_run():
    with _workspace() as ws, _Rig(ws) as rig:
        path = rig.stage_dir('prior-workload') / 'selection.json'
        payload = {'kind': 'probe', 'stage': 'prior-workload'}
        stages._write_record(rig.ctx, 'prior-workload', path, payload)
        registered = sha256_file(path)
        # Written once: a second write refuses, leaves the record where it is and moves nothing aside.
        assert_raises(FileExistsError, stages._write_record, rig.ctx, 'prior-workload', path, payload)
        assert sha256_file(path) == registered
        assert [entry.name for entry in path.parent.iterdir()] == ['selection.json']
        assert stages._verified_record(rig.ctx, 'prior-workload', path)['kind'] == 'probe'

        # A real record is not read in a smoke run, and a smoke record is not read in a real one.
        smoke_ctx = dataclasses.replace(rig.ctx, smoke=True)
        _expect_stop(lambda: stages._verified_record(smoke_ctx, 'prior-workload', path),
                     'prior-workload', 'smoke False', 'smoke True')
        smoke_path = rig.stage_dir('prior-cooling') / 'selection.json'
        stages._write_record(smoke_ctx, 'prior-cooling', smoke_path, {'kind': 'probe', 'stage': 'prior-cooling'})
        _expect_stop(lambda: stages._verified_record(rig.ctx, 'prior-cooling', smoke_path), 'prior-cooling', 'smoke')


def test_baseline_arms_follow_the_configured_pair_order():
    arms, pairings = stages._arms(CFG)
    assert [list(pair) for pair in CFG.pair_order] == [['workload', 'battery'], ['workload', 'cooling'],
                                                       ['cooling', 'battery']]
    assert list(arms)[-3:] == ['mix-noop-rule-noop', 'mix-noop-noop-rule', 'mix-rule-noop-noop']
    assert [name for name in pairings if name.startswith('pair-')] == \
        ['pair-workload-battery', 'pair-workload-cooling', 'pair-cooling-battery']
    # Another order in the config gives the other order, so the shipped order is not a default.
    flipped = dataclasses.replace(CFG, pair_order=(('cooling', 'battery'), ('workload', 'cooling'),
                                                   ('workload', 'battery')))
    arms, pairings = stages._arms(flipped)
    assert list(arms)[-3:] == ['mix-rule-noop-noop', 'mix-noop-noop-rule', 'mix-noop-rule-noop']
    assert [name for name in pairings if name.startswith('pair-')] == \
        ['pair-cooling-battery', 'pair-workload-cooling', 'pair-workload-battery']
    assert pairings['pair-cooling-battery']['reference'] == 'mix-rule-noop-noop'


def test_joint_scores_the_frozen_priors_trio_from_the_prior_headlines():
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        priors, end = rig.chain(identical=False)              # every pair stage handed on a new headline
        assert priors != end
        rig.halt_transfer_gate = True
        assert_raises(_Halt, rig.run, JointStage())
        for arm, refs in (('frozen-priors-trio', priors), ('frozen-chain-trio', end)):
            requests = [request for call in rig.scorer_calls for request in call if request['label'].startswith(arm)]
            assert len(requests) == 8, (arm, len(requests))
            assert all(request['actors'] == [refs[agent].init_entry() for agent in AGENTS] for request in requests), arm


def test_exported_actors_that_are_not_the_winning_events_stop_the_prior():
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        plan = _prior_plan()
        # Seed 2's winner is event 4, but its runner exported the actors of event 3.
        plan[2] = _seed_plan({3: _report(3, 89500.0), 4: _report(4, 89000.0)}, 3)
        ws.set_plan('prior-workload', plan)
        _expect_stop(lambda: rig.run(PriorStage('workload')), 'prior-workload', 'seed 2', 'differs from event 4')
        assert not (rig.stage_dir('prior-workload') / 'selection.json').exists()


def test_joint_comparator_is_the_adjusted_bill_and_demand_has_the_configured_tolerance():
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        rig.chain(identical=True)
        rig.restore_extra_c = 25.0                            # adjusted_bill_c is 25 c above bill_c in every month
        frozen = 100000.0
        warm = {event: _report(event, frozen) for event in (1, 2)}
        ws.set_plan('joint', {
            1: _seed_plan({1: _report(1, 99000.0, demand_c=1000.4)}, 1, warmup=warm),     # within 0.5 c of 1000
            2: _seed_plan({1: _report(1, 99000.0, demand_c=1000.6)}, 1, warmup=warm),     # a hair above it
            3: _seed_plan({1: _report(1, frozen + 500.0)}, 1, warmup=warm),
        })
        rig.run(JointStage())
        record = rig.selection('joint')
        comparator = record['comparator']
        assert comparator['bill_c'] == {label: frozen + 25.0 + 10.0 * i for i, label in enumerate(LABELS)}
        assert comparator['demand_c'] == {label: 1000.0 for label in LABELS}
        assert comparator['demand_tolerance_c'] == 0.5 == CFG.criteria.team_demand_tolerance_c
        criteria = [record['seeds'][str(seed)]['criteria'] for seed in (1, 2, 3)]
        assert [item['b'] for item in criteria] == [True, False, True], criteria
        assert [item['met'] for item in criteria] == [True, False, False]
        assert (record['headline']['seed'], record['headline']['event']) == (1, 1)


# The cooling exploration run's per-agent entropy schedule (spec 2026-12-15-cooling-entropy-exploration).
_SCHEDULED_CFG = dataclasses.replace(CFG, prior_order=('cooling', 'workload', 'battery'),
                                     entropy_schedules=FrozenMap({'cooling': EntropySchedule(0.1, 0.001)}))


def test_prior_record_carries_the_entropy_schedule_only_when_configured():
    with _workspace() as ws, _Rig(ws) as rig:
        rig.ctx.cfg = _SCHEDULED_CFG
        rig.baselines()
        stage = _ready_prior(rig, 'cooling')
        assert rig.selection(stage)['entropy_schedules'] == {
            'config': {'cooling': {'start': 0.1, 'end': 0.001}},
            'applied': {'agent_dc': {'start': 0.1, 'end': 0.001}}, 'note': None}
        assert _seed_config(rig, stage, 1)['algo_args']['algo']['entropy_schedules'] == {
            'agent_dc': {'start': 0.1, 'end': 0.001}}
    with _workspace() as ws, _Rig(ws) as rig:
        rig.baselines()
        assert 'entropy_schedules' not in rig.selection(_ready_prior(rig, 'cooling'))


def test_run_stages_refuses_a_stage_outside_the_scope_before_running_any():
    ran = []
    stand_ins = [SimpleNamespace(name=name, done=lambda ctx: False, run=lambda ctx, name=name: ran.append(name))
                 for name in stage_names(_SCHEDULED_CFG)]
    ctx = SimpleNamespace(cfg=_SCHEDULED_CFG, console=SimpleNamespace(info=lambda text: None))
    for bounds in ({}, {'until_stage': 'prior-workload'}, {'from_stage': 'joint'}):
        _expect_stop(lambda bounds=bounds: stages.run_stages(
            ctx, stand_ins, **{'from_stage': None, 'until_stage': None, **bounds}), 'Pass --until-stage prior-cooling')
    assert ran == []
    stages.run_stages(ctx, stand_ins, from_stage=None, until_stage='prior-cooling')
    assert ran == ['preflight', 'baselines', 'prior-cooling']


if __name__ == '__main__':
    sys.exit(run_module_tests(globals()))
