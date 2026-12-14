"""Pair stages of the training pipeline, and the chain ``build_training_stages`` builds.

A pair stage trains two agents together while the third is its rule or noop partner. It starts from
the actors the lineage fold hands it and hands on either its headline's two actors or its incoming
pair unchanged. These tests pin what would cost the thesis a result if it were wrong:

- a replay mismatch stops the pipeline and never becomes "no winner" (D14);
- a headline that meets criteria a to c carries both its actors, from one seed and one event; with no
  such winner the incoming pair goes forward and the chain continues;
- every pair and joint stage loads only the actors the records name, in simulator order, and a byte
  changed in a carried actor stops the stage that would load it, naming the agent and its producer;
- the pair stages run in ``pair_order``, and ``--from-stage`` refuses to start without the lineage;
- a failed warm-up check stops, naming seed and month; an ineligible frozen pair is recorded and
  never gates;
- a finished pair stage is skipped on a rerun only while the lineage still folds to its incoming;
- no scoring request names a test month or the held-out trace, and no file of it is opened (D5).

The rig is Task 13's, imported from ``tests/test_pipeline_stages.py``: its workspace under
``results/pipeline-smoke/``, the canned trainer around ``fake_train.py``, the canned scorer, the
gate-stub seam on ``pipeline.stages`` and a ``disabled`` tracker. Nothing trains, simulates or needs
wandb. Two changes, by subclassing: actor bytes name their stage, so no two stages' actors share a
SHA-256, and the transfer-gate stub can mark a frozen month ineligible. Every seed process a test
starts has exited when ``wait_for_seeds`` returns; ``_pair_rig`` checks that no seed it launched is
still alive and kills only one whose command line names its own workspace.
"""
import builtins
import contextlib
import dataclasses
import io
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from tests.test_pipeline_stages import (    # Task 13's rig: none of these names is collected as a test
    AGENTS,
    CFG,
    HELD_OUT,
    LABELS,
    NATIVE,
    PRIOR_OF,
    SELECTION,
    VALIDATION,
    _CANNED_TRAIN,
    _Rig,
    _Workspace,
    _alive,
    _assert_no_heldout,
    _expect_stop,
    _joint_plan,
    _patched,
    _prior_plan,
    _report,
    _seed_config,
    _seed_plan,
    assert_raises,
)
from harl.envs.sustaindc import fixed_month_validation as fmv
from pipeline import stages
from pipeline.config import PRIORS, ROOT, pair_stage_name, stage_learners, stage_names
from pipeline.lineage import ActorRef, LineageMissing, headline_refs
from pipeline.records import Manifest, sha256_file, write_record
from pipeline.stages import (
    InputMismatch,
    PairStage,
    PipelineStop,
    build_training_stages,
    run_stages,
)

MEETS_S1E8, NO_WINNER = 'meets-s1e8', 'no-winner'
FROZEN_C = 100000.0          # the transfer-gate stub's frozen incoming pair: this plus 10 c a month, 1000 c of demand
PAIRS = ('pair-workload-battery', 'pair-workload-cooling', 'pair-cooling-battery')

_PAIR_TRAIN = _CANNED_TRAIN.replace("f'actor|{seed}|{event}|{index}'", "f'actor|{stage}|{seed}|{event}|{index}'")
assert _PAIR_TRAIN != _CANNED_TRAIN, 'the canned trainer no longer writes the actor bytes this module rewrites'


# --- Rig -------------------------------------------------------------------------------

def _actor(stage, seed, event, index):
    """The bytes the canned trainer writes for one actor file."""
    return f'actor|{stage}|{seed}|{event}|{index}'.encode()


class _PairWorkspace(_Workspace):
    """Task 13's workspace, whose trainer writes actor bytes that name their stage."""

    def __init__(self):
        super().__init__()
        self.trainer_script.write_text(_PAIR_TRAIN, encoding='utf-8')


class _PairRig(_Rig):
    """Task 13's rig over a config of the test's choosing, with two more switches.

    ``frozen_ineligible`` names validation months the transfer-gate stub records as not strictly
    eligible. ``replay_override`` adds ``delta_c`` to ``key`` in every pair-stage replay of ``seed``.
    ``gate_error``, when set, is raised by the transfer-gate stub, as the real gate raises on bad input.
    """

    def __init__(self, workspace, *, cfg=CFG, **kwargs):
        super().__init__(workspace, **kwargs)
        self.ctx.cfg = cfg
        self.frozen_ineligible = set()
        self.replay_override = None
        self.gate_error = None

    def transfer_gate(self, cfg, *, stage, incoming, seed_configs, workers, out, smoke, root=ROOT):
        self.gate_calls.append({'stage': stage, 'incoming': dict(incoming), 'seed_configs': dict(seed_configs)})
        if self.gate_error is not None:
            raise self.gate_error
        frozen = {label: {'init_day': day, 'steps': fmv.month_steps(day), 'bill_c': self.frozen_base_c + 10.0 * i,
                          'adjusted_bill_c': self.frozen_base_c + 10.0 * i + self.restore_extra_c, 'demand_c': 1000.0,
                          'grid_peak_kw': 5000.0, 'strict_eligible': label not in self.frozen_ineligible}
                  for i, (label, day) in enumerate(VALIDATION.items())}
        return self._write_gate(out, smoke, {
            'kind': 'transfer-gate', 'stage': stage, 'passed': True,
            'checks': [{'name': 'reconciliation', 'passed': True, 'values': {}, 'detail': 'equals the plain path'}],
            'seed_config_sha256': {str(seed): sha256_file(path) for seed, path in seed_configs.items()},
            'incoming': {agent: ref.to_json() for agent, ref in incoming.items()}, 'frozen_incoming': frozen})

    def _summary_for(self, request):
        summary = super()._summary_for(request)
        override, label = self.replay_override, request['label']
        if override and label.startswith('replay pair-') and label.split()[2] == f's{override["seed"]}':
            summary = {**summary, override['key']: summary[override['key']] + override['delta_c']}
        return summary


def _live_seeds(workspace):
    """Launch records of seed processes this workspace started that are still alive, judged by command line."""
    live = []
    for path in workspace.base.rglob('launch.json'):
        launch = json.loads(path.read_text(encoding='utf-8'))
        if not _alive(launch['pid']):
            continue
        command = subprocess.run(['ps', '-o', 'command=', '-p', str(launch['pid'])], capture_output=True,
                                 text=True, check=False).stdout
        if str(workspace.base) in command:          # a reused pid that is not ours is never signalled
            live.append(launch)
    return live


@contextlib.contextmanager
def _pair_rig(**kwargs):
    workspace = _PairWorkspace()
    left = None
    try:
        with _PairRig(workspace, **kwargs) as rig:
            yield rig
        left = _live_seeds(workspace)
    finally:
        for launch in _live_seeds(workspace):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(launch['pgid'], signal.SIGKILL)
        workspace.close()
    assert not left, f'seed processes left running: {left}'


def _pair_plan(scores=MEETS_S1E8, *, warmup_bump=None):
    """Three pair seeds against the frozen incoming pair. Every seed's two warm-up reports reproduce it.

    ``MEETS_S1E8``: seed 1 event 8 bills 1000 c a month below it and meets a to c. ``NO_WINNER``: seed 1
    event 8 bills 500 c a month above it, so a fails. Either way seed 2 event 6 bills less but raises the
    demand charge to 1500 c, so b fails, and seed 3 has no eligible event. ``warmup_bump`` maps a seed to
    ``{month: cents}`` added to both of its warm-up reports.
    """
    bumps = warmup_bump or {}

    def warm(seed):
        return {event: _report(event, FROZEN_C, bump=bumps.get(seed)) for event in (1, 2)}

    if scores == MEETS_S1E8:
        first = {7: _report(7, FROZEN_C - 500.0), 8: _report(8, FROZEN_C - 1000.0)}
    elif scores == NO_WINNER:
        first = {8: _report(8, FROZEN_C + 500.0)}
    else:
        raise ValueError(f'unknown pair plan {scores!r}')
    return {
        1: _seed_plan(first, 8, warmup=warm(1)),
        2: _seed_plan({6: _report(6, FROZEN_C - 800.0, demand_c=1500.0)}, 6, warmup=warm(2)),
        3: _seed_plan({1: _report(1, FROZEN_C - 1000.0, clamp_in='winter')}, None, warmup=warm(3)),
    }


def _ctx(rig, scores=MEETS_S1E8, *, replay_override=None, pairs=None, warmup_bump=None):
    """Plan every stage of the chain and return the context: ready priors, ``scores`` for each pair stage
    unless ``pairs`` names another plan for it, and Task 13's joint plan."""
    for prior in PRIORS:
        rig.ws.set_plan(f'prior-{prior}', _prior_plan())
    for pair in rig.ctx.cfg.pair_order:
        name = pair_stage_name(pair)
        rig.ws.set_plan(name, _pair_plan((pairs or {}).get(name, scores), warmup_bump=warmup_bump))
    rig.ws.set_plan('joint', _joint_plan())
    rig.replay_override = replay_override
    return rig.ctx


def _ctx_with_records(rig, through, **kwargs):
    """Run the chain from its start through ``through`` and return the context."""
    ctx = _ctx(rig, **kwargs)
    run_stages(ctx, build_training_stages(ctx), from_stage=None, until_stage=through)
    return ctx


def _refs(record, key):
    return {agent: ActorRef.from_json(data) for agent, data in record[key].items()}


def _prior_refs(rig):
    return {agent: ActorRef.from_json(rig.selection(f'prior-{PRIOR_OF[agent]}')['headline_actor']) for agent in AGENTS}


def _expected_incoming(rig, stage):
    """The actors ``stage`` must start from, folded here by hand: the prior headlines, then each pair's carried."""
    held = _prior_refs(rig)
    for pair in rig.ctx.cfg.pair_order:
        if pair_stage_name(pair) == stage:
            break
        held.update(_refs(rig.selection(pair_stage_name(pair)), 'carried'))
    return {agent: held[agent] for agent in stage_learners(rig.ctx.cfg, stage)}


def _origins(refs_json):
    return {agent: (data['origin_stage'], data['seed'], data['event']) for agent, data in refs_json.items()}


def _flip_byte(path):
    """Change one byte of ``path`` in place."""
    data = bytearray(path.read_bytes())
    data[0] ^= 0x01
    os.chmod(path, 0o644)
    path.write_bytes(bytes(data))


def _table_row(out, banner, seed):
    """The cells of ``seed``'s row in the selection table under ``banner``."""
    block = out[out.index(banner):]
    for line in block.splitlines()[2:6]:
        cells = line.split()
        if cells and cells[0] == str(seed):
            return cells
    raise AssertionError(f'no row for seed {seed} under {banner}')


def _foreign_priors(rig):
    """Another policy-gradient run's three prior selections, registered in its own manifest, naming other actors."""
    other = rig.ws.run_root / 'other'
    manifest = Manifest.load_or_create(_mkdir(other) / 'manifest.json')
    for agent in AGENTS:
        stage = f'prior-{PRIOR_OF[agent]}'
        ref = rig.ws.ref(agent, stage, seed=3, event=7)
        path = _mkdir(other / 'stages' / stage) / 'selection.json'
        digest = write_record(path, {'stage': stage, 'algo': 'mappo', 'actor_class': 'StochasticPolicy',
                                     'headline_actor': ref.to_json(), 'overrides': []}, smoke=False)
        manifest.register(f'other/stages/{stage}/selection.json', digest)
    manifest.save()
    return other


def _mkdir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


# --- Tests -----------------------------------------------------------------------------

def test_pair_replay_mismatch_stops_not_carries():
    with _pair_rig() as rig:
        ctx = _ctx(rig, scores=MEETS_S1E8,
                   replay_override={'seed': 1, 'key': 'episode/tariff/cost/total_c', 'delta_c': 1.0})
        error = assert_raises(PipelineStop, run_stages, ctx, build_training_stages(ctx), from_stage=None,
                              until_stage='pair-workload-battery')
        assert 'seed 1' in str(error) and 'episode/tariff/cost/total_c' in str(error)
        assert not (ctx.algo_dir / 'stages/pair-workload-battery/selection.json').exists()

        # It is the pair stage's own replay that stopped, after seed 1 event 8 met a to c, not a prior's.
        assert (error.stage, error.seed, error.month) == ('pair-workload-battery', 1, 'winter')
        assert all(rig.selection(f'prior-{prior}')['outcome'] == 'headline' for prior in PRIORS)
        assert len(rig.labels('replay pair-workload-battery')) == 8      # both run winners, four months each
        assert 'headline s1 e8' not in rig.stream.getvalue() and 'goes forward' not in rig.stream.getvalue()


def test_from_stage_refuses_without_lineage():
    with _pair_rig() as rig:
        ctx = _ctx_with_records(rig, through='pair-workload-battery')
        error = assert_raises(LineageMissing, run_stages, ctx, build_training_stages(ctx),
                              from_stage='pair-cooling-battery', until_stage=None)
        assert error.stage == 'pair-workload-cooling'

        # Nothing of the refused stage was started: no frozen score, no seed config, no gate, no seed.
        assert not rig.stage_dir('pair-cooling-battery').exists()
        assert not list((rig.algo_dir / 'configs').glob('pair-cooling-battery-*'))
        assert [call['stage'] for call in rig.gate_calls if call['stage'].startswith('pair-')] == [
            'pair-workload-battery']

        # The joint stage refuses too, and names the same missing stage.
        _expect_stop(lambda: run_stages(ctx, build_training_stages(ctx), from_stage='joint', until_stage=None),
                     'joint', 'pair-workload-cooling', 'does not exist')
        assert not rig.stage_dir('joint').exists()


def test_headline_meeting_criteria_carries_both_actors():
    with _pair_rig() as rig:
        _ctx_with_records(rig, through='pair-workload-cooling')
        stage = 'pair-workload-battery'
        record = rig.selection(stage)
        assert record['carry'] == 'headline' and record['outcome'] == 'headline'
        assert (record['headline']['seed'], record['headline']['event']) == (1, 8)
        run = Path(os.path.realpath(ROOT / record['seeds']['1']['harl_run']))
        expected = headline_refs(run, 8, learners=('agent_ls', 'agent_bat'), native_obs_dim=NATIVE,
                                 origin_stage=stage, seed=1, root=Path(os.path.realpath(ROOT)))
        assert record['carried'] == {agent: ref.to_json() for agent, ref in expected.items()}
        for index, agent in enumerate(('agent_ls', 'agent_bat')):    # one seed, one event, learner order
            assert (ROOT / record['carried'][agent]['path']).read_bytes() == _actor(stage, 1, 8, index)
        assert record['incoming'] == {agent: ref.to_json() for agent, ref in _expected_incoming(rig, stage).items()}

        # Seed 1 meets a to c; seed 2 bills less but raises its demand charge; seed 3 had no eligible event.
        winners = record['run_winners']
        assert sorted(winners) == ['1', '2']
        assert (winners['1']['event'], winners['1']['months_below'], winners['1']['met']) == (8, 4, True)
        assert winners['1']['bill_c'] == 4 * (FROZEN_C - 1000.0) + 60.0
        assert (winners['2']['a'], winners['2']['b'], winners['2']['met']) == (True, False, False)
        assert record['replay'] == {'exact': True, 'checked': 2}
        assert record['selection_readout']['seed'] == 1 and sorted(record['selection_readout']['months']) == sorted(
            SELECTION)

        # The next stage starts from workload v1 and the cooling prior.
        second = rig.selection('pair-workload-cooling')
        assert second['incoming']['agent_ls'] == record['carried']['agent_ls']
        assert second['incoming']['agent_dc'] == rig.selection('prior-cooling')['headline_actor']

        # The terminal shows the spec's selection block for each pair stage.
        out = rig.stream.getvalue()
        banner = '════ pair/workload-cooling · happo · selection'
        assert banner in out
        header = out[out.index(banner):].splitlines()[1]
        assert header == '  seed  event  4-month bill  vs frozen pair  months below  demand  criteria'
        assert _table_row(out, banner, 1) == ['1', '8', '$3,960.60', '-$40.00', '4/4', 'ok', 'met']
        assert _table_row(out, banner, 2) == ['2', '6', '$3,968.60', '-$32.00', '4/4', 'above', 'not', 'met']
        assert _table_row(out, banner, 3) == ['3', '-', 'no', 'eligible', 'event']
        assert 'headline s1 e8 · criteria met · replay exact 2/2' in out
        assert '  goes forward: workload v1 and battery v1, both from s1 e8\n' in out
        assert '  goes forward: workload v2 and cooling v1, both from s1 e8\n' in out


def test_no_winner_carries_incoming_and_continues():
    with _pair_rig() as rig:
        ctx = _ctx_with_records(rig, through='pair-workload-cooling', pairs={'pair-workload-battery': NO_WINNER})
        record = rig.selection('pair-workload-battery')
        priors = _prior_refs(rig)
        assert record['carry'] == 'incoming' and record['outcome'] == 'no eligible winner'
        assert record['carried'] == record['incoming']
        assert record['incoming'] == {agent: priors[agent].to_json() for agent in ('agent_ls', 'agent_bat')}
        assert record['headline'] is None and record['selection_readout'] is None
        assert [record['run_winners'][seed]['met'] for seed in ('1', '2')] == [False, False]
        assert record['run_winners']['1']['a'] is False and record['run_winners']['1']['months_below'] == 0
        assert record['replay'] == {'exact': True, 'checked': 2}       # run winners are replayed with no headline too
        assert PairStage(('workload', 'battery')).done(ctx) is True

        # The chain went on: the next stage starts from the workload prior and carries its own headline.
        second = rig.selection('pair-workload-cooling')
        assert second['incoming']['agent_ls'] == priors['agent_ls'].to_json()
        assert second['carry'] == 'headline'
        out = rig.stream.getvalue()
        assert ('  goes forward: workload prior and battery prior, the incoming pair unchanged (workload from '
                'prior/workload s2 e4, battery from prior/battery s2 e4)\n') in out
        assert '  goes forward: workload v1 and cooling v1, both from s1 e8\n' in out
        assert 'no eligible winner: no seed meets criteria a to c against the frozen incoming pair' in out


def test_pair_and_joint_load_only_named_actors():
    with _pair_rig() as rig:
        _ctx_with_records(rig, through='joint', pairs={'pair-workload-cooling': NO_WINNER})
        for stage in (*PAIRS, 'joint'):
            learners = stage_learners(CFG, stage)
            expected = _expected_incoming(rig, stage)
            entries = [expected[agent].init_entry() for agent in learners]
            assert [entry['obs_dim'] for entry in entries] == [NATIVE[agent] for agent in learners]
            assert rig.selection(stage)['incoming'] == {agent: ref.to_json() for agent, ref in expected.items()}
            for seed in CFG.seeds:
                assert _seed_config(rig, stage, seed)['algo_args']['train']['init_actors'] == entries, (stage, seed)
            call = next(call for call in rig.gate_calls if call['stage'] == stage)
            assert list(call['incoming']) == list(learners) and call['incoming'] == expected
        for request in (request for call in rig.scorer_calls for request in call
                        if request['label'].startswith('frozen-pair ')):
            learners = request['env_args']['pipeline_lockstep']['learners']
            stage = next(name for name in PAIRS if list(stage_learners(CFG, name)) == learners)
            assert request['actors'] == [_expected_incoming(rig, stage)[agent].init_entry() for agent in learners]
        assert len(rig.labels('frozen-pair ')) == 24                   # three stages, eight months each

        # The fold, as the stages saw it: stage 2 handed on its incoming pair, so stage 3 starts from cooling's
        # prior and from stage 1's battery, and the joint stage from stages 1 and 3.
        assert _origins(rig.selection('pair-cooling-battery')['incoming']) == {
            'agent_dc': ('prior-cooling', 2, 4), 'agent_bat': ('pair-workload-battery', 1, 8)}
        assert _origins(rig.selection('joint')['incoming']) == {
            'agent_ls': ('pair-workload-battery', 1, 8), 'agent_dc': ('pair-cooling-battery', 1, 8),
            'agent_bat': ('pair-cooling-battery', 1, 8)}

    # One byte changed in a carried actor after its stage: the next stage that loads it stops, naming the agent
    # and the stage that produced it, before any frozen score, gate or seed.
    with _pair_rig() as rig:
        ctx = _ctx_with_records(rig, through='pair-workload-battery')
        carried = ActorRef.from_json(rig.selection('pair-workload-battery')['carried']['agent_ls'])
        _flip_byte(ROOT / carried.path)
        gates, scores = len(rig.gate_calls), len(rig.scorer_calls)
        error = _expect_stop(lambda: run_stages(ctx, build_training_stages(ctx), from_stage=None,
                                                until_stage='pair-workload-cooling'),
                             'agent_ls from pair-workload-battery seed 1 event 8', carried.path)
        assert error.stage == 'pair-workload-cooling'
        assert (len(rig.gate_calls), len(rig.scorer_calls)) == (gates, scores)
        assert not rig.stage_dir('pair-workload-cooling').exists()


def test_pair_stages_follow_config_order():
    assert_raises(ValueError, PairStage, ('battery', 'workload'))      # a pair is written in prior order
    order = (('cooling', 'battery'), ('workload', 'battery'), ('workload', 'cooling'))
    cfg = dataclasses.replace(CFG, pair_order=order)
    with _pair_rig(cfg=cfg) as rig:
        names = [stage.name for stage in build_training_stages(rig.ctx)]
        assert names == ['baselines', 'prior-workload', 'prior-cooling', 'prior-battery', 'pair-cooling-battery',
                         'pair-workload-battery', 'pair-workload-cooling', 'joint']
        assert names == [name for name in stage_names(cfg) if name not in ('preflight', 'final', 'report')]
        _ctx_with_records(rig, through='pair-workload-cooling')
        ran = [call['stage'] for call in rig.gate_calls if call['stage'].startswith('pair-')]
        assert ran == ['pair-cooling-battery', 'pair-workload-battery', 'pair-workload-cooling']
        out = rig.stream.getvalue()
        where = [out.index(f'════ pair/{name[len("pair-"):]} · happo · gate') for name in ran]
        assert where == sorted(where)

        first, second, third = (rig.selection(name) for name in ran)
        assert _origins(first['incoming']) == {'agent_dc': ('prior-cooling', 2, 4),
                                               'agent_bat': ('prior-battery', 2, 4)}
        assert _origins(second['incoming']) == {'agent_ls': ('prior-workload', 2, 4),
                                                'agent_bat': ('pair-cooling-battery', 1, 8)}
        assert second['incoming']['agent_bat'] == first['carried']['agent_bat']
        assert _origins(third['incoming']) == {'agent_ls': ('pair-workload-battery', 1, 8),
                                               'agent_dc': ('pair-cooling-battery', 1, 8)}
        assert third['incoming']['agent_ls'] == second['carried']['agent_ls']
        assert third['incoming']['agent_dc'] == first['carried']['agent_dc']
        for name in ran:
            expected = _expected_incoming(rig, name)
            assert rig.selection(name)['incoming'] == {agent: ref.to_json() for agent, ref in expected.items()}
        assert '  goes forward: cooling v1 and battery v1, both from s1 e8\n' in out
        assert '  goes forward: workload v2 and cooling v2, both from s1 e8\n' in out


def test_pair_warmup_failure_stops():
    with _pair_rig() as rig:
        # Seed 1 is off by exactly the $1 tolerance, which passes; seed 2 by one cent more, which does not.
        ctx = _ctx(rig, warmup_bump={1: {'spring': 100.0}, 2: {'spring': 101.0}})
        error = _expect_stop(lambda: run_stages(ctx, build_training_stages(ctx), from_stage=None,
                                                until_stage='pair-workload-battery'),
                             'warm-up', 'seed 2', 'spring', '101.0 c')
        assert (error.stage, error.seed, error.month) == ('pair-workload-battery', 2, 'spring')
        assert not (rig.stage_dir('pair-workload-battery') / 'selection.json').exists()
        assert rig.labels('replay pair-') == []

    # The other ways a pair stage stops before its selection: each error is a PipelineStop naming the stage,
    # and the seed where there is one, never a raw exception.
    with _pair_rig() as rig:
        stage = 'pair-workload-battery'
        ctx = _ctx_with_records(rig, through='prior-battery')
        run = lambda: run_stages(ctx, build_training_stages(ctx), from_stage=None, until_stage=stage)   # noqa: E731

        rig.gate_error = ValueError('incoming must hold an actor for each learner')     # the gate refuses its input
        error = _expect_stop(run, stage, 'the gate could not run', 'incoming must hold')
        assert error.stage == stage and not list(rig.stage_dir(stage).glob('seed-*'))
        rig.gate_error = None

        real_launch = stages.launch_seed

        def launch(seed, *args, **kwargs):                                # seed 1 starts, seed 2 cannot
            if seed == 2:
                raise OSError('no such trainer')
            return real_launch(seed, *args, **kwargs)

        with _patched(stages, 'launch_seed', launch):
            error = _expect_stop(run, stage, 'seed 2', 'could not be launched', 'no such trainer')
        assert (error.stage, error.seed) == (stage, 2)
        assert _live_seeds(rig.ws) == [], 'seed 1 must be terminated with the failed launch'

        plan = _pair_plan()                                              # seed 3 leaves a report with no cases
        del plan[3]['warmup']['2']['cases']
        rig.ws.set_plan(stage, plan)
        error = _expect_stop(run, stage, 'seed 3', 'cannot be read', 'warmup/event-2/validation.json')
        assert (error.stage, error.seed) == (stage, 3)
        assert not (rig.stage_dir(stage) / 'selection.json').exists()


def test_ineligible_frozen_pair_does_not_stop():
    with _pair_rig() as rig:
        rig.frozen_ineligible = {'summer'}
        _ctx_with_records(rig, through='pair-workload-battery')
        stage_dir = rig.stage_dir('pair-workload-battery')
        assert len(list(stage_dir.glob('seed-?/launch.json'))) == 3          # every seed launched
        record = rig.selection('pair-workload-battery')
        frozen = record['frozen']['frozen-pair']
        assert frozen['gate']['summer']['strict_eligible'] is False and frozen['strict_eligible'] is False
        assert all(frozen['gate'][label]['strict_eligible'] is True for label in ('winter', 'spring', 'autumn'))
        assert record['carry'] == 'headline'                                # the winner meets c on its own months
        assert 'the frozen incoming pair is not strictly eligible in summer' in rig.stream.getvalue()


def _shift_frozen_score(rig, arm, month, key, cents):
    """Add ``cents`` to ``key`` in the scorer's figures of ``arm`` on ``month``, leaving the transfer gate's alone."""
    real = rig._summary_for

    def summary_for(request):
        summary = dict(real(request))
        if request['label'] == f'{arm} {month}':
            summary[key] = summary[key] + cents
        return summary

    rig._summary_for = summary_for


def test_frozen_pair_and_trio_figures_must_agree_with_the_transfer_gate_to_the_cent():
    """The frozen pair's and the frozen chain trio's scored validation figures equal the transfer gate's copy.

    The criteria judge the gate's figures and the report prints the scorer's, so a stage stops when any month's
    bill, adjusted bill or demand charge differs by a cent or more, before any seed trains, and writes no record.
    Less than a cent apart is the same figure.
    """
    first, last_prior = PAIRS[0], f'prior-{CFG.prior_order[-1]}'
    with _pair_rig() as rig:                         # agreement to the cent: a 0.4 c gap is the same figure
        _ctx_with_records(rig, through=last_prior)
        _shift_frozen_score(rig, 'frozen-pair', 'spring', 'episode/tariff/cost/total_c', 0.4)
        run_stages(rig.ctx, build_training_stages(rig.ctx), from_stage=None, until_stage=first)
        assert rig.selection(first)['outcome'] == 'headline'
    cases = (('frozen-pair', first, 'summer', 'episode/tariff/cost/total_c', 'bill_c'),
             ('frozen-pair', first, 'winter', 'episode/tariff/cost/demand_increment_c', 'demand_c'),
             ('frozen-pair', first, 'autumn', 'episode/terminal/soc_restore_cost_c', 'adjusted_bill_c'),
             ('frozen-chain-trio', 'joint', 'spring', 'episode/tariff/cost/total_c', 'bill_c'))
    for arm, stage, month, key, named in cases:
        with _pair_rig() as rig:
            through = PAIRS[-1] if stage == 'joint' else last_prior
            _ctx_with_records(rig, through=through)
            _shift_frozen_score(rig, arm, month, key, 1.0)
            error = _expect_stop(
                lambda: run_stages(rig.ctx, build_training_stages(rig.ctx), from_stage=None, until_stage=stage),
                stage, arm, month, named, 'transfer gate')
            assert isinstance(error, PipelineStop) and 'a cent' in str(error), str(error)
            assert not (rig.stage_dir(stage) / 'selection.json').exists()
            assert not list(rig.stage_dir(stage).glob('seed-*')), 'a seed trained against a doubtful comparator'


def test_pair_resume_needs_incoming_named_by_producer():
    with _pair_rig() as rig:
        ctx = _ctx_with_records(rig, through='pair-workload-battery')
        stage = PairStage(('workload', 'battery'))
        assert stage.done(ctx) is True

        # A rerun finds every record and neither launches a seed, runs a gate nor scores a month.
        gates, scores = len(rig.gate_calls), len(rig.scorer_calls)
        quiet = dataclasses.replace(ctx, trainer=(sys.executable, '-c', 'raise SystemExit(9)'))
        run_stages(quiet, build_training_stages(quiet), from_stage=None, until_stage='pair-workload-battery')
        assert (len(rig.gate_calls), len(rig.scorer_calls)) == (gates, scores)
        assert 'pair-workload-battery: done, skipped' in rig.stream.getvalue()
        assert not list(rig.stage_dir('pair-workload-battery').glob('*.aborted-*'))

        # Another --priors-from folds to other priors, whose files all verify: the record's incoming is not
        # what the producing stages name today, so the stage is not done.
        moved = dataclasses.replace(ctx, priors_from=_foreign_priors(rig))
        error = _expect_stop(lambda: stage.done(moved), 'pair-workload-battery', 'incoming', kind=InputMismatch)
        assert error.input == 'incoming'
        assert stage.done(ctx) is True

        # An incoming actor whose file changed since its producer named it: not done either.
        prior = ActorRef.from_json(rig.selection('prior-battery')['headline_actor'])
        _flip_byte(ROOT / prior.path)
        error = _expect_stop(lambda: stage.done(ctx), 'pair-workload-battery', 'agent_bat from prior-battery',
                             kind=InputMismatch)
        assert error.input == 'incoming'


def test_pair_stage_never_scores_test_months():
    allowed = set(VALIDATION.values()) | set(SELECTION.values())
    assert len(allowed) == 8 and not allowed & set(CFG.months.test)
    opened = []

    def guard(real):
        def guarded(file, *args, **kwargs):
            name = os.fsdecode(file) if isinstance(file, (str, bytes, os.PathLike)) else ''
            if HELD_OUT in name:
                opened.append(name)
            return real(file, *args, **kwargs)
        return guarded

    with _pair_rig() as rig, _patched(builtins, 'open', guard(builtins.open)), _patched(io, 'open', guard(io.open)):
        _ctx_with_records(rig, through='pair-cooling-battery')
        requests = [request for call in rig.scorer_calls for request in call]
        for request in requests:
            assert request['case'][1] in allowed, request['label']
            assert request['env_args']['workload_file'] == CFG.traces.train, request['label']
            assert HELD_OUT not in json.dumps(request), request['label']
        pair_days = sorted(request['case'][1] for request in requests
                           if len(request['env_args']['pipeline_lockstep']['learners']) == 2)
        assert set(pair_days) == allowed and len(pair_days) == 3 * 8 + 3 * (8 + 4)   # frozen, replays, readouts
        for stage in PAIRS:
            config = _seed_config(rig, stage, 1)
            assert config['env_args']['workload_file'] == CFG.traces.train
            assert {day for _, day in config['algo_args']['eval']['fixed_month_validation']['cases']} == set(
                VALIDATION.values())
        _assert_no_heldout(rig.ws.run_root)
    assert opened == [], opened
    assert HELD_OUT not in Path(stages.__file__).read_text(encoding='utf-8')


def test_pair_selection_record_names_lineage():
    with _pair_rig() as rig:
        _ctx_with_records(rig, through='pair-workload-cooling')
        stage = 'pair-workload-cooling'
        record = rig.selection(stage)
        assert record['stage'] == stage and record['kind'] == 'pair-selection'
        assert record['learners'] == ['agent_ls', 'agent_dc']
        assert record['third_agent'] == {'agent': 'agent_bat', 'prior': 'battery', 'mode': 'rule'}
        for key in ('incoming', 'carried'):
            assert sorted(record[key]) == ['agent_dc', 'agent_ls']
            for agent, ref in _refs(record, key).items():            # every ActorRef key, and no other
                assert ref.agent == agent and ref.obs_dim == NATIVE[agent]
                assert sha256_file(ROOT / ref.path) == ref.sha256
        assert _origins(record['incoming']) == {'agent_ls': ('pair-workload-battery', 1, 8),
                                                'agent_dc': ('prior-cooling', 2, 4)}
        assert _origins(record['carried']) == {agent: (stage, 1, 8) for agent in ('agent_ls', 'agent_dc')}
        assert record['carry'] == 'headline'
        assert (record['headline']['seed'], record['headline']['event']) == (1, 8)
        assert record['overrides'] == [] and record['smoke'] is False and record['inputs']['algo'] == 'happo'

        frozen = record['frozen']['frozen-pair']
        assert frozen['actors'] == record['incoming']
        assert sorted(frozen['gate']) == sorted(LABELS) and sorted(frozen['validation']) == sorted(LABELS)
        assert sorted(frozen['selection']) == sorted(SELECTION) and frozen['strict_eligible'] is True
        assert record['comparator']['source'] == 'transfer-gate'
        assert record['comparator']['bill_c'] == {label: FROZEN_C + 10.0 * i for i, label in enumerate(LABELS)}
        assert record['warmup']['reproduces'] is True and record['warmup']['updates_validated'] == [10, 20]
        assert record['gate'] == {'path': 'happo/stages/pair-workload-cooling/transfer-gate.json', 'passed': True,
                                  'sha256': sha256_file(rig.stage_dir(stage) / 'transfer-gate.json')}
        assert sorted(record['seed_configs']) == ['1', '2', '3']

        # Each seed trains the pair at the pair budget and learning rate, beside the third agent's partner.
        config = _seed_config(rig, stage, 2)
        assert config['env_args']['pipeline_lockstep']['learners'] == ['agent_ls', 'agent_dc']
        assert config['env_args']['pipeline_lockstep']['partners'] == {'agent_bat': 'rule'}
        assert config['algo_args']['model']['lr'] == CFG.shared_hyperparameters.pair_lr
        assert config['algo_args']['train']['actor_warmup_updates'] == CFG.budget.pair.warmup_updates
        assert config['algo_args']['logger']['log_dir'] == str(rig.stage_dir(stage) / 'seed-2' / 'harl')
        assert set(config['algo_args']['logger']['pipeline_reference_lines']) == {
            'all-noop', 'all-rule', 'reference-pairing', 'frozen-pair'}

    # A noop partner is recorded as one, and the seeds train beside it.
    cfg = dataclasses.replace(CFG, partners=dataclasses.replace(CFG.partners, cooling='noop'))
    with _pair_rig(cfg=cfg) as rig:
        _ctx_with_records(rig, through='pair-workload-battery')
        record = rig.selection('pair-workload-battery')
        assert record['third_agent'] == {'agent': 'agent_dc', 'prior': 'cooling', 'mode': 'noop'}
        config = _seed_config(rig, 'pair-workload-battery', 1)
        assert config['env_args']['pipeline_lockstep']['partners'] == {'agent_dc': 'noop'}


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
