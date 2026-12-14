"""Actor lineage and the carry rule for the pipeline's chained pair stages.

``pipeline/lineage.py`` is the bookkeeping for which saved actor each agent starts
from at each stage. A prior's selection record names its headline actor. A pair
stage's record names the actors it started from, ``incoming``, the actors it hands
on, ``carried``, and the carry kind: ``headline`` when its criteria are met, so both
headline actors go forward, or ``incoming`` when they are not, so its incoming actors
pass through unchanged. ``fold_lineage`` folds those records in stage order and
refuses a record that does not start from what the fold before it holds.

These tests pin the carry rule, the default chain and a chain whose middle stage
passes its actors through, the break and missing-record refusals, the JSON form of
an ``ActorRef`` and its ``init_actors`` entry, and the file check that proves an
actor on disk is the one its record names. Fixture refs carry fake digests; the
file tests work in their own temporary directories.
"""
import hashlib
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from pipeline.lineage import (
    ActorRef,
    CarryOutcome,
    LineageBreak,
    LineageMissing,
    MixedCarry,
    carry,
    fold_lineage,
    headline_refs,
    incoming_actors,
    same_actors,
    verify_actor_files,
)
from pipeline.config import PRIORS, stage_names
from harl.envs.sustaindc.pipeline_env import PIPELINE_AGENTS


def assert_raises(exc_type, fn, *args, **kwargs):
    """Fail unless ``fn(*args, **kwargs)`` raises ``exc_type``; return the error."""
    try:
        fn(*args, **kwargs)
    except exc_type as error:
        return error
    raise AssertionError(f'expected {exc_type.__name__} from {fn.__name__}{args}')


# ---- fixtures ----------------------------------------------------------------

LS, DC, BAT = 'agent_ls', 'agent_dc', 'agent_bat'
# D2: the native widths, which every saved actor and init_actors entry keeps.
NATIVE_OBS_DIM = {LS: 43, DC: 29, BAT: 32}
# Each training stage's learners in simulator order, as stage_learners gives them.
STAGE_LEARNERS = {
    'prior-workload': (LS,),
    'prior-cooling': (DC,),
    'prior-battery': (BAT,),
    'pair-workload-battery': (LS, BAT),
    'pair-workload-cooling': (LS, DC),
    'pair-cooling-battery': (DC, BAT),
}
DEFAULT_PAIR_ORDER = (('workload', 'battery'), ('workload', 'cooling'), ('cooling', 'battery'))
# The real stage order for the default chain, from the config module itself.
ORDER = stage_names(SimpleNamespace(prior_order=PRIORS, pair_order=DEFAULT_PAIR_ORDER))


def make_ref(agent, origin_stage, seed, event):
    """A ref laid out as the pipeline writes it, with a digest unique to its fields."""
    index = STAGE_LEARNERS[origin_stage].index(agent)
    path = (f'results/pipeline/test-run/happo/stages/{origin_stage}/seed-{seed}/harl/run/'
            f'models/candidates/event-{event}/actor_agent{index}.pt')
    digest = hashlib.sha256(f'{agent} {origin_stage} {seed} {event}'.encode()).hexdigest()
    return ActorRef(agent=agent, path=path, sha256=digest, obs_dim=NATIVE_OBS_DIM[agent],
                    origin_stage=origin_stage, seed=seed, event=event)


def head(stage, seed, event):
    """The headline refs of one seed and event of a stage, one per learner."""
    return {agent: make_ref(agent, stage, seed, event) for agent in STAGE_LEARNERS[stage]}


def pair_record(stage, incoming, outcome):
    """A pair selection record with the extra keys Task 13a writes beside the lineage."""
    return {
        'schema_version': 1,
        'smoke': False,
        'stage': stage,
        'learners': list(STAGE_LEARNERS[stage]),
        'carry': outcome.kind,
        'incoming': {agent: ref.to_json() for agent, ref in incoming.items()},
        'carried': {agent: ref.to_json() for agent, ref in outcome.actors.items()},
        'overrides': [],
    }


def prior_record(stage, ref):
    """A prior selection record, which names its headline under ``headline_actor``."""
    return {'schema_version': 1, 'smoke': False, 'stage': stage, 'headline_actor': ref.to_json(),
            'overrides': []}


PRIOR_REFS = {
    LS: make_ref(LS, 'prior-workload', 1, 5),
    DC: make_ref(DC, 'prior-cooling', 2, 3),
    BAT: make_ref(BAT, 'prior-battery', 3, 7),
}

# pair-workload-battery starts from the workload and battery priors.
INCOMING = {LS: PRIOR_REFS[LS], BAT: PRIOR_REFS[BAT]}
HEAD_S1E8 = head('pair-workload-battery', 1, 8)
HEAD_S2E6 = head('pair-workload-battery', 2, 6)
WB_HEADLINE = pair_record('pair-workload-battery', INCOMING,
                          carry(INCOMING, headline=HEAD_S1E8, met=True))

# pair-workload-cooling starts from the workload actor WB carried and the cooling prior.
WC_INCOMING = {LS: HEAD_S1E8[LS], DC: PRIOR_REFS[DC]}
WC_HEAD = head('pair-workload-cooling', 2, 4)
WC_HEADLINE = pair_record('pair-workload-cooling', WC_INCOMING,
                          carry(WC_INCOMING, headline=WC_HEAD, met=True))
WC_KEPT = pair_record('pair-workload-cooling', WC_INCOMING,
                      carry(WC_INCOMING, headline=WC_HEAD, met=False))

# pair-cooling-battery after WC carried its headline: cooling from WC, battery from WB.
CB_INCOMING = {DC: WC_HEAD[DC], BAT: HEAD_S1E8[BAT]}
CB_HEAD = head('pair-cooling-battery', 3, 2)
CB_HEADLINE = pair_record('pair-cooling-battery', CB_INCOMING,
                          carry(CB_INCOMING, headline=CB_HEAD, met=True))

# pair-cooling-battery after WC passed its actors through: cooling is still the prior.
CB_AFTER_KEPT_INCOMING = {DC: PRIOR_REFS[DC], BAT: HEAD_S1E8[BAT]}
CB_AFTER_KEPT = pair_record('pair-cooling-battery', CB_AFTER_KEPT_INCOMING,
                            carry(CB_AFTER_KEPT_INCOMING, headline=CB_HEAD, met=True))

PRIOR_RECORDS = {f'prior-{prior}': prior_record(f'prior-{prior}', PRIOR_REFS[agent])
                 for prior, agent in (('workload', LS), ('cooling', DC), ('battery', BAT))}


def reader(records, log=None):
    """A ``read_selection`` over ``records`` that raises FileNotFoundError for an absent stage."""
    def read(stage):
        if log is not None:
            log.append(stage)
        if stage not in records:
            raise FileNotFoundError(f'no selection record for {stage}')
        return records[stage]
    return read


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


# ---- the carry rule ------------------------------------------------------------

def test_met_carries_both_headline_actors():
    out = carry(INCOMING, headline=HEAD_S1E8, met=True)
    assert out.kind == 'headline' and out.actors == HEAD_S1E8
    assert set(out.actors) == {LS, BAT}
    # The record a met stage writes carries both headline actors forward.
    assert WB_HEADLINE['carry'] == 'headline'
    assert {agent: ActorRef.from_json(data) for agent, data in WB_HEADLINE['carried'].items()} == HEAD_S1E8


def test_not_met_carries_incoming_unchanged():
    assert carry(INCOMING, headline=HEAD_S1E8, met=False) == CarryOutcome('incoming', dict(INCOMING))
    assert carry(INCOMING, headline=None, met=False).actors == INCOMING
    # Not met ignores the headline entirely, even one that could never be carried.
    mixed = {LS: HEAD_S1E8[LS], BAT: HEAD_S2E6[BAT]}
    assert carry(INCOMING, headline=mixed, met=False).actors == INCOMING
    assert_raises(ValueError, CarryOutcome, 'both', dict(INCOMING))


def test_mixed_seed_or_event_refused():
    mixed = {'agent_ls': HEAD_S1E8['agent_ls'], 'agent_bat': HEAD_S2E6['agent_bat']}
    error = assert_raises(MixedCarry, carry, INCOMING, headline=mixed, met=True)
    assert error.stage == 'pair-workload-battery' and 'pair-workload-battery' in str(error)
    # One seed but two events.
    same_seed = {LS: HEAD_S1E8[LS], BAT: make_ref(BAT, 'pair-workload-battery', 1, 9)}
    assert_raises(MixedCarry, carry, INCOMING, headline=same_seed, met=True)
    # A headline that does not cover the stage's learners, though all from one event.
    error = assert_raises(MixedCarry, carry, INCOMING, headline={LS: HEAD_S1E8[LS]}, met=True)
    assert error.stage == 'pair-workload-battery'
    # A headline filed under the wrong agent is refused before anything is carried.
    assert_raises(ValueError, carry, INCOMING, headline={LS: HEAD_S1E8[BAT], BAT: HEAD_S1E8[BAT]}, met=True)


def test_met_without_headline_refused():
    assert_raises(ValueError, carry, INCOMING, headline=None, met=True)
    assert_raises(ValueError, carry, INCOMING, headline={}, met=True)
    # A string is not a criteria outcome, and 'false' is truthy.
    assert_raises(TypeError, carry, INCOMING, headline=HEAD_S1E8, met='false')


# ---- folding the records ---------------------------------------------------------

def test_default_chain_lineage():
    refs = fold_lineage(PRIOR_REFS, [WB_HEADLINE, WC_HEADLINE, CB_HEADLINE])
    assert {agent: ref.origin_stage for agent, ref in refs.items()} == {
        'agent_ls': 'pair-workload-cooling', 'agent_dc': 'pair-cooling-battery', 'agent_bat': 'pair-cooling-battery'}
    assert refs == {LS: WC_HEAD[LS], DC: CB_HEAD[DC], BAT: CB_HEAD[BAT]}
    assert fold_lineage(PRIOR_REFS, []) == PRIOR_REFS

    # Through the reader: each stage gets the fold of every training stage before it.
    records = dict(PRIOR_RECORDS, **{'pair-workload-battery': WB_HEADLINE,
                                    'pair-workload-cooling': WC_HEADLINE,
                                    'pair-cooling-battery': CB_HEADLINE})
    log = []
    joint = incoming_actors(reader(records, log), ORDER, 'joint', PIPELINE_AGENTS)
    assert joint == refs and list(joint) == list(PIPELINE_AGENTS)
    assert log == ['prior-workload', 'prior-cooling', 'prior-battery',
                   'pair-workload-battery', 'pair-workload-cooling', 'pair-cooling-battery']
    assert incoming_actors(reader(records), ORDER, 'pair-workload-battery', iter((LS, BAT))) == INCOMING
    assert incoming_actors(reader(records), ORDER, 'pair-workload-cooling', (LS, DC)) == WC_INCOMING
    cb = incoming_actors(reader(records), ORDER, 'pair-cooling-battery', (DC, BAT))
    assert cb == CB_INCOMING and list(cb) == [DC, BAT]
    # The refs come back in the order the learners are asked for.
    assert list(incoming_actors(reader(records), ORDER, 'pair-cooling-battery', (BAT, DC))) == [BAT, DC]


def test_lineage_with_middle_stage_carrying_incoming():
    refs = fold_lineage(PRIOR_REFS, [WB_HEADLINE, WC_KEPT, CB_AFTER_KEPT])
    assert refs[LS].origin_stage == 'pair-workload-battery'
    assert refs[DC].origin_stage == 'pair-cooling-battery'
    assert refs == {LS: HEAD_S1E8[LS], DC: CB_HEAD[DC], BAT: CB_HEAD[BAT]}
    assert WC_KEPT['carry'] == 'incoming' and WC_KEPT['carried'] == WC_KEPT['incoming']

    records = dict(PRIOR_RECORDS, **{'pair-workload-battery': WB_HEADLINE,
                                    'pair-workload-cooling': WC_KEPT,
                                    'pair-cooling-battery': CB_AFTER_KEPT})
    assert incoming_actors(reader(records), ORDER, 'joint', PIPELINE_AGENTS) == refs
    assert incoming_actors(reader(records), ORDER, 'pair-cooling-battery', (DC, BAT)) == CB_AFTER_KEPT_INCOMING


def test_lineage_break_detected():
    # CB names the cooling prior, but WC carried its own cooling headline.
    error = assert_raises(LineageBreak, fold_lineage, PRIOR_REFS, [WB_HEADLINE, WC_HEADLINE, CB_AFTER_KEPT])
    assert error.stage == 'pair-cooling-battery' and 'pair-cooling-battery' in str(error)
    # The records out of order break at the first one.
    error = assert_raises(LineageBreak, fold_lineage, PRIOR_REFS, [CB_HEADLINE, WC_HEADLINE, WB_HEADLINE])
    assert error.stage == 'pair-cooling-battery'
    # A changed SHA-256 on an incoming actor is a different actor.
    tampered = dict(WC_HEADLINE, incoming=dict(WC_HEADLINE['incoming'],
                                               agent_ls=dict(WC_HEADLINE['incoming'][LS], sha256='0' * 64)))
    error = assert_raises(LineageBreak, fold_lineage, PRIOR_REFS, [WB_HEADLINE, tampered])
    assert error.stage == 'pair-workload-cooling'

    # A record whose carry kind contradicts what it carried.
    error = assert_raises(LineageBreak, fold_lineage, PRIOR_REFS, [dict(WB_HEADLINE, carry='incoming')])
    assert error.stage == 'pair-workload-battery'
    error = assert_raises(LineageBreak, fold_lineage, PRIOR_REFS, [WB_HEADLINE, dict(WC_KEPT, carry='headline')])
    assert error.stage == 'pair-workload-cooling'
    elsewhere = {agent: replace(ref, origin_stage='pair-workload-cooling').to_json()
                 for agent, ref in HEAD_S1E8.items()}
    error = assert_raises(LineageBreak, fold_lineage, PRIOR_REFS, [dict(WB_HEADLINE, carried=elsewhere)])
    assert error.stage == 'pair-workload-battery'
    one_agent = {LS: HEAD_S1E8[LS].to_json()}
    assert_raises(LineageBreak, fold_lineage, PRIOR_REFS, [dict(WB_HEADLINE, carried=one_agent)])
    two_events = {LS: HEAD_S1E8[LS].to_json(), BAT: HEAD_S2E6[BAT].to_json()}
    error = assert_raises(LineageBreak, fold_lineage, PRIOR_REFS, [dict(WB_HEADLINE, carried=two_events)])
    assert error.stage == 'pair-workload-battery'

    # A malformed record is refused with its stage named.
    no_carried = {key: value for key, value in WB_HEADLINE.items() if key != 'carried'}
    error = assert_raises(ValueError, fold_lineage, PRIOR_REFS, [no_carried])
    assert 'pair-workload-battery' in str(error)
    assert_raises(ValueError, fold_lineage, PRIOR_REFS, [dict(WB_HEADLINE, incoming={})])
    assert_raises(ValueError, fold_lineage, PRIOR_REFS, [dict(WB_HEADLINE, carry='both')])
    swapped = {LS: INCOMING[BAT].to_json(), BAT: INCOMING[BAT].to_json()}
    error = assert_raises(ValueError, fold_lineage, PRIOR_REFS, [dict(WB_HEADLINE, incoming=swapped)])
    assert 'agent_ls' in str(error)

    # Through the reader: a prior record naming another stage's actor, or a pair record
    # filed under the wrong stage, breaks the lineage at that stage.
    records = dict(PRIOR_RECORDS, **{'pair-workload-battery': WB_HEADLINE,
                                    'pair-workload-cooling': WC_HEADLINE,
                                    'pair-cooling-battery': CB_HEADLINE})
    wrong_agent = dict(records, **{'prior-cooling': prior_record(
        'prior-cooling', replace(PRIOR_REFS[BAT], origin_stage='prior-cooling'))})
    error = assert_raises(LineageBreak, incoming_actors, reader(wrong_agent), ORDER, 'joint', PIPELINE_AGENTS)
    assert error.stage == 'prior-cooling'
    no_headline = dict(records, **{'prior-battery': {'schema_version': 1, 'smoke': False}})
    error = assert_raises(ValueError, incoming_actors, reader(no_headline), ORDER, 'joint', PIPELINE_AGENTS)
    assert 'prior-battery' in str(error)
    wrong_origin = dict(records, **{'prior-workload': prior_record(
        'prior-workload', replace(PRIOR_REFS[LS], origin_stage='prior-cooling'))})
    error = assert_raises(LineageBreak, incoming_actors, reader(wrong_origin), ORDER, 'joint', PIPELINE_AGENTS)
    assert error.stage == 'prior-workload'
    misfiled = dict(records, **{'pair-workload-cooling': WB_HEADLINE})
    error = assert_raises(LineageBreak, incoming_actors, reader(misfiled), ORDER, 'joint', PIPELINE_AGENTS)
    assert error.stage == 'pair-workload-cooling'
    # A pair record with no stage at all is malformed, not a break.
    unnamed = dict(records, **{'pair-workload-cooling': {key: value for key, value in WC_HEADLINE.items()
                                                         if key != 'stage'}})
    error = assert_raises(ValueError, incoming_actors, reader(unnamed), ORDER, 'joint', PIPELINE_AGENTS)
    assert 'stage' in str(error)


def test_incoming_actors_missing_record_refused():
    records = dict(PRIOR_RECORDS, **{'pair-workload-battery': WB_HEADLINE,
                                    'pair-cooling-battery': CB_HEADLINE})
    error = assert_raises(LineageMissing, incoming_actors, reader(records), ORDER, 'joint', PIPELINE_AGENTS)
    assert error.stage == 'pair-workload-cooling' and 'pair-workload-cooling' in str(error)
    # The stage itself and anything after it are never read.
    log = []
    assert incoming_actors(reader(records, log), ORDER, 'pair-workload-cooling', (LS, DC)) == WC_INCOMING
    assert 'pair-workload-cooling' not in log and 'pair-cooling-battery' not in log
    # A missing prior is named the same way.
    no_prior = {stage: record for stage, record in records.items() if stage != 'prior-battery'}
    error = assert_raises(LineageMissing, incoming_actors, reader(no_prior), ORDER,
                          'pair-workload-battery', (LS, BAT))
    assert error.stage == 'prior-battery'
    # A learner the fold does not hold is refused by name.
    error = assert_raises(ValueError, incoming_actors, reader(records), ORDER, 'prior-battery', (BAT,))
    assert 'agent_bat' in str(error)
    # A stage outside the order is refused by name.
    error = assert_raises(ValueError, incoming_actors, reader(records), ORDER, 'pair-battery-cooling', (DC, BAT))
    assert 'pair-battery-cooling' in str(error)


# ---- references, files and comparison ---------------------------------------------

def test_same_actors():
    assert same_actors(HEAD_S1E8, dict(HEAD_S1E8))
    assert same_actors(HEAD_S1E8, {BAT: HEAD_S1E8[BAT], LS: HEAD_S1E8[LS]})
    # Only the SHA-256 decides: the same bytes under another path are the same actor.
    moved = {agent: replace(ref, path=f'elsewhere/{agent}.pt', seed=9) for agent, ref in HEAD_S1E8.items()}
    assert same_actors(HEAD_S1E8, moved)
    changed = dict(HEAD_S1E8, agent_bat=replace(HEAD_S1E8[BAT], sha256='f' * 64))
    assert not same_actors(HEAD_S1E8, changed)
    assert not same_actors(changed, HEAD_S1E8)
    assert not same_actors(HEAD_S1E8, {LS: HEAD_S1E8[LS]})
    assert not same_actors({LS: HEAD_S1E8[LS]}, HEAD_S1E8)
    trio = {LS: WC_HEAD[LS], DC: CB_HEAD[DC], BAT: CB_HEAD[BAT]}
    assert same_actors(trio, dict(trio)) and not same_actors(trio, PRIOR_REFS)


def test_actor_ref_round_trip_and_init_entry():
    from harl.utils.pretrained_actors import _check_entry

    ref = HEAD_S1E8[BAT]
    data = ref.to_json()
    assert set(data) == {'agent', 'path', 'sha256', 'obs_dim', 'origin_stage', 'seed', 'event'}
    assert ActorRef.from_json(data) == ref
    assert ActorRef.from_json(json.loads(json.dumps(data))) == ref
    entry = ref.init_entry()
    assert entry == {'path': ref.path, 'sha256': ref.sha256, 'obs_dim': 32}
    assert _check_entry(0, entry) is None

    missing = {key: value for key, value in data.items() if key != 'event'}
    assert 'event' in str(assert_raises(ValueError, ActorRef.from_json, missing))
    assert 'stage' in str(assert_raises(ValueError, ActorRef.from_json, dict(data, stage='x')))
    assert_raises(ValueError, ActorRef.from_json, None)
    for key, bad in (('sha256', 'A' * 64), ('sha256', 'a' * 63), ('obs_dim', True), ('obs_dim', '32'),
                     ('obs_dim', 0), ('seed', -1), ('event', 0), ('event', 8.0), ('agent', ''), ('path', '')):
        assert_raises(ValueError, ActorRef.from_json, dict(data, **{key: bad}))

    # headline_refs: learner i is actor_agent<i>.pt, relative to the root, at native width.
    with tempfile.TemporaryDirectory(prefix='pipeline-lineage-') as directory:
        root = Path(directory) / 'dc-rl'
        harl_run = root / 'results/pipeline/test-run/happo/stages/pair-workload-battery/seed-1/harl/run'
        event_dir = harl_run / 'models/candidates/event-8'
        ls_digest = write_bytes(event_dir / 'actor_agent0.pt', b'workload actor')
        bat_digest = write_bytes(event_dir / 'actor_agent1.pt', b'battery actor')
        refs = headline_refs(harl_run, 8, learners=(LS, BAT), native_obs_dim=NATIVE_OBS_DIM,
                             origin_stage='pair-workload-battery', seed=1, root=root)
        assert list(refs) == [LS, BAT]
        prefix = 'results/pipeline/test-run/happo/stages/pair-workload-battery/seed-1/harl/run/models/candidates/event-8'
        assert refs[LS] == ActorRef(agent=LS, path=f'{prefix}/actor_agent0.pt', sha256=ls_digest, obs_dim=43,
                                    origin_stage='pair-workload-battery', seed=1, event=8)
        assert refs[BAT] == ActorRef(agent=BAT, path=f'{prefix}/actor_agent1.pt', sha256=bat_digest, obs_dim=32,
                                     origin_stage='pair-workload-battery', seed=1, event=8)
        for index, agent in enumerate((LS, BAT)):
            assert ActorRef.from_json(refs[agent].to_json()) == refs[agent]
            assert _check_entry(index, refs[agent].init_entry()) is None
        # A headline whose actors cannot be named inside the root, or at a known width, is refused.
        assert_raises(ValueError, headline_refs, Path(directory) / 'elsewhere', 8, learners=(LS,),
                      native_obs_dim=NATIVE_OBS_DIM, origin_stage='pair-workload-battery', seed=1, root=root)
        error = assert_raises(ValueError, headline_refs, harl_run, 8, learners=(LS, BAT),
                              native_obs_dim={LS: 43}, origin_stage='pair-workload-battery', seed=1, root=root)
        assert 'agent_bat' in str(error)
        assert_raises(FileNotFoundError, headline_refs, harl_run, 9, learners=(LS, BAT),
                      native_obs_dim=NATIVE_OBS_DIM, origin_stage='pair-workload-battery', seed=1, root=root)


def test_verify_actor_files_names_agent_and_origin():
    with tempfile.TemporaryDirectory(prefix='pipeline-lineage-') as directory:
        root = Path(directory) / 'dc-rl'
        harl_run = root / 'results/pipeline/test-run/happo/stages/pair-workload-battery/seed-1/harl/run'
        write_bytes(harl_run / 'models/candidates/event-8/actor_agent0.pt', b'workload actor')
        write_bytes(harl_run / 'models/candidates/event-8/actor_agent1.pt', b'battery actor')
        refs = headline_refs(harl_run, 8, learners=(LS, BAT), native_obs_dim=NATIVE_OBS_DIM,
                             origin_stage='pair-workload-battery', seed=1, root=root)
        assert verify_actor_files(refs, root) == []

        missing = replace(refs[LS], path=refs[LS].path.replace('event-8', 'event-9'))
        mismatched = replace(refs[BAT], sha256=hashlib.sha256(b'another actor').hexdigest())
        lines = verify_actor_files({LS: missing, BAT: mismatched}, root)
        assert len(lines) == 2
        assert 'agent_ls' in lines[0] and 'pair-workload-battery' in lines[0] and 'missing' in lines[0]
        assert 'agent_bat' in lines[1] and 'pair-workload-battery' in lines[1] and 'sha256' in lines[1]
        assert verify_actor_files({BAT: mismatched}, root) == lines[1:]
        # A path that cannot be read as a file is reported, not raised.
        directory_ref = replace(refs[LS], path=refs[LS].path.rsplit('/', 1)[0])
        lines = verify_actor_files({LS: directory_ref}, root)
        assert len(lines) == 1 and 'agent_ls' in lines[0] and 'unreadable' in lines[0]

        # A path that leaves the root is reported, never read, even when its bytes match.
        outside_digest = write_bytes(Path(directory) / 'outside.pt', b'outside actor')
        for path in ('../outside.pt', str(Path(directory) / 'outside.pt')):
            escaping = replace(refs[BAT], path=path, sha256=outside_digest, origin_stage='prior-battery')
            lines = verify_actor_files({BAT: escaping}, root)
            assert len(lines) == 1 and 'agent_bat' in lines[0] and 'prior-battery' in lines[0]


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
