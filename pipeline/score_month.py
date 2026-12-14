"""Score one month for a set of saved actors; the child process ``score_parallel`` starts.

    python -m pipeline.score_month --request <request.json> --out <out.json>

Run it from the dc-rl root without ``-I``: ``-I`` drops the working directory from
``sys.path``, and ``pipeline.score_month`` would not import.

The request is a record the pipeline wrote with ``write_record``. It holds ``env_args``,
``algo``, ``algo_args``, ``actors`` as ``[{path, sha256, obs_dim}]`` in learner order,
``case`` as ``[name, init_day]``, ``seed``, ``event``, ``label`` and ``smoke``. An actor path
is absolute or relative to the dc-rl root. In order:

1. The out must not exist, because a record is never overwritten.
2. The request is read and checked. Its environment must carry a ``pipeline_lockstep``
   block, with one actor per learner at that learner's native width of D2.
3. Every actor file's SHA-256 is checked against the request before any actor is loaded.
   The first mismatch stops the run with a message naming the file.
4. Each actor is built with ``build_validation_actor`` for the request's ``algo`` at its
   ``obs_dim``, inside the observation the pipeline environment gives its learners, the
   widest learner's native width, as ``pipeline.gates`` builds the frozen actors it scores.
   An on-policy actor is ``build_initial_actor``'s agent, a narrower one wrapped in
   ``ObservationSlice``; hasac, had3qn and the four continuous algorithms get the off-policy
   runner's deterministic adapters around ``OffPolicyObservationSlice``. One as wide as the observation loads directly, which
   is how ``a10-c1-selection.py`` replays a candidate, and like C1 each actor's network is put
   in eval mode. ``build_initial_actor`` hashes the bytes it loads once more.
5. The validator scores the one month at the request's scenario seed and event, with the
   zero state ``validation_state_shape`` gives for the algorithm, as its runners validate,
   writing no trace, with the simulators' console output dropped. It plays the request's
   environment without its action adapter (``validation_env_args``), as the runner's own
   validation does: a continuous algorithm's ``ThreeBinActor`` acts in bins already. A seed
   config's environment, which a replay request carries, holds the adapter.
6. The out record holds ``request_sha256``, the SHA-256 of the request file, the ``label``,
   the ``case``, the month's ``summary`` and ``strict_eligible`` under the request's
   ``algo_args.eval.fixed_month_validation`` rules. It is a smoke record when the request is.

It opens the request, the actor files and what the request's environment names, nothing
else, so it opens the held-out trace only when the request's ``env_args`` name it. A failure
raises, which exits the child nonzero with the traceback in its log. A non-finite number in
the summary makes ``write_record`` refuse, so no record is written. Run as a program, it uses
one CPU thread, as the gate workers do.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from harl.envs.sustaindc.fixed_month_validation import ValidationCase, month_steps, validate_fixed_months
from harl.envs.sustaindc.pipeline_env import validate_pipeline_block, validation_env_args
# Every actor is built by build_validation_actor, which loads through
# pretrained_actors.build_initial_actor. The name stays importable here because the launcher
# tests look it up on this module.
from harl.utils.pretrained_actors import (  # noqa: F401
    build_initial_actor,
    build_validation_actor,
    validation_network,
    validation_state_shape,
)
from harl.utils.validation_scalars import strict_eligible
from pipeline.config import ROOT
from pipeline.gates import ACTION_SIZE, NATIVE_OBS_DIM
from pipeline.records import read_record, sha256_file, write_record

REQUEST_KEYS = ('env_args', 'algo', 'algo_args', 'actors', 'case', 'seed', 'event', 'label', 'smoke')
ACTOR_KEYS = ('path', 'sha256', 'obs_dim')


def _is_int(value):
    return type(value) is int


def _check_request(request, path):
    """Refuse a request that is not the documented shape, naming what is wrong."""
    missing = [key for key in REQUEST_KEYS if key not in request]
    unknown = sorted(set(request) - set(REQUEST_KEYS) - {'schema_version'})
    if missing or unknown:
        raise ValueError(f'{path}: request keys missing {missing}, unknown {unknown}')
    algo_args = request['algo_args']
    problems = []
    if not isinstance(request['env_args'], Mapping):
        problems.append('env_args is not a mapping')
    if not isinstance(request['algo'], str) or not request['algo']:
        problems.append('algo is not a name')
    if not (isinstance(algo_args, Mapping) and isinstance(algo_args.get('model'), Mapping)
            and isinstance(algo_args.get('eval'), Mapping)
            and isinstance(algo_args['eval'].get('fixed_month_validation'), Mapping)):
        problems.append('algo_args has no model or eval.fixed_month_validation')
    if not isinstance(request['actors'], list):
        problems.append('actors is not a list')
    case = request['case']
    if not (isinstance(case, list) and len(case) == 2 and isinstance(case[0], str) and case[0]
            and _is_int(case[1])):
        problems.append(f'case is not [name, init_day]: {case!r}')
    if not _is_int(request['seed']):
        problems.append('seed is not an integer')
    if not _is_int(request['event']) or request['event'] < 0:
        problems.append('event is not a non-negative integer')
    if not isinstance(request['label'], str) or not request['label']:
        problems.append('label is not a non-empty string')
    if problems:
        raise ValueError(f'{path}: ' + '; '.join(problems))
    month_steps(case[1])                     # an init_day that starts no month raises here


def _entries(actors, learners):
    """The actor entries with each path made absolute, checked against the learners."""
    if len(actors) != len(learners):
        raise ValueError(f'the request has {len(actors)} actors for the learners {list(learners)}')
    entries = []
    for index, (actor, agent) in enumerate(zip(actors, learners)):
        if not isinstance(actor, Mapping) or sorted(actor) != sorted(ACTOR_KEYS):
            raise ValueError(f'actor {index} must hold exactly {list(ACTOR_KEYS)}')
        if not isinstance(actor['path'], str) or not actor['path']:
            raise ValueError(f'actor {index} has no path')
        if actor['obs_dim'] != NATIVE_OBS_DIM[agent]:
            raise ValueError(f'actor {index} for {agent} is {actor["obs_dim"]!r} wide; {agent} is '
                             f'{NATIVE_OBS_DIM[agent]} wide')
        entries.append({'path': str(ROOT / actor['path']), 'sha256': actor['sha256'], 'obs_dim': actor['obs_dim']})
    return entries


def _check_hashes(entries):
    """Every file against its entry, before anything loads; the first mismatch raises."""
    for index, entry in enumerate(entries):
        actual = sha256_file(entry['path'])
        if actual != entry['sha256']:
            raise ValueError(f'actor {index} {entry["path"]}: sha256 is {actual}, the request names '
                             f'{entry["sha256"]}; no actor was loaded')


def _build_actors(entries, learners, algo, algo_args):
    """Each validation actor at its ``obs_dim`` in the learners' shared observation, CPU, its network in eval mode."""
    if not learners:
        return []
    width = max(NATIVE_OBS_DIM[agent] for agent in learners)
    obs_space = spaces.Box(-np.inf, np.inf, (width,), np.float32)
    act_space = spaces.Discrete(ACTION_SIZE)
    actors = []
    for index, entry in enumerate(entries):
        actor = build_validation_actor(entry, index=index, algo=algo, algo_args=algo_args, obs_space=obs_space,
                                       act_space=act_space, device=torch.device('cpu'))
        validation_network(actor).eval()
        actors.append(actor)
    return actors


def main(argv: Sequence[str] | None = None, *, validate=validate_fixed_months) -> int:
    """Score the request's month and write the out record; 0 when it is written."""
    parser = argparse.ArgumentParser(prog='python -m pipeline.score_month',
                                     description='Score one month for a set of saved actors.')
    parser.add_argument('--request', required=True, type=Path, help='the request record the pipeline wrote')
    parser.add_argument('--out', required=True, type=Path, help='the record to write; it must not exist')
    args = parser.parse_args(argv)
    if os.path.lexists(args.out):
        raise FileExistsError(f'the score record already exists and is never overwritten: {args.out}')

    request_sha256 = sha256_file(args.request)
    request = read_record(args.request, expected_sha256=request_sha256, allow_smoke=True)
    _check_request(request, args.request)
    env_args, algo_args = request['env_args'], request['algo_args']
    learners = validate_pipeline_block(env_args).learners
    entries = _entries(request['actors'], learners)
    _check_hashes(entries)

    name, init_day = request['case']
    recurrent_n, rnn_hidden_size = validation_state_shape(request['algo'], algo_args)
    with contextlib.redirect_stdout(io.StringIO()):
        actors = _build_actors(entries, learners, request['algo'], algo_args)
        outcome = validate(env_args=copy.deepcopy(validation_env_args(env_args)), actors=actors,
                           recurrent_n=recurrent_n, rnn_hidden_size=rnn_hidden_size, seed=request['seed'],
                           event=request['event'], output_dir=None, cases=(ValidationCase(name, init_day),))
    if len(outcome.cases) != 1:
        raise RuntimeError(f'the validator returned {len(outcome.cases)} months for one case')
    (month,) = outcome.cases
    rules = algo_args['eval']['fixed_month_validation']
    write_record(args.out, {
        'request_sha256': request_sha256,
        'label': request['label'],
        'case': [name, init_day],
        'summary': month['summary'],
        'strict_eligible': bool(strict_eligible(outcome, rules)),
    }, smoke=request['smoke'])
    return 0


if __name__ == '__main__':
    torch.set_num_threads(1)
    sys.exit(main())
