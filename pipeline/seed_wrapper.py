"""The leader of a seed's process group: it runs the trainer and records how the trainer ended.

    python -m pipeline.seed_wrapper --exit-record <seed_dir>/exit.json -- <trainer argv>

``pipeline.launcher.launch_seed`` starts this in a new session, so the wrapper's pid is the
seed's pid and process group id. It runs the trainer as its child in the same group, waits for
it, writes the exit record once and exits with the trainer's code. The record holds the trainer's
return code as ``subprocess`` reports it: 0, a positive exit status, or minus the number of the
signal that ended it. It is created with ``O_EXCL`` and mode 0o444, so it is never overwritten.

Signals. The wrapper ignores SIGINT and SIGTERM itself through handlers that do nothing. Unlike
``SIG_IGN``, a handler is reset to the default by ``exec``, so the trainer starts with the default
dispositions. A SIGTERM to the group therefore ends the trainer, and the wrapper records -15,
which is not a clean exit. A SIGKILL to the group ends the wrapper too and leaves no record, also
not clean. A normal finish is recorded with nobody watching, so a seed that outlives its
orchestrator still leaves its exit code. A trainer ended by a signal is mirrored after the record
is written: the wrapper ends itself by the same signal, so its parent sees the same code. SIGKILL
cannot be caught, so it is sent as it is; any other signal first gets its default disposition
back. A trainer SIGKILLed alone, as the OOM killer picks the large trainer and not the small
wrapper, therefore shows -9 in the record and in the wrapper's exit, with nothing in the log.

Standard library only, so the wrapper costs little memory beside a run that lasts days. It writes
nothing to stdout or stderr unless it fails.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from datetime import datetime

USAGE = 'usage: python -m pipeline.seed_wrapper --exit-record <path> -- <command> [args...]'


def _ignore(signum, frame):
    """Do nothing: the trainer, not the wrapper, answers SIGINT and SIGTERM."""


def _parse(argv):
    """``(record path, command)`` from ``--exit-record <path> -- <command...>``."""
    if len(argv) < 4 or argv[0] != '--exit-record' or argv[2] != '--' or not argv[1]:
        raise SystemExit(USAGE)
    return argv[1], list(argv[3:])


def _write_record(path, payload):
    data = (json.dumps(payload, sort_keys=True, indent=2) + '\n').encode('utf-8')
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    with os.fdopen(fd, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def main(argv=None) -> int:
    """Run the command, record its return code, and return that code."""
    record, command = _parse(sys.argv[1:] if argv is None else list(argv))
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, _ignore)
    trainer = subprocess.Popen(command)
    code = trainer.wait()
    _write_record(record, {
        'exit_code': code,
        'trainer_pid': trainer.pid,
        'pid': os.getpid(),
        'pgid': os.getpgrp(),
        'ended': datetime.now().astimezone().isoformat(timespec='seconds'),
        'written_by': 'seed_wrapper',
    })
    return code


if __name__ == '__main__':
    exit_code = main()
    if exit_code < 0:
        signum = -exit_code
        # signal.signal refuses SIGKILL, whose disposition is always the default. A stop is
        # never reported here, because wait() does not ask for stopped children.
        if signum != signal.SIGKILL:
            signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
    # Reached for a normal exit, or for a signal whose default does not end a process.
    sys.exit(exit_code if exit_code >= 0 else 128 - exit_code)
