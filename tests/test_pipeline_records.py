"""Records, locks and the manifest for the training pipeline.

``pipeline/records.py`` is the storage layer every later stage writes through.
Records are write-once, read-only JSON files returned with their SHA-256. A run
lock keeps a second orchestrator out of one run directory. The manifest is the
one mutable file: it lists each record's SHA-256 and the frozen inputs.

These tests pin the crash behaviour (a failed write leaves nothing a retry could
trip on), the lock's live, stale and other-host paths, tamper detection, and the
refusals (second write, NaN, smoke records for real input). Every test works in
its own temporary directory and signals no real process.
"""
import contextlib
import hashlib
import json
import os
import re
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests._harness import run_module_tests
from pipeline import records
from pipeline.records import (
    Manifest,
    RecordMismatch,
    RunLock,
    RunLocked,
    SmokeRecord,
    StaleLock,
    move_aside,
    read_record,
    sha256_file,
    write_record,
)


def assert_raises(exc_type, fn, *args, **kwargs):
    """Fail unless ``fn(*args, **kwargs)`` raises ``exc_type``; return the error."""
    try:
        fn(*args, **kwargs)
    except exc_type as error:
        return error
    raise AssertionError(f'expected {exc_type.__name__} from {fn.__name__}{args}')


@contextlib.contextmanager
def patched(obj, name, *, value=None, raises=None):
    """Replace ``obj.name`` with ``value``, or with a function that raises."""
    original = getattr(obj, name)
    if raises is not None:
        def replacement(*args, **kwargs):
            raise raises
        setattr(obj, name, replacement)
    else:
        setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


@contextlib.contextmanager
def _tmp():
    with tempfile.TemporaryDirectory(prefix='pipeline-records-') as directory:
        yield Path(directory)


@contextlib.contextmanager
def _io_log():
    """Yield the ordered log of ``os.fsync`` on a file or a directory, and of ``os.replace``."""
    log = []
    real_fsync = os.fsync
    real_replace = os.replace

    def fsync_spy(fd):
        log.append('dir' if stat.S_ISDIR(os.fstat(fd).st_mode) else 'file')
        return real_fsync(fd)

    def replace_spy(src, dst):
        log.append('replace')
        return real_replace(src, dst)

    with patched(os, 'fsync', value=fsync_spy), patched(os, 'replace', value=replace_spy):
        yield log


def _names(directory):
    return sorted(entry.name for entry in Path(directory).iterdir())


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def _dead_pid():
    """A pid that is not alive here: spawn a short child, wait for it, reuse its pid.

    Probes with signal 0, which delivers nothing. A pid that something else
    already reused is skipped.
    """
    for _ in range(20):
        child = subprocess.Popen([sys.executable, '-I', '-c', 'pass'])
        child.wait()
        try:
            os.kill(child.pid, 0)
        except ProcessLookupError:
            return child.pid
        except PermissionError:
            continue
    raise AssertionError('could not find a dead pid')


def _write_lock(run_dir, pid, host=None):
    body = {
        'host': host or socket.gethostname(),
        'pid': pid,
        'started': '2026-01-01T00:00:00-05:00',
        'token': 'test-holder',
    }
    (Path(run_dir) / 'run.lock').write_text(json.dumps(body))


def test_crash_mid_write_leaves_no_record():
    with _tmp() as tmp:
        target = tmp / 'gate.json'
        seen = []

        def full_disk(src, dst):
            seen.append((Path(src), Path(dst), _mode(src)))
            raise OSError('disk full')

        with patched(os, 'replace', value=full_disk):
            assert_raises(OSError, write_record, target, {'a': 1}, smoke=False)
        assert not target.exists()
        assert _names(tmp) == [], f'temp file left behind: {_names(tmp)}'
        # The temp sits beside the target, dot-prefixed, so one rename publishes it
        # and nothing mistakes it for a record.
        (src, dst, temp_mode), = seen
        assert src.parent == tmp and dst == target, (src, dst)
        assert src.name.startswith('.gate.json.') and src.name.endswith('.tmp'), src.name
        assert temp_mode == 0o444, oct(temp_mode)     # read only before it takes the name
        assert_raises(FileNotFoundError, read_record, target, allow_smoke=False)

        # A failure while writing the temp file cleans up too.
        with patched(os, 'fsync', raises=OSError('io error')):
            assert_raises(OSError, write_record, target, {'a': 1}, smoke=False)
        assert _names(tmp) == []

        # A temp left by a hard crash, where no cleanup could run, blocks nothing.
        leaked = tmp / '.gate.json.crash0.tmp'
        leaked.write_text('{"half": ')
        sha = write_record(target, {'a': 1}, smoke=False)   # a retry succeeds
        assert read_record(target, expected_sha256=sha, allow_smoke=False)['a'] == 1
        assert leaked.read_text() == '{"half": '             # untouched, never read as a record


def test_second_orchestrator_refuses():
    with _tmp() as tmp:
        with _io_log() as kinds:
            lock = RunLock.acquire(tmp, break_stale=False)
        assert kinds == ['file', 'dir']
        with lock:
            error = assert_raises(RunLocked, RunLock.acquire, tmp, break_stale=False)
            assert (error.pid, error.host) == (os.getpid(), socket.gethostname())
            # break_stale never overrides a live holder.
            assert_raises(RunLocked, RunLock.acquire, tmp, break_stale=True)
        assert not (tmp / 'run.lock').exists()
        other = RunLock.acquire(tmp, break_stale=False)  # the directory is free again
        lock.release()                                   # a late release never touches their lock
        assert (tmp / 'run.lock').exists()
        other.release()
        assert not (tmp / 'run.lock').exists()
        other.release()                                  # releasing twice is harmless
        lock.release()

    # A holder owned by another user still counts as alive.
    with _tmp() as tmp:
        _write_lock(tmp, pid=_dead_pid())
        with patched(os, 'kill', raises=PermissionError('not permitted')):
            assert_raises(RunLocked, RunLock.acquire, tmp, break_stale=True)
        assert not list(tmp.glob('run.lock.stale-*'))

    # A failed acquire leaves no empty lock behind.
    with _tmp() as tmp:
        with patched(os, 'fsync', raises=OSError('io error')):
            assert_raises(OSError, RunLock.acquire, tmp, break_stale=False)
        assert _names(tmp) == []
        real_fsync = os.fsync

        def directory_sync_fails(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError('directory sync failed')
            return real_fsync(fd)

        with patched(os, 'fsync', value=directory_sync_fails):
            assert_raises(OSError, RunLock.acquire, tmp, break_stale=False)
        assert _names(tmp) == []
        RunLock.acquire(tmp, break_stale=False).release()

    # The holder released between our create and our read: take it on the next pass.
    with _tmp() as tmp:
        _write_lock(tmp, pid=os.getpid())

        def released_meanwhile(lock_path):
            os.unlink(lock_path)
            raise FileNotFoundError(lock_path)

        with patched(records, '_read_holder', value=released_meanwhile):
            RunLock.acquire(tmp, break_stale=False).release()

    # A lock that keeps changing hands is given up on, not spun on.
    with _tmp() as tmp:
        _write_lock(tmp, pid=os.getpid())

        def always_gone(lock_path):
            raise FileNotFoundError(lock_path)

        with patched(records, '_read_holder', value=always_gone):
            assert_raises(RuntimeError, RunLock.acquire, tmp, break_stale=False)

    # Any holder on another host refuses, even one whose pid is not alive here.
    with _tmp() as tmp:
        _write_lock(tmp, pid=_dead_pid(), host='some-other-host')
        before = (tmp / 'run.lock').read_bytes()
        for break_stale in (False, True):
            error = assert_raises(RunLocked, RunLock.acquire, tmp, break_stale=break_stale)
            assert error.host == 'some-other-host'
        assert (tmp / 'run.lock').read_bytes() == before
        assert not list(tmp.glob('run.lock.stale-*'))

    # A lock that is no longer ours is never removed by release.
    with _tmp() as tmp:
        lock = RunLock.acquire(tmp, break_stale=False)
        _write_lock(tmp, pid=os.getpid())
        assert_raises(RuntimeError, lock.release)
        assert (tmp / 'run.lock').exists()


def test_stale_lock_needs_override():
    with _tmp() as tmp:
        dead = _dead_pid()
        _write_lock(tmp, pid=dead)
        before = (tmp / 'run.lock').read_bytes()
        error = assert_raises(StaleLock, RunLock.acquire, tmp, break_stale=False)
        assert error.pid == dead
        assert (tmp / 'run.lock').read_bytes() == before        # refusing changes nothing
        assert not list(tmp.glob('run.lock.stale-*'))

        lock = RunLock.acquire(tmp, break_stale=True)
        aside = list(tmp.glob('run.lock.stale-*'))
        assert len(aside) == 1
        assert re.fullmatch(r'run\.lock\.stale-\d{8}-\d{6}', aside[0].name), aside[0].name
        assert aside[0].read_bytes() == before                   # moved, not rewritten
        assert json.loads((tmp / 'run.lock').read_text())['pid'] == os.getpid()
        lock.release()
        assert not (tmp / 'run.lock').exists()

        # Two breaks in the same second never overwrite the first set-aside lock.
        with patched(records, '_stamp', value=lambda: '20260101-000000'):
            for _ in range(2):
                _write_lock(tmp, pid=_dead_pid())
                RunLock.acquire(tmp, break_stale=True).release()
        assert _names(tmp) == sorted([
            aside[0].name,
            'run.lock.stale-20260101-000000',
            'run.lock.stale-20260101-000000-2',
        ]), _names(tmp)

    # A holder that has created the file but not yet written it is waited for, not broken.
    with _tmp() as tmp:
        (tmp / 'run.lock').write_text('')
        writer = threading.Timer(0.08, _write_lock, args=(tmp, os.getpid()))
        writer.start()
        try:
            assert_raises(RunLocked, RunLock.acquire, tmp, break_stale=True)
        finally:
            writer.join()
        assert not list(tmp.glob('run.lock.stale-*'))

    # Another operator moved the stale lock first: take the free name on the next pass.
    with _tmp() as tmp:
        _write_lock(tmp, pid=_dead_pid())

        def moved_by_someone_else(path, tag):
            os.unlink(path)
            raise FileNotFoundError(path)

        with patched(records, '_rename_with_tag', value=moved_by_someone_else):
            RunLock.acquire(tmp, break_stale=True).release()

    # A pid that cannot name a process is never signalled. It counts as unreadable.
    with _tmp() as tmp:
        here = socket.gethostname()
        with patched(time, 'sleep', value=lambda seconds: None):
            for body in (
                    json.dumps({'pid': 0, 'host': here}),
                    json.dumps({'pid': -5, 'host': here}),
                    json.dumps({'pid': 2 ** 40, 'host': here}),
                    json.dumps({'pid': '12', 'host': here}),
                    json.dumps({'pid': True, 'host': here}),
                    json.dumps({'pid': 12}),
                    json.dumps({'pid': 12, 'host': ''}),
                    '[1, 2]'):
                (tmp / 'run.lock').write_text(body)
                error = assert_raises(StaleLock, RunLock.acquire, tmp, break_stale=False)
                assert (error.pid, error.host) == (None, None), body

    # A lock file that cannot be read has no provable holder, so it counts as stale.
    with _tmp() as tmp:
        (tmp / 'run.lock').write_text('{"pid": ')
        with patched(time, 'sleep', value=lambda seconds: None):
            error = assert_raises(StaleLock, RunLock.acquire, tmp, break_stale=False)
            assert (error.pid, error.host) == (None, None)
            RunLock.acquire(tmp, break_stale=True).release()
        assert len(list(tmp.glob('run.lock.stale-*'))) == 1


def test_record_is_read_only_and_hash_returned():
    with _tmp() as tmp:
        target = tmp / 'gate.json'
        with _io_log() as kinds:
            sha = write_record(target, {'b': [1, 2.5], 'a': 'x'}, smoke=False)
        # The temp file is synced, takes its name, then the directory is synced.
        assert kinds == ['file', 'replace', 'dir'], kinds
        assert re.fullmatch(r'[0-9a-f]{64}', sha)
        assert sha == sha256_file(target) == hashlib.sha256(target.read_bytes()).hexdigest()
        assert _mode(target) == 0o444
        expected = {'a': 'x', 'b': [1, 2.5], 'schema_version': 1, 'smoke': False}
        assert target.read_text() == json.dumps(expected, sort_keys=True, indent=2) + '\n'
        assert read_record(target, expected_sha256=sha, allow_smoke=False) == expected
        assert read_record(target, allow_smoke=False) == expected
        assert _names(tmp) == ['gate.json']

        big = tmp / 'big.bin'                            # more than one read chunk
        big.write_bytes(os.urandom(2_500_000))
        assert sha256_file(big) == hashlib.sha256(big.read_bytes()).hexdigest()
        big.unlink()

        error = assert_raises(RecordMismatch, read_record, target,
                              expected_sha256='0' * 64, allow_smoke=False)
        assert 'gate.json' in str(error)

        # The two keys the writer adds are reserved. An equal value is harmless.
        clash = tmp / 'clash.json'
        assert_raises(ValueError, write_record, clash, {'smoke': True}, smoke=False)
        assert_raises(ValueError, write_record, clash, {'schema_version': 2}, smoke=False)
        assert_raises(ValueError, write_record, clash, {'schema_version': True}, smoke=False)
        assert_raises(ValueError, write_record, clash, {'smoke': 0}, smoke=False)
        assert_raises(TypeError, write_record, clash, {'a': 1}, smoke='yes')
        assert _names(tmp) == ['gate.json']
        write_record(tmp / 'same.json', {'schema_version': 1, 'smoke': False}, smoke=False)


def test_second_write_refuses():
    with _tmp() as tmp:
        target = tmp / 'gate.json'
        sha = write_record(target, {'a': 1}, smoke=False)
        assert_raises(FileExistsError, write_record, target, {'a': 2}, smoke=False)
        assert_raises(FileExistsError, write_record, target, {'a': 1}, smoke=False)
        assert sha256_file(target) == sha                # the first record is untouched
        assert _mode(target) == 0o444
        assert _names(tmp) == ['gate.json']

        # A dangling symlink holds the name too, and nothing is written through it.
        link = tmp / 'link.json'
        os.symlink(tmp / 'nowhere.json', link)
        assert_raises(FileExistsError, write_record, link, {'a': 1}, smoke=False)
        assert not (tmp / 'nowhere.json').exists()
        assert os.path.islink(link)


def test_nan_payload_refused():
    with _tmp() as tmp:
        target = tmp / 'gate.json'
        for bad in (float('nan'), float('inf'), float('-inf')):
            assert_raises(ValueError, write_record, target, {'a': bad}, smoke=False)
            assert_raises(ValueError, write_record, target, {'a': {'b': [1.0, bad]}}, smoke=False)
        assert _names(tmp) == [], 'a refused payload must leave no file and no temp'

        # A record that carries a non-finite number is refused on read too.
        for text in ('NaN', 'Infinity', '-Infinity', '1e999'):
            hand = tmp / 'hand.json'
            hand.write_text('{"schema_version": 1, "smoke": false, "x": %s}' % text)
            error = assert_raises(ValueError, read_record, hand, allow_smoke=False)
            assert 'hand.json' in str(error), str(error)
            hand.unlink()


def test_smoke_record_refused_for_real_input():
    with _tmp() as tmp:
        smoke = tmp / 'smoke.json'
        real = tmp / 'real.json'
        smoke_sha = write_record(smoke, {'a': 1}, smoke=True)
        write_record(real, {'a': 1}, smoke=False)
        error = assert_raises(SmokeRecord, read_record, smoke, allow_smoke=False)
        assert 'smoke.json' in str(error)
        assert read_record(smoke, allow_smoke=True)['smoke'] is True
        assert read_record(real, allow_smoke=False)['smoke'] is False
        # The hash is checked first, so a tampered smoke flag reads as a mismatch.
        assert_raises(RecordMismatch, read_record, smoke,
                      expected_sha256='0' * 64, allow_smoke=False)
        assert_raises(SmokeRecord, read_record, smoke,
                      expected_sha256=smoke_sha, allow_smoke=False)

        # Anything that is not a version-1 pipeline record is refused, not trusted.
        odd = tmp / 'odd.json'
        for text in ('[1, 2]', '{"a": 1}', '{"schema_version": 1, "a": 1}',
                     '{"schema_version": 2, "smoke": false}',
                     '{"schema_version": 1, "smoke": "no"}', 'not json'):
            odd.write_text(text)
            error = assert_raises(ValueError, read_record, odd, allow_smoke=False)
            assert 'odd.json' in str(error), str(error)          # the message names the file
            odd.unlink()


def test_manifest_detects_tamper():
    with _tmp() as tmp:
        (tmp / 'stages').mkdir()
        gate = tmp / 'stages' / 'gate.json'
        selection = tmp / 'stages' / 'selection.json'
        gate_sha = write_record(gate, {'stage': 'gate', 'bill': 12345}, smoke=False)
        selection_sha = write_record(selection, {'stage': 'selection'}, smoke=False)

        path = tmp / 'manifest.json'
        manifest = Manifest.load_or_create(path)
        assert path.exists()                              # created on disk at once
        assert manifest.verify_all(tmp) == []
        manifest.register('stages/selection.json', selection_sha)   # not in sorted order
        manifest.register('stages/gate.json', gate_sha)
        manifest.set_inputs('config', {'sha256': 'abc', 'seeds': [1, 2, 3]})
        with _io_log() as kinds:
            manifest.save()
        assert kinds == ['file', 'replace', 'dir'], kinds
        assert _mode(path) == 0o644                       # the one mutable file
        assert _names(tmp) == ['manifest.json', 'stages']

        reloaded = Manifest.load_or_create(path)
        assert reloaded.verify_all(tmp) == []
        assert reloaded.inputs('config') == {'sha256': 'abc', 'seeds': [1, 2, 3]}
        assert reloaded.inputs('missing') is None

        # Tamper: make the record writable, change one byte.
        os.chmod(gate, 0o644)
        gate.write_bytes(gate.read_bytes().replace(b'12345', b'12346'))
        problems = reloaded.verify_all(tmp)
        assert len(problems) == 1, problems
        assert problems[0].startswith('stages/gate.json'), problems
        assert 'selection' not in problems[0]

        # A missing record is named too.
        selection.unlink()
        problems = manifest.verify_all(tmp)               # registered selection first
        assert len(problems) == 2, problems
        assert problems[0].startswith('stages/gate.json')
        assert problems[1].startswith('stages/selection.json') and 'missing' in problems[1]

        # A registered path that cannot be read is named, not raised.
        (tmp / 'stages' / 'dir.json').mkdir()
        manifest.register('stages/dir.json', 'a' * 64)
        unreadable = [p for p in manifest.verify_all(tmp) if p.startswith('stages/dir.json')]
        assert len(unreadable) == 1 and 'unreadable' in unreadable[0], unreadable

        # A record never changes hash under the same name.
        manifest.register('stages/gate.json', gate_sha)   # same hash again is harmless
        assert_raises(RecordMismatch, manifest.register, 'stages/gate.json', 'f' * 64)
        for bad_path in ('/abs/gate.json', '../gate.json', 'a//b.json', 'a/./b.json', ''):
            assert_raises(ValueError, manifest.register, bad_path, gate_sha)
        for bad_sha in ('xyz', 'A' * 64, 'f' * 63, ''):
            assert_raises(ValueError, manifest.register, 'stages/other.json', bad_sha)

        # Inputs are copied in and out, and must be finite JSON.
        value = {'k': [1]}
        manifest.set_inputs('n', value)
        value['k'].append(2)
        manifest.inputs('n')['k'].append(9)
        assert manifest.inputs('n') == {'k': [1]}
        assert_raises(ValueError, manifest.set_inputs, 'bad', {'x': float('nan')})
        assert_raises(TypeError, manifest.set_inputs, 'bad', [('a', 1)])
        assert_raises(ValueError, manifest.set_inputs, '', {'a': 1})
        assert manifest.inputs('bad') is None

        # A failed save leaves the saved manifest intact and no temp behind.
        saved = path.read_bytes()
        with patched(os, 'replace', raises=OSError('disk full')):
            assert_raises(OSError, manifest.save)
        assert path.read_bytes() == saved
        assert _names(tmp) == ['manifest.json', 'stages']

        # A manifest that is not valid is refused, not silently replaced.
        path.write_text('{"schema_version": 1, "records": {"../x": "' + 'a' * 64 + '"}, "inputs": {}}')
        assert_raises(ValueError, Manifest.load_or_create, path)
        path.write_text('{"schema_version": 1, "records": {"a.json": "xyz"}, "inputs": {}}')
        assert_raises(ValueError, Manifest.load_or_create, path)
        path.write_text('{"schema_version": 2, "records": {}, "inputs": {}}')
        assert_raises(ValueError, Manifest.load_or_create, path)
        path.write_text('{"schema_version": 1, "records": {}}')
        assert_raises(ValueError, Manifest.load_or_create, path)
        path.write_text('not json')
        error = assert_raises(ValueError, Manifest.load_or_create, path)
        assert 'manifest.json' in str(error), str(error)


def test_manifest_reports_registered_hash():
    with _tmp() as tmp:
        path = tmp / 'manifest.json'
        gate_sha = hashlib.sha256(b'gate').hexdigest()               # real hashes, so a
        shared_sha = hashlib.sha256(b'shared').hexdigest()           # reversed one differs
        assert gate_sha != gate_sha[::-1] and shared_sha != shared_sha[::-1]
        manifest = Manifest.load_or_create(path)
        assert manifest.sha256_of('stages/gate.json') is None       # nothing registered yet

        manifest.register('stages/gate.json', gate_sha)
        manifest.register('shared/baselines/record.json', shared_sha)
        # Each path returns its own hash, so a lookup cannot be answered from the wrong entry.
        assert manifest.sha256_of('stages/gate.json') == gate_sha
        assert manifest.sha256_of('shared/baselines/record.json') == shared_sha
        assert manifest.sha256_of('stages/selection.json') is None   # an unknown path
        assert manifest.sha256_of('stages') is None                  # a prefix is not a match

        # The hash survives a save and a reload.
        manifest.save()
        reloaded = Manifest.load_or_create(path)
        assert reloaded.sha256_of('stages/gate.json') == gate_sha
        assert reloaded.sha256_of('shared/baselines/record.json') == shared_sha
        assert reloaded.sha256_of('stages/selection.json') is None

        # The path is checked the way register checks it, so a lookup never escapes the root.
        for bad_path in ('/abs/gate.json', '../gate.json', 'a//b.json', 'a/./b.json', '', None):
            assert_raises(ValueError, manifest.sha256_of, bad_path)


def test_move_aside_keeps_contents():
    with _tmp() as tmp:
        seed = tmp / 'seed-1'
        (seed / 'sub').mkdir(parents=True)
        (seed / 'log.txt').write_text('hello')
        (seed / 'sub' / 'x.bin').write_bytes(b'\x00\x01')
        before = time.strftime('%Y%m%d-%H%M%S')           # local time
        with _io_log() as kinds:
            moved = move_aside(seed)
        after = time.strftime('%Y%m%d-%H%M%S')
        assert kinds == ['dir'], kinds
        assert not seed.exists()
        assert moved.parent == tmp
        match = re.fullmatch(r'seed-1\.aborted-(\d{8}-\d{6})', moved.name)
        assert match, moved.name
        assert before <= match.group(1) <= after, (before, match.group(1), after)
        assert (moved / 'log.txt').read_text() == 'hello'
        assert (moved / 'sub' / 'x.bin').read_bytes() == b'\x00\x01'

        # Two moves in the same second keep both. Nothing is overwritten.
        gate = tmp / 'gate.json'
        with patched(records, '_stamp', value=lambda: '20260101-000000'):
            first_sha = write_record(gate, {'a': 1}, smoke=False)
            first = move_aside(gate)
            write_record(gate, {'a': 2}, smoke=False)
            second = move_aside(gate)
            assert not gate.exists()
        assert first.name == 'gate.json.aborted-20260101-000000'
        assert second.name == 'gate.json.aborted-20260101-000000-2'
        assert sha256_file(first) == first_sha
        assert json.loads(second.read_text())['a'] == 2

        error = assert_raises(FileNotFoundError, move_aside, tmp / 'nothing')
        assert 'nothing to move aside' in str(error)


if __name__ == "__main__":
    sys.exit(run_module_tests(globals()))
