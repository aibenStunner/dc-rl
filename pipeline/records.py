"""Write-once records, the run lock and the manifest of the training pipeline.

Three pieces, all on plain files so a crash at any point leaves something a
person can read and a retry can continue from.

* Records. ``write_record`` writes a JSON file once, read only, and returns its
  SHA-256. The bytes go to a temp file in the same directory first, are synced,
  and only then take the final name with ``os.replace``, so a record either
  exists whole or does not exist. The temp name is dot-prefixed, random and ends
  in ``.tmp``: a temp left by a crash blocks no retry and is never read as a
  record. ``read_record`` checks the SHA-256 on the bytes it parses, and refuses
  a smoke record unless the caller allows it.
* ``RunLock``. ``run.lock`` in a run directory is created with ``O_CREAT |
  O_EXCL``, so one orchestrator holds a run directory at a time. A dead holder
  on this host is a stale lock that needs an explicit override. The lock is
  advisory and cannot prove a holder on another host dead, so it always refuses.
* ``Manifest``. The one mutable file: each record's SHA-256 by relative path and
  the frozen inputs, saved by atomic replace.

``move_aside`` renames something to ``<name>.aborted-<time>``. Nothing here
deletes.

Limits, stated so nobody relies on more than is there. Writers into one
directory are serialised by the run lock, not by this module: ``write_record``
checks that the name is free and then replaces, which two unlocked writers could
race. Breaking a stale lock is an operator step, and two operators doing it at
once is not supported. A pid reused by an unrelated process makes a dead holder
look alive, which fails safe: the lock refuses and a person clears it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import socket
import tempfile
import time
import uuid
from contextlib import suppress
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path, PurePosixPath

SCHEMA_VERSION = 1
LOCK_NAME = 'run.lock'

_SHA256 = re.compile(r'[0-9a-f]{64}')
_MAX_PID = 2 ** 31 - 1          # larger values cannot be passed to os.kill
_LOCK_READ_ATTEMPTS = 6         # a holder is mid-write for microseconds, 0.25 s is ample
_LOCK_READ_PAUSE_S = 0.05
_ACQUIRE_ATTEMPTS = 3


class RecordMismatch(Exception):
    """A record's SHA-256 differs from the one expected, or a manifest name changed hash."""


class SmokeRecord(Exception):
    """A smoke record was read where only real records are allowed."""


class RunLocked(Exception):
    """The run directory is held by a live process, or by any process on another host."""

    def __init__(self, pid, host):
        super().__init__(pid, host)
        self.pid = pid
        self.host = host

    def __str__(self):
        return f'run directory is locked by pid {self.pid} on host {self.host}'


class StaleLock(Exception):
    """The lock's holder is gone, or the lock cannot be read. It needs ``break_stale``."""

    def __init__(self, pid, host):
        super().__init__(pid, host)
        self.pid = pid
        self.host = host

    def __str__(self):
        if self.pid is None:
            holder = 'the lock file cannot be read'
        else:
            holder = f'pid {self.pid} on host {self.host} is not running'
        return f'stale run lock, {holder}. Pass break_stale to move it aside'


# ---- small shared helpers --------------------------------------------------

def _stamp() -> str:
    """Local time as YYYYmmdd-HHMMSS, for set-aside names."""
    return datetime.now().strftime('%Y%m%d-%H%M%S')


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes, mode: int) -> None:
    """Write ``data`` to ``path`` so it appears whole or not at all.

    The temp file sits in the same directory, so ``os.replace`` is one rename on
    one filesystem. It takes its final mode before the rename, so a read-only
    record never exists with write permission. On any failure the temp is
    removed and the error propagates.
    """
    directory = path.parent
    fd, temp_name = tempfile.mkstemp(dir=directory, prefix=f'.{path.name}.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_name, mode)
        os.replace(temp_name, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(temp_name)
        raise
    _fsync_dir(directory)


def _dump(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _refuse_constant(name):
    raise ValueError(f'non-finite number {name} in JSON')


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f'non-finite number {text} in JSON')
    return value


def _loads(data: bytes):
    return json.loads(data.decode('utf-8'), parse_constant=_refuse_constant,
                      parse_float=_finite_float)


def _is_sha256(value) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _unused_name(base: Path) -> Path:
    """``base``, or ``base-2``, ``base-3`` and so on, whichever is free first."""
    candidate = base
    number = 1
    while os.path.lexists(candidate):
        number += 1
        candidate = base.with_name(f'{base.name}-{number}')
    return candidate


def _rename_with_tag(path: Path, tag: str) -> Path:
    """Rename ``path`` to ``<name>.<tag>-<time>`` without overwriting anything."""
    target = _unused_name(path.with_name(f'{path.name}.{tag}-{_stamp()}'))
    os.rename(path, target)
    _fsync_dir(path.parent)
    return target


# ---- records ---------------------------------------------------------------

def sha256_file(path: Path) -> str:
    """SHA-256 of the file's bytes as lowercase hex."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_record(path: Path, payload: Mapping, *, smoke: bool) -> str:
    """Write ``payload`` once as a read-only JSON record and return its SHA-256.

    The record is the payload plus ``schema_version`` 1 and ``smoke``, which the
    payload may repeat with the same value but not contradict. Raises
    ``FileExistsError`` if ``path`` holds anything, a dangling symlink included,
    and ``ValueError`` for a NaN or infinity anywhere in the payload. Nothing is
    written in either case.
    """
    if not isinstance(smoke, bool):
        raise TypeError(f'smoke must be a bool, got {type(smoke).__name__}')
    path = Path(path)
    record = dict(payload)
    for key, value in (('schema_version', SCHEMA_VERSION), ('smoke', smoke)):
        if key in record and (record[key] != value or type(record[key]) is not type(value)):
            raise ValueError(f'{key} is set by write_record and cannot be {record[key]!r}')
        record[key] = value
    data = _dump(record)                      # fails on NaN before any file exists
    if os.path.lexists(path):
        raise FileExistsError(f'record already exists and is never overwritten: {path}')
    _atomic_write(path, data, 0o444)
    return hashlib.sha256(data).hexdigest()


def read_record(path: Path, *, expected_sha256: str | None = None, allow_smoke: bool) -> dict:
    """Read a record written by ``write_record``.

    Raises ``FileNotFoundError`` when it is absent, ``RecordMismatch`` when
    ``expected_sha256`` differs from the file's bytes, ``ValueError`` when the
    file is not a version-1 record or holds a non-finite number, and
    ``SmokeRecord`` when the record is smoke and ``allow_smoke`` is false. The
    hash is checked before anything else, on the same bytes that are parsed.
    """
    path = Path(path)
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise RecordMismatch(
            f'{path}: sha256 is {actual}, expected {expected_sha256}')
    try:
        record = _loads(data)
    except ValueError as error:
        raise ValueError(f'{path}: {error}') from error
    if (not isinstance(record, dict)
            or type(record.get('schema_version')) is not int
            or record['schema_version'] != SCHEMA_VERSION
            or not isinstance(record.get('smoke'), bool)):
        raise ValueError(f'{path}: not a version-{SCHEMA_VERSION} pipeline record')
    if record['smoke'] and not allow_smoke:
        raise SmokeRecord(f'{path}: a smoke record cannot be used as real input')
    return record


def move_aside(path: Path) -> Path:
    """Rename ``path`` to ``<name>.aborted-<YYYYmmdd-HHMMSS>``, local time, and return the new path.

    Works on files and directories and keeps everything inside. If that name is
    taken, which two moves in one second can do, ``-2``, ``-3`` and so on are
    added, so nothing is ever overwritten.
    """
    path = Path(path)
    if not os.path.lexists(path):
        raise FileNotFoundError(f'nothing to move aside: {path}')
    return _rename_with_tag(path, 'aborted')


# ---- run lock --------------------------------------------------------------

def _pid_alive(pid: int) -> bool:
    """True when ``pid`` exists. Signal 0 only checks, it delivers nothing."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True                           # it exists and belongs to someone else
    return True


def _read_holder(lock_path: Path) -> tuple:
    """``(pid, host)`` from the lock file, ``(None, None)`` when it cannot be read.

    Raises ``FileNotFoundError`` when the lock has gone. A holder that has just
    created the file may not have written it yet, so an unreadable file is read
    again a few times before it is called unreadable.
    """
    for attempt in range(_LOCK_READ_ATTEMPTS):
        raw = lock_path.read_bytes()
        try:
            info = json.loads(raw.decode('utf-8'))
            pid, host = info['pid'], info['host']
            if (type(pid) is int and 0 < pid <= _MAX_PID
                    and isinstance(host, str) and host):
                return pid, host
        except (ValueError, KeyError, TypeError):
            pass
        if attempt + 1 < _LOCK_READ_ATTEMPTS:
            time.sleep(_LOCK_READ_PAUSE_S)
    return None, None


class RunLock:
    """Holds ``run.lock`` in one run directory. Use ``acquire``, then ``release`` or ``with``."""

    def __init__(self, path: Path, token: str):
        self.path = path
        self._token = token
        self._released = False

    @classmethod
    def acquire(cls, run_dir: Path, *, break_stale: bool) -> 'RunLock':
        """Take the lock or raise.

        ``RunLocked(pid, host)`` when a live process here, or any process on
        another host, holds it. ``StaleLock`` when the holder here is dead or the
        file is unreadable, unless ``break_stale``, which moves the lock aside to
        ``run.lock.stale-<YYYYmmdd-HHMMSS>``, local time, and takes a new one.
        """
        lock_path = Path(run_dir) / LOCK_NAME
        host = socket.gethostname()
        for _ in range(_ACQUIRE_ATTEMPTS):
            try:
                return cls._create(lock_path, host)
            except FileExistsError:
                pass
            try:
                pid, holder_host = _read_holder(lock_path)
            except FileNotFoundError:
                continue                      # released between our create and our read
            if holder_host is not None and (holder_host != host or _pid_alive(pid)):
                raise RunLocked(pid, holder_host)
            if not break_stale:
                raise StaleLock(pid, holder_host)
            with suppress(FileNotFoundError):  # someone else already moved it
                _rename_with_tag(lock_path, 'stale')
        raise RuntimeError(f'could not take {lock_path}: it kept changing hands')

    @classmethod
    def _create(cls, lock_path: Path, host: str) -> 'RunLock':
        token = uuid.uuid4().hex
        body = json.dumps({
            'pid': os.getpid(),
            'host': host,
            'started': datetime.now().astimezone().isoformat(timespec='seconds'),
            'token': token,
        }, sort_keys=True, indent=2) + '\n'
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            _fsync_dir(lock_path.parent)
        except BaseException:
            with suppress(OSError):
                os.unlink(lock_path)          # never leave a lock behind that no one holds
            raise
        return cls(lock_path, token)

    def release(self) -> None:
        """Remove the lock if it is still ours. Releasing twice is harmless.

        A lock that now belongs to someone else is left in place and raises
        ``RuntimeError``, because a lock taken from under a live run means two
        orchestrators may have run.
        """
        if self._released:
            return
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            self._released = True
            return
        try:
            token = json.loads(raw.decode('utf-8')).get('token')
        except (ValueError, AttributeError):
            token = None
        if token != self._token:
            raise RuntimeError(f'{self.path} is no longer held by this process and was left in place')
        os.unlink(self.path)
        self._released = True
        _fsync_dir(self.path.parent)

    def __enter__(self) -> 'RunLock':
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False


# ---- manifest --------------------------------------------------------------

def _check_rel_path(rel_path) -> str:
    """A normalised relative POSIX path with no ``..``, so it stays under the root."""
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError(f'manifest path must be a non-empty string, got {rel_path!r}')
    parts = PurePosixPath(rel_path)
    if parts.is_absolute() or '..' in parts.parts or str(parts) != rel_path:
        raise ValueError(f'manifest path must be relative and normalised, got {rel_path!r}')
    return rel_path


class Manifest:
    """SHA-256 of each record by relative path, plus the frozen inputs. The one mutable file."""

    def __init__(self, path: Path, records: dict, inputs: dict):
        self.path = path
        self._records = records
        self._inputs = inputs

    @classmethod
    def load_or_create(cls, path: Path) -> 'Manifest':
        """Load the manifest at ``path``, or create an empty one on disk.

        A file that is not a valid manifest raises ``ValueError`` and is left as
        it is.
        """
        path = Path(path)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            manifest = cls(path, {}, {})
            manifest.save()
            return manifest
        try:
            data = _loads(raw)
        except ValueError as error:
            raise ValueError(f'{path}: {error}') from error
        if (not isinstance(data, dict)
                or type(data.get('schema_version')) is not int
                or data['schema_version'] != SCHEMA_VERSION
                or not isinstance(data.get('records'), dict)
                or not isinstance(data.get('inputs'), dict)):
            raise ValueError(f'{path}: not a version-{SCHEMA_VERSION} manifest')
        try:
            for rel_path, sha256 in data['records'].items():
                _check_rel_path(rel_path)
                if not _is_sha256(sha256):
                    raise ValueError(f'bad sha256 {sha256!r}')
        except ValueError as error:
            raise ValueError(f'{path}: {error}') from error
        return cls(path, dict(data['records']), dict(data['inputs']))

    def register(self, rel_path: str, sha256: str) -> None:
        """Record ``sha256`` for ``rel_path``. The same pair again is harmless.

        A different hash for a name already listed raises ``RecordMismatch``:
        records are written once, so a name does not change hash.
        """
        _check_rel_path(rel_path)
        if not _is_sha256(sha256):
            raise ValueError(f'sha256 must be 64 lowercase hex characters, got {sha256!r}')
        known = self._records.get(rel_path)
        if known is not None and known != sha256:
            raise RecordMismatch(
                f'{rel_path} is already registered with sha256 {known}, not {sha256}')
        self._records[rel_path] = sha256

    def sha256_of(self, rel_path: str) -> str | None:
        """The SHA-256 registered for ``rel_path``, or ``None`` when it is not registered.

        The path is checked the way ``register`` checks it, so an absolute or
        ``..`` path raises ``ValueError`` instead of looking up an entry.
        """
        _check_rel_path(rel_path)
        return self._records.get(rel_path)

    def set_inputs(self, name: str, value: Mapping) -> None:
        """Store a copy of ``value`` under ``name``, replacing any earlier value.

        ``value`` must be a mapping of finite JSON, else ``TypeError`` or
        ``ValueError``.
        """
        if not isinstance(name, str) or not name:
            raise ValueError(f'input name must be a non-empty string, got {name!r}')
        if not isinstance(value, Mapping):
            raise TypeError(f'inputs must be a mapping, got {type(value).__name__}')
        self._inputs[name] = _loads(_dump(dict(value)))

    def inputs(self, name: str) -> Mapping | None:
        """A copy of the inputs stored under ``name``, or ``None``."""
        return copy.deepcopy(self._inputs.get(name))

    def verify_all(self, root: Path) -> list[str]:
        """Check every registered record under ``root``. Returns one line per problem.

        Empty when every file is present and matches. Each line starts with the
        relative path. Sorted by path.
        """
        root = Path(root)
        problems = []
        for rel_path in sorted(self._records):
            expected = self._records[rel_path]
            try:
                actual = sha256_file(root / rel_path)
            except FileNotFoundError:
                problems.append(f'{rel_path}: missing')
                continue
            except OSError as error:
                problems.append(f'{rel_path}: unreadable, {type(error).__name__}')
                continue
            if actual != expected:
                problems.append(
                    f'{rel_path}: sha256 is {actual}, the manifest has {expected}')
        return problems

    def save(self) -> None:
        """Write the manifest by atomic replace. A failed save leaves the old file as it was."""
        data = _dump({
            'schema_version': SCHEMA_VERSION,
            'records': self._records,
            'inputs': self._inputs,
        })
        _atomic_write(self.path, data, 0o644)
