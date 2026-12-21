# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Prepared v2 control/log adapters; not imported by the frozen candidate.

Backend contract: pack_io.PackService.get(root,path)->bytes|None and
put(root,path,bytes,immutable=False)->shared-verified receipt. All logical paths
are mapped to records; no shared open/append/rename or per-event file creation.
"""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import threading
import time


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode()


class Records:
    """Explicit read/write adapter; do NOT globally monkeypatch pathlib/open."""
    def __init__(self, root, backend):
        self.root, self.backend = Path(root), backend

    def read_bytes(self, path, *, legacy=False):
        path = Path(path)
        path.relative_to(self.root)
        data = self.backend.get(self.root, path)
        if data is None and legacy and path.exists():
            if path.is_symlink():
                raise ValueError('Legacy record symlink rejected')
            return path.read_bytes()
        return data

    def read_json(self, path, *, legacy=False):
        data = self.read_bytes(path, legacy=legacy)
        return None if data is None else json.loads(data)

    def exists(self, path):
        return self.read_bytes(path) is not None

    def put_json(self, path, value, *, immutable=False):
        path = Path(path)
        path.relative_to(self.root)
        data = encoded(value)
        receipt = self.backend.put(self.root, path, data, immutable=immutable)
        if receipt.get('shared_verified') is not True or receipt.get('record_sha256') != hashlib.sha256(data).hexdigest():
            raise OSError('Control record not shared-committed')
        return receipt


class StatusCoalescer:
    """Keep 2-second status in RAM; publish newest snapshot at most every 30s.

No claims/answers/checkpoints may use this lossy status-only path. UI can read
snapshot() from a compute-node HTTP handler for current status without artifact-store IO.
"""
    def __init__(self, records, path, *, interval=30, clock=time.monotonic):
        if interval < 1:
            raise ValueError('Invalid snapshot interval')
        self.records, self.path = records, Path(path)
        self.interval, self.clock = interval, clock
        self.current, self.received, self.committed = None, 0, 0
        self.last = -float('inf')
        self.lock = threading.RLock()

    def update(self, value):
        with self.lock:
            self.current = json.loads(encoded(value))
            self.received += 1
            return self.flush() if self.clock() - self.last >= self.interval else None

    def snapshot(self):
        with self.lock:
            return dict(status=self.current, accepted_watermark=self.received,
                        shared_watermark=self.committed, underlying_persisted_watermark=None)

    def flush(self):
        with self.lock:
            if self.received == self.committed:
                return None
            receipt = self.records.put_json(self.path, dict(status=self.current,
                accepted_watermark=self.received, shared_watermark=self.received,
                underlying_persisted_watermark=None))
            self.committed, self.last = self.received, self.clock()
            return receipt


class LocalJournal:
    """Bounded node-local WAL → immutable compressed segments → shared head.

append acknowledges node-local fsync only. flush acknowledges shared segment and
head. Round checkpoint/final answer code MUST flush first; never infer durability
from append return. Single writer ownership must also be enforced by task claim.
"""
    def __init__(self, *args, **kwargs):
        try:
            self._initialize(*args, **kwargs)
        except BaseException:
            owner = getattr(self, 'owner', None)
            if owner is not None:
                owner.close()
            raise

    def _initialize(self, records, stream, local, *, max_bytes=64 << 20):
        self.records, self.stream, self.local = records, Path(stream), Path(local)
        if max_bytes <= 0:
            raise ValueError('Invalid WAL limit')
        if self.local == self.records.root or self.records.root in self.local.parents:
            raise ValueError('Journal WAL must be node-local, outside shared root')
        self.local.mkdir(parents=True, exist_ok=True)
        self.owner = (self.local / 'owner.lock').open('a+b')
        fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_path = self.local / 'identity.json'
        identity = dict(root=str(records.root.absolute()), stream=str(self.stream.absolute()))
        if identity_path.exists():
            if json.loads(identity_path.read_bytes()) != identity:
                raise ValueError('Journal local identity mismatch')
        else:
            with identity_path.open('xb') as f:
                f.write(encoded(identity))
                f.flush()
                os.fsync(f.fileno())
        self.lock, self.max_bytes = threading.RLock(), max_bytes
        self.wal = self.local / 'pending.jsonl'
        self.head_path = self.stream / 'head.json'
        self.head = records.read_json(self.head_path, legacy=False)
        self.shared = 0 if self.head is None else self.head['last']
        self.pending, self.byte_count = [], 0
        if self.wal.exists():
            lines = self.wal.read_bytes().splitlines(keepends=True)
            for line in lines:
                if not line.endswith(b'\n'):
                    # Not fsync-acknowledged append; keep evidence for diagnosis.
                    raise ValueError('Incomplete local WAL tail; preserve file and reconcile')
                row = json.loads(line)
                if row['seq'] <= self.shared:
                    continue
                expected = self.shared + len(self.pending) + 1
                if row['seq'] != expected:
                    raise ValueError('Local WAL sequence gap')
                self.pending.append(row)
                self.byte_count += len(line)
        self.accepted = self.shared + len(self.pending)
        if self.byte_count > max_bytes:
            raise ValueError('Recovered WAL exceeds limit; flush with explicit larger bound')

    def append(self, value):
        with self.lock:
            row = dict(seq=self.accepted + 1, value=value)
            line = encoded(row) + b'\n'
            if len(line) > self.max_bytes:
                raise ValueError('Single record exceeds WAL bound')
            if self.byte_count + len(line) > self.max_bytes:
                self.flush()
            with self.wal.open('ab') as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            self.pending.append(row)
            self.accepted = row['seq']
            self.byte_count += len(line)
            return self.watermarks()

    def watermarks(self):
        return dict(accepted=self.accepted, shared_committed=self.shared,
                    underlying_persisted=None, pending_bytes=self.byte_count)

    def flush(self):
        with self.lock:
            if not self.pending:
                return self.watermarks()
            envelope = dict(schema=1, previous=self.head, records=self.pending)
            body = gzip.compress(encoded(envelope), compresslevel=1, mtime=0)
            sha = hashlib.sha256(body).hexdigest()
            first, last = self.pending[0]['seq'], self.pending[-1]['seq']
            path = self.stream / 'segments' / f'{first}-{last}-{sha}.jsonl.gz'
            expected_head = dict(schema=1, key=str(path.relative_to(self.records.root)),
                                 sha256=sha, first=first, last=last, count=len(self.pending))
            current = self.records.read_json(self.head_path, legacy=False)
            if current != self.head and current != expected_head:
                raise ValueError('Stream head changed; fence duplicate writers')
            if current != expected_head:
                receipt = self.records.backend.put(self.records.root, path, body, immutable=True)
                if not receipt.get('shared_verified') or receipt.get('record_sha256') != sha:
                    raise OSError('Segment not shared-committed')
                self.records.put_json(self.head_path, expected_head)
            self.head, self.shared = expected_head, last
            self.pending, self.byte_count = [], 0
            # Reclaim local WAL only after the head was committed. If a process
            # dies before replacement, startup drops already-shared sequence IDs.
            temp = self.wal.with_suffix('.tmp')
            with temp.open('wb') as f:
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, self.wal)
            return self.watermarks()

    def close(self, *, flush=True):
        try:
            return self.flush() if flush else self.watermarks()
        finally:
            self.owner.close()


def journal_records(records, stream):
    """Reader adapter for auditors/exporters. Verify chain before yielding."""
    head = records.read_json(Path(stream) / 'head.json', legacy=False)
    refs, seen, next_first = [], set(), None
    while head is not None:
        key = head['key']
        if key in seen or Path(key).is_absolute() or '..' in Path(key).parts:
            raise ValueError('Invalid/cyclic journal chain')
        seen.add(key)
        body = records.read_bytes(records.root / key, legacy=False)
        if body is None or hashlib.sha256(body).hexdigest() != head['sha256']:
            raise ValueError('Missing/corrupt journal segment')
        envelope = json.loads(gzip.decompress(body))
        seqs = [row['seq'] for row in envelope['records']]
        if envelope.get('schema') != 1 or seqs != list(range(head['first'], head['last'] + 1)):
            raise ValueError('Journal segment sequence mismatch')
        if next_first is not None and head['last'] + 1 != next_first:
            raise ValueError('Journal chain sequence gap')
        next_first = head['first']
        refs.append((key, head['sha256']))
        head = envelope['previous']
    if refs and next_first != 1:
        raise ValueError('Journal origin missing')
    for key, sha in reversed(refs):
        body = records.read_bytes(records.root / key, legacy=False)
        if body is None or hashlib.sha256(body).hexdigest() != sha:
            raise ValueError('Journal changed during export')
        for row in json.loads(gzip.decompress(body))['records']:
            yield row
