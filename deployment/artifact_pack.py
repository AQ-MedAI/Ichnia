# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Immutable, verified ZIP packs. Publication never deletes the source files.

Build on local disk; publish closed packs to shared storage. Callers must switch
readers and freeze source writers before invoking remove_verified_sources.
"""
from collections import OrderedDict
import fcntl
import threading
import time
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid
import zipfile

INDEX = '__pack_index_v1__.json'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_key(key):
    p = Path(key)
    if not key or p.is_absolute() or '..' in p.parts or str(p) != key or key == INDEX:
        raise ValueError('Unsafe pack key')
    return key


def build(root, keys, output):
    """Create one closed pack from a bounded batch; caller controls batch size."""
    root, output = Path(root).resolve(), Path(output)
    index = {}
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as z:
        for key in keys:
            safe_key(key)
            if key in index:
                raise ValueError('Duplicate key')
            source = root / key
            if source.is_symlink() or not source.resolve().is_relative_to(root):
                raise ValueError('Symlink/outside source')
            before = source.stat()
            data = source.read_bytes()
            after = source.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                    after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError('Source changed during read')
            index[key] = {'sha256': digest(data), 'size': len(data)}
            z.writestr(key, data)
            info = z.getinfo(key)
            index[key].update(header_offset=info.header_offset,
                              compressed_size=info.compress_size)
        z.writestr(INDEX, json.dumps({'version': 1, 'files': index}).encode())
    with output.open('rb') as f:
        os.fsync(f.fileno())
    verify(output)
    return index


def verify(path):
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read(INDEX))
        if meta['version'] != 1:
            raise ValueError('Unknown version')
        index = meta['files']
        names = z.namelist()
        if len(names) != len(set(names)) or set(names) != set(index) | {INDEX}:
            raise ValueError('Pack coverage mismatch')
        for key, entry in index.items():
            safe_key(key)
            info = z.getinfo(key)
            if (entry.get('header_offset', info.header_offset) != info.header_offset or
                    entry.get('compressed_size', info.compress_size) != info.compress_size):
                raise ValueError('Record offset/length mismatch')
            data = z.read(key)
            if len(data) != entry['size'] or digest(data) != entry['sha256']:
                raise ValueError('Record checksum mismatch')
        return index


def file_digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def publish(local_pack, shared_dir):
    """Return receipt only after close/readback. Not a artifact store receipt."""
    sha = file_digest(local_pack)
    shared_dir = Path(shared_dir)
    shared_dir.mkdir(parents=True, exist_ok=True)
    verify(local_pack)
    dest = shared_dir / (uuid.uuid4().hex + '.pack')
    partial = dest.with_suffix('.partial')
    with open(local_pack, 'rb') as src, partial.open('xb') as dst:
        shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
        dst.flush()
        os.fsync(dst.fileno())
    if file_digest(partial) != sha:
        raise ValueError('Shared readback mismatch; source preserved')
    verify(partial)
    os.replace(partial, dest)
    return {'path': str(dest), 'sha256': sha, 'shared_verified': True,
            'underlying_persistence_verified': False}


class LocalPackCache:
    """Bounded, rebuildable node-local cache, with one owner per directory.

    Never place this directory on a shared artifact store. Callers supply the SHA from a committed
    catalog, not one computed from an untrusted/possibly incomplete shared file.
    Open readers pin their packs. Oversized packs or all-pinned capacity fail
    explicitly. Index metadata is held in memory; no shared index mutations.
    """
    def __init__(self, directory, max_bytes):
        if max_bytes <= 0:
            raise ValueError('Cache budget must be positive')
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.owner = (self.root / '.owner.lock').open('a+b')
        try:
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.owner.close()
            raise
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.mutex = threading.RLock()
        self.capacity_changed = threading.Condition(self.mutex)
        self.capacity_wait_seconds = 60
        self.capacity_waits = 0
        self.closed = False
        # This dedicated directory is reconstructible. Drop interrupted copies.
        for p in self.root.glob('*.partial'):
            p.unlink()
        for p in self.root.glob('*.pack'):
            self.entries[p.stem] = {'path': p, 'size': p.stat().st_size,
                                    'index': None, 'pins': 0}
        self._make_room(0)

    def _make_room(self, incoming):
        if incoming > self.max_bytes:
            raise ValueError('Pack exceeds local cache budget')
        deadline = time.monotonic() + self.capacity_wait_seconds
        while sum(e['size'] for e in self.entries.values()) + incoming > self.max_bytes:
            victim = next((k for k, e in self.entries.items() if not e['pins']), None)
            if victim is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise BlockingIOError('Cache readers busy; retry without dropping state')
                self.capacity_waits += 1
                self.capacity_changed.wait(remaining)
                if self.closed:
                    raise RuntimeError('Cache closed')
                continue
            self.entries.pop(victim)['path'].unlink(missing_ok=True)

    def open(self, shared_path, expected_sha256):
        if (len(expected_sha256) != 64 or
                any(c not in '0123456789abcdef' for c in expected_sha256)):
            raise ValueError('Invalid expected SHA256')
        if str(shared_path).endswith('.partial'):
            raise ValueError('Unpublished pack')
        with self.mutex:
            if self.closed:
                raise RuntimeError('Cache closed')
            key = expected_sha256
            if key not in self.entries:
                source = Path(shared_path)
                size = source.stat().st_size
                self._make_room(size)
                partial = self.root / (key + '.partial')
                target = self.root / (key + '.pack')
                try:
                    with source.open('rb') as src, partial.open('xb') as dst:
                        copied = 0
                        while True:
                            block = src.read(8 * 1024 * 1024)
                            if not block:
                                break
                            copied += len(block)
                            if copied > size:
                                raise ValueError('Source grew during copy')
                            dst.write(block)
                    if copied != size or file_digest(partial) != key:
                        raise ValueError('Downloaded pack checksum mismatch')
                    index = verify(partial)
                    os.replace(partial, target)
                    self.entries[key] = {'path': target, 'size': size,
                                         'index': index, 'pins': 0}
                finally:
                    partial.unlink(missing_ok=True)
            entry = self.entries[key]
            if entry['index'] is None:
                if file_digest(entry['path']) != key:
                    self.entries.pop(key)['path'].unlink()
                    raise ValueError('Local cache checksum mismatch')
                entry['index'] = verify(entry['path'])
            self.entries.move_to_end(key)
            def release():
                with self.mutex:
                    entry['pins'] -= 1
                    self.capacity_changed.notify_all()
            reader = Reader(entry['path'], _verified_index=entry['index'], _on_close=release)
            entry['pins'] += 1
            return reader

    def close(self):
        with self.mutex:
            if any(e['pins'] for e in self.entries.values()):
                raise RuntimeError('Close readers before closing cache')
            if not self.closed:
                self.owner.close()
                self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Reader:
    """Reads a verified local pack; shared packs are downloaded as whole files."""
    def __init__(self, path, *, _verified_index=None, _on_close=None):
        if str(path).endswith('.partial'):
            raise ValueError('Unpublished pack')
        self.index = verify(path) if _verified_index is None else _verified_index
        self.archive = zipfile.ZipFile(path)
        self._on_close = _on_close
        self._closed = False

    def read(self, key):
        entry = self.index[safe_key(key)]
        data = self.archive.read(key)
        if len(data) != entry['size'] or digest(data) != entry['sha256']:
            raise ValueError('Read checksum mismatch')
        return data

    def close(self):
        if not self._closed:
            self.archive.close()
            self._closed = True
            if self._on_close:
                self._on_close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def remove_verified_sources(root, pack, *, writers_frozen=False,
                            readers_switched=False, persistence_verified=False):
    """Offline cleanup only. No flag defaults to permission to delete."""
    if not (writers_frozen and readers_switched and persistence_verified):
        raise ValueError('Migration gates incomplete')
    index = verify(pack)
    root = Path(root).resolve()
    removed = []
    candidates = []
    for key, entry in index.items():
        p = root / safe_key(key)
        if p.is_symlink() or not p.resolve().is_relative_to(root):
            raise ValueError('Unsafe source')
        if not p.exists():
            continue
        if file_digest(p) != entry['sha256']:
            raise ValueError('Source changed; refusing deletion')
        candidates.append((key, p, entry))
    for key, p, entry in candidates:
        # Writers must stay frozen throughout; recheck just before unlink.
        if p.is_symlink() or not p.resolve().is_relative_to(root) or file_digest(p) != entry['sha256']:
            raise ValueError('Source changed; refusing deletion')
        p.unlink()
        removed.append(key)
    return removed
