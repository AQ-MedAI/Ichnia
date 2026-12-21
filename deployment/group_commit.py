# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Single-owner immutable-pack service. ACK means shared verified, never UFS durable.

Deploy exactly one service for a catalog root; clients on all workers use that
endpoint. Its local lock is NOT a cross-host lease. Do not start a replacement
until the old owner is fenced. Packs are their own commit/catalog records: no
per-record pointer files, no shared append, no catalog directory scan per GET.
"""
import argparse
import base64
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import artifact_pack as core


class Pending:
    def __init__(self, namespace, key, data, immutable):
        self.namespace, self.key, self.data = namespace, key, data
        self.immutable = immutable
        self.sha256 = core.digest(data)
        self.done = threading.Event()
        self.receipt = self.error = None


class Store:
    def __init__(self, *args, **kwargs):
        try:
            self._initialize(*args, **kwargs)
        except BaseException:
            cache = getattr(self, 'cache', None)
            if cache is not None:
                cache.close()
            owner = getattr(self, 'lock_file', None)
            if owner is not None:
                owner.close()
            raise

    def _initialize(self, shared, local, *, wait_seconds=2, target_bytes=256 << 20,
                 pending_bytes=512 << 20, cache_bytes=2 << 30, catalogs=(),
                 expected_sequence=None):
        if not 0 < wait_seconds <= 30:
            raise ValueError('Invalid group delay')
        self.shared, self.local = Path(shared), Path(local)
        if self.shared.resolve() == self.local.resolve():
            raise ValueError('Local staging must not be shared catalog')
        self.shared.mkdir(parents=True, exist_ok=True)
        self.local.mkdir(parents=True, exist_ok=True)
        self.lock_file = (self.local / 'owner.lock').open('a+b')
        fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.cache = core.LocalPackCache(self.local / 'cache', cache_bytes)
        self.wait_seconds, self.target_bytes, self.capacity = wait_seconds, target_bytes, pending_bytes
        self.lock, self.queue = threading.RLock(), queue.Queue()
        self.latest, self.pending = {}, {}
        self.seq, self.queued_bytes, self.fatal = 0, 0, None
        self.stopping = False
        restart_marker = self.shared / 'SERVICE_CREATED.json'
        if restart_marker.exists() and expected_sequence is None:
            raise ValueError('Restart requires fenced owner and independently confirmed expected_sequence; listing alone is not completeness evidence')
        if not restart_marker.exists():
            # One lifecycle marker, not a per-record/per-batch small file. Never
            # treat a missing directory listing as proof that this is a new run.
            with restart_marker.open('x') as f:
                json.dump(dict(schema=1, created=time.time()), f)
                f.flush()
                os.fsync(f.fileno())
        sequences = set()
        # Read-only migration catalogs form sequence zero. Future commits take
        # priority; validation occurs on first read using the pack SHA receipt.
        for catalog_path in catalogs:
            catalog = json.loads(Path(catalog_path).read_text())
            if catalog.get('version') != 1:
                raise ValueError('Unsupported migration catalog')
            namespace = catalog['namespace']
            for key, entry in catalog['records'].items():
                self.validate(namespace, key)
                meta = dict(namespace=namespace, key=key, sequence=0, entry=key,
                            sha256=entry.get('record_sha256', entry.get('sha256')),
                            pack_path=entry['pack'], pack_sha256=entry['pack_sha256'])
                old = self.latest.get((namespace, key))
                if old and old['sha256'] != meta['sha256']:
                    raise ValueError('Conflicting migration records')
                self.latest[(namespace, key)] = meta
        # Restart only: discover closed packs and rebuild the disposable index.
        # Corruption is fatal rather than silently rolling back acknowledged data.
        for path in self.shared.glob('*.pack'):
            sha = core.file_digest(path)
            with self.cache.open(path, sha) as reader:
                if 'batch.json' not in reader.index:
                    raise ValueError('Unexpected pack in dedicated service catalog')
                batch = json.loads(reader.read('batch.json'))
                if batch.get('schema') != 1:
                    raise ValueError('Unsupported commit schema')
                for meta in batch['records']:
                    key = (meta['namespace'], meta['key'])
                    data = reader.read(meta['entry'])
                    if core.digest(data) != meta['sha256']:
                        raise ValueError('Invalid commit record SHA')
                    seq = meta['sequence']
                    if seq in sequences:
                        raise ValueError('Duplicate writer sequence; fence owners')
                    sequences.add(seq)
                    self.seq = max(self.seq, seq)
                    old = self.latest.get(key)
                    if old and old['sequence'] == seq:
                        raise ValueError('Conflicting writer sequence; fence owners')
                    if not old or old['sequence'] < seq:
                        self.latest[key] = dict(meta, pack_path=str(path), pack_sha256=sha)
        if expected_sequence is not None and self.seq < expected_sequence:
            raise ValueError('Catalog visibility incomplete: expected acknowledged sequence is missing')
        if sequences and sequences != set(range(1, self.seq + 1)):
            raise ValueError('Catalog visibility incomplete: sequence gap')
        self.thread = threading.Thread(target=self._writer, name='pack-group-writer', daemon=True)
        self.thread.start()

    @staticmethod
    def validate(namespace, key):
        if not isinstance(namespace, str) or not namespace or len(namespace) > 512:
            raise ValueError('Invalid namespace')
        if not isinstance(key, str) or not key or len(key) > 8192:
            raise ValueError('Invalid key')

    @staticmethod
    def receipt(meta):
        return {k: meta[k] for k in ('namespace', 'key', 'sequence', 'sha256', 'pack_path', 'pack_sha256')} | {
            'record_sha256': meta['sha256'],
            'shared_verified': True, 'underlying_persistence_verified': False}

    def get(self, namespace, key):
        self.validate(namespace, key)
        with self.lock:
            meta = self.latest.get((namespace, key))
            if meta is None:
                return None
            meta = dict(meta)
        with self.cache.open(meta['pack_path'], meta['pack_sha256']) as reader:
            data = reader.read(meta['entry'])
        if core.digest(data) != meta['sha256']:
            raise ValueError('Value SHA mismatch')
        return data, self.receipt(meta)

    def put(self, namespace, key, data, *, immutable=False, timeout=300):
        self.validate(namespace, key)
        if not isinstance(data, bytes):
            raise TypeError('bytes required')
        k = namespace, key
        sha = core.digest(data)
        with self.lock:
            if self.fatal or self.stopping:
                raise RuntimeError(self.fatal or 'Writer stopping')
            old = self.latest.get(k)
            if old and old['sha256'] == sha:
                # Imported manifests are not evidence of readable pack bytes.
                # Verify before reusing a commit acknowledgement.
                self.get(namespace, key)
                return self.receipt(old)
            if old and immutable:
                raise ValueError('Immutable record conflict')
            pending = self.pending.get(k)
            if pending and pending.sha256 != sha:
                raise ValueError('Concurrent update for same key; serialize owner')
            if pending is None:
                if self.queued_bytes + len(data) > self.capacity:
                    raise BlockingIOError('Pending capacity exceeded; retry without dropping round')
                pending = Pending(namespace, key, data, immutable)
                self.pending[k] = pending
                self.queued_bytes += len(data)
                self.queue.put(pending)
        if not pending.done.wait(timeout):
            raise TimeoutError('Commit not acknowledged; outcome unknown, GET before retry')
        if pending.error:
            raise RuntimeError(pending.error)
        return pending.receipt

    def _writer(self):
        while True:
            first = self.queue.get()
            if first is None:
                return
            batch, size = [first], len(first.data)
            deadline = time.monotonic() + self.wait_seconds
            while size < self.target_bytes:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = self.queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if item is None:
                    self.queue.put(None)
                    break
                batch.append(item)
                size += len(item.data)
            stage = self.local / ('stage-' + uuid.uuid4().hex)
            stage.mkdir()
            output = stage / 'commit.pack'
            try:
                records, keys = [], []
                for item in batch:
                    self.seq += 1
                    name = 'data-' + str(self.seq)
                    (stage / name).write_bytes(item.data)
                    keys.append(name)
                    records.append(dict(namespace=item.namespace, key=item.key, sequence=self.seq,
                                        sha256=item.sha256, entry=name))
                (stage / 'batch.json').write_text(json.dumps(dict(schema=1, records=records)))
                core.build(stage, keys + ['batch.json'], output)
                published = core.publish(output, self.shared)
                # Reopen published final name before advertising a commit. The
                # publisher already checked the shared copy's bytes and records.
                with self.cache.open(published['path'], published['sha256']) as reader:
                    if json.loads(reader.read('batch.json'))['records'] != records:
                        raise ValueError('Published catalog readback mismatch')
                with self.lock:
                    for item, meta in zip(batch, records):
                        meta.update(pack_path=published['path'], pack_sha256=published['sha256'])
                        self.latest[(item.namespace, item.key)] = meta
                        item.receipt = self.receipt(meta)
                shutil.rmtree(stage)
            except Exception as exc:
                # Preserve staging and previous shared state. Do not silently
                # restart a failed publisher or advertise local acceptance.
                with self.lock:
                    self.fatal = type(exc).__name__ + ': ' + str(exc)
                    for item in batch:
                        item.error = self.fatal
            finally:
                with self.lock:
                    for item in batch:
                        self.pending.pop((item.namespace, item.key), None)
                        self.queued_bytes -= len(item.data)
                        item.done.set()
            if self.fatal:
                while True:
                    try:
                        item = self.queue.get_nowait()
                    except queue.Empty:
                        return
                    if item is not None:
                        with self.lock:
                            item.error = self.fatal
                            self.pending.pop((item.namespace, item.key), None)
                            self.queued_bytes -= len(item.data)
                            item.done.set()

    def close(self):
        with self.lock:
            self.stopping = True
        self.queue.put(None)
        self.thread.join()
        self.cache.close()
        self.lock_file.close()
        return dict(sequence=max((m['sequence'] for m in self.latest.values()), default=0),
                    assigned_sequence=self.seq, queued_bytes=self.queued_bytes,
                    pending=len(self.pending), fatal=self.fatal,
                    shared_verified=self.fatal is None,
                    underlying_persistence_verified=False)


def handler(store, token):
    # Admission happens BEFORE reading JSON/base64 into memory. Queue byte bounds
    # alone are too late with ThreadingHTTPServer and large checkpoint bodies.
    # A PUT holds its slot until shared commit. Never let those waiters starve
    # GETs required by checkpoint recovery and normal task progression.
    read_admissions = threading.BoundedSemaphore(16)
    write_admissions = threading.BoundedSemaphore(32)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Request bodies/credentials never go into access logs.

        def do_GET(self):
            if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + token):
                self.send_error(403)
                return
            if self.path not in ('/health', '/status'):
                self.send_error(404)
                return
            with store.lock:
                status = dict(healthy=not store.fatal and not store.stopping,
                    read_admission_limit=16, write_admission_limit=32,
                    sequence=max((m['sequence'] for m in store.latest.values()), default=0),
                    records=len(store.latest), pending_records=len(store.pending),
                    pending_bytes=store.queued_bytes, fatal=store.fatal,
                    underlying_persistence_verified=False)
            body = json.dumps(status).encode()
            self.send_response(200 if status['healthy'] else 503)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + token):
                self.send_error(403)
                return
            admissions = read_admissions if self.path == '/get' else write_admissions
            if not admissions.acquire(timeout=90):
                self.send_error(429, 'Request admission full; retry without discarding state')
                self.close_connection = True
                return
            try:
                self.connection.settimeout(330)
                self._request()
            finally:
                admissions.release()

        def _request(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if self.path == '/get' and length > 32768:
                    raise ValueError('GET metadata body too large')
                if not 0 < length <= 192 << 20:
                    raise ValueError('Invalid body length')
                request = json.loads(self.rfile.read(length))
                ns, key = request['namespace'], request['key']
                if self.path == '/get':
                    result = store.get(ns, key)
                    response = dict(found=False) if result is None else dict(
                        found=True, data_b64=base64.b64encode(result[0]).decode(), receipt=result[1])
                elif self.path == '/put':
                    data = base64.b64decode(request['data_b64'], validate=True)
                    receipt = store.put(ns, key, data, immutable=bool(request.get('immutable', False)))
                    response = dict(receipt=receipt)
                else:
                    self.send_error(404)
                    return
                status = 200
            except BlockingIOError as exc:
                status, response = 429, dict(error=str(exc))
            except ValueError as exc:
                status, response = 409, dict(error=str(exc))
            except Exception as exc:
                status, response = 503, dict(error=type(exc).__name__ + ': ' + str(exc))
            body = json.dumps(response).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shared', required=True)
    p.add_argument('--local', required=True)
    p.add_argument('--token-file', required=True)
    p.add_argument('--bind', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8429)
    p.add_argument('--delay', type=float, default=2)
    p.add_argument('--catalog', action='append', default=[])
    p.add_argument('--expected-sequence', type=int)
    args = p.parse_args()
    token = Path(args.token_file).read_text().strip()
    if len(token) < 24:
        raise ValueError('Service credential must have at least 24 characters')
    closing_path = Path(args.local) / 'closed-watermark.json'
    expected = args.expected_sequence
    if expected is None and closing_path.exists():
        closed = json.loads(closing_path.read_text())
        if closed['shared'] != str(Path(args.shared).absolute()) or closed.get('pending') != 0:
            raise ValueError('Invalid clean-close watermark')
        expected = closed['sequence']
    store = Store(args.shared, args.local, wait_seconds=args.delay, catalogs=args.catalog,
                  expected_sequence=expected)
    # A future unclean exit must not reuse an older clean-close receipt.
    closing_path.unlink(missing_ok=True)
    server = ThreadingHTTPServer((args.bind, args.port), handler(store, token))
    server.daemon_threads = True
    def terminate(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        receipt = store.close()
        receipt.update(shared=str(Path(args.shared).absolute()), at=time.time(), event='writer_closed')
        with closing_path.open('w') as f:
            json.dump(receipt, f)
            f.flush()
            os.fsync(f.fileno())
        # Controller must archive this watermark before moving service to a
        # different host. It is not itself a artifact-store persistence receipt.
        print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
