# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Prepared replacement for claim_worker.publish_tree, with explicit readers.

Must be introduced in a new release together with judge/export read adapters.
This never recreates a shared directory full of request/trace/config files.
"""
import hashlib
import json
from pathlib import Path
import tempfile

import artifact_pack as core

MANIFEST = 'artifact-manifest.json'
BENCHMARK = 'run/run_1/benchmark_results.jsonl'


def publish_result_tree(source, logical_target, shared_packs, local_staging, records,
                        *, writers_frozen=False, target_bytes=256 << 20):
    if not writers_frozen:
        raise ValueError('Result writer must exit/close all files before publish')
    source, logical_target = Path(source), Path(logical_target)
    if not (source / 'COMPLETED').is_file() or not (source / BENCHMARK).is_file():
        raise ValueError('Final result/COMPLETED missing; no completion receipt')
    files = []
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('Result tree symlinks are not publishable')
        if path.is_file():
            files.append((path.relative_to(source).as_posix(), path.stat().st_size))
    source_shas = {key: core.file_digest(source / key) for key, size in files}
    Path(local_staging).mkdir(parents=True, exist_ok=True)
    manifest_path = logical_target / MANIFEST
    old = records.read_json(manifest_path, legacy=False)
    if old is not None:
        if {k: v['sha256'] for k, v in old['records'].items()} != source_shas:
            raise ValueError('Different final result already published; refuse overwrite')
        with tempfile.TemporaryDirectory(prefix='verify-existing-', dir=local_staging) as verify_dir:
            with core.LocalPackCache(verify_dir, max(2 << 30, target_bytes * 2)) as cache:
                for key, entry in old['records'].items():
                    with cache.open(entry['pack'], entry['pack_sha256']) as reader:
                        if core.digest(reader.read(key)) != source_shas[key]:
                            raise ValueError('Existing artifact is no longer valid')
        return old
    manifest = dict(schema=1, result_path=str(logical_target), records={},
                    source_sha256=source_shas[BENCHMARK], shared_verified=True,
                    underlying_persistence_verified=False)
    with tempfile.TemporaryDirectory(prefix='result-pack-', dir=local_staging) as stage:
        batches, current, size = [], [], 0
        for key, length in files:
            if current and size + length > target_bytes:
                batches.append(current)
                current, size = [], 0
            current.append(key)
            size += length
        if current:
            batches.append(current)
        for index, keys in enumerate(batches):
            local = Path(stage) / f'result-{index}.pack'
            checked = core.build(source, keys, local)
            for key, meta in checked.items():
                if meta['sha256'] != source_shas[key]:
                    raise ValueError('Source changed since frozen inventory')
            published = core.publish(local, shared_packs)
            for key, meta in checked.items():
                manifest['records'][key] = dict(sha256=meta['sha256'], size=meta['size'],
                    pack=published['path'], pack_sha256=published['sha256'])
    if set(manifest['records']) != set(source_shas):
        raise ValueError('Result pack coverage mismatch')
    # Final index ACK is the completion boundary. Failure leaves original local
    # tree and published packs intact; no completion receipt may be emitted.
    records.put_json(manifest_path, manifest, immutable=True)
    return manifest


def read_artifact(logical_target, relative_key, records, cache, *, legacy=True):
    target = Path(logical_target)
    key = core.safe_key(relative_key)
    manifest = records.read_json(target / MANIFEST, legacy=False)
    if manifest is None:
        old = target / key
        if legacy and old.is_file() and not old.is_symlink():
            return old.read_bytes()
        raise FileNotFoundError('No committed artifact manifest')
    if manifest.get('schema') != 1 or manifest.get('result_path') != str(target):
        raise ValueError('Artifact identity mismatch')
    entry = manifest['records'][key]
    with cache.open(entry['pack'], entry['pack_sha256']) as reader:
        body = reader.read(key)
    if len(body) != entry['size'] or hashlib.sha256(body).hexdigest() != entry['sha256']:
        raise ValueError('Artifact checksum mismatch')
    if key == BENCHMARK and hashlib.sha256(body).hexdigest() != manifest['source_sha256']:
        raise ValueError('Judge source binding mismatch')
    return body
