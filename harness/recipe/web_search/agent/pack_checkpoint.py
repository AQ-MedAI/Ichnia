# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Storage-only LoopCheckpoint adapter; frozen run identity remains mandatory.

Install beside turn_checkpoint.py in a NEW harness release. Append:
    from .pack_checkpoint import adapt
    LoopCheckpoint = adapt(LoopCheckpoint, globals())

The release fingerprint changes; claim_worker must authorize the exact previous
release through its existing checkpoint_migration gate. Never edit live code.
"""
import gzip
import hashlib
import json
from pathlib import Path
import os
import time


def adapt(Legacy, symbols, backend=None):
    if backend is None:
        from agentic.tools.web_search.pack_io import backend

    class PackedCheckpoint(Legacy):
        def _storage(self):
            return None if self.root is None else backend(self.root.parent)

        def _get(self, storage, path):
            data = storage.get(self.root.parent, path)
            # Only genuine absence permits old-format fallback. Transport,
            # checksum and identity failures must remain failures.
            if data is None and path.exists():
                data = path.read_bytes()
            return data

        def load(self, runtime, orchestrator):
            storage = self._storage()
            if storage is None:
                return super().load(runtime, orchestrator)
            data = self._get(storage, self.root / 'committed-state.json.gz')
            if data is None:
                raw = self._get(storage, self.root / 'latest.json')
                if raw is None:
                    return None
                pointer = json.loads(raw)
                filename = pointer['file']
                if Path(filename).name != filename:
                    raise ValueError('Invalid checkpoint filename')
                data = self._get(storage, self.root / filename)
                if data is None or hashlib.sha256(data).hexdigest() != pointer['sha256']:
                    raise ValueError('Corrupt or missing legacy checkpoint')
            envelope = json.loads(gzip.decompress(data))
            migrated_from = None
            if envelope['identity'] != self.identity:
                previous = os.environ.get('DEEPSEARCH_CHECKPOINT_PREVIOUS_IDENTITY')
                if not previous or envelope['identity'] != dict(self.identity, release=previous):
                    raise ValueError('Checkpoint identity mismatch')
                migrated_from = previous
            state = symbols['unpack'](envelope['state'])
            runtime.__dict__.update(state['runtime'])
            runtime._visible_context.__dict__.update(state['tracker'])
            runtime._context_budget = runtime._build_context_budget_estimator()
            orchestrator._restore_attempt_mutable_state(state['attempt'])
            manager = orchestrator._context_compression_manager
            if state['compression'] is not None:
                if manager is None:
                    raise ValueError('Missing compression manager')
                manager._previous_summary, manager._last_trigger_turn = state['compression']
            caches = symbols['RAW_CACHES']
            if len(state['raw_caches']) != len(caches):
                raise ValueError('Raw cache topology mismatch')
            for cache, saved in zip(caches, state['raw_caches']):
                cache.__dict__.update(saved)
            # Same proof as legacy last-resume, now a record in a group pack.
            storage.put(self.root.parent, self.root / 'last-resume.json', json.dumps(dict(
                time=time.time(), turn=state['loop']['effective_turn_count'],
                release=self.identity['release'], migrated_from=migrated_from,
                storage='pack-v1')).encode())
            return state['loop']

        def save(self, runtime, orchestrator, values):
            storage = self._storage()
            if storage is None:
                return super().save(runtime, orchestrator, values)
            manager = orchestrator._context_compression_manager
            state = {
                'runtime': {k: v for k, v in runtime.__dict__.items()
                            if k not in symbols['RUNTIME_EXCLUDE']},
                'tracker': {k: v for k, v in runtime._visible_context.__dict__.items()
                            if k != '_estimate_tokens'},
                'attempt': orchestrator._snapshot_attempt_mutable_state(),
                'compression': None if manager is None else [manager._previous_summary, manager._last_trigger_turn],
                'raw_caches': [{k: v for k, v in c.__dict__.items() if k != '_lock'}
                               for c in symbols['RAW_CACHES']],
                'loop': {k: values[k] for k in symbols['LOOP_KEYS'] if k in values}}
            data = gzip.compress(json.dumps(dict(identity=self.identity, state=symbols['pack'](state)),
                ensure_ascii=False, allow_nan=False).encode(), compresslevel=1)
            # No latest.json write, no directory creation, no local-only ACK.
            # Documents referenced in state must already have been synchronously
            # committed by the document adapter before this call is reached.
            self.last_commit_receipt = storage.put(self.root.parent,
                self.root / 'committed-state.json.gz', data)

    return PackedCheckpoint
