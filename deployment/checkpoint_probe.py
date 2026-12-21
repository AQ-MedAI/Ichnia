# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Read pack or legacy checkpoint proof without globbing per-task directories."""
import gzip
import hashlib
import json
from pathlib import Path


def _field(packed, key):
    if not isinstance(packed, dict) or packed.get('type') != 'dict':
        raise ValueError('Expected packed dictionary')
    values = [v for k, v in packed['value'] if k == key]
    if len(values) != 1:
        raise ValueError('Missing/duplicate packed field ' + key)
    return values[0]


def read_point(unit_root, task_id):
    from agentic.tools.web_search.pack_io import backend
    unit_root = Path(unit_root)
    root = unit_root / hashlib.sha256(task_id.encode()).hexdigest()
    storage = backend(unit_root)
    def read(path):
        data = None if storage is None else storage.get(unit_root, path)
        return path.read_bytes() if data is None and path.exists() else data
    raw = read(root / 'committed-state.json.gz')
    source = 'pack-state'
    if raw is None:
        pointer_raw = read(root / 'latest.json')
        if pointer_raw is None:
            return None
        pointer = json.loads(pointer_raw)
        name = pointer['file']
        if Path(name).name != name:
            raise ValueError('Invalid checkpoint filename')
        raw = read(root / name)
        if raw is None or hashlib.sha256(raw).hexdigest() != pointer['sha256']:
            raise ValueError('Missing/corrupt checkpoint')
        source = 'legacy-pointer'
    envelope = json.loads(gzip.decompress(raw))
    if envelope['identity']['task_id'] != task_id:
        raise ValueError('Probe task identity mismatch')
    turn = _field(_field(envelope['state'], 'loop'), 'effective_turn_count')
    if type(turn) is not int or turn < 0:
        raise ValueError('Invalid checkpoint turn')
    resume_raw = read(root / 'last-resume.json')
    return dict(turn=turn, sha256=hashlib.sha256(raw).hexdigest(),
                identity=envelope['identity'], source=source,
                resume=None if resume_raw is None else json.loads(resume_raw))
