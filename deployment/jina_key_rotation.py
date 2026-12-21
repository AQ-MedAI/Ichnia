# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Round-robin credentials for web-reader requests through the shared helper."""
import json
import os
from pathlib import Path
import stat
import threading

# Optional mode-0600 JSON file containing distinct reader credentials.
KEY_FILE = os.environ.get('ICHNIA_KEY_POOL_FILE', '')
VERSION = 'reader-key-pool-v3'


class KeyPool:
    def __init__(self, keys):
        if not isinstance(keys, (list, tuple)) or not keys:
            raise ValueError('Expected at least one reader credential')
        if any(not isinstance(key, str) or not key or key != key.strip() for key in keys) or len(set(keys)) != len(keys):
            raise ValueError('Expected distinct nonempty reader credentials')
        self._keys = tuple(keys)
        self._next = 0
        self._counts = [0] * len(keys)
        self._lock = threading.Lock()

    @classmethod
    def from_file(cls, path=None, *, fallback_key_file=None):
        configured = path or os.environ.get('ICHNIA_KEY_POOL_FILE', KEY_FILE)
        if not configured:
            if fallback_key_file is None:
                raise ValueError('Set ICHNIA_KEY_POOL_FILE or provide the search credential file')
            return cls([Path(fallback_key_file).read_text().strip()])
        path = Path(configured)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError('Reader credential file must be a regular mode-0600 file')
        return cls(json.loads(path.read_bytes())['keys'])

    def headers_for(self, payload, original_key_file):
        if payload.get('model') not in ('jina-read', 'jina-search'):
            return {'Authorization': 'Bearer ' + Path(original_key_file).read_text().strip()}
        with self._lock:
            slot = self._next
            self._next = (slot + 1) % len(self._keys)
            self._counts[slot] += 1
        return {'Authorization': 'Bearer ' + self._keys[slot]}

    def status(self):
        with self._lock:
            return dict(version=VERSION, key_count=len(self._keys), requests_by_slot=list(self._counts))
