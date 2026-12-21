# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Versioned storage transport retry; frozen model/harness identities unchanged."""
import base64
import hashlib
import random
import time
import urllib.error


def install(cls=None, *, clock=time.monotonic, sleep=time.sleep, budget=300):
    if cls is None:
        from agentic.tools.web_search.pack_io import PackService
        cls = PackService
    if getattr(cls, '_pack_retry_v1', False):
        return
    original = cls._request

    def request(self, op, payload):
        deadline = clock() + budget
        attempt = 0
        while True:
            attempt += 1
            try:
                single = cls(self.endpoint, timeout=min(self.timeout, max(1, deadline-clock())), token_file=self.token_file)
                return original(single, op, payload)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                code = getattr(exc, 'code', None)
                if code is not None and code not in (408, 429, 500, 502, 503, 504):
                    raise
                if clock() >= deadline:
                    raise
                # A PUT timeout may have committed. Reconcile the exact record
                # SHA first; replay only the identical request, never an answer.
                if op == 'put' and code != 429:
                    try:
                        result = original(single, 'get', {k:payload[k] for k in ('namespace','key')})
                        expected = hashlib.sha256(base64.b64decode(payload['data_b64'], validate=True)).hexdigest()
                        receipt = result.get('receipt', {})
                        if result.get('found') is True and receipt.get('record_sha256') == expected:
                            actual = hashlib.sha256(base64.b64decode(result['data_b64'], validate=True)).hexdigest()
                            if actual != expected or receipt.get('shared_verified') is not True:
                                raise ValueError('Retry reconciliation checksum/commit mismatch')
                            return {'receipt':receipt}
                    except (urllib.error.URLError, TimeoutError, ConnectionError):
                        pass
                delay = min(8, .5 * 2 ** min(attempt-1, 5)) * random.uniform(.8, 1.2)
                sleep(min(delay, max(0, deadline-clock())))
    cls._request = request
    cls._pack_retry_v1 = True
