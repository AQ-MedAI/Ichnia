# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in pack transport. Install next to the versioned web_search adapters.

The service is a compute-node-owned group-commit writer, not the developer host.
No successful write is acknowledged from a node-local queue alone. This module
does not claim that shared readback proves artifact store underlying persistence.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import threading
import urllib.request


def storage_root(root):
    """Use longest configured namespace root, e.g. one whole experiment.

    The namespace roots are frozen in the release manifest and migration
    catalog; changing them mid-run changes record identity.
    """
    current = Path(os.path.abspath(os.fspath(root)))
    configured = json.loads(os.environ.get('ICHNIA_PACK_ALLOWED_ROOTS', '[]'))
    choices = [Path(os.path.abspath(r)) for r in configured
               if current == Path(os.path.abspath(r)) or Path(os.path.abspath(r)) in current.parents]
    return max(choices,key=lambda p:len(p.parts)) if choices else current


def namespace(root):
    return 'files-' + hashlib.sha256(str(storage_root(root)).encode()).hexdigest()


def relative_key(root, path):
    requested = Path(os.path.abspath(os.fspath(root)))
    path = Path(os.path.abspath(os.fspath(path)))
    # Do not allow a caller for one document store to escape into a sibling.
    path.relative_to(requested)
    root = storage_root(root)
    key = path.relative_to(root).as_posix()
    if key == '.' or '..' in Path(key).parts:
        raise ValueError('INVALID_PACK_KEY')
    return key


class PackService:
    def __init__(self, endpoint, *, timeout=120, token_file=None):
        if not endpoint.startswith(('http://', 'https://')):
            raise ValueError('INVALID_PACK_ENDPOINT')
        self.endpoint = endpoint.rstrip('/')
        self.timeout = timeout
        self.token_file = token_file

    def _request(self, op, payload):
        headers = {'Content-Type': 'application/json'}
        if self.token_file:
            headers['Authorization'] = 'Bearer ' + Path(self.token_file).read_text().strip()
        request = urllib.request.Request(
            self.endpoint + '/' + op,
            json.dumps(payload).encode(), headers, method='POST')
        # Internal compute-node endpoint must not pass through desktop HTTP proxies.
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                request, timeout=self.timeout) as response:
            result = json.load(response)
        if not isinstance(result, dict) or result.get('error'):
            raise OSError('PACK_SERVICE_ERROR: ' + str(result.get('error') if isinstance(result, dict) else 'invalid response'))
        return result

    def get(self, root, path):
        result = self._request('get', {'namespace': namespace(root), 'key': relative_key(root, path)})
        if result.get('found') is False:
            return None
        if result.get('found') is not True:
            raise OSError('INVALID_PACK_RESPONSE')
        data = base64.b64decode(result['data_b64'], validate=True)
        receipt = result.get('receipt', {})
        expected = receipt.get('record_sha256')
        if not expected or hashlib.sha256(data).hexdigest() != expected:
            raise OSError('PACK_RECORD_CHECKSUM_MISMATCH')
        return data

    def put(self, root, path, data, *, immutable=False):
        expected = hashlib.sha256(data).hexdigest()
        result = self._request('put', {
            'namespace': namespace(root), 'key': relative_key(root, path),
            'data_b64': base64.b64encode(data).decode(), 'immutable': immutable})
        receipt = result.get('receipt', {})
        if receipt.get('shared_verified') is not True:
            raise OSError('PACK_WRITE_NOT_COMMITTED')
        # Bind ACK to the submitted bytes. Never accept an unrelated successful ACK.
        if receipt.get('record_sha256') != expected:
            raise OSError('PACK_WRITE_RECEIPT_MISMATCH')
        return receipt


_lock = threading.Lock()
_instances = {}


def backend(root):
    """None means legacy mode. New releases must set both required env vars.

    Explicit root allowlisting stops accidental writes from an unrelated run.
    Roots may contain task documents below an allowed experiment root.
    """
    endpoint = os.environ.get('ICHNIA_PACK_SERVICE_URL', '').strip()
    if not endpoint:
        return None
    roots = json.loads(os.environ.get('ICHNIA_PACK_ALLOWED_ROOTS', '[]'))
    current = Path(os.path.abspath(os.fspath(root)))
    if not roots or not any(current == Path(r) or Path(r) in current.parents for r in roots):
        raise ValueError('PACK_ROOT_NOT_ALLOWED')
    with _lock:
        token = os.environ.get('ICHNIA_PACK_TOKEN_FILE')
        key = (endpoint,token)
        return _instances.setdefault(key, PackService(endpoint,token_file=token))


def valid_cache_content(content):
    """Conservative exact-page signatures, not keyword censorship of articles."""
    if not isinstance(content, str) or not content.strip():
        return False
    low = content.strip().lower()
    if len(low) < 4096:
        markers = ('just a moment...', 'verify you are human',
                   'please enable javascript and cookies to continue',
                   'our systems have detected unusual traffic',
                   'your request has been blocked', 'too many requests',
                   'access denied', 'captcha verification required')
        if any(low == m or low.startswith(m + '\n') for m in markers):
            return False
        if any(low.startswith('title: '+title+'\n') for title in
               ('just a moment...', 'access denied', 'robot check', 'security check',
                'too many requests', 'captcha verification')):
            return False
    return True
