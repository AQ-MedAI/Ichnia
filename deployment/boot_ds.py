# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Node-local supervisor: gateway -> real preflight -> resumable manager."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlsplit
from common_ds import load


def main(settings):
    s, _, records = load(settings)
    gateway_url = urlsplit(s['gateway_url'])
    if gateway_url.scheme != 'http' or gateway_url.hostname not in ('127.0.0.1', 'localhost'):
        raise ValueError('Gateway must use a node-local HTTP endpoint')
    gateway_port = gateway_url.port or 80
    local = Path(s['local_root']); local.mkdir(parents=True, exist_ok=True)
    lock = (local / 'boot.lock').open('a+b')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    here = Path(__file__).resolve().parent
    # Prior supervisor failure may have left a healthy gateway serving workers.
    try:
        with urllib.request.urlopen(s['gateway_url'] + '/health', timeout=3) as response:
            old = json.load(response)
    except OSError:
        old = None
    if old is not None:
        if old.get('model') != s['model'] or old.get('slot') != s['slot'] or old.get('main') != s['main_url']:
            raise RuntimeError('Existing gateway identity mismatch')
        if records.read_json(Path(s['deployment_receipt'])) is None:
            subprocess.run([sys.executable, str(here / 'probe_ds.py'), '--settings', settings], check=True, timeout=1800)
        subprocess.run([sys.executable, str(here / 'manager_ds.py'), '--settings', settings], check=True)
        return
    gateway_log = (local / 'gateway.log').open('ab')
    gateway = subprocess.Popen([sys.executable, str(here / 'gateway_ds.py'), '--settings', settings, '--port', str(gateway_port)], stdout=gateway_log, stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            if gateway.poll() is not None: raise RuntimeError('Gateway exited')
            try:
                with urllib.request.urlopen(s['gateway_url'] + '/health', timeout=3) as response:
                    health = json.load(response)
                if health['model'] != s['model'] or health['slot'] != s['slot']: raise RuntimeError('Wrong gateway owner')
                break
            except OSError: time.sleep(1)
        else: raise RuntimeError('Gateway did not become healthy')
        gate = records.read_json(Path(s['deployment_receipt']))
        if gate is None:
            subprocess.run([sys.executable, str(here / 'probe_ds.py'), '--settings', settings], check=True, timeout=1800)
        # Manager independently validates every admission receipt and adopts live
        # workers; a failed manager must never lead to blind worker replacement.
        result = subprocess.run([sys.executable, str(here / 'manager_ds.py'), '--settings', settings])
        if result.returncode: raise RuntimeError('Manager failed; retain gateway for live workers')
    except BaseException:
        # Gateway is intentionally retained for any adopted/inflight workers.
        raise
    else:
        gateway.terminate(); gateway.wait(timeout=30)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--settings', required=True)
    main(str(Path(p.parse_args().settings).resolve()))
