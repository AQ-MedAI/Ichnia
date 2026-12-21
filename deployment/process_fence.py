# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Capture descendants before signalling their parent; never trust parent exit alone."""
import asyncio
import os
import signal
import psutil

async def stop_worker_tree(proc, expected_worker, *, grace=10):
    parent = psutil.Process(proc.pid)
    if expected_worker not in parent.cmdline():
        raise RuntimeError('Refuse to stop an unexpected worker')
    # The runner uses start_new_session=True, so killpg(parent) is insufficient.
    owned = [parent, *parent.children(recursive=True)]
    identities = [(p.pid, p.create_time()) for p in owned]
    def live(p):
        try:
            return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
    os.killpg(proc.pid, signal.SIGTERM)
    # SIGTERM may orphan descendants before the worker's own signal handler
    # enumerates them. The previously captured psutil identities remain valid.
    for p in reversed(owned[1:]):
        if live(p):
            try:p.terminate()
            except psutil.NoSuchProcess:pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=grace)
    except asyncio.TimeoutError:
        if live(parent):parent.kill()
        await asyncio.wait_for(proc.wait(), timeout=5)
    _, alive = await asyncio.to_thread(psutil.wait_procs, owned, timeout=grace)
    for p in alive:
        if live(p):
            try:p.kill()
            except psutil.NoSuchProcess:pass
    await asyncio.to_thread(psutil.wait_procs, alive, timeout=5)
    if any(live(p) for p in owned):
        raise RuntimeError('Owned runner remains alive; do not resume')
    return identities
