# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""HTTP/1.1 informational responses keep a queued read alive without changing final status."""
import asyncio

async def wait_http(request,awaitable,first_wait=15.,heartbeat=10.):
    task=asyncio.create_task(awaitable)
    try:
        if tuple(request.version)!=(1,1):return await task
        try:return await asyncio.wait_for(asyncio.shield(task),first_wait)
        except asyncio.TimeoutError:pass
        while not task.done():
            transport=request.transport
            if transport is None or transport.is_closing():raise ConnectionResetError('Reader client disconnected')
            transport.write(b'HTTP/1.1 103 Early Hints\r\n\r\n')
            try:await asyncio.wait_for(asyncio.shield(task),heartbeat)
            except asyncio.TimeoutError:pass
        return await task
    finally:
        if not task.done():
            task.cancel()
            try:await task
            except asyncio.CancelledError:pass
