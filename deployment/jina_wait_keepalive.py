# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Whitespace keeps a queued JSON read alive; the harness wall deadline remains."""
import asyncio,json
from aiohttp import web

async def wait_json(request,awaitable,first_wait=15.,heartbeat=10.):
 task=asyncio.create_task(awaitable)
 try:
  try:return await asyncio.wait_for(asyncio.shield(task),first_wait)
  except asyncio.TimeoutError:pass
  stream=web.StreamResponse(status=200,headers={'Content-Type':'application/json','Cache-Control':'no-store'})
  await stream.prepare(request)
  while not task.done():
   await stream.write(b'\n')
   try:await asyncio.wait_for(asyncio.shield(task),heartbeat)
   except asyncio.TimeoutError:pass
  response=await task;body=response.body
  if response.status!=200:
   try:value=json.loads(body)
   except (ValueError,TypeError):value={'message':body.decode(errors='replace') if isinstance(body,bytes) else str(body)}
   if not isinstance(value,dict):value={'message':str(value)}
   value['code']=response.status;body=json.dumps(value,ensure_ascii=False).encode()
  await stream.write(body);await stream.write_eof();return stream
 finally:
  if not task.done():
   task.cancel()
   try:await task
   except asyncio.CancelledError:pass
