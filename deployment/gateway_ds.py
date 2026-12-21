# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Node-local DS main route + shared helper sidecar (one shared helper limiter)."""
import argparse
import asyncio
import collections
import json
import os
from protocol import GENERAL_ROOT
from jina_adapter import normalize, VERSION
from pathlib import Path
import time

import httpx
from aiohttp import web
from protocol import parameters
from jina_wait_keepalive import wait_json
from jina_read_wait import wait_http


def application(settings):
    s = settings
    app = web.Application(client_max_size=96 << 20)
    from local_count import LocalCounter
    counter=LocalCounter(s['weights'])
    app['slots'] = asyncio.Semaphore(1024)
    app['active'] = collections.Counter()
    app['counts'] = collections.Counter()
    os.environ['JINA_CACHE_DIR']=GENERAL_ROOT
    pending=set();prefetch_sem=asyncio.Semaphore(2)
    async def prefetch(url):
        from agentic.tools.web_search._scrape_utils import scrape_with_jina
        try:
            async with prefetch_sem:
                r=await scrape_with_jina(url,'LOCAL_GATEWAY',s['gateway_url']+'/genericCall',client=app['client'])
                app['counts']['prefetch_'+r.get('jina_cache_status','error')]+=1
        except Exception:app['counts']['prefetch_error']+=1
    async def start(a):
        a['client'] = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(7200, connect=20),
            limits=httpx.Limits(max_connections=1500, max_keepalive_connections=600))
    async def stop(a):
        await a['client'].aclose()
    async def main(q):
        b = parameters(await q.json(), effort=100)
        app['active']['main'] += 1
        try:
            async with app['slots']:
                r = await app['client'].post(s['main_url'] + '/v1/chat/completions', json=b)
            app['counts'][str(r.status_code)] += 1
            return web.Response(body=r.content, status=r.status_code, content_type='application/json')
        finally:
            app['active']['main'] -= 1
    async def tokenize(q):
        return web.json_response(await asyncio.to_thread(counter.count,await q.json()))
    async def summary(q):
        return await helper(q)
    async def helper(q):
        # Reuse existing summary/search/reader normalization and limits. Do not
        # create independent 384 helper slots or duplicate provider credentials.
        payload=await q.read()
        if q.path=='/genericCall' and json.loads(payload).get('model')=='jina-search':
            app['counts']['jina_keepalive_requests']+=1
            return await wait_json(q,forward(q,payload))
        if q.path=='/genericCall' and json.loads(payload).get('model')=='jina-read':
            app['counts']['jina_read_keepalive_requests']+=1
            return await wait_http(q,forward(q,payload))
        return await forward(q,payload)
    async def forward(q,payload):
        r = await app['client'].post(s['helper_url'] + q.path, content=payload,
            headers={'Content-Type': 'application/json', 'Accept': q.headers.get('Accept', 'application/json'),
                     'Authorization': 'Bearer ' + Path(s['pack_token']).read_text().strip()})
        body=r.content
        if q.path=='/genericCall' and json.loads(payload).get('model')=='jina-search' and r.status_code==200:
            from agentic.tools.web_search.search import _parse_jina_search_response,_unwrap_jina_search_response
            try:
                body=normalize(r.text).encode()
                rows=_parse_jina_search_response(_unwrap_jina_search_response(body.decode()))
                app['counts']['jina_search_ok']+=1
                for row in rows:
                    if len(pending)<64:
                        task=asyncio.create_task(prefetch(row['link']));pending.add(task);task.add_done_callback(pending.discard)
            except Exception as exc:
                app['counts']['jina_search_parse_error']+=1
                return web.json_response({'error':'Jina normalization failed','type':type(exc).__name__},status=502)
        return web.Response(body=body,status=r.status_code,headers={'Content-Type':r.headers.get('content-type','application/json')})
    async def health(q):
        return web.json_response(dict(ok=True, model=s['model'], effort=100, main_limit=1024,
            summary_route='summary', summary_thinking=False,
            active=dict(app['active']), counts=dict(app['counts']), slot=s['slot'],
            main=s['main_url'], helper=s['helper_url'],search_backend='jina',jina_adapter=VERSION,transport_revision='jina-search-json-reader-informational-v3'))
    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    app.router.add_post('/v1/chat/completions', main)
    app.router.add_post('/tokenize', tokenize)
    app.router.add_post('/summary/v1/chat/completions', summary)
    for path in ('/serper/search', '/genericCall'):
        app.router.add_post(path, helper)
    app.router.add_get('/health', health)
    return app


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--settings', required=True)
    p.add_argument('--port', type=int, default=8440)
    a = p.parse_args()
    from common_ds import load
    settings,_,_=load(a.settings)
    web.run_app(application(settings),host='127.0.0.1',port=a.port,access_log=None,shutdown_timeout=900)
