# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""One internal authenticated helper for both DS owners; no result caching."""
import asyncio,collections,json,os,sys,time
from pathlib import Path
import httpx
from aiohttp import web
import config
from stream_transport import post_stream, IncompleteStream
from common_ds import load
from protocol import SUMMARY, GENERAL_ROOT
s,_,_=load(sys.argv[1]);token=Path(s['pack_token']).read_text().strip()
if s.get('general_cache_adapter') == 'node-local-v1':
 os.environ['ICHNIA_GENERAL_LOCAL_URL']=s['general_cache_url']
keys=Path(config.SECRETS_DIR)
from jina_key_rotation import KeyPool
jina_keys=KeyPool.from_file(fallback_key_file=keys/config.SEARCH_TOKEN_FILE)
os.environ['JINA_CACHE_DIR']=GENERAL_ROOT
class Limiter:
 def __init__(self,n):self.n=n;self.q=collections.deque();self.lock=asyncio.Lock()
 async def get(self):
  async with self.lock:
   while True:
    now=time.monotonic()
    while self.q and self.q[0]<now-60:self.q.popleft()
    if len(self.q)<self.n:self.q.append(now);return
    await asyncio.sleep(max(.01,self.q[0]+60-now))
app=web.Application(client_max_size=96<<20);counts=collections.Counter();pending=set();prefetch_sem=asyncio.Semaphore(8)
active=collections.Counter();started={}
summary_limit=Limiter(1000);reader_limit=Limiter(1000)
async def start(a):a['http']=httpx.AsyncClient(trust_env=False,timeout=210,limits=httpx.Limits(max_connections=2048,max_keepalive_connections=128))
async def prefetch(url):
 from agentic.tools.web_search._scrape_utils import scrape_with_jina
 try:
  async with prefetch_sem:
   r=await scrape_with_jina(url,token,s['helper_url']+'/genericCall',client=app['http'])
   counts['prefetch_'+r.get('jina_cache_status','error')]+=1
 except Exception:counts['prefetch_error']+=1
async def request(q):
 local_auth=s.get('helper_local_gateway_auth') is True and s['bind_host']=='127.0.0.1'
 if q.headers.get('Authorization')!='Bearer '+token and not(local_auth and (q.headers.get('Authorization')=='Bearer LOCAL_GATEWAY' or q.headers.get('X-API-KEY')=='LOCAL_GATEWAY')):raise web.HTTPUnauthorized()
 b=await q.json();client=q.app['http']
 if q.path=='/summary/v1/chat/completions':
  await summary_limit.get()
  for k in ['top_k','min_p','presence_penalty','repetition_penalty','chat_template_kwargs','reasoning_effort']:b.pop(k,None)
  b.update(model=SUMMARY,temperature=1.,top_p=1.,thinking={'type':'disabled'})
  r,_=await post_stream(client,config.LLM_ENDPOINT,b,{'Authorization':'Bearer '+(keys/config.LLM_TOKEN_FILE).read_text().strip()},httpx.Timeout(120,connect=20))
 elif q.path=='/serper/search':
  search_body=dict(model='jina-search',method='/search',q=b.get('q',b.get('query','')),num=10,page=b.get('page',1),country=b.get('gl','us'),language=b.get('hl','en'))
  r=await client.post(config.SEARCH_ENDPOINT,json=search_body,headers=jina_keys.headers_for(search_body,keys/config.SEARCH_TOKEN_FILE),timeout=180)
  if r.status_code==200:
   from jina_adapter import normalize
   from agentic.tools.web_search.search import _parse_jina_search_response,_unwrap_jina_search_response
   organic=_parse_jina_search_response(_unwrap_jina_search_response(normalize(r.text)))
   r=httpx.Response(200,json=dict(organic=organic,search_backend='jina'),request=r.request)
  if r.status_code==200:
   for item in r.json().get('organic',[]):
    if item.get('link') and len(pending)<256:
     t=asyncio.create_task(prefetch(item['link']));pending.add(t);t.add_done_callback(pending.discard)
 elif q.path=='/genericCall':
  await reader_limit.get();r=await client.post(config.SEARCH_ENDPOINT,json=b,headers=jina_keys.headers_for(b, keys/config.SEARCH_TOKEN_FILE),timeout=210)
 else:raise web.HTTPNotFound()
 counts[str(r.status_code)]+=1
 return web.Response(body=r.content,status=r.status_code,content_type='application/json')
async def route(q):
 ident=id(q);started[ident]=(q.path,time.monotonic());active[q.path]+=1
 try:
  # Includes rate-limit admission and stream consumption. Partial SSE is never returned.
  return await asyncio.wait_for(request(q),timeout=900)
 except (asyncio.TimeoutError,httpx.TimeoutException):
  counts[q.path+':timeout']+=1
  return web.json_response({'error':{'type':'ToolTransportTimeout','message':'Tool transport deadline exceeded'}},status=504)
 except (httpx.HTTPError,IncompleteStream):
  counts[q.path+':transport_error']+=1
  return web.json_response({'error':{'type':'ToolTransportError','message':'Incomplete or failed upstream response'}},status=502)
 finally:
  active[q.path]-=1;started.pop(ident,None)
async def health(q):
 if q.headers.get('Authorization')!='Bearer '+token:raise web.HTTPUnauthorized()
 return web.json_response(dict(model=SUMMARY,thinking=False,counts=dict(counts),active=dict(active),version='tool-deadline-900-idle120-v1',oldest_seconds=max([time.monotonic()-t for _,t in started.values()] or [0])))
app.on_startup.append(start);app.router.add_get('/health',health);app.router.add_post('/{tail:.*}',route)
web.run_app(app,host=s['bind_host'],port=s.get('helper_listen_port',8450),access_log=None,handler_cancellation=True,shutdown_timeout=20)
