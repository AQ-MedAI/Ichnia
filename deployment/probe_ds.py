# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Real synthetic/tool/helper checks, then identity-bound pack admission receipt."""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid
import os

from common_ds import load
from protocol import parameters, SUMMARY, GENERAL_ROOT


async def main(path):
    s, rows, records = load(path)
    os.environ.update(JINA_CACHE_DIR=GENERAL_ROOT,SEARCH_BACKEND='jina',JINA_SEARCH_API_KEY='LOCAL_GATEWAY',JINA_SEARCH_BASE_URL=s['gateway_url']+'/genericCall',JINA_SEARCH_DISABLE_CLIENT_LIMITS='1',JINA_READ_DISABLE_CLIENT_LIMITS='1',JINA_TENANT_LIMITER_ENABLED='0')
    import httpx
    evidence = dict(at=time.time(), server_slot=s['slot'], model=s['model'],
                    release_fingerprint=s['release_fingerprint'])
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(120, connect=20)) as client:
        async def post_once(url, data):
            if '/serper/search' in url and s.get('local_search_url'):
                url=s['local_search_url']+'/serper/search'
            print(json.dumps(dict(preflight_endpoint=url,at=time.time())),flush=True)
            response = await client.post(url, json=data,headers={'X-API-KEY':'LOCAL_GATEWAY'})
            response.raise_for_status()
            try:return response.json()
            except ValueError:return response.text
        async def post(url,data):
            for attempt in range(4):
                try:return await post_once(url,data)
                except (httpx.TransportError,httpx.HTTPStatusError) as exc:
                    if isinstance(exc,httpx.HTTPStatusError) and exc.response.status_code not in (429,500,502,503,504):raise
                    print(json.dumps(dict(preflight_retry=attempt+1,error=type(exc).__name__,endpoint=url)),flush=True)
                    if attempt==3:raise
                    await asyncio.sleep(2**attempt)
        from agentic.tools.web_search.search import _parse_jina_search_response,_unwrap_jina_search_response,create_search_tool
        async def search(query):
            response=await post(s['gateway_url']+'/genericCall',dict(model='jina-search',method='/search',q=query,num=10))
            raw=response if isinstance(response,str) else json.dumps(response)
            return dict(organic=_parse_jina_search_response(_unwrap_jina_search_response(raw)))
        models = await client.get(s['main_url'] + '/v1/models')
        models.raise_for_status()
        assert s['model'] in [m['id'] for m in models.json()['data']]
        evidence['model_ready'] = True
        messages = [{'role': 'user', 'content': 'Reply briefly.'}]
        from local_count import LocalCounter
        counter=LocalCounter(s['weights'])
        rendered=counter.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=True)
        assert '<think>' in rendered
        evidence['native_thinking_verified']=True
        tools = [{'type': 'function', 'function': {'name': 'search', 'description': 'Search the web.',
            'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query']}}}]
        messages = [{'role': 'user', 'content': 'Tool plumbing test: call search with query "OpenAI official" once. Wait for result.'}]
        body = parameters(dict(model=s['model'], messages=messages, tools=tools, max_tokens=4096), effort=100)
        first = await post(s['gateway_url'] + '/v1/chat/completions', body)
        assistant = first['choices'][0]['message']
        calls = assistant.get('tool_calls') or []
        assert len(calls) == 1 and calls[0]['function']['name'] == 'search'
        query = json.loads(calls[0]['function']['arguments'])['query']
        search_result = await search(query)
        assert search_result.get('organic') and search_result['organic'][0].get('link')
        evidence['real_search_verified'] = True
        reader = await post(s['gateway_url'] + '/genericCall', dict(model='jina-read', method='/read', url='https://example.com'))
        content = (reader.get('data') or {}).get('content', '')
        page = reader.get('data') or {}
        assert page.get('httpStatus', 200) == 200
        assert 'Example Domain' in (page.get('title', '') + '\n' + content)
        assert 'documentation' in content.lower() and len(content) > 100
        evidence['real_reader_verified'] = True
        follow = messages + [assistant, {'role': 'tool', 'tool_call_id': calls[0]['id'],
            'content': json.dumps(search_result['organic'][:1]) + '\nReply briefly with the first result title; do not search again.'}]
        final = await post(s['gateway_url'] + '/v1/chat/completions',
            parameters(dict(model=s['model'], messages=follow, max_tokens=4096), effort=100))
        assert final['choices'][0]['message'].get('content')
        evidence['tool_roundtrip_verified'] = True
        summary = await post(s['gateway_url'] + '/summary/v1/chat/completions', dict(model=SUMMARY,
            temperature=1., max_tokens=128, messages=[{'role': 'user',
                'content': 'Summarize this source in one sentence: ' + json.dumps(search_result['organic'][0])}]))
        assert summary['choices'][0]['message'].get('content')
        evidence['real_summary_verified'] = True
        evidence['source_url'] = search_result['organic'][0]['link']
        evidence['request_usage'] = [first.get('usage'), final.get('usage'), summary.get('usage')]
        health = (await client.get(s['gateway_url'] + '/health')).json()
        assert health['summary_route'] == 'summary' and health['summary_thinking'] is False
        summary_usage = summary.get('usage') or {}
        reasoning = (summary_usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
        assert reasoning in (None, 0)
        evidence['summary_route'] = 'summary'
        evidence['summary_thinking'] = False
        from agentic.tools.web_search._scrape_utils import _load_jina_url_cache
        from agentic.tools.web_search.scrape import create_visit_tool,ScrapeBackendOptions,LLMExtractionOptions,RawScrapeCacheOptions
        result=await search('site:example.com "Example Domain"')
        url=result['organic'][0]['link']
        for _ in range(90):
            if await asyncio.to_thread(_load_jina_url_cache,url):break
            await asyncio.sleep(2)
        else:raise RuntimeError('Search prefetch not committed')
        headers={'Authorization':'Bearer '+Path(s['pack_token']).read_text().strip()}
        helper_health=s['gateway_url']+'/health'
        before=(await client.get(helper_health,headers=headers)).json()['counts'].get('prefetch_hit',0)
        await search('site:example.com "Example Domain"')
        for _ in range(60):
            health=(await client.get(helper_health,headers=headers)).json()
            if health['counts'].get('prefetch_hit',0)>before:break
            await asyncio.sleep(2)
        else:raise RuntimeError('Search cache hit absent')
        evidence['search_cache_hit_verified']=True
        visit=create_visit_tool(scrape_backend_options=ScrapeBackendOptions(jina_api_key='LOCAL_GATEWAY',jina_base_url=s['gateway_url']+'/genericCall',content_type_routing=False),llm_extraction_options=LLMExtractionOptions(base_url=s['gateway_url']+'/summary/v1',model_name=SUMMARY,api_key='EMPTY',cache_enabled=False,request_extra_body={'temperature':1.,'chat_template_kwargs':{'thinking':False}}),raw_scrape_cache_options=RawScrapeCacheOptions(enabled=True))
        import agentic.tools.web_search.scrape as sm
        original=sm.scrape_with_jina;observed=[]
        async def observe(*args,**kwargs):
            value=await original(*args,**kwargs);observed.append(value.get('jina_cache_status'));return value
        sm.scrape_with_jina=observe
        try:viewed=await visit._fn(url=url,goal='What is this domain used for?')
        finally:sm.scrape_with_jina=original
        assert viewed.metadata.get('success') is True and observed==['hit']
        evidence['visit_cache_hit_verified']=True
        search_tool=create_search_tool(jina_api_key='LOCAL_GATEWAY',jina_base_url=s['gateway_url']+'/genericCall',max_consecutive_calls_with_same_args=None)
        batch=await search_tool._fn(query=['OpenAI official website','Python official documentation'],min=1,max=3)
        assert batch.metadata['query_count']==2 and batch.metadata['success_count']==2
        payload=json.loads(batch.content)
        for item in payload['queries']:
            assert item['response']['organic']
            for row in item['response']['organic']:
                if 'position' in row:assert 1<=row['position']<=3
        evidence.update(search_backend='jina',multi_query_verified=True,rank_window_verified=True,jina_response_adapter='jina-json-list-to-text-v1')

    root = Path(s['run_root']) / 'preflight' / (f'slot-{s["slot"]}-' + uuid.uuid4().hex)
    script = Path(__file__).with_name('preflight_real_checkpoint.py')
    release_args = ['--release-receipt', s['release_receipt']] if s.get('release_receipt') else []
    for phase in ('save', 'advance', 'verify', 'reject'):
        result = subprocess.run([sys.executable, str(script), '--harness', s['harness'],
            '--root', str(root), '--phase', phase, *release_args], check=True, capture_output=True, text=True, timeout=180)
        evidence.setdefault('checkpoint_phases', []).append(json.loads(result.stdout.strip().splitlines()[-1]))
    evidence['pack_roundtrip_verified'] = True
    records.put_json(Path(s['deployment_receipt']), evidence, immutable=True)
    print(json.dumps(evidence), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--settings', required=True)
    asyncio.run(main(p.parse_args().settings))
