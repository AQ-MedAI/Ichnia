# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""API adaptation must retain harness policy and fail closed on invalid evidence."""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys

import httpx
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'deployment'), str(ROOT / 'harness')]
from api_worker import configure
from api_gateway import application, model_payload, completed_response, responses_payload
from api_run import smoke_evidence
from recipe.web_search.config import WebSearchEvalConfig


@pytest.mark.parametrize('variant', ['no_context', 'incremental_state', 'incremental_state_self_verify'])
def test_api_changes_transport_not_harness_policy(variant):
    source = yaml.safe_load((ROOT / 'variants' / variant / 'template.yaml').read_text())
    result = configure(source, variant=variant, model='remote-model', gateway='http://127.0.0.1:12345', dataset='input.jsonl')
    WebSearchEvalConfig.model_validate(result, strict=True)
    assert result['agent']['max_turns'] == (650 if variant == 'no_context' else 300)
    assert result['agent']['self_verification']['enabled'] == (variant == 'incremental_state_self_verify')
    assert result['model']['max_output_tokens'] == source['model']['max_output_tokens']
    assert result['model']['context'] == source['model']['context']
    assert result['agent']['keep_tool_result'] == source['agent']['keep_tool_result']
    assert result['model']['request_extra_body'] == {}
    assert result['model']['endpoint_profile'] is None
    assert result['run']['system_prompt_render_template'] is None
    assert not result['judge']['online']


def test_proxy_retains_tools_and_rejects_model_substitution():
    messages = [{'role': 'assistant', 'reasoning_content': 'think', 'tool_calls': [{'id': 'call1'}]}]
    value = model_payload(dict(model='expected', messages=messages, tools=[{'type': 'function'}],
        max_tokens=81920, chat_template_kwargs={'enable_thinking': True}, top_k=20), 'expected')
    assert value['messages'] is messages and value['max_tokens'] == 81920
    assert value['tools'] == [{'type': 'function'}]
    assert 'chat_template_kwargs' not in value and 'top_k' not in value
    assert model_payload(dict(model='expected'), 'expected', summary=True)['thinking'] == {'type': 'disabled'}
    with pytest.raises(ValueError):
        model_payload(dict(model='different'), 'expected')


def test_responses_judge_requires_complete_matching_verdict():
    request = responses_payload(dict(model='judge', messages=[dict(role='user', content='grade')], n=1, max_completion_tokens=4096))
    assert request['input'] == [dict(role='user', content='grade')]
    assert request['max_output_tokens'] == 4096 and request['stream'] and not request['store']
    response = dict(id='response-1', model='judge', status='completed',
        output=[dict(type='message', role='assistant', content=[dict(type='output_text', text='correct: yes')])],
        usage=dict(input_tokens=50, output_tokens=10, total_tokens=60))
    stream = 'data:' + json.dumps(dict(type='response.completed', response=response)) + '\n\ndata: [DONE]\n'
    converted = completed_response(stream, 'judge')
    assert converted['choices'][0]['message']['content'] == 'correct: yes'
    assert converted['usage']['prompt_tokens'] == 50
    for bad in ('data: {"type":"response.incomplete"}\n', stream + stream, ''):
        with pytest.raises(ValueError):
            completed_response(bad, 'judge')
    with pytest.raises(ValueError):
        completed_response(stream, 'other-model')


def test_live_smoke_requires_actual_search_and_visit(tmp_path):
    run = tmp_path / 'run/run_1'
    traces = run / 'web-search-benchmark'; traces.mkdir(parents=True)
    (run / 'benchmark_results.jsonl').write_text(json.dumps(dict(task_id='one', output='answer')) + '\n')
    with pytest.raises(ValueError, match='search'):
        smoke_evidence(tmp_path)
    (traces / 'one.json').write_text(json.dumps({'tool_calls': [dict(tool_name=name, status='success', metadata={'success': True}) for name in ('search','visit')]}))
    assert smoke_evidence(tmp_path)['successful_tools'] == {'search': 1, 'visit': 1}
    (tmp_path / 'worker.log').write_text('orchestrator.error: model_error: schema rejected')
    with pytest.raises(ValueError, match='model error'):
        smoke_evidence(tmp_path)


def test_proxy_uses_provider_prompt_count_and_protects_routes(tmp_path):
    from aiohttp.test_utils import TestServer, TestClient
    token_file = tmp_path / 'token'; token_file.write_text('local-secret')
    credential_file = tmp_path / 'credentials.json'
    with os.fdopen(os.open(credential_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w') as stream:
        json.dump({'API_KEY': 'provider-secret', 'EXTRA_HEADERS': {'X-Custom-Token': 'secondary-secret'}}, stream)
    settings = dict(token_file=str(token_file), credentials_file=str(credential_file), model='remote-model',
        summary_model='remote-model', model_endpoint='https://provider.invalid/v1/chat/completions',
        tools_endpoint='https://tools.invalid/v1/genericCall', schema_retry_delay=0)
    sent = []
    def respond(request):
        sent.append(request)
        if len(sent) == 1:
            return httpx.Response(400, json={'error': {'message': 'Prefill server error: Required properties must match all properties in the object'}})
        return httpx.Response(200, json={'model': 'remote-model', 'usage': {'prompt_tokens': 137}})
    async def run():
        app = application(settings)
        async with TestClient(TestServer(app)) as client:
            await app['http'].aclose()
            app['http'] = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            denied = await client.post('/v1/chat/completions', json={'model': 'remote-model'})
            assert denied.status == 401 and not sent
            response = await client.post('/tokenize', json=dict(model='remote-model', messages=[dict(role='user', content='count')], add_generation_prompt=True, chat_template_kwargs={}))
            assert response.status == 200 and (await response.json())['count'] == 137
            body = json.loads(sent[-1].content)
            assert body['max_tokens'] == 1 and 'add_generation_prompt' not in body
            assert len(sent) == 2 and sent[0].content == sent[1].content
            assert sent[-1].headers['Authorization'] == 'Bearer provider-secret'
            assert sent[-1].headers['X-Custom-Token'] == 'secondary-secret'
    asyncio.run(run())
