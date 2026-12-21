# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Loopback-only credential boundary for remote model and web-tool evaluation."""
import argparse
import asyncio
import collections
import json
from pathlib import Path
import stat
import time

import httpx
from aiohttp import web

from jina_adapter import normalize


def credentials(path):
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
        raise ValueError('Credentials must be a regular mode-0600 file outside the repository')
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get('API_KEY'), str) or not data['API_KEY'].strip():
        raise ValueError('Credentials file must contain a non-empty string API_KEY')
    extra = data.get('EXTRA_HEADERS')
    if extra is not None and (
        not isinstance(extra, dict)
        or any(not isinstance(k, str) or not isinstance(v, str) for k, v in extra.items())
    ):
        raise ValueError('Credentials EXTRA_HEADERS must be a mapping of string header names to string values')
    return data


def model_payload(body, model, *, summary=False):
    body = dict(body)
    if body.get('model') != model:
        raise ValueError('Unexpected model identity')
    for field in ('chat_template_kwargs', 'top_k', 'min_p', 'repetition_penalty'):
        body.pop(field, None)
    body['stream'] = False
    if summary:
        body['thinking'] = {'type': 'disabled'}
    return body


def responses_payload(body):
    if body.get('n', 1) != 1 or body.get('tools'):
        raise ValueError('Judge Responses adapter supports one text-only verdict')
    return dict(model=body['model'], input=body['messages'], stream=True, store=False,
        reasoning={'effort': body.get('reasoning_effort', 'none')},
        max_output_tokens=body.get('max_completion_tokens', body.get('max_tokens', 4096)),
        temperature=body.get('temperature', 0))


def completed_response(text, expected_model):
    completed = []
    for line in text.splitlines():
        if not line.startswith('data:'):
            continue
        value = line[5:].strip()
        if value == '[DONE]':
            continue
        event = json.loads(value)
        if event.get('type') in ('response.failed', 'response.incomplete', 'error'):
            raise ValueError('Judge stream failed or was truncated')
        if event.get('type') == 'response.completed':
            completed.append(event['response'])
    if len(completed) != 1:
        raise ValueError('Judge stream must contain exactly one completed response')
    response = completed[0]
    if response.get('model') != expected_model or response.get('status') != 'completed' or response.get('error'):
        raise ValueError('Judge response identity or completion mismatch')
    parts = [part['text'] for item in response.get('output', []) if item.get('type') == 'message' and item.get('role') == 'assistant'
             for part in item.get('content', []) if part.get('type') == 'output_text']
    text = '\n'.join(parts)
    if not text.strip():
        raise ValueError('Judge response text is empty')
    usage = response.get('usage') or {}
    return dict(id=response['id'], model=response['model'], object='chat.completion',
        choices=[dict(index=0, finish_reason='stop', message={'role': 'assistant', 'content': text})],
        usage=dict(prompt_tokens=usage.get('input_tokens'), completion_tokens=usage.get('output_tokens'), total_tokens=usage.get('total_tokens')))


def application(settings):
    app = web.Application(client_max_size=96 << 20)
    token = Path(settings['token_file']).read_text().strip()
    actor_keys = credentials(settings['credentials_file'])
    judge_keys = credentials(settings['judge_credentials_file']) if settings.get('judge_credentials_file') else actor_keys
    counts = collections.Counter()
    gate = asyncio.Semaphore(settings.get('request_concurrency', 32))

    async def start(a):
        a['http'] = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(1800, connect=20),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32))

    async def stop(a):
        await a['http'].aclose()

    def authenticated(request):
        return request.headers.get('Authorization') == 'Bearer ' + token

    async def health(request):
        if not authenticated(request):
            raise web.HTTPUnauthorized()
        return web.json_response({'ok': True, 'model': settings['model'], 'counts': dict(counts)})

    async def route(request):
        tokenize = request.path == '/tokenize'
        # Native source_guard does not attach auth to the loopback tokenizer.
        if not authenticated(request) and not (tokenize and request.remote in ('127.0.0.1', '::1')):
            raise web.HTTPUnauthorized()
        body = await request.json()
        path = request.path
        judge = path == '/judge/v1/chat/completions'
        summary = path == '/summary/v1/chat/completions'
        tool = path == '/genericCall'
        if tool:
            if body.get('model') not in ('jina-search', 'jina-read'):
                raise web.HTTPBadRequest(text='Unsupported tool model')
            endpoint = settings['tools_endpoint']
        else:
            model = settings['judge_model'] if judge else settings['summary_model'] if summary else settings['model']
            try:
                body = model_payload(body, model, summary=summary)
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            endpoint = settings.get('judge_endpoint', settings['model_endpoint']) if judge else settings['model_endpoint']
            if tokenize:
                body.pop('add_generation_prompt', None)
                body['max_tokens'] = 1
                if body.get('tools'):
                    body['parallel_tool_calls'] = False
        keys = judge_keys if judge else actor_keys
        use_responses = judge and settings.get('judge_api') == 'responses'
        if use_responses:
            body = responses_payload(body)
        headers = dict(keys.get('EXTRA_HEADERS') or {})
        headers['Authorization'] = 'Bearer ' + keys['API_KEY']
        started = time.monotonic()
        try:
            for attempt in range(1, 4):
                async with gate:
                    response = await app['http'].post(endpoint, headers=headers, json=body,
                        timeout=httpx.Timeout(210 if tool else 1800, connect=20))
                schema_failure = (not tool and response.status_code == 400
                    and 'Prefill server error' in response.text
                    and 'Required properties must match all properties' in response.text)
                if not schema_failure or attempt == 3:
                    break
                counts['provider_schema_retry'] += 1
                print(json.dumps(dict(at=time.time(), route=path, event='provider_schema_retry',
                    attempt=attempt, http_status=400, model=body['model'])), flush=True)
                await asyncio.sleep(settings.get('schema_retry_delay', 1) * attempt)
            raw = response.content
            if use_responses and response.status_code == 200:
                try:
                    raw = json.dumps(completed_response(response.text, settings['judge_model'])).encode()
                except (ValueError, KeyError) as exc:
                    print(json.dumps(dict(at=time.time(), route=path, error=type(exc).__name__, message=str(exc))), flush=True)
                    return web.json_response({'error': {'type': 'IncompleteJudgeResponse', 'message': str(exc)}}, status=502)
            if tool and body['model'] == 'jina-search' and response.status_code == 200:
                raw = normalize(response.text).encode()
            counts[f'{body["model"]}:{response.status_code}'] += 1
            event = dict(at=time.time(), route=path, model=body['model'], http_status=response.status_code,
                         elapsed=round(time.monotonic() - started, 3))
            try:
                data = json.loads(raw)
                event.update(response_model=data.get('model'), response_id=data.get('id'),
                             business_code=data.get('code'), usage=data.get('usage'))
            except ValueError:
                event['response_json'] = False
            print(json.dumps(event), flush=True)
            if tokenize and response.status_code == 200:
                count = response.json().get('usage', {}).get('prompt_tokens')
                if type(count) is not int or count < 0:
                    return web.json_response({'error': 'Provider returned no exact prompt token count'}, status=502)
                return web.json_response({'count': count, 'method': 'provider_usage_prompt_tokens'})
            return web.Response(body=raw, status=response.status_code, content_type='application/json')
        except httpx.HTTPError as exc:
            print(json.dumps(dict(at=time.time(), route=path, error=type(exc).__name__)), flush=True)
            return web.json_response({'error': {'type': type(exc).__name__, 'message': 'Upstream transport failed'}}, status=502)

    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    app.router.add_get('/health', health)
    for path in ('/v1/chat/completions', '/summary/v1/chat/completions', '/judge/v1/chat/completions', '/genericCall', '/tokenize'):
        app.router.add_post(path, route)
    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    web.run_app(application(settings), host='127.0.0.1', port=settings['port'], access_log=None)
