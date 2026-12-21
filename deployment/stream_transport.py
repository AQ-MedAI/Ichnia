# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Consume upstream SSE without exposing partial generations to the harness."""
import json
import time
import httpx


class IncompleteStream(RuntimeError):
    pass


class Collector:
    def __init__(self):
        self.meta = {}
        self.choices = {}
        self.usage = None
        self.done = False
        self.chunks = 0

    def feed(self, payload):
        if payload == '[DONE]':
            self.done = True
            return
        data = json.loads(payload)
        if data.get('error'):
            raise IncompleteStream('Upstream SSE error event')
        self.chunks += 1
        for k in ('id', 'model', 'created', 'system_fingerprint'):
            if k in data:
                if k == 'model' and k in self.meta and self.meta[k] != data[k]:
                    raise IncompleteStream('Model changed within stream')
                self.meta[k] = data[k]
        if data.get('usage') is not None:
            self.usage = data['usage']
        for part in data.get('choices') or []:
            idx = part['index']
            c = self.choices.setdefault(idx, {'index': idx, 'message': {'role': 'assistant'}, 'finish_reason': None, '_tools': {}})
            d = part.get('delta') or {}
            for key in ('content', 'reasoning_content', 'reasoning', 'refusal'):
                val = d.get(key)
                if val is not None:
                    if not isinstance(val, str):
                        raise IncompleteStream('Unsupported non-string delta')
                    c['message'][key] = c['message'].get(key, '') + val
            for td in d.get('tool_calls') or []:
                t = c['_tools'].setdefault(td['index'], {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                if td.get('id'):
                    if t['id'] and t['id'] != td['id']:
                        raise IncompleteStream('Tool ID changed')
                    t['id'] = td['id']
                if td.get('type'):
                    t['type'] = td['type']
                for k in ('name', 'arguments'):
                    if (td.get('function') or {}).get(k) is not None:
                        t['function'][k] += td['function'][k]
            if d.get('function_call'):
                f = c['message'].setdefault('function_call', {'name': '', 'arguments': ''})
                for k, v in d['function_call'].items():
                    f[k] = f.get(k, '') + v
            if part.get('finish_reason') is not None:
                c['finish_reason'] = part['finish_reason']

    def result(self):
        if not self.done or not self.choices or any(c['finish_reason'] is None for c in self.choices.values()):
            raise IncompleteStream('Missing DONE, choices, or finish_reason')
        out = []
        for idx in sorted(self.choices):
            c = self.choices[idx]
            tools = c.pop('_tools')
            if tools:
                if any(not t['id'] or not t['function']['name'] for t in tools.values()):
                    raise IncompleteStream('Incomplete tool call')
                c['message']['tool_calls'] = [tools[i] for i in sorted(tools)]
            c['message'].setdefault('content', None)
            out.append(c)
        return {**self.meta, 'object': 'chat.completion', 'choices': out, 'usage': self.usage}


async def post_stream(client, url, body, headers, timeout):
    body = dict(body, stream=True, stream_options={'include_usage': True})
    headers = dict(headers, Accept='text/event-stream')
    started = time.time()
    first = None
    collector = Collector()
    async with client.stream('POST', url, json=body, headers=headers, timeout=timeout) as resp:
        if resp.status_code != 200:
            raw = await resp.aread()
            # An unexpected redirect from the model API is not an answer.
            status = 502 if 300 <= resp.status_code < 400 else resp.status_code
            if status == 502 and resp.status_code != 502:
                raw = json.dumps({'error': {'type': 'UnexpectedUpstreamRedirect', 'message': 'Model upstream returned HTTP ' + str(resp.status_code)}}).encode()
            response_headers = {'content-type': 'application/json'}
            for key in ('retry-after', 'x-request-id', 'x-trace-id', 'trace-id'):
                if key in resp.headers:
                    response_headers[key] = resp.headers[key]
            return httpx.Response(status, content=raw, headers=response_headers), {'stream': True, 'upstream_status': resp.status_code}
        event = []
        async for line in resp.aiter_lines():
            if not line:
                if event:
                    if first is None:
                        first = time.time() - started
                    collector.feed('\n'.join(event))
                    event = []
                    # DONE ends SSE; do not wait for TCP EOF after a complete answer.
                    # result() below still rejects missing choices/finish/usage.
                    if collector.done:
                        break
                continue
            if line.startswith('data:'):
                event.append(line[5:].lstrip(' '))
        if event:
            collector.feed('\n'.join(event))
        result = collector.result()
        if result.get('model') != body['model']:
            raise IncompleteStream('Response model mismatch')
        if not isinstance((result.get('usage') or {}).get('prompt_tokens'), int):
            raise IncompleteStream('Missing exact prompt token usage')
        return httpx.Response(200, json=result), {'stream': True, 'sse_chunks': collector.chunks, 'first_event_seconds': first, 'upstream_status': 200}
