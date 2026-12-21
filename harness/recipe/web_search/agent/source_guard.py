# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed exact chat-template capacity gate for ephemeral source observations."""
import json
import httpx
import asyncio
import hashlib
import os
import time
from pathlib import Path


async def provider_count(base, payload, *, client=None, total_seconds=21600,
                         request_seconds=240, sleep=asyncio.sleep):
    """Retry infrastructure failures in this step, without changing agent state."""
    started=time.monotonic();attempt=0
    key=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    def record(**event):
        root=os.environ.get('DEEPSEARCH_LOCAL_LOG_ROOT')
        if root:
            p=Path(root)/'count-transport-events.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('a') as f:f.write(json.dumps(dict(time=time.time(),request_sha256=key,attempt=attempt,**event))+'\n')
    owned=client is None
    from agentic.request_identity import headers as correlation_headers
    call_headers=correlation_headers()
    http=client or httpx.AsyncClient(trust_env=False,timeout=httpx.Timeout(request_seconds,connect=30))
    try:
        while True:
            remaining=total_seconds-(time.monotonic()-started)
            if remaining<=0:raise RuntimeError('TokenCountUnavailable: infrastructure retry deadline exhausted; checkpoint preserved')
            attempt+=1;retry_after=0
            try:
                reply=await asyncio.wait_for(http.post(base+'/tokenize',json=payload,headers=call_headers),timeout=min(request_seconds,remaining))
                if reply.status_code>=400:
                    # Error responses contain provider diagnostics, never authorization headers.
                    detail=reply.text[:1000]
                    record(kind='http_error',status=reply.status_code,detail=detail)
                    if reply.status_code not in (408,429,500,502,503,504):
                        raise RuntimeError('TokenCountRejected HTTP '+str(reply.status_code)+': '+detail)
                    try:retry_after=max(0,float(reply.headers.get('retry-after','0')))
                    except ValueError:pass
                else:
                    count=reply.json().get('count')
                    if type(count) is not int or count<0:raise RuntimeError('TokenCountProtocolError: missing valid count')
                    if attempt>1:record(kind='recovered',elapsed=time.monotonic()-started)
                    return count
            except (httpx.TransportError,asyncio.TimeoutError) as exc:
                record(kind='transport_error',exception_type=type(exc).__name__,detail=str(exc)[:300])
            delay=max(retry_after,min(60,5*2**min(attempt-1,4)))
            await sleep(min(delay,max(0,total_seconds-(time.monotonic()-started))))
    finally:
        if owned:await http.aclose()


async def exact_prompt_tokens(model_client, messages, tools):
    client=model_client
    while hasattr(client,'_inner'):client=client._inner
    config=client._config
    base=config.api_base.rstrip('/')
    if base.endswith('/v1'):base=base[:-3]
    raw=[client._normalize_outbound_message(client._to_model_message(m)) for m in messages]
    extra=client._merged_extra_body(None)
    payload=dict(model=config.model,messages=raw,tools=tools,add_generation_prompt=True,
                 chat_template_kwargs=extra.get('chat_template_kwargs',{}))
    return await provider_count(base,payload)


async def guard_source_outcomes(runtime, outcomes, model_client, *, counter=exact_prompt_tokens):
    sources=[]
    for outcome in outcomes:
        if outcome.message.name not in {'find','read'}:continue
        try:value=json.loads(outcome.message.content or '')
        except (ValueError,TypeError):continue
        if value.get('status')=='ok':sources.append((outcome,value))
    if not sources:return
    probe=runtime.clone()
    probe._append_messages([o.message for o in outcomes])
    messages=probe._build_visible_conversation()
    from agentic.model_clients.context_budget import output_budget, MIN_SOURCE_OUTPUT
    client=model_client
    while not hasattr(client, '_cap_max_tokens_for_context') and hasattr(client, '_inner'):
        client=client._inner
    if not hasattr(client, '_cap_max_tokens_for_context'):
        raise RuntimeError('Unified source budget requires the request budget wrapper')
    reserve=int(client._inner.max_output_tokens)
    margin=max(1024,int(client.context_safety_margin or 0))
    budget=client._inner.context_window
    reason=None;count=None
    allowed=None;baseline_count=None
    try:
        if not budget:raise ValueError('UNKNOWN_CONTEXT_WINDOW')
        count=await counter(model_client,messages,runtime.tools)
        allowed=output_budget(count,reserve,budget,margin)
        if allowed<min(MIN_SOURCE_OUTPUT,reserve):
            # Count the same complete tool batch with source text replaced by
            # a compact refusal. Never count unmatched tool calls or only one
            # member of a parallel batch.
            source_ids={id(o) for o,_ in sources}
            compact=[]
            for outcome in outcomes:
                msg=outcome.message
                if id(outcome) in source_ids:
                    msg=msg.model_copy(update={'content':json.dumps({'status':'refused','reason':'SOURCE_TOO_LARGE','instruction':'Use find or a smaller read range.'})})
                compact.append(msg)
            baseline=runtime.clone();baseline._append_messages(compact)
            baseline_count=await counter(model_client,baseline._build_visible_conversation(),runtime.tools)
            baseline_allowed=output_budget(baseline_count,reserve,budget,margin)
            reason='HISTORY_BUDGET_EXHAUSTED' if baseline_allowed<min(MIN_SOURCE_OUTPUT,reserve) else 'SOURCE_TOO_LARGE'
    except Exception:
        reason='CONTEXT_CHECK_UNAVAILABLE'
    for outcome,value in sources:
        outcome.result.metadata['source_context_check']=dict(prompt_tokens=count,output_reserve=allowed,requested_output=reserve,safety_margin=margin,context_window=budget,baseline_prompt_tokens=baseline_count,refused=reason)
        if reason:
            instruction=('Existing conversation has exhausted the usable budget. Stop using tools and answer from existing evidence.' if reason=='HISTORY_BUDGET_EXHAUSTED' else 'No source text was inserted. Use find or read a smaller line range.' if reason=='SOURCE_TOO_LARGE' else 'Context counting is temporarily unavailable. No source text was inserted; retry later.')
            refusal=dict(status='refused',reason=reason,doc_id=value.get('doc_id'),line_count=value.get('line_count'),prompt_tokens=count,output_reserve=allowed,context_window=budget,instruction=instruction)
            text=json.dumps(refusal,ensure_ascii=False)
            outcome.result.content=text
            outcome.message=outcome.message.model_copy(update={'content':text})
