# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Every ten assistant turns, compact only history older than ten turns."""
import asyncio
import hashlib
import json
import httpx
from agentic.contracts import MessageRole, build_compaction_marker
from recipe.web_search.agent.context_compression_tool import (
    SYSTEM_PROMPT, USER_PROMPT_TEMPLATE, ContextCompressionTool,
)
from recipe.web_search.agent.compress_200k import (
    audit, count_raw, inner_client, render_history, apply_memory,
)
from recipe.web_search.agent.source_guard import exact_prompt_tokens

INTERVAL = 10
KEEP_TURNS = 10
OUTPUT_BUDGETS = (81920, 131072, 131072)
INPUT_LIMIT = 129000
MEMORY_PREFIX = '[context_compression_summary]\n'


def split_history(messages):
    prefix = 0
    while prefix < len(messages) and messages[prefix].role == MessageRole.SYSTEM:
        prefix += 1
    if prefix < len(messages) and messages[prefix].role == MessageRole.USER:
        prefix += 1
    turns = [i for i, m in enumerate(messages) if i >= prefix
             and m.role == MessageRole.ASSISTANT
             and not (m.content or '').startswith(MEMORY_PREFIX)]
    if len(turns) <= KEEP_TURNS:
        return prefix, prefix
    # A complete assistant action plus its observations stays on the same side.
    return prefix, turns[-KEEP_TURNS]


def summary_inputs(messages):
    previous = '(none yet)'
    delta = []
    for m in messages:
        if (m.content or '').startswith(MEMORY_PREFIX):
            previous = m.content[len(MEMORY_PREFIX):]
        else:
            delta.append(m)
    return previous, render_history(delta)


async def summarize(client, question, text, previous='(none yet)', *, depth=0):
    client = inner_client(client)
    messages = [dict(role='system', content=SYSTEM_PROMPT), dict(role='user',
        content=USER_PROMPT_TEMPLATE.format(task_context=question,
            new_context=text, previous_summary=previous))]
    tokens = await count_raw(client, messages, thinking=True)
    if tokens > INPUT_LIMIT:
        if depth >= 12 or len(text) < 2:
            raise RuntimeError('Compression input cannot fit with thinking output reserve')
        midpoint = len(text) // 2
        # Update the same state sequentially; no bytes silently truncated.
        first = await summarize(client, question, text[:midpoint], previous, depth=depth+1)
        return await summarize(client, question, text[midpoint:], first, depth=depth+1)
    error = None
    from agentic.request_identity import headers as correlation_headers
    call_headers=correlation_headers()
    budget_index = 0
    for attempt in range(len(OUTPUT_BUDGETS)):
        budget = OUTPUT_BUDGETS[budget_index]
        output_truncated = False
        payload = dict(model=client._config.model, messages=messages,
            temperature=1.0,
            top_p=0.95, top_k=20, max_tokens=budget,
            stream=False, chat_template_kwargs={'enable_thinking': True})
        try:
            assert tokens + budget + 1024 <= 262144
            async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(1800, connect=10)) as http:
                response = await http.post(client._config.api_base.rstrip('/')+'/chat/completions', json=payload,headers=call_headers)
                response.raise_for_status()
                data = response.json()
            choice = data['choices'][0]
            content = (choice['message'].get('content') or '').strip()
            summary = ContextCompressionTool._sanitize_output(content)
            valid, reason = ContextCompressionTool._validate_summary(summary)
            audit(dict(kind='summary_call',strategy='reasoning_think',input_tokens=tokens,
                depth=depth,attempt=attempt,request=payload,response=data,
                valid=valid,validation_error=reason))
            output_truncated = choice.get('finish_reason') == 'length'
            if choice.get('finish_reason') != 'stop' or not valid:
                raise RuntimeError('Incomplete compression output: '+str(choice.get('finish_reason'))+'; '+reason)
            return summary
        except Exception as exc:
            error = type(exc).__name__+': '+str(exc)
            audit(dict(kind='summary_error',strategy='reasoning_think',attempt=attempt,
                input_tokens=tokens,max_tokens=budget,error=error))
            # A larger output allowance cannot repair a rejected request.
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            if status is not None and 400 <= status < 500 and status not in (408, 429):
                break
            # Only explicit output truncation warrants a larger output budget.
            if output_truncated:
                budget_index = min(budget_index + 1, len(OUTPUT_BUDGETS) - 1)
            if attempt < len(OUTPUT_BUDGETS)-1:
                await asyncio.sleep(2)
    raise RuntimeError('Thinking compression failed: '+str(error))


async def prepare(runtime, client, question, *, counter=exact_prompt_tokens, summarizer=summarize):
    turn = int(runtime._assistant_turn_count)
    if turn < INTERVAL or turn % INTERVAL or getattr(runtime, '_xyz_last_checked', -1) == turn:
        return None
    runtime._xyz_last_checked = turn
    visible = runtime._build_visible_conversation()
    prefix, boundary = split_history(visible)
    if boundary <= prefix:
        audit(dict(kind='compression_check',strategy='reasoning_think',turn=turn,
            outcome='no_history_older_than_ten_turns'))
        return None
    before = await counter(client, visible, runtime.tools)
    previous, text = summary_inputs(visible[prefix:boundary])
    summary_received = False
    try:
        summary = await summarizer(client, question, text, previous)
        summary_received = True
        marker = build_compaction_marker(summary=MEMORY_PREFIX+summary,
            prefix_len=prefix, compressed_count=boundary-prefix)
        probe = runtime.clone()
        apply_memory(probe, marker)
        candidate = probe._build_visible_conversation()
        recent = visible[boundary:]
        assert candidate[-len(recent):] == recent, 'Recent ten turns changed'
        after = await counter(client, candidate, runtime.tools)
        if after >= before or after + 1024 >= 262144:
            raise RuntimeError('Summary did not reduce context safely; retained ten turns untouched')
        audit(dict(kind='compression',strategy='reasoning_think',turn=turn,
            before_tokens=before,after_tokens=after,compressed_messages=boundary-prefix,
            retained_recent_messages=len(recent),retained_recent_turns=KEEP_TURNS,
            thinking=True,prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()))
        return marker
    except Exception as exc:
        audit(dict(kind='compression_failed',strategy='reasoning_think',turn=turn,
            error=type(exc).__name__+': '+str(exc),history_preserved=True))
        if not summary_received:
            runtime._xyz_last_checked = -1
            # Fail this worker before consuming another main-model turn. The
            # pool can restore the last complete checkpoint with its bounded
            # infrastructure policy; a provider refusal remains terminal.
            raise RuntimeError('CompressionRecoveryRequired: '+str(exc)) from exc
        return None
