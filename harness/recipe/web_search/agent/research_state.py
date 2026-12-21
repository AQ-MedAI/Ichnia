# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Main-agent research-state commits; immutable raw traces and round checkpoints remain."""
import json
import hashlib
import os
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from agentic.contracts import ConversationMessage, ConversationStage, MessageRole, build_compaction_marker
from recipe.web_search.agent.compress_200k import audit, count_raw
from recipe.web_search.agent.source_guard import exact_prompt_tokens
from recipe.web_search.agent import state_delta

NAME = 'commit_research_state'
PREFIX = '[research_state]\n'
INSTRUCTION = '''Maintain a compact, evidence-grounded research state using commit_research_state.
A successful commit erases ALL prior ReAct messages from your visible context. Only the original question, system instructions, and your new state remain. Write a COMPLETE replacement, not a delta. Preserve every question condition, leading and rejected candidates, decisive evidence, unresolved contradictions, failed search directions and next checks. Distinguish supported facts from hypotheses. Search failure is not proof of absence. Do not retain a chain of thought or a chronological diary.
Tool observations carry immutable O identifiers. Evidence must cite an observation you actually received. A quote, if provided, must be a verbatim contiguous excerpt of that observation; a Visit summary quote is a quote of the tool output, not necessarily the original page. URLs must occur in that observation or its request. Preserve document IDs and line numbers in locator so Find/Read can reopen the source after reset. Use concise claims, exact names/dates/negations and critical short quotes. Refer to evidence IDs from requirements/candidates. Carry forward still-useful evidence when replacing the state. Avoid redundant records. There is no separate state-token limit; preserve the evidence needed to solve the question while keeping the state concise.
Commit alone, never alongside another tool. If validation fails, the previous history is retained: correct the reported issue and resubmit. A commit is a reasoning turn and does not reset any budget. When evidence is sufficient, output your final response in the format required by the system instructions instead of committing for its own sake.'''

class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')

class Requirement(Strict):
    id: str
    condition: str
    status: Literal['supported', 'contradicted', 'unresolved']
    evidence: list[str] = Field(description='Evidence IDs from state.evidence, e.g. ["E1"]. Do not put claims or condition IDs here.')

class Candidate(Strict):
    id: str
    answer: str
    status: Literal['leading', 'alternative', 'rejected']
    supports: list[str] = Field(description='Supporting evidence IDs from state.evidence, e.g. ["E1"]. No requirement IDs or prose.')
    contradicts: list[str] = Field(description='Opposing evidence IDs from state.evidence. Use [] if none.')
    missing: list[str] = Field(description='Unmet requirement IDs from state.requirements, e.g. ["R2"]. NOT natural-language descriptions; put explanations in note or blockers.')
    note: str = Field(description='Concise free-text qualifications and remaining evidence gaps for this candidate.')

class Evidence(Strict):
    id: str
    claim: str
    observation_id: str = Field(pattern=r'^O[1-9][0-9]*$', description='Only the identifier, e.g. O1. Never copy observation text or the bracketed header here.')
    url: str
    locator: str
    quote: str
    kind: Literal['observed', 'inference']

class PathRecord(Strict):
    path: str
    outcome: str
    revisit_if: str

class State(Strict):
    requirements: list[Requirement] = Field(min_length=1)
    candidates: list[Candidate]
    evidence: list[Evidence]
    conflicts: list[str]
    investigated: list[PathRecord]
    next_checks: list[str]
    answer_status: Literal['not_ready', 'ready']
    draft_answer: str
    blockers: list[str]

def mode():
    return os.environ.get('DEEPSEARCH_RESEARCH_STATE', '')

def enabled():
    return mode() in ('fixed10', 'autonomous')

def incremental():
    return os.environ.get('DEEPSEARCH_STATE_DELTA') == '1'

def instruction():
    if not incremental():return INSTRUCTION
    provenance = INSTRUCTION.split('Tool observations carry', 1)[1].split('Commit alone', 1)[0]
    return state_delta.INSTRUCTION+'\nTool observations carry'+provenance

def definition():
    schema = State.model_json_schema()
    defs = schema.pop('$defs', {})
    def expand(v):
        if isinstance(v, list): return [expand(x) for x in v]
        if not isinstance(v, dict): return v
        if '$ref' in v: return expand(defs[v['$ref'].split('/')[-1]])
        return {k: expand(x) for k,x in v.items() if k != 'title'}
    if incremental():
        return {'type':'function','function':{'name':NAME,'description':state_delta.INSTRUCTION,
                'parameters':state_delta.schema(expand(schema))}}
    return {'type':'function','function':{'name':NAME,'description':
        'Submit a complete research state and erase prior ReAct context. Preserve the information needed to solve the original question. Must be the only tool call. Use the current base_version (initially 0).',
        'parameters':{'type':'object','properties':{'base_version':{'type':'integer'},'state':expand(schema)},
                      'required':['base_version','state'],'additionalProperties':False}}}

def text(state):
    return json.dumps(state, ensure_ascii=False, separators=(',', ':'), allow_nan=False)

def validate(arguments, runtime):
    if incremental():
        if not isinstance(arguments,dict) or set(arguments)!={'base_version','patch'}:
            raise ValueError('Expected base_version and patch only; submit incremental changes')
        if type(arguments['base_version']) is not int or arguments['base_version']!=getattr(runtime,'_research_version',0):
            raise ValueError('Stale base_version; current version is '+str(getattr(runtime,'_research_version',0)))
        merged=state_delta.merge(getattr(runtime,'_research_state',None),arguments['patch'])
        return validate_full({'base_version':arguments['base_version'],'state':merged},runtime)
    return validate_full(arguments,runtime)

def validate_full(arguments, runtime):
    if set(arguments) != {'base_version','state'}: raise ValueError('Expected base_version and state only')
    version = getattr(runtime, '_research_version', 0)
    if type(arguments['base_version']) is not int or arguments['base_version'] != version:
        raise ValueError('Stale base_version; current version is '+str(version))
    submitted = arguments['state']
    if isinstance(submitted, str):
        # Some native responses encode the nested object twice. Decode exactly once,
        # then apply the identical schema and evidence validation; no field repair.
        submitted = json.loads(submitted)
    state = State.model_validate(submitted).model_dump()
    def ids(rows):
        result = [r['id'] for r in rows]
        if len(set(result)) != len(result) or any(not x for x in result): raise ValueError('Duplicate or empty IDs')
        return set(result)
    reqs, evs = ids(state['requirements']), ids(state['evidence'])
    ids(state['candidates'])
    errors = []
    for row in state['requirements']:
        if not set(row['evidence']) <= evs: errors.append(row['id']+'.evidence: unknown evidence IDs '+text(sorted(set(row['evidence'])-evs))+'; allowed evidence IDs '+text(sorted(evs)))
        if row['status'] != 'unresolved' and not row['evidence']: errors.append(row['id']+': resolved condition requires evidence')
    for row in state['candidates']:
        for field in ['supports','contradicts']:
            bad=set(row[field])-evs
            if bad: errors.append(row['id']+'.'+field+': unknown evidence IDs '+text(sorted(bad))+'; allowed evidence IDs '+text(sorted(evs)))
        bad=set(row['missing'])-reqs
        if bad: errors.append(row['id']+'.missing: requires requirement IDs, not prose. Invalid values '+text(sorted(bad))+'; allowed requirement IDs '+text(sorted(reqs))+'. Preserve prose gaps in note or blockers; do not discard research information to satisfy the schema.')
    observations = getattr(runtime, '_research_observations', {})
    normalize = lambda s: ' '.join(s.split())
    for row in state['evidence']:
        obs = observations.get(row['observation_id'])
        if obs is None:
            errors.append(row['id']+': unknown observation ID: '+row['observation_id'])
            continue
        if row['quote'] and normalize(row['quote']) not in normalize(obs['content']):
            errors.append(row['id']+': Quote is not present in '+row['observation_id']+'; use an exact contiguous excerpt or empty quote')
        if row['url'] and row['url'] not in obs['content'] and row['url'] not in obs['request']:
            errors.append(row['id']+': URL not present in cited observation or request: '+row['observation_id'])
    if errors: raise ValueError('Fix all listed issues before resubmitting:\n'+'\n'.join(errors))
    return state

def annotate(runtime, outcomes):
    observations = getattr(runtime, '_research_observations', {})
    for outcome in outcomes:
        oid = 'O'+str(len(observations)+1)
        observations[oid] = {'content':outcome.message.content or '',
                             'request':text(outcome.request.arguments), 'tool':outcome.message.name}
        outcome.message.content = '['+oid+' tool observation]\n'+(outcome.message.content or '')
    runtime._research_observations = observations

def apply_state(runtime, marker, version):
    counts = dict(Counter(x['tool'] for x in getattr(runtime, '_research_observations', {}).values()))
    policy = ('Next scheduled commit is after ten additional research turns; wait for its instruction.' if mode() == 'fixed10'
              else 'Choose the next commit when useful; no immediate repeat is needed.')
    receipt = ConversationMessage.user('Harness receipt: research state version '+str(version)+' was successfully committed. The old messages were intentionally removed; their absence does NOT mean the actions have not happened. Tool observations already executed in this attempt: '+text(counts)+'. Continue from the retained evidence and remaining gaps. If the conclusion is established, output your final response in the format required by the system instructions now. '+policy)
    runtime._append_messages([marker, receipt])
    return [marker, receipt]

async def prepare(runtime, client, step, tools):
    if not getattr(runtime, '_research_initialized', False):
        policy = ('Commit when instructed after ten research turns; do not commit earlier.' if mode() == 'fixed10'
                  else 'Choose when to commit: after a meaningful research phase or when accumulated history obscures useful evidence. Avoid unnecessary commits.')
        runtime._append_messages([ConversationMessage.user(instruction()+'\n'+policy)])
        runtime._research_initialized = True
        runtime._research_version = 0
        runtime._research_last_commit_turn = 0
        runtime._research_observations = {}
    tools = list(tools or [])
    if not any(t['function']['name'] == NAME for t in tools): tools.append(definition())
    runtime.tools = tools
    visible = runtime._build_visible_conversation()
    before = await exact_prompt_tokens(client, visible, tools)
    # The local counter includes allocation reserve. Calibrate raw input against
    # normal generation usage; never send a separate generation to count tokens.
    raw = max(1, (before - 1024) / 1.05)
    estimated = round(raw * getattr(runtime, '_research_count_ratio', 1.0))
    safety = estimated >= int(os.environ.get('DEEPSEARCH_STATE_AT_TOKENS', '196608'))
    turn = int(runtime._assistant_turn_count)
    due = mode() == 'fixed10' and turn - runtime._research_last_commit_turn >= 10
    final = step.stage == ConversationStage.FORCE_FINAL_AWAIT_ASSISTANT
    forced = (due or safety or getattr(runtime, '_research_force_commit', False)) and not final
    runtime._research_commit_allowed = mode() == 'autonomous' or forced
    if forced:
        reminder = ConversationMessage.user('Context reached the research-state checkpoint threshold. Before further research, call commit_research_state alone with '+('an incremental patch' if incremental() else 'a COMPLETE replacement state')+'. Current base_version='+str(runtime._research_version)+'. Preserve decisive evidence and unresolved conditions. Previous context is erased only on success. This does not reset the 300-turn research budget.')
        # Request-only reminder is reconstructed deterministically after resume; it is not accumulated.
        visible = visible + [reminder]
    return step.model_copy(update={'visible_conversation':visible,'full_conversation':list(runtime._full_conversation)}), tools, forced

async def commit(orchestrator, runtime, step, assistant_message, task_id, turn_idx, usage, timing):
    calls = assistant_message.tool_calls or []
    if not any(c.function.name == NAME for c in calls): return None
    state = None
    try:
        if len(calls) != 1: raise ValueError('Commit must be the only call; no tool in this batch was executed')
        if not getattr(runtime, '_research_commit_allowed', False): raise ValueError('Fixed10 policy: wait for the checkpoint instruction')
        state = validate(calls[0].function.arguments, runtime)
        tokens = await count_raw(orchestrator.model_client, [{'role':'user','content':text(state)}], thinking=False)
    except (ValueError, TypeError) as exc:
        error = str(exc)[:6000]
        messages = [ConversationMessage.tool('STATE_NOT_COMMITTED: '+error,tool_call_id=c.id,name=c.function.name) for c in calls]
        result = runtime.apply_batch_tool_messages(messages, tools_exhausted=False)
        orchestrator._sync_trace(task_id,result.appended_messages)
        audit({'kind':'research_state_rejected','turn':turn_idx,'error':error,'history_preserved':True})
        info,reward = orchestrator._build_step_info(step_result=result,assistant_message=assistant_message,tool_outcomes=[],usage=usage,inference_timing=timing)
        info['research_state_rejected'] = error
        return result,reward,False,None,info
    # Complete the tool exchange first. The outer loop persists this entire round before next inference.
    version = runtime._research_version+1
    result = runtime.apply_batch_tool_messages([ConversationMessage.tool('STATE_COMMITTED version='+str(version),tool_call_id=calls[0].id,name=NAME)], tools_exhausted=False)
    orchestrator._sync_trace(task_id,result.appended_messages)
    visible = runtime._build_visible_conversation()
    prefix = 0
    while prefix < len(visible) and visible[prefix].role == MessageRole.SYSTEM: prefix += 1
    if prefix < len(visible) and visible[prefix].role == MessageRole.USER: prefix += 1
    memory = PREFIX+text({'version':version,'state':state})+'\n'+instruction()+'\nRemaining assistant turns: '+str(max(0,(runtime.config.max_turns or 650)-int(runtime._assistant_turn_count)))
    marker = build_compaction_marker(summary=memory,prefix_len=prefix,compressed_count=len(visible)-prefix)
    # Validate compaction on a clone before changing the active visible history.
    probe = runtime.clone(); apply_state(probe,marker,version)
    candidate = probe._build_visible_conversation()
    if any(m.tool_calls or m.role == MessageRole.TOOL for m in candidate): raise RuntimeError('Old ReAct exchange survived reset')
    if incremental():
        previous=getattr(runtime,'_research_state',None)
        change={'base_version':version-1,'version':version,'patch':calls[0].function.arguments['patch'],
                'previous_state_sha256':hashlib.sha256(text(previous).encode()).hexdigest(),
                'state_sha256':hashlib.sha256(text(state).encode()).hexdigest()}
        runtime._research_changes=list(getattr(runtime,'_research_changes',[]))+[change]
        audit({'kind':'research_state_delta','turn':turn_idx,**change})
    runtime._research_version = version
    runtime._research_force_commit = False
    runtime._research_context_recoveries = 0
    runtime._research_last_commit_turn = int(runtime._assistant_turn_count)
    runtime._research_state = state
    orchestrator._sync_trace(task_id,apply_state(runtime,marker,version))
    if runtime.stage == ConversationStage.FORCE_FINAL_AWAIT_ASSISTANT:
        final_message = ConversationMessage.user('The research turn budget is exhausted. Do not call tools or submit state again. Give your best final response now in the format required by the system instructions using the evidence already collected.')
        runtime._append_messages([final_message])
        orchestrator._sync_trace(task_id,[final_message])
    result = result.model_copy(update={'visible_conversation':runtime._build_visible_conversation(),'full_conversation':list(runtime._full_conversation)})
    audit({'kind':'research_state_commit','version':version,'turn':turn_idx,'state_tokens':tokens,'state':state,'mode':mode(),'retained_recent_turns':0})
    runtime.reset_rollback_counter()
    info,reward = orchestrator._build_step_info(step_result=result,assistant_message=assistant_message,tool_outcomes=[],usage=usage,inference_timing=timing)
    info.update(research_state_version=version,research_state_tokens=tokens)
    return result,reward,False,None,info
