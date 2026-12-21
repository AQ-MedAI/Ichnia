# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Independent DS task/config contracts; no job mutation or remote launch."""
import copy
import hashlib
import json
import os
from pathlib import Path

import config as deployment_config

SUITE_PATH = os.environ.get('ICHNIA_SUITE') or str(Path(deployment_config.VARIANT_DIR) / 'suite.json')
SUITE = json.loads(Path(SUITE_PATH).read_text())
RUN_NAME = SUITE['run_name']
QUESTION_COUNT = SUITE['question_count']
SLOTS = deployment_config.NODE_COUNT * deployment_config.SERVICES_PER_NODE
BENCHMARK_NAME = SUITE['benchmark']
ROOT = deployment_config.ROOT
MODEL = deployment_config.MODEL
WEIGHTS = deployment_config.WEIGHTS
GENERAL_ROOT = deployment_config.GENERAL_ROOT
SUMMARY = deployment_config.SUMMARY
VARIANTS = (SUITE['variant'],)


def validate_effort(effort):
    if type(effort) is not int or effort not in (50, 100):
        raise ValueError('Explicit verified numeric DS effort 50 or 100 required')


def parameters(raw, *, effort, summary=False):
    validate_effort(effort)
    b = copy.deepcopy(raw)
    if b.get('model', MODEL) not in ((MODEL, SUMMARY) if summary else (MODEL,)):
        raise ValueError('Wrong model identity')
    for key in ('thinking','reasoning_effort','enable_thinking','stream_options','presence_penalty','repetition_penalty','frequency_penalty'):
        b.pop(key,None)
    b.update(model=MODEL,temperature=1.,top_p=.95,top_k=20,min_p=0.,
        stream=False,chat_template_kwargs={'enable_thinking':True})
    if summary:
        b.update(model=SUMMARY,chat_template_kwargs={'thinking':False})
    return b


def task_plan(rows):
    if len(rows) != QUESTION_COUNT or len({r['task_id'] for r in rows}) != QUESTION_COUNT:
        raise ValueError(f'Expected {QUESTION_COUNT} unique question identities')
    # Assignment uses the configured topology, including nodes still starting.
    return [dict(run=RUN_NAME, trial=t, variant=v, unit=u, task_id=row['task_id'],
                 server_slot=u % SLOTS, id=f'{t}-{v}-{u}')
            for u, row in enumerate(rows) for t in (1,) for v in VARIANTS]


def config(template, *, variant, endpoint, summary_endpoint, effort,
           dataset_path, tokenizer_path=WEIGHTS):
    validate_effort(effort)
    if variant not in VARIANTS:
        raise ValueError('Wrong harness')
    c = copy.deepcopy(template)
    c['run']['system_prompt_render_template'] = tokenizer_path
    c['model'].update(openai_model=MODEL, openai_base_url=endpoint + '/v1',
        endpoint_profile='qwen3-thinking', temperature=1., top_p=.95,
        request_extra_body={'chat_template_kwargs': {'enable_thinking':True},'top_k':20,'min_p':0.0},
        max_output_tokens=81920)
    for key in ('presence_penalty','repetition_penalty','frequency_penalty'):c['model'].pop(key,None)
    c['agent']['max_turns'] = 650 if variant == 'no_context' else 300
    c['agent']['retry'].update(max_task_retries=0, attempt_budget_sweep_enabled=False)
    sv = SUITE.get('self_verification')
    c['agent']['self_verification'] = dict(enabled=False)
    if sv and sv.get('enabled'):
        c['agent']['self_verification'] = dict(enabled=True,
            max_reanswer_attempts=sv.get('max_reanswer_attempts', 3),
            verification_max_turns=300,
            verdict_resample_max_attempts=sv.get('verdict_resample_max_attempts', 3))
    c['benchmark'].update(data_path=dataset_path, max_concurrent=1)
    # The frozen web-search JSONL loader uses the browsecomp schema for both;
    # task IDs and the externally frozen judge identify the actual benchmark.
    c['tools'].update(serper_base_url=endpoint + '/serper', jina_base_url=endpoint + '/genericCall')
    c['tools']['raw_scrape_cache']['enabled'] = True
    c['tools']['summary_llm'].pop('temperature',None)
    c['tools']['summary_llm'].update(base_url=summary_endpoint + '/summary/v1',
        model_name=SUMMARY, cache_enabled=False,
        request_extra_body={'temperature':1.,'chat_template_kwargs': {'thinking': False}})
    return c


def environment(base, *, trial, variant, pack_endpoint, pack_token):
    if trial not in range(1, 7) or variant not in VARIANTS:
        raise ValueError('Wrong cohort')
    e = {k: v for k, v in base.items() if not k.startswith(('ICHNIA_', 'DEEPSEARCH_', 'JUDGE_'))}
    e.update(ROLL_TRIAL=str(trial), POOL_VARIANT=variant,
        DEEPSEARCH_DISABLE_ONLINE_JUDGE='1', DEEPSEARCH_RUN_ID=RUN_NAME + f'-trial-{trial}-' + variant,
        SEARCH_BACKEND=SUITE['search_backend'], JINA_CACHE_DIR=GENERAL_ROOT,
        JINA_READ_DISABLE_CLIENT_LIMITS='1', JINA_SEARCH_DISABLE_CLIENT_LIMITS='1',
        JINA_TENANT_LIMITER_ENABLED='0', ICHNIA_FIND_READ_PRESERVE='1', ICHNIA_FIND_READ='1',
        ICHNIA_COMPRESS_200K='0', ICHNIA_CONTEXT_FOLDING='0', ICHNIA_THINK='0',
        DEEPSEARCH_ANSWER_AT_TOKENS='196608' if variant == 'no_context' else '0',
        ICHNIA_PACK_SERVICE_URL=pack_endpoint, ICHNIA_PACK_TOKEN_FILE=pack_token,
        ICHNIA_PACK_ALLOWED_ROOTS=json.dumps([ROOT, GENERAL_ROOT]))
    if variant in ('incremental_state', 'incremental_state_self_verify'):
        e.update(DEEPSEARCH_RESEARCH_STATE='autonomous', DEEPSEARCH_STATE_DELTA='1',
                 DEEPSEARCH_STATE_AT_TOKENS='196608')
    return e


def write_plan(source, output, *, effort):
    validate_effort(effort)
    raw = Path(source).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    tasks = task_plan(rows)
    plan = dict(schema=1, run=RUN_NAME, root=ROOT, source_dataset_sha256=hashlib.sha256(raw).hexdigest(),
        model=MODEL, weights=WEIGHTS, reasoning_effort=effort, summary=SUMMARY,
        server_slots=SLOTS, concurrency_per_server=32, total_trajectories=len(tasks),
        tasks=tasks, admission_open=False, infrastructure_retries_preserve_identity=True,
        glm_result_reuse=False, benchmark=BENCHMARK_NAME)
    with Path(output).open('x') as f:
        json.dump(plan, f, ensure_ascii=False)
    return plan
