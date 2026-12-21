# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Validate configured inputs and the isolated serving toolchain before GPU startup."""
import argparse
import collections
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import config as deployment_config

sys.path[:0] = [str(Path(__file__).resolve().parent), deployment_config.HARNESS_DIR]


def validate_configuration():
    import yaml
    from protocol import QUESTION_COUNT, SLOTS, SUITE, VARIANTS, config, task_plan
    from recipe.web_search.config import WebSearchEvalConfig

    dataset = Path(deployment_config.DATASET)
    raw = dataset.read_bytes()
    dataset_sha256 = hashlib.sha256(raw).hexdigest()
    if dataset_sha256 != SUITE['dataset_sha256']:
        raise ValueError('Dataset SHA does not match the selected suite')
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    tasks = task_plan(rows)
    if len(tasks) != QUESTION_COUNT or len({task['id'] for task in tasks}) != QUESTION_COUNT:
        raise ValueError('Task plan count or identity mismatch')
    counts = collections.Counter(task['server_slot'] for task in tasks)
    all_counts = [counts[slot] for slot in range(SLOTS)]
    if set(counts) - set(range(SLOTS)) or max(all_counts) - min(all_counts) > 1:
        raise ValueError('Task assignments are not balanced across the configured slots')
    template = yaml.safe_load((Path(deployment_config.VARIANT_DIR) / 'template.yaml').read_text())
    gateway_endpoint = f'http://127.0.0.1:{deployment_config.GATEWAY_PORT_BASE}'
    generated = config(template, variant=VARIANTS[0], endpoint=gateway_endpoint,
                       summary_endpoint=gateway_endpoint, effort=100,
                       dataset_path=str(dataset))
    WebSearchEvalConfig.model_validate(generated, strict=True)
    return dict(questions=len(rows), slots=dict(counts), variant=VARIANTS[0],
                dataset_sha256=dataset_sha256, gateway_endpoint=gateway_endpoint)


def validate_serving_toolchain():
    for name in ('aiohttp', 'httpx', 'openai', 'yaml', 'psutil', 'pydantic',
                 'json_repair', 'rollout_runtime.runtime.claim_worker',
                 'agentic.tools.web_search.scrape', 'artifact_pack', 'pack_workflow_io', 'vllm'):
        importlib.import_module(name)
    from transformers import AutoConfig, AutoTokenizer
    from vllm.reasoning import ReasoningParserManager
    import torch

    tokenizer = AutoTokenizer.from_pretrained(deployment_config.WEIGHTS, local_files_only=True)
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': 'Test'}],
                                          tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if '<think>' not in prompt:
        raise ValueError('Configured tokenizer does not enable the required thinking template')
    parser = ReasoningParserManager.get_reasoning_parser('qwen3')(tokenizer)
    if parser is None or torch.cuda.is_initialized():
        raise RuntimeError('CPU preflight failed its parser or CUDA-isolation check')
    model = AutoConfig.from_pretrained(deployment_config.WEIGHTS, local_files_only=True)
    return dict(model_type=model.model_type, reasoning_parser='qwen3', cuda_initialized=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-only', action='store_true', help='Check dataset, task assignment and variant config without loading weights')
    args = parser.parse_args()
    result = dict(at=time.time(), passed=True, **validate_configuration())
    if args.config_only:
        result['scope'] = 'configuration'
    else:
        result.update(validate_serving_toolchain(), scope='serving_toolchain')
        destination = Path(deployment_config.WORK_DIR) / 'CPU_PREFLIGHT.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
