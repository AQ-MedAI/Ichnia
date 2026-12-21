# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Run one native harness task via API, with durable turn checkpoints and packs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


def digest(value):
    return hashlib.sha256(value).hexdigest()


def configure(template, *, variant, model, gateway, dataset):
    import copy
    config = copy.deepcopy(template)
    config['run'].update(system_prompt_render_template=None, env_file=None)
    config['model'].update(openai_model=model, openai_base_url=gateway + '/v1',
        endpoint_profile=None, api_key_env='LOCAL_VLLM_API_KEY', request_extra_body={})
    config['model'].pop('repetition_penalty', None)
    config['benchmark'].update(data_path=str(dataset), max_tasks=1, max_concurrent=1)
    config['agent']['max_turns'] = 650 if variant == 'no_context' else 300
    config['agent'].setdefault('self_verification', {})['enabled'] = variant == 'incremental_state_self_verify'
    config['agent']['retry'].update(max_task_retries=0, attempt_budget_sweep_enabled=False)
    config['tools'].update(jina_base_url=gateway + '/genericCall')
    config['tools']['summary_llm'].update(base_url=gateway + '/summary/v1', model_name=model,
        api_key_env='LOCAL_VLLM_API_KEY', request_extra_body={'thinking': {'type': 'disabled'}})
    config['judge']['online'] = False
    return config


def execute(settings, unit):
    import yaml
    from recipe.common.runtime_identity import runtime_identity
    from recipe.web_search.config import WebSearchEvalConfig
    from agentic.tools.web_search.pack_io import backend
    from pack_workflow_io import Records
    from pack_artifacts import publish_result_tree
    from rollout_runtime.runtime.claim_worker import validate_benchmark_results

    root, local = Path(settings['root']), Path(settings['local'])
    repo = Path(settings['repo'])
    variant = settings['variant']
    data = (repo / 'data/selected_inputs.jsonl').read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    suite = json.loads((repo / 'variants' / variant / 'suite.json').read_text())
    if digest(data) != suite['dataset_sha256'] or len(rows) != suite['question_count']:
        raise ValueError('Dataset differs from the published suite')
    fingerprint = runtime_identity(repo / 'harness')['source_fingerprint']
    if fingerprint != settings['fingerprint']:
        raise ValueError('Harness source changed during evaluation')
    destination = root / 'trial-1/results' / variant / 'browsecomp' / f'unit-{unit:06d}'
    receipt_path = root / 'trial-1/receipts' / variant / f'{unit}.json'
    records = Records(root, backend(root))
    lock_dir = local / 'locks'; lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f'{unit}.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing = records.read_json(receipt_path)
        if existing is not None:
            if (existing['task_id'], existing['model'], existing['release']) != (rows[unit]['task_id'], settings['model'], fingerprint):
                raise ValueError('Existing completion identity mismatch')
            print(json.dumps(dict(event='already_completed', variant=variant, unit=unit)), flush=True)
            return
        work = local / 'tasks' / f'unit-{unit:06d}' / uuid.uuid4().hex
        work.mkdir(parents=True)
        subset = work / 'input.jsonl'
        subset.write_text(json.dumps(rows[unit], ensure_ascii=False) + '\n')
        template = yaml.safe_load((repo / 'variants' / variant / 'template.yaml').read_text())
        config = configure(template, variant=variant, model=settings['model'], gateway=settings['gateway'], dataset=subset)
        config['run'].update(output_dir=str(work / 'run'), resume=True)
        WebSearchEvalConfig.model_validate(config, strict=True)
        config_path = work / 'config.yaml'
        config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        # Transport ports and attempt paths can change on resume; task/model/policy cannot.
        contract = configure(template, variant=variant, model=settings['model'], gateway='http://transport.invalid', dataset='input.jsonl')
        identity = dict(release=fingerprint, config=contract, question=rows[unit],
                        model_endpoint=settings['model_endpoint'], tools_endpoint=settings['tools_endpoint'])
        environment = dict(os.environ,
            DEEPSEARCH_CHECKPOINT_ROOT=str(root / 'trial-1/checkpoints' / variant / 'browsecomp' / f'unit-{unit:06d}'),
            DEEPSEARCH_LOCAL_LOG_ROOT=str(work),
            DEEPSEARCH_CHECKPOINT_IDENTITY=digest(json.dumps(identity, sort_keys=True).encode()))
        started = time.time()
        with (work / 'worker.log').open('ab') as log:
            result = subprocess.run([sys.executable, '-m', 'recipe.web_search.runners.run_eval_config',
                '--config', str(config_path), '--resume'], cwd=repo / 'harness', env=environment,
                stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Runner failed ({result.returncode}); see {work / "worker.log"}')
        validate_benchmark_results(work)
        result_file = work / 'run/run_1/benchmark_results.jsonl'
        saved = json.loads(result_file.read_text().strip())
        if saved['task_id'] != rows[unit]['task_id'] or saved['ground_truth'] != rows[unit]['ground_truth']:
            raise ValueError('Saved result identity mismatch')
        (work / 'COMPLETED').write_text(json.dumps(dict(unit_id=unit, time=time.time(), model=settings['model'])))
        publish_result_tree(work, destination, root / 'artifact-packs' / f'slot-{unit % 4}',
            local / 'artifact-staging', records, writers_frozen=True)
        receipt = dict(at=time.time(), result_path=str(destination), task_id=rows[unit]['task_id'],
                       server_slot=unit % 4, storage='pack-v1', model=settings['model'], release=fingerprint)
        records.put_json(receipt_path, receipt, immutable=True)
        print(json.dumps(dict(event='completed', variant=variant, unit=unit, task_id=rows[unit]['task_id'],
            answer=saved['output'], elapsed=round(time.time() - started, 2), local=str(work))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--unit', type=int, required=True)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    repo = Path(settings['repo'])
    sys.path[:0] = [str(repo / 'deployment'), str(repo / 'harness')]
    variant = settings['variant']
    os.environ.update(ICHNIA_ROOT=settings['root'], ICHNIA_WORK_DIR=settings['local'],
        ICHNIA_VARIANT_DIR=str(repo / 'variants' / variant), ICHNIA_MODEL=settings['model'],
        ICHNIA_SUMMARY_MODEL=settings['model'], ICHNIA_NODE_COUNT='1')
    from protocol import environment
    os.environ.update(environment(os.environ, trial=1, variant=variant,
        pack_endpoint=settings['pack_url'], pack_token=settings['token_file']))
    token = Path(settings['token_file']).read_text().strip()
    os.environ.update(LOCAL_VLLM_API_KEY=token, JINA_API_KEY=token, JINA_SEARCH_API_KEY=token,
        JINA_BASE_URL=settings['gateway'] + '/genericCall', JINA_SEARCH_BASE_URL=settings['gateway'] + '/genericCall',
        JINA_READ_USE_GATEWAY='1', JINA_DIRECT_HTTP_FALLBACK='0', JINA_PUBLIC_FALLBACK='0',
        PYTHONPATH=str(repo / 'harness') + os.pathsep + str(repo / 'deployment'),
        PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
        HARNESS_EXPECTED_FINGERPRINT=settings['fingerprint'], ICHNIA_PACK_RETRY_V1='1')
    from pack_retry_v1 import install
    install()
    execute(settings, args.unit)


if __name__ == '__main__':
    main()
