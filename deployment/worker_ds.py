# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""One original harness task, explicitly packed final publication; no shared tree copy."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import signal
from pathlib import Path
import sys
import time

from common_ds import load, paths
from protocol import config, environment, SUMMARY, BENCHMARK_NAME


def main():
    # Storage-only transport revision; original checkpoint/model identity stays.
    os.environ['ICHNIA_PACK_RETRY_V1'] = '1'
    from pack_retry_v1 import install
    install()
    # run_eval_config starts the actual runner in a separate process group.
    # Killing only this worker's group otherwise leaves a live, orphaned writer.
    def stop_descendants(signum, frame):
        import psutil
        children = psutil.Process().children(recursive=True)
        for child in reversed(children):
            try:
                child.terminate()
                child.resume()
            except psutil.NoSuchProcess:
                pass
        def alive(child):
            try:
                return child.is_running() and child.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return False
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if not any(alive(c) for c in children):
                break
            time.sleep(.1)
        for child in children:
            try:
                if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                    child.kill()
            except psutil.NoSuchProcess:
                pass
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop_descendants)
    signal.signal(signal.SIGINT, stop_descendants)
    p = argparse.ArgumentParser()
    p.add_argument('--settings', required=True)
    p.add_argument('--trial', type=int, required=True)
    p.add_argument('--variant', required=True)
    p.add_argument('--unit', type=int, required=True)
    p.add_argument('--attempt', required=True)
    a = p.parse_args()
    # Versioned storage-only migration applies at the next worker boundary.
    # Existing runners keep their frozen harness and are never interrupted.
    cache_settings = Path(a.settings).with_name('settings.localcache-v1.json')
    if cache_settings.is_file():
        a.settings = str(cache_settings)
    s, rows, records = load(a.settings)
    if s.get('general_cache_adapter') == 'node-local-v1':
        os.environ['ICHNIA_GENERAL_LOCAL_URL'] = s['general_cache_url']
    loc = paths(s, a.trial, a.variant, a.unit)
    existing = records.read_json(loc['receipt'])
    if existing is not None:
        if existing['task_id'] != rows[a.unit]['task_id'] or existing['server_slot'] != s['slot']:
            raise ValueError('Existing receipt identity mismatch')
        return
    import yaml
    from rollout_runtime.runtime import claim_worker as worker
    from pack_artifacts import publish_result_tree
    local = Path(s['local_root']) / f'trial-{a.trial}' / a.variant
    local.mkdir(parents=True, exist_ok=True)
    cfg = config(yaml.safe_load(Path(s['template']).read_text()), variant=a.variant,
        endpoint=s['gateway_url'], summary_endpoint=s['gateway_url'], effort=100,
        dataset_path=s['dataset'], tokenizer_path=s['weights'])
    from recipe.web_search.config import WebSearchEvalConfig
    WebSearchEvalConfig.model_validate(cfg, strict=True)
    cfg_path = local / 'config.yaml'
    text = yaml.safe_dump(cfg, sort_keys=False)
    if cfg_path.exists() and cfg_path.read_text() != text:
        raise ValueError('Frozen configuration changed')
    if not cfg_path.exists():
        # Different tasks may initialize this same local cohort concurrently.
        temp = cfg_path.with_name(f'config-{os.getpid()}.tmp')
        temp.write_text(text)
        os.replace(temp, cfg_path)
    os.environ.update(environment(os.environ, trial=a.trial, variant=a.variant,
                                  pack_endpoint=s['pack_url'], pack_token=s['pack_token']))
    os.environ.update(HARNESS_EXPECTED_FINGERPRINT=s['release_fingerprint'],
        LOCAL_VLLM_API_KEY='EMPTY', SERPER_API_KEY='LOCAL_GATEWAY',
        SERPER_BASE_URL=s['gateway_url'] + '/serper', JINA_API_KEY='LOCAL_GATEWAY',
        JINA_BASE_URL=s['gateway_url'] + '/genericCall', JINA_READ_USE_GATEWAY='1',
        JINA_SEARCH_API_KEY='LOCAL_GATEWAY', JINA_SEARCH_BASE_URL=s['gateway_url']+'/genericCall',
        PYTHONPATH=s['harness'] + os.pathsep + os.environ.get('PYTHONPATH', ''),
        PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    if s.get('general_cache_adapter') == 'node-local-v1':
        os.environ['SERPER_BASE_URL'] = s['local_search_url'] + '/serper'
    @contextmanager
    def local_lock(destination, owner):
        lock_dir = Path(s['local_root']) / 'task-locks'
        lock_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(str(destination).encode()).hexdigest()
        with (lock_dir / (key + '.lock')).open('a+b') as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
    def publish(source, destination):
        publish_result_tree(source, destination, Path(s['run_root']) / 'artifact-packs' / f'slot-{s["slot"]}',
            Path(s['local_root']) / 'artifact-staging', records, writers_frozen=True)
    # Explicit integration points in this isolated worker process, not a global
    # filesystem monkeypatch. Scheduler fences task ownership across hosts.
    worker.unit_execution_lock = local_lock
    worker.publish_tree = publish
    task = dict(unit_id=a.unit, item_index=a.unit, config_path=str(cfg_path),
                data_path=s['dataset'], policy=a.variant, benchmark=BENCHMARK_NAME)
    args = argparse.Namespace(output_root=loc['trial'] / 'results', local_output_root=local / 'work',
        harness_root=Path(s['harness']), model_base_url=s['gateway_url'] + '/v1',
        model_id=s['model'], summary_base_url=s['gateway_url'] + '/summary/v1',
        summary_model_id=SUMMARY, python=sys.executable, release_receipt=s.get('release_receipt'))
    result = worker.run_unit(task, args, owner=a.attempt)
    records.put_json(loc['receipt'], dict(at=time.time(), result_path=str(result),
        task_id=rows[a.unit]['task_id'], server_slot=s['slot'], storage='pack-v1',
        model=s['model'], release=s['release_fingerprint']), immutable=True)


if __name__ == '__main__':
    main()
