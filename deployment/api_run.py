# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""API-only evaluation: three real smoke tasks, then the published sample, then grading."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time

import httpx
import psutil

VARIANTS = ('no_context', 'incremental_state', 'incremental_state_self_verify')


def persist(path, value):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Artifact symlink rejected')
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError('Immutable artifact differs: ' + str(path))
    else:
        with path.open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    if path.read_bytes() != raw:
        raise OSError('Artifact readback failed')


def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def smoke_evidence(path):
    work = Path(path)
    worker_log = work / 'worker.log'
    if worker_log.exists() and 'model_error:' in worker_log.read_text(errors='replace'):
        raise ValueError('Smoke encountered a model error; forced recovery is not a clean API validation')
    rows = [json.loads(line) for line in (work / 'run/run_1/benchmark_results.jsonl').read_text().splitlines() if line.strip()]
    if len(rows) != 1 or not isinstance(rows[0].get('output'), str) or not rows[0]['output'].strip():
        raise ValueError('Smoke requires a nonempty saved final answer')
    tools = {}
    for file in (work / 'run/run_1/web-search-benchmark').glob('*.json'):
        trace = json.loads(file.read_text())
        for call in trace.get('tool_calls', []):
            if call.get('status') == 'success' and (call.get('metadata') or {}).get('success') is True:
                name = call.get('tool_name')
                tools[name] = tools.get(name, 0) + 1
    if not any(tools.get(name) for name in ('search', 'web_search')):
        raise ValueError('Smoke has not demonstrated a successful search')
    if not any(tools.get(name) for name in ('visit', 'scrape_and_extract_info')):
        raise ValueError('Smoke has not demonstrated a successful visit')
    return dict(task_id=rows[0]['task_id'], answer=rows[0]['output'], successful_tools=tools, local=str(work))


def stop_tree(process):
    try:
        parent = psutil.Process(process.pid)
        targets = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for target in reversed(targets):
        try:
            target.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(targets, timeout=10)
    for target in alive:
        try:
            target.kill()
        except psutil.NoSuchProcess:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    repo, root, local = map(Path, (settings['repo'], settings['root'], settings['local']))
    local.mkdir(parents=True, exist_ok=True)
    run_lock = (local / 'controller.lock').open('a+b')
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, str(repo / 'harness'))
    from recipe.common.runtime_identity import runtime_identity
    fingerprint = runtime_identity(repo / 'harness')['source_fingerprint']
    dataset = (repo / 'data/selected_inputs.jsonl').read_bytes()
    count = len([line for line in dataset.splitlines() if line.strip()])
    if count != 100:
        raise ValueError('Expected the published 100-question sample')
    hashes = {name: hashlib.sha256((repo / 'deployment' / name).read_bytes()).hexdigest()
              for name in ('api_run.py', 'api_worker.py', 'api_gateway.py')}
    manifest = dict(settings=settings, source_fingerprint=fingerprint, api_files_sha256=hashes,
        dataset_sha256=hashlib.sha256(dataset).hexdigest(), questions=count, variants=list(VARIANTS),
        host=socket.gethostname(), scope='API evaluation; no local GPU model', smoke_reused_in_full=True)
    persist(root / 'manifest.json', manifest)
    token_file = local / 'gateway.token'
    if not token_file.exists():
        with os.fdopen(os.open(token_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w') as stream:
            stream.write(secrets.token_hex(32))
    token = token_file.read_text().strip()
    active = []
    events = []
    def event(**value):
        value.update(at=time.time())
        events.append(value)
        print(json.dumps(value, ensure_ascii=False), flush=True)
        persist(root / 'events' / f'{time.time_ns()}.json', value)
    def spawn(command, log_name):
        with (local / log_name).open('ab') as log:
            p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1'))
        active.append(p)
        return p
    def ready(url, process):
        deadline = time.monotonic() + 120
        with httpx.Client(trust_env=False, timeout=3) as client:
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError('Local service exited; inspect logs')
                try:
                    response = client.get(url + '/health', headers={'Authorization': 'Bearer ' + token})
                    if response.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(.5)
        raise TimeoutError('Local service startup timed out')
    def interrupted(signum, frame):
        for process in reversed(active):
            if process.poll() is None:
                stop_tree(process)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        gateway_port = settings.get('gateway_port') or port()
        gateway = f'http://127.0.0.1:{gateway_port}'
        gateway_settings = dict(settings, token_file=str(token_file), port=gateway_port)
        gateway_path = local / f'gateway-{gateway_port}.json'
        persist(gateway_path, gateway_settings)
        p = spawn([sys.executable, str(repo / 'deployment/api_gateway.py'), '--settings', str(gateway_path)], 'gateway.log')
        ready(gateway, p)
        worker_settings = {}
        for variant in VARIANTS:
            pack_port = settings.get('pack_ports', {}).get(variant) or port()
            pack_url = f'http://127.0.0.1:{pack_port}'
            variant_root, variant_local = root / variant, local / variant
            variant_local.mkdir(exist_ok=True)
            p = spawn([sys.executable, str(repo / 'deployment/group_commit.py'), '--shared', str(variant_root / 'committed-packs/node-0'),
                '--local', str(variant_local / 'pack-local'), '--token-file', str(token_file), '--port', str(pack_port), '--delay', '1'], variant + '-pack.log')
            ready(pack_url, p)
            value = dict(settings, root=str(variant_root), local=str(variant_local), variant=variant,
                gateway=gateway, token_file=str(token_file), pack_url=pack_url, fingerprint=fingerprint)
            path = variant_local / f'settings-{pack_port}.json'
            persist(path, value)
            worker_settings[variant] = path
        def task(variant, unit):
            logfile = local / variant / f'unit-{unit:06d}-launcher.log'
            with logfile.open('ab') as log:
                process = subprocess.Popen([sys.executable, str(repo / 'deployment/api_worker.py'),
                    '--settings', str(worker_settings[variant]), '--unit', str(unit)], stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1'))
            active.append(process)
            code = process.wait()
            if code:
                return dict(variant=variant, unit=unit, status='failed', exit_code=code, log=str(logfile))
            lines = logfile.read_text().splitlines()
            result = next((json.loads(line) for line in reversed(lines) if line.startswith('{') and json.loads(line).get('event') in ('completed', 'already_completed')), None)
            if result is None:
                raise RuntimeError('Worker exited without a completion receipt')
            return dict(variant=variant, unit=unit, status='completed', worker=result)
        smoke_file = root / 'smoke_passed.json'
        if not smoke_file.exists():
            event(phase='smoke_started', model=settings['model'], tasks=3)
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                smoke = list(pool.map(lambda v: task(v, 0), VARIANTS))
            evidence = []
            for result in smoke:
                event(phase='smoke_task_finished', **result)
                if result['status'] != 'completed' or 'local' not in result['worker']:
                    raise RuntimeError('Smoke did not finish with inspectable live results')
                evidence.append(dict(variant=result['variant'], **smoke_evidence(result['worker']['local'])))
            persist(smoke_file, dict(passed=True, source_fingerprint=fingerprint, api_files_sha256=hashes, evidence=evidence))
        else:
            smoke = json.loads(smoke_file.read_text())
            if smoke['source_fingerprint'] != fingerprint or smoke['api_files_sha256'] != hashes:
                raise ValueError('Smoke release differs from current sources')
        event(phase='smoke_passed')
        if args.smoke_only:
            return
        failed = []
        event(phase='full_started', trajectories=300, smoke_trajectories_reused=3)
        with concurrent.futures.ThreadPoolExecutor(max_workers=settings.get('task_concurrency', 6)) as pool:
            pending = [pool.submit(task, variant, unit) for unit in range(1, count) for variant in VARIANTS]
            for future in concurrent.futures.as_completed(pending):
                result = future.result()
                event(phase='task_finished', **result)
                if result['status'] != 'completed':
                    failed.append(result)
        if failed:
            event(phase='rollout_incomplete', failed=failed)
            return
        event(phase='rollout_complete', trajectories=300)
        for variant in VARIANTS:
            env = dict(os.environ, ICHNIA_ROOT=str(root / variant), ICHNIA_WORK_DIR=str(local / variant),
                ICHNIA_VARIANT_DIR=str(repo / 'variants' / variant), ICHNIA_HARNESS_DIR=str(repo / 'harness'),
                ICHNIA_DATASET=str(repo / 'data/selected_inputs.jsonl'), ICHNIA_MODEL=settings['model'], ICHNIA_NODE_COUNT='1',
                ICHNIA_JUDGE_ENDPOINT=gateway + '/judge/v1/chat/completions', ICHNIA_JUDGE_MODEL=settings['judge_model'],
                ICHNIA_JUDGE_TOKEN_FILE=str(token_file), PYTHONDONTWRITEBYTECODE='1')
            with (local / (variant + '-judge.log')).open('ab') as log:
                result = subprocess.run([sys.executable, str(repo / 'deployment/judge/boot.py')], env=env, stdout=log, stderr=subprocess.STDOUT)
            event(phase='judge_finished', variant=variant, exit_code=result.returncode)
            if result.returncode:
                raise RuntimeError('Judge failed; durable verdicts preserved')
        event(phase='complete')
    except BaseException as exc:
        event(phase='attention', error=type(exc).__name__, message=str(exc))
        raise
    finally:
        for process in reversed(active):
            if process.poll() is None:
                stop_tree(process)
        run_lock.close()


if __name__ == '__main__':
    main()
