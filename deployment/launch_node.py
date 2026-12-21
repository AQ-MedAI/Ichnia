# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Stage the complete repository and launch its checked runtime in a chroot."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import config


def container_path(value, *, repository, work, shared_mount=None):
    """Map configured host paths onto the mounts created by prepare_runtime."""
    source = Path(value).expanduser().resolve()
    for host, target in [(repository, Path('/work/runtime')), (work, Path('/work'))]:
        if source.is_relative_to(host):
            return str(target / source.relative_to(host))
    if shared_mount is not None and source.is_relative_to(shared_mount):
        return str(source)
    raise ValueError(f'Path is outside the staged repository, work directory and ICHNIA_SHARED_MOUNT: {source}')


def runtime_environment(repository, work, shared_mount=None):
    env = dict(os.environ)
    configured = {
        'ICHNIA_HARNESS_DIR': config.HARNESS_DIR,
        'ICHNIA_VARIANT_DIR': config.VARIANT_DIR,
        'ICHNIA_DATASET': config.DATASET,
        'ICHNIA_JUDGE_DIR': config.JUDGE_DIR,
        'ICHNIA_ROOT': config.ROOT,
        'ICHNIA_WEIGHTS': config.WEIGHTS,
        'ICHNIA_CACHE_DIR': config.GENERAL_ROOT,
        'ICHNIA_SECRETS_DIR': config.SECRETS_DIR,
        'ICHNIA_PACK_TOKEN_FILE': config.PACK_TOKEN_FILE,
    }
    for name in ('ICHNIA_SUITE', 'ICHNIA_KEY_POOL_FILE', 'ICHNIA_JUDGE_TOKEN_FILE'):
        if env.get(name):
            configured[name] = env[name]
    for name in ('ICHNIA_LLM_TOKEN_FILE', 'ICHNIA_SEARCH_TOKEN_FILE'):
        value = env.get(name)
        if value and Path(value).is_absolute():
            configured[name] = value
    for name, value in configured.items():
        env[name] = container_path(value, repository=repository, work=work, shared_mount=shared_mount)
    env['ICHNIA_WORK_DIR'] = '/work'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONPATH'] = '/work/runtime/deployment:' + env['ICHNIA_HARNESS_DIR']
    return env


def stage_repository(repository, work):
    target = work / 'runtime'
    if work.is_relative_to(repository):
        raise ValueError('ICHNIA_WORK_DIR must be outside the source repository')
    if target.exists():
        raise FileExistsError('Existing staged runtime requires reconciliation: ' + str(target))
    shutil.copytree(repository, target, ignore=shutil.ignore_patterns(
        '.git', '__pycache__', '*.pyc', '.venv', 'venv', '.env', '.env.*', 'secrets'))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node-rank', type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.node_rank < config.NODE_COUNT:
        parser.error('--node-rank must be below ICHNIA_NODE_COUNT')
    work = Path(config.WORK_DIR).expanduser().resolve()
    repository = Path(__file__).resolve().parent.parent
    shared_value = os.environ.get('ICHNIA_SHARED_MOUNT')
    shared = Path(shared_value).expanduser().resolve() if shared_value else None
    env = runtime_environment(repository, work, shared)
    work.mkdir(parents=True, exist_ok=True)
    with (work / 'host-launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (work / 'NODE_LAUNCH_INTENT.json').exists():
            raise RuntimeError('Existing launch intent: inspect its process and receipt before retrying')
        prepared = work / 'ENVIRONMENT_PREPARED.json'
        if not prepared.exists():
            subprocess.run([sys.executable, str(Path(__file__).with_name('prepare_runtime.py'))], check=True)
        receipt = json.loads(prepared.read_text())
        if receipt.get('work') != str(work) or receipt.get('shared_mount') != (str(shared) if shared else None):
            raise ValueError('Prepared runtime mounts differ from current configuration')
        stage_repository(repository, work)
        entry = str(work / 'enter.sh')
        base = [entry, '/usr/bin/env', 'PYTHONPATH=' + env['PYTHONPATH'], '/usr/bin/python3']
        cpu_env = dict(env, CUDA_VISIBLE_DEVICES='')
        subprocess.run(base + ['/work/runtime/deployment/cpu_preflight.py'], env=cpu_env, check=True, timeout=180)
        gpu = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
            text=True, timeout=30)
        if gpu.strip():
            raise RuntimeError('GPUs are already owned by another process')
        with (work / 'NODE_LAUNCH_INTENT.json').open('x') as stream:
            json.dump(dict(at=time.time(), host=socket.gethostname(), node_rank=args.node_rank,
                           source=str(repository), runtime=str(work / 'runtime')), stream)
        command = base + ['-u', '/work/runtime/deployment/serve_and_roll.py', '--node-rank', str(args.node_rank)]
        os.execve(command[0], command, env)


if __name__ == '__main__':
    main()
