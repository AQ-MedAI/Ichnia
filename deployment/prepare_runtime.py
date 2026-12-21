# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Prepare a user-supplied chroot image and explicit mounts for the node launcher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import time


def entry_script(rootfs, work, shared_mount=None):
    quote = shlex.quote
    mount_shared = ''
    if shared_mount is not None:
        mount_shared = 'mount --bind ' + quote(str(shared_mount)) + ' ' + quote(str(rootfs / str(shared_mount).lstrip('/'))) + '\n'
    return f'''#!/bin/bash
set -euo pipefail
if [ "${{ICHNIA_PRIVATE_NS:-}}" != 1 ]; then
  exec env ICHNIA_PRIVATE_NS=1 unshare -m "$0" "$@"
fi
mount --make-rprivate /
R={quote(str(rootfs))}
mount --rbind /dev "$R/dev"
mount -t proc proc "$R/proc"
mount --rbind /sys "$R/sys"
{mount_shared}mount --bind {quote(str(work))} "$R/work"
exec chroot "$R" /usr/bin/env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT -u PYTHONPATH -u PYTHONHOME -u LD_PRELOAD HOME=/root PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin TZ={quote(os.environ.get('ICHNIA_TZ', 'UTC'))} CUDA_HOME=/usr/local/cuda LD_LIBRARY_PATH=/opt/host-nvidia:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/work/vllm-cache TRITON_CACHE_DIR=/work/triton-cache "$@"
'''


def nvml_library():
    configured = os.environ.get('ICHNIA_NVML_LIBRARY')
    if configured:
        path = Path(configured).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError('ICHNIA_NVML_LIBRARY must name a library file')
        return path
    roots = [Path('/usr/lib64'), Path('/usr/lib/x86_64-linux-gnu'), Path('/usr/local/nvidia/lib64')]
    candidates = {path.resolve() for root in roots for path in root.glob('libnvidia-ml.so*') if path.is_file()}
    if len(candidates) != 1:
        raise ValueError('Set ICHNIA_NVML_LIBRARY to the host libnvidia-ml.so.1 library')
    return candidates.pop()


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    archive_value = os.environ.get('ICHNIA_ROOTFS_ARCHIVE')
    if not archive_value:
        raise ValueError('ICHNIA_ROOTFS_ARCHIVE must point to the prepared root filesystem archive')
    archive = Path(archive_value).expanduser().resolve(strict=True)
    work = Path(os.environ.get('ICHNIA_WORK_DIR', '/tmp/ichnia-work')).expanduser().resolve()
    shared_value = os.environ.get('ICHNIA_SHARED_MOUNT')
    shared = Path(shared_value).expanduser().resolve(strict=True) if shared_value else None
    if shared is not None and (not shared.is_dir() or shared in (Path('/'), Path('/work'))):
        raise ValueError('ICHNIA_SHARED_MOUNT must be a directory separate from / and /work')
    work.mkdir(parents=True, exist_ok=True)
    rootfs = work / 'rootfs'
    if rootfs.exists():
        raise FileExistsError('Runtime already exists: inspect the original preparation receipt')
    expected_sha = os.environ.get('ICHNIA_ROOTFS_SHA256')
    archive_sha = None
    if expected_sha:
        digest = hashlib.sha256()
        with archive.open('rb') as source:
            for block in iter(lambda: source.read(16 * 1024 ** 2), b''):
                digest.update(block)
        archive_sha = digest.hexdigest()
        if archive_sha != expected_sha:
            raise ValueError('Rootfs archive sha256 mismatch')
    nvml = nvml_library()
    rootfs.mkdir()
    print(json.dumps(dict(phase='extracting', at=time.time(), host=socket.gethostname())), flush=True)
    subprocess.run(['tar', '-xzf', str(archive), '-C', str(rootfs)], check=True)
    bind_dirs = ['dev', 'proc', 'sys', 'tmp', 'work', 'opt/host-nvidia']
    if shared is not None:
        bind_dirs.append(str(shared).lstrip('/'))
    for name in bind_dirs:
        (rootfs / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(nvml, rootfs / 'opt/host-nvidia/libnvidia-ml.so.1')
    entry = work / 'enter.sh'
    with entry.open('x') as stream:
        stream.write(entry_script(rootfs, work, shared))
    entry.chmod(0o755)
    probe = ('import torch,vllm,transformers,json; '
             'print(json.dumps(dict(torch=torch.__version__,vllm=vllm.__version__,'
             'transformers=transformers.__version__,cuda_initialized=torch.cuda.is_initialized())))')
    result = subprocess.run([str(entry), '/usr/bin/env', 'CUDA_VISIBLE_DEVICES=', '/usr/bin/python3', '-c', probe],
                            capture_output=True, text=True, timeout=180)
    (work / 'cpu-import.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError('CPU imports failed: inspect cpu-import.log')
    versions = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')][-1]
    if versions['cuda_initialized']:
        raise RuntimeError('Runtime preparation unexpectedly initialized CUDA')
    receipt = dict(at=time.time(), host=socket.gethostname(), work=str(work), rootfs=str(rootfs),
                   shared_mount=str(shared) if shared else None, entry=str(entry), archive_sha256=archive_sha,
                   versions=versions, model_started=False, gpu_generation_verified=False)
    with (work / 'ENVIRONMENT_PREPARED.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
