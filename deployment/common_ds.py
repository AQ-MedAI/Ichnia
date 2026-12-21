# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
from protocol import QUESTION_COUNT, SLOTS, VARIANTS, BENCHMARK_NAME


def load(path):
    settings = json.loads(Path(path).read_text())
    required = ('run_root', 'local_root', 'harness', 'dataset', 'template', 'judge_dir',
                'gateway_url', 'pack_url', 'pack_token', 'judge_token', 'slot',
                'model', 'weights', 'effort', 'release_fingerprint', 'dataset_sha256',
                'deployment_receipt')
    for key in required:
        if key not in settings:
            raise ValueError('Missing setting ' + key)
    if type(settings['slot']) is not int or settings['slot'] not in range(SLOTS) or settings['effort'] != 100:
        raise ValueError(f'Expected slot in 0..{SLOTS - 1} and effort 100')
    from protocol import ROOT, GENERAL_ROOT, MODEL
    if settings['model'] != MODEL:
        raise ValueError('Wrong model identity')
    if settings['run_root'] != ROOT:
        raise ValueError('Do not mix model run roots')
    raw = Path(settings['dataset']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != settings['dataset_sha256']:
        raise ValueError('Dataset SHA mismatch')
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != QUESTION_COUNT or len({r['task_id'] for r in rows}) != QUESTION_COUNT:
        raise ValueError('Dataset identity mismatch')
    sys.path.insert(0, settings['harness'])
    sys.path.insert(0, settings['judge_dir'])
    from recipe.common.runtime_identity import runtime_identity
    release_path = Path(settings.get('release_receipt', Path(settings['harness']) / 'TURN_CHECKPOINT_RELEASE.json'))
    release = json.loads(release_path.read_text())
    observed = runtime_identity(Path(settings['harness']))['source_fingerprint']
    if observed != settings['release_fingerprint'] or release['fingerprint'] != observed:
        raise ValueError('Frozen harness fingerprint mismatch')
    os.environ.update(ICHNIA_PACK_SERVICE_URL=settings['pack_url'],
        ICHNIA_PACK_TOKEN_FILE=settings['pack_token'],
        ICHNIA_PACK_ALLOWED_ROOTS=json.dumps([settings['run_root'], GENERAL_ROOT]))
    if settings.get('general_cache_adapter') == 'node-local-v1':
        os.environ['ICHNIA_GENERAL_LOCAL_URL'] = settings['general_cache_url']
    from agentic.tools.web_search.pack_io import backend
    from pack_workflow_io import Records
    root = Path(settings['run_root'])
    return settings, rows, Records(root, backend(root))


def paths(settings, trial, variant, unit):
    if trial not in range(1, 7) or variant not in VARIANTS or settings['slot'] not in range(SLOTS) or not 0 <= unit < QUESTION_COUNT or unit % SLOTS != settings['slot']:
        raise ValueError('Task does not belong to this fixed server')
    root = Path(settings['run_root'])
    task_id = f'{trial}-{variant}-{unit}'
    r = root / f'trial-{trial}'
    return dict(id=task_id, trial=r, claim=root / 'claims' / (task_id + '.json'),
                receipt=r / 'receipts' / variant / f'{unit}.json',
                judge=r / 'judged' / variant / f'{unit}.json',
                result=r / 'results' / variant / BENCHMARK_NAME / f'unit-{unit:06d}',
                checkpoint=r / 'checkpoints' / variant / BENCHMARK_NAME / f'unit-{unit:06d}')
