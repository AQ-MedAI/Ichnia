#!/usr/bin/env python3
# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Normalize the configured completed rollout and grade its saved final answers."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

DEPLOYMENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEPLOYMENT))
import config as deployment_config
import protocol as rollout_protocol
import judge
from collect import normalize


def prepare(args):
    root = Path(deployment_config.ROOT).absolute()
    work = Path(deployment_config.WORK_DIR).absolute()
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='judge-read-', dir=work) as scratch:
        rows, coverage = normalize(root, deployment_config.DATASET, rollout_protocol.SUITE,
                                   deployment_config.MODEL, rollout_protocol.SLOTS, args.trial, scratch)
    body = b''.join((judge.canonical(row) + '\n').encode() for row in rows)
    input_sha = hashlib.sha256(body).hexdigest()
    variant = rollout_protocol.VARIANTS[0]
    snapshot = root / 'judge' / variant / f'trial-{args.trial}' / input_sha
    normalized = judge.persist_bytes(snapshot / 'normalized.jsonl', body)
    label = f'{variant}_trial_{args.trial}'
    manifest = dict(baseline=label, runs=[dict(label=label, path=str(normalized),
                                             sha256=input_sha, total=len(rows))])
    manifest_path = judge.persist_json(snapshot / 'manifest.json', manifest)
    judge.persist_json(snapshot / 'coverage.json', coverage)
    effective_protocol, _ = judge.protocol()
    protocol_sha = judge.PROTOCOL_SHA256
    durable_output = snapshot / protocol_sha
    judge.persist_json(durable_output / 'protocol.json', effective_protocol)
    run_identity = hashlib.sha256(str(root).encode()).hexdigest()[:16]
    local = work / 'judge' / run_identity / variant / f'trial-{args.trial}' / input_sha / protocol_sha
    key_file = args.key_file or os.environ.get('ICHNIA_JUDGE_TOKEN_FILE')
    if key_file is None:
        key_file = str(Path(deployment_config.SECRETS_DIR) / deployment_config.LLM_TOKEN_FILE)
    settings = argparse.Namespace(manifest=manifest_path, output=local,
        cache=args.cache or work / 'judge-cache', key_file=Path(key_file), report_only=args.report_only,
        durable_cache=root / 'judge' / 'verdict-cache', durable_output=durable_output)
    print(json.dumps(dict(event='judge_inputs_prepared', variant=variant, trial=args.trial,
        total=coverage['total'], valid_answers=coverage['valid_answers'],
        answer_production_rate=coverage['answer_production_rate'], manifest=str(manifest_path),
        protocol_sha256=protocol_sha, durable_output=str(durable_output), local_output=str(local)),
        ensure_ascii=False), flush=True)
    return settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=int, choices=range(1, 7), default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true', help='Verify completed packs and write normalized inputs without model requests')
    mode.add_argument('--report-only', action='store_true', help='Rebuild metrics using durable or local cached verdicts')
    parser.add_argument('--key-file', type=Path, help='Judge API credential file; defaults to ICHNIA_JUDGE_TOKEN_FILE')
    parser.add_argument('--cache', type=Path, help='Node-local verdict cache directory')
    args = parser.parse_args(argv)
    settings = prepare(args)
    if not args.prepare_only:
        asyncio.run(judge.run(settings))


if __name__ == '__main__':
    main()
