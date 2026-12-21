# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Read completed rollout receipts and their checksum-verified packed answers."""
import hashlib
import json
from pathlib import Path

import artifact_pack
from pack_artifacts import BENCHMARK, read_artifact
from pack_workflow_io import Records

FORMAT_ERROR = 'No \\boxed{} content found in the final answer.'


class CommittedPackReader:
    """Read a fixed snapshot of immutable node catalogs without starting a writer."""

    def __init__(self, root, cache):
        self.root = Path(root).absolute()
        self.namespace = 'files-' + hashlib.sha256(str(self.root).encode()).hexdigest()
        self.cache = cache
        self.latest = {}
        catalogs = {path.parent for path in (self.root / 'committed-packs').rglob('*.pack')}
        for catalog in sorted(catalogs):
            self._load_catalog(catalog)

    def _load_catalog(self, catalog):
        sequences = set()
        records = {}
        for path in sorted(catalog.glob('*.pack')):
            sha = artifact_pack.file_digest(path)
            with self.cache.open(path, sha) as reader:
                batch = json.loads(reader.read('batch.json'))
                if batch.get('schema') != 1:
                    raise ValueError('Unsupported committed-pack schema')
                for meta in batch['records']:
                    sequence = meta['sequence']
                    if type(sequence) is not int or sequence < 1 or sequence in sequences:
                        raise ValueError('Duplicate or invalid committed sequence')
                    sequences.add(sequence)
                    body = reader.read(meta['entry'])
                    if hashlib.sha256(body).hexdigest() != meta['sha256']:
                        raise ValueError('Committed record checksum mismatch')
                    if meta['namespace'] != self.namespace:
                        continue
                    artifact_pack.safe_key(meta['key'])
                    old = records.get(meta['key'])
                    if old is None or old['sequence'] < sequence:
                        records[meta['key']] = dict(meta, pack=str(path), pack_sha256=sha)
        if sequences and sequences != set(range(1, max(sequences) + 1)):
            raise ValueError('Committed catalog has a sequence gap; retry after storage visibility recovers')
        for key, meta in records.items():
            old = self.latest.get(key)
            if old is not None and old['sha256'] != meta['sha256']:
                raise ValueError('Conflicting record across node catalogs: ' + key)
            self.latest[key] = meta

    def get(self, root, path):
        if Path(root).absolute() != self.root:
            raise ValueError('Unexpected record root')
        key = Path(path).absolute().relative_to(self.root).as_posix()
        meta = self.latest.get(key)
        if meta is None:
            return None
        with self.cache.open(meta['pack'], meta['pack_sha256']) as reader:
            body = reader.read(meta['entry'])
        if hashlib.sha256(body).hexdigest() != meta['sha256']:
            raise ValueError('Committed record changed during read')
        return body


def normalize(root, dataset, suite, model, slots, trial, cache_directory):
    """Return literal nonempty saved answers plus explicit coverage information."""
    root = Path(root).absolute()
    raw = Path(dataset).read_bytes()
    if hashlib.sha256(raw).hexdigest() != suite['dataset_sha256']:
        raise ValueError('Dataset differs from the selected suite')
    inputs = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(inputs) != suite['question_count'] or len({row['task_id'] for row in inputs}) != len(inputs):
        raise ValueError('Dataset question count or task identities differ from the selected suite')
    variant = suite['variant']
    normalized = []
    missing = []
    invalid = []
    releases = set()
    source_records = []
    with artifact_pack.LocalPackCache(cache_directory, 4 << 30) as cache:
        backend = CommittedPackReader(root, cache)
        records = Records(root, backend)
        for unit, item in enumerate(inputs):
            receipt_path = root / f'trial-{trial}' / 'receipts' / variant / f'{unit}.json'
            receipt = records.read_json(receipt_path, legacy=True)
            if receipt is None:
                missing.append(item['task_id'])
                continue
            if receipt['task_id'] != item['task_id'] or receipt['model'] != model or receipt['server_slot'] != unit % slots:
                raise ValueError('Completed receipt identity mismatch for ' + item['task_id'])
            result_path = root / f'trial-{trial}' / 'results' / variant / suite['benchmark'] / f'unit-{unit:06d}'
            if Path(receipt['result_path']) != result_path:
                raise ValueError('Completed receipt result path mismatch')
            releases.add(receipt['release'])
            body = read_artifact(result_path, BENCHMARK, records, cache)
            rows = [json.loads(line) for line in body.splitlines() if line.strip()]
            if len(rows) != 1 or rows[0]['task_id'] != item['task_id']:
                raise ValueError('Expected exactly one matching saved result')
            result = rows[0]
            if result.get('ground_truth') != item['ground_truth']:
                raise ValueError('Saved result reference answer differs from the dataset')
            prediction = result.get('output')
            if prediction is None or isinstance(prediction, str) and (not prediction.strip() or prediction.strip() == FORMAT_ERROR):
                invalid.append(item['task_id'])
                continue
            if not isinstance(prediction, str):
                raise ValueError('Saved answer must be a string')
            normalized.append(dict(task_id=item['task_id'], question=item['task_question'],
                                   ground_truth=item['ground_truth'], prediction=prediction))
            source_records.append(dict(task_id=item['task_id'], result_path=str(result_path),
                                       result_sha256=hashlib.sha256(body).hexdigest()))
    if len(releases) > 1:
        raise ValueError('Completed receipts contain multiple harness releases')
    coverage = dict(total=len(inputs), completed=len(inputs) - len(missing),
                    valid_answers=len(normalized), answer_production_rate=len(normalized) / len(inputs),
                    missing_task_ids=missing, invalid_answer_task_ids=invalid,
                    dataset_sha256=suite['dataset_sha256'], releases=sorted(releases), sources=source_records)
    if missing:
        raise ValueError(f'{len(missing)} completion receipts are unavailable; finish rollout or restore catalog visibility before grading')
    if not normalized:
        raise ValueError('No valid nonempty saved answers to grade')
    return normalized, coverage
