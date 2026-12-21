"""Offline regression coverage for packed-answer normalization and durable grading."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
sys.path.insert(0, str(REPO / 'deployment' / 'judge'))
import artifact_pack
from collect import normalize
from pack_artifacts import BENCHMARK, publish_result_tree
import judge


class MemoryRecords:
    def __init__(self):
        self.values = {}

    def read_json(self, path, **kwargs):
        return self.values.get(Path(path))

    def put_json(self, path, value, **kwargs):
        self.values[Path(path)] = value


def commit_catalog(root, directory, values, start=1):
    stage = directory.parent / (directory.name + '-staging')
    stage.mkdir(parents=True)
    directory.mkdir(parents=True)
    namespace = 'files-' + hashlib.sha256(str(root).encode()).hexdigest()
    rows = []
    keys = []
    for sequence, (path, value) in enumerate(values.items(), start):
        key = 'data-' + str(sequence)
        body = json.dumps(value).encode()
        (stage / key).write_bytes(body)
        keys.append(key)
        rows.append(dict(namespace=namespace, key=path.relative_to(root).as_posix(),
                         sequence=sequence, entry=key, sha256=hashlib.sha256(body).hexdigest()))
    (stage / 'batch.json').write_text(json.dumps(dict(schema=1, records=rows)))
    artifact_pack.build(stage, keys + ['batch.json'], directory / 'closed.pack')


def rollout_fixture(tmp_path, answers=('  Saved literal answer  ', 'No \\boxed{} content found in the final answer.')):
    root = tmp_path / 'run'
    root.mkdir()
    data = tmp_path / 'data.jsonl'
    inputs = [dict(task_id=f'q-{i}', task_question=f'Question {i}?', ground_truth=f'Reference {i}')
              for i in range(len(answers))]
    data.write_text(''.join(json.dumps(row) + '\n' for row in inputs))
    suite = dict(variant='incremental_state', benchmark='browsecomp', question_count=len(inputs),
                 dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                 run_name='fixture', slots=4, search_backend='jina')
    records = MemoryRecords()
    for i, prediction in enumerate(answers):
        source = tmp_path / f'source-{i}'
        (source / 'run/run_1').mkdir(parents=True)
        (source / 'COMPLETED').write_text('completed')
        saved = dict(task_id=inputs[i]['task_id'], ground_truth=inputs[i]['ground_truth'], output=prediction)
        (source / BENCHMARK).write_text(json.dumps(saved) + '\n')
        result = root / 'trial-1/results/incremental_state/browsecomp' / f'unit-{i:06d}'
        publish_result_tree(source, result, root / 'artifact-packs/slot-0', tmp_path / 'staging',
                            records, writers_frozen=True)
        records.put_json(root / f'trial-1/receipts/incremental_state/{i}.json',
                         dict(task_id=inputs[i]['task_id'], model='fixture-model', server_slot=i % 4,
                              result_path=str(result), release='fixture-release', storage='pack-v1'))
    return root, data, suite, records


def test_packed_answers_keep_literal_text_and_exclude_invalid(tmp_path):
    root, data, suite, records = rollout_fixture(tmp_path)
    commit_catalog(root, root / 'committed-packs/node-0', records.values)
    rows, coverage = normalize(root, data, suite, 'fixture-model', 4, 1, tmp_path / 'cache')
    assert rows[0]['prediction'] == '  Saved literal answer  '
    assert len(rows) == 1
    assert coverage['total'] == 2 and coverage['completed'] == 2
    assert coverage['answer_production_rate'] == 0.5
    assert coverage['invalid_answer_task_ids'] == ['q-1']
    assert not (root / 'trial-1/receipts/incremental_state/0.json').exists()


def test_missing_receipts_do_not_become_empty_answers(tmp_path):
    root, data, suite, records = rollout_fixture(tmp_path)
    records.values.pop(root / 'trial-1/receipts/incremental_state/1.json')
    commit_catalog(root, root / 'committed-packs', records.values)
    with pytest.raises(ValueError, match='completion receipts are unavailable'):
        normalize(root, data, suite, 'fixture-model', 4, 1, tmp_path / 'cache')


def test_sequence_gap_is_rejected(tmp_path):
    root, data, suite, records = rollout_fixture(tmp_path)
    commit_catalog(root, root / 'committed-packs/node-0', records.values, start=2)
    with pytest.raises(ValueError, match='sequence gap'):
        normalize(root, data, suite, 'fixture-model', 4, 1, tmp_path / 'cache')


def test_conflicting_node_catalogs_are_rejected(tmp_path):
    root, data, suite, records = rollout_fixture(tmp_path)
    commit_catalog(root, root / 'committed-packs/node-0', records.values)
    receipt_path = root / 'trial-1/receipts/incremental_state/0.json'
    conflict = dict(records.values[receipt_path], model='another-model')
    commit_catalog(root, root / 'committed-packs/node-1', {receipt_path: conflict})
    with pytest.raises(ValueError, match='Conflicting record across node catalogs'):
        normalize(root, data, suite, 'fixture-model', 4, 1, tmp_path / 'cache')


@pytest.mark.parametrize('field,value', [('task_id', 'wrong-id'), ('model', 'wrong-model'), ('server_slot', 3)])
def test_receipt_identity_is_checked(tmp_path, field, value):
    root, data, suite, records = rollout_fixture(tmp_path)
    records.values[root / 'trial-1/receipts/incremental_state/0.json'][field] = value
    commit_catalog(root, root / 'committed-packs/node-0', records.values)
    with pytest.raises(ValueError, match='receipt identity mismatch'):
        normalize(root, data, suite, 'fixture-model', 4, 1, tmp_path / 'cache')


def test_dataset_checksum_is_checked(tmp_path):
    root, data, suite, records = rollout_fixture(tmp_path)
    data.write_text(data.read_text() + '\n')
    with pytest.raises(ValueError, match='Dataset differs'):
        normalize(root, data, suite, 'fixture-model', 4, 1, tmp_path / 'cache')


def test_documented_boot_prepare_and_report_without_credentials(tmp_path):
    root, data, suite, records = rollout_fixture(tmp_path)
    commit_catalog(root, root / 'committed-packs/node-0', records.values)
    suite_path = tmp_path / 'suite.json'
    suite_path.write_text(json.dumps(suite))
    env = dict(os.environ, ICHNIA_SUITE=str(suite_path), ICHNIA_ROOT=str(root),
               ICHNIA_DATASET=str(data), ICHNIA_WORK_DIR=str(tmp_path / 'work'),
               ICHNIA_MODEL='fixture-model', ICHNIA_NODE_COUNT='1', PYTHONDONTWRITEBYTECODE='1')
    for option in ['--prepare-only', '--report-only']:
        process = subprocess.run([sys.executable, str(REPO / 'deployment/judge/boot.py'), option],
                                 env=env, capture_output=True, text=True, timeout=30)
        assert process.returncode == 0, process.stderr
        assert '"valid_answers": 1' in process.stdout
    assert list((root / 'judge').rglob('coverage.json'))
    reports = list((root / 'judge').rglob('summary-*.json'))
    assert len(reports) == 1
    summary = json.loads(reports[0].read_text())
    assert summary['runs']['incremental_state_trial_1']['unjudged'] == 1


def test_configured_protocols_have_separate_cache_identities(monkeypatch):
    monkeypatch.delenv('ICHNIA_JUDGE_ENDPOINT', raising=False)
    monkeypatch.delenv('ICHNIA_JUDGE_MODEL', raising=False)
    judge.protocol()
    base = judge.PROTOCOL_SHA256
    monkeypatch.setenv('ICHNIA_JUDGE_ENDPOINT', 'https://judge.example/v1/chat/completions')
    config, _ = judge.protocol()
    endpoint_hash = judge.PROTOCOL_SHA256
    assert endpoint_hash != base
    monkeypatch.setenv('ICHNIA_JUDGE_MODEL', 'configured-judge')
    config, _ = judge.protocol()
    assert judge.PROTOCOL_SHA256 not in (base, endpoint_hash)
    assert config['accepted_response_models'] == ['configured-judge']


def test_base_protocol_tampering_is_rejected(tmp_path, monkeypatch):
    config = json.loads((judge.ROOT / 'protocol.json').read_text())
    config['request']['temperature'] = 0.9
    (tmp_path / 'protocol.json').write_text(json.dumps(config))
    monkeypatch.setattr(judge, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='Base protocol changed'):
        judge.protocol()


def test_real_grading_flow_uses_mock_api_and_recovers_durable_verdicts(tmp_path, monkeypatch):
    monkeypatch.setenv('ICHNIA_JUDGE_MODEL', 'fixture-judge')
    monkeypatch.setenv('ICHNIA_JUDGE_ENDPOINT', 'https://judge.example/v1/chat/completions')
    config, _ = judge.protocol()
    row = dict(task_id='q1', question='Question?', ground_truth='answer', prediction='answer')
    normalized = tmp_path / 'normalized.jsonl'
    normalized.write_text(json.dumps(row) + '\n')
    manifest = dict(baseline='fixture', runs=[dict(label='fixture', path=str(normalized), total=1,
                     sha256=hashlib.sha256(normalized.read_bytes()).hexdigest())])
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest))
    token = tmp_path / 'token'
    token.write_text('fixture-only')
    requests = []
    response = dict(model='fixture-judge', choices=[dict(finish_reason='stop', message=dict(content=
        'extracted_final_answer: answer\nreasoning: equivalent\ncorrect: yes\nconfidence: 100'))])

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, endpoint, json):
            requests.append((endpoint, json))
            return SimpleNamespace(status_code=200, json=lambda: response)

    async def immediate(self):
        pass

    import httpx
    monkeypatch.setattr(httpx, 'AsyncClient', Client)
    monkeypatch.setattr(judge.RateLimiter, 'acquire', immediate)
    args = SimpleNamespace(manifest=manifest_path, output=tmp_path / 'out', cache=tmp_path / 'local-cache',
                           key_file=token, report_only=False, durable_cache=tmp_path / 'durable-cache',
                           durable_output=tmp_path / 'durable-output')
    asyncio.run(judge.run(args))
    assert len(requests) == 2  # Synthetic preflight plus the saved answer.
    durable = list(args.durable_cache.rglob('*.json'))
    assert len(durable) == 1
    assert json.loads(durable[0].read_text())['input'] == row
    args.output = tmp_path / 'new-local-output'
    args.cache = tmp_path / 'new-local-cache'
    args.key_file = None
    args.report_only = True
    asyncio.run(judge.run(args))
    assert len(requests) == 2
    summary = json.loads((args.output / 'summary.json').read_text())
    assert summary['runs']['fixture']['accuracy'] == 1.0


def test_immutable_shared_artifact_rejects_conflicts(tmp_path):
    path = tmp_path / 'record.json'
    judge.persist_json(path, {'score': 1})
    judge.persist_json(path, {'score': 1})
    with pytest.raises(ValueError, match='conflicting durable artifact'):
        judge.persist_json(path, {'score': 0})
