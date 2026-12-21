"""Offline regressions for the published serving and scheduling entry points."""
import asyncio
import hashlib
import importlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def deployment(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / 'harness'))
    monkeypatch.syspath_prepend(str(REPO / 'deployment'))
    return importlib.import_module


def test_gateway_boot_uses_advertised_port(deployment, monkeypatch, tmp_path):
    boot = deployment('boot_ds')
    settings = dict(local_root=str(tmp_path), gateway_url='http://127.0.0.1:45678',
                    model='fixture', slot=5, main_url='http://127.0.0.1:45679',
                    deployment_receipt=str(tmp_path / 'preflight.json'))
    records = SimpleNamespace(read_json=lambda path: {'verified': True})
    monkeypatch.setattr(boot, 'load', lambda path: (settings, [], records))
    requests = []

    def urlopen(url, **kwargs):
        requests.append(url)
        if len(requests) == 1:
            raise OSError('No previous gateway')
        return io.BytesIO(json.dumps(dict(model='fixture', slot=5)).encode())

    process = Mock()
    process.poll.return_value = None
    spawn = Mock(return_value=process)
    run = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(boot.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(boot.subprocess, 'Popen', spawn)
    monkeypatch.setattr(boot.subprocess, 'run', run)
    boot.main(str(tmp_path / 'settings.json'))
    command = spawn.call_args.args[0]
    assert command[command.index('--port') + 1] == '45678'
    assert requests == [settings['gateway_url'] + '/health'] * 2
    assert run.call_count == 1
    assert run.call_args.args[0][1].endswith('manager_ds.py')
    process.terminate.assert_called_once()


@pytest.mark.parametrize('variant', ['no_context', 'incremental_state', 'incremental_state_self_verify'])
def test_fresh_manager_admits_each_variant(deployment, monkeypatch, tmp_path, variant):
    manager = deployment('manager_ds')
    common = deployment('common_ds')
    adoption = deployment('adoption_reconcile_v3')
    psutil = deployment('psutil')
    root = tmp_path / 'run'
    gate_path = root / 'preflight.json'
    settings = dict(local_root=str(tmp_path / 'local'), run_root=str(root), slot=0,
                    model='fixture', release_fingerprint='source-hash', deployment_receipt=str(gate_path))
    gate = dict(model='fixture', release_fingerprint='source-hash', server_slot=0)
    for name in ('model_ready', 'native_thinking_verified', 'tool_roundtrip_verified',
                 'real_search_verified', 'real_reader_verified', 'real_summary_verified',
                 'pack_roundtrip_verified', 'search_cache_hit_verified', 'visit_cache_hit_verified'):
        gate[name] = True
    saved = {gate_path: gate}

    class Records:
        def read_json(self, path):
            return saved.get(Path(path))

        def put_json(self, path, value, **kwargs):
            saved[Path(path)] = value

    task = dict(id='1-' + variant + '-0', task_id='q0', trial=1, unit=0,
                variant=variant, server_slot=0)
    monkeypatch.setattr(manager, 'load', lambda path: (settings, [{'task_id': 'q0'}], Records()))
    monkeypatch.setattr(manager, 'VARIANTS', (variant,))
    monkeypatch.setattr(common, 'VARIANTS', (variant,))
    monkeypatch.setattr(manager, 'task_plan', lambda rows: [task])
    monkeypatch.setattr(adoption, 'reconcile', lambda *args: [])
    monkeypatch.setattr(psutil, 'Process', lambda pid=None: SimpleNamespace(create_time=lambda: 1.0))

    class AdmissionReached(Exception):
        pass

    def observe_admission(coroutine):
        assert coroutine.cr_frame.f_locals['t'] == task
        coroutine.close()
        raise AdmissionReached

    monkeypatch.setattr(manager.asyncio, 'create_task', observe_admission)
    with pytest.raises(AdmissionReached):
        asyncio.run(manager.main(str(tmp_path / 'settings.json')))


def test_reader_pool_uses_configured_single_credential(deployment, monkeypatch, tmp_path):
    module = deployment('jina_key_rotation')
    monkeypatch.delenv('ICHNIA_KEY_POOL_FILE', raising=False)
    monkeypatch.setattr(module, 'KEY_FILE', '')
    credential = tmp_path / 'search_token'
    credential.write_text('fixture-single-credential\n')
    pool = module.KeyPool.from_file(fallback_key_file=credential)
    for _ in range(3):
        assert pool.headers_for({'model': 'jina-read'}, credential) == {
            'Authorization': 'Bearer fixture-single-credential'}
    assert pool.status()['requests_by_slot'] == [3]


def test_reader_pool_rotates_explicit_credentials(deployment, tmp_path):
    module = deployment('jina_key_rotation')
    path = tmp_path / 'pool.json'
    path.write_text(json.dumps({'keys': ['fixture-a', 'fixture-b']}))
    path.chmod(0o600)
    pool = module.KeyPool.from_file(path)
    observed = [pool.headers_for({'model': 'jina-search'}, tmp_path / 'unused')
                for _ in range(4)]
    assert [value['Authorization'] for value in observed] == [
        'Bearer fixture-a', 'Bearer fixture-b', 'Bearer fixture-a', 'Bearer fixture-b']


def test_explicit_invalid_pool_is_rejected(deployment, tmp_path):
    module = deployment('jina_key_rotation')
    path = tmp_path / 'pool.json'
    path.write_text(json.dumps({'keys': ['fixture-a', 'fixture-b']}))
    path.chmod(0o644)
    with pytest.raises(ValueError, match='mode-0600'):
        module.KeyPool.from_file(path, fallback_key_file=tmp_path / 'unused')


@pytest.mark.parametrize('rank', [0, 1])
def test_each_node_owns_services_and_disjoint_catalog(deployment, monkeypatch, tmp_path, rank):
    serve = deployment('serve_and_roll')
    protocol = deployment('protocol')
    psutil = deployment('psutil')
    root = tmp_path / 'shared'
    work = tmp_path / 'work'
    token = tmp_path / 'pack.token'
    token.write_text('fixture-pack-token')
    monkeypatch.setattr(serve, 'ROOT', str(root))
    monkeypatch.setattr(serve, 'R', root)
    monkeypatch.setattr(serve.config, 'NODE_COUNT', 2)
    monkeypatch.setattr(serve.config, 'WORK_DIR', str(work))
    monkeypatch.setattr(serve.config, 'PACK_TOKEN_FILE', str(token))
    monkeypatch.setattr(protocol, 'SLOTS', 8)
    processes = []

    def spawn(command, **kwargs):
        boot = any(str(arg).endswith('/boot_ds.py') for arg in command)
        process = SimpleNamespace(pid=100 + len(processes), returncode=0 if boot else None)
        process.poll = lambda: process.returncode
        processes.append((command, process))
        return process

    class Response(io.BytesIO):
        status = 200

    def open_url(request, **kwargs):
        return Response(json.dumps({'data': [{'id': serve.MODEL}]}).encode())

    monkeypatch.setattr(serve.subprocess, 'Popen', spawn)
    monkeypatch.setattr(psutil, 'Process', lambda pid=None: SimpleNamespace(create_time=lambda: 1.0))
    monkeypatch.setattr(serve.HTTP, 'open', open_url)
    monkeypatch.setattr(serve.time, 'sleep', lambda seconds: None)
    serve.main(rank)
    commands = [command for command, _ in processes]
    pack_commands = [command for command in commands if str(command[1]).endswith('/group_commit.py')]
    assert len(pack_commands) == 1
    assert pack_commands[0][pack_commands[0].index('--shared') + 1] == str(root / 'committed-packs' / f'node-{rank}')
    assert sum(str(command[1]).endswith('/shared_helper.py') for command in commands) == 1
    assert sum(str(command[1]).endswith('/boot_ds.py') for command in commands) == 4
    settings = [json.loads((work / f'node-{rank}' / f'roll-{i}' / 'settings.json').read_text())
                for i in range(4)]
    assert [item['slot'] for item in settings] == list(range(rank * 4, rank * 4 + 4))
    assert all(item['release_receipt'] == str(work / f'node-{rank}' / 'release.json') for item in settings)
    assert [item['gateway_url'] for item in settings] == [
        f'http://127.0.0.1:{serve.config.GATEWAY_PORT_BASE + i}' for i in range(4)]


def test_worker_import_uses_published_package(deployment):
    worker = deployment('rollout_runtime.runtime.claim_worker')
    assert callable(worker.run_unit)


def test_shared_status_preserves_inode_and_permissions(deployment, monkeypatch, tmp_path):
    serve = deployment('serve_and_roll')
    path = tmp_path / 'shared' / 'runtime.json'
    serve.dump_shared_status(path, {'large': 'x' * 1000})
    path.chmod(0o640)
    before = path.stat()
    monkeypatch.setattr(serve.os, 'replace', Mock(side_effect=AssertionError('No shared rename')))
    serve.dump_shared_status(path, {'phase': 'running'})
    after = path.stat()
    assert (after.st_ino, after.st_mode, after.st_uid, after.st_gid) == (
        before.st_ino, before.st_mode, before.st_uid, before.st_gid)
    assert json.loads(path.read_text()) == {'phase': 'running'}
    assert not path.with_name(path.name + '.tmp').exists()


def test_shared_status_rejects_symlink(deployment, tmp_path):
    serve = deployment('serve_and_roll')
    target = tmp_path / 'target.json'
    target.write_text('original')
    path = tmp_path / 'status.json'
    path.symlink_to(target)
    with pytest.raises(ValueError, match='not a symlink'):
        serve.dump_shared_status(path, {'phase': 'running'})
    assert target.read_text() == 'original'


def test_serving_rejects_dataset_with_wrong_suite_hash(deployment, monkeypatch, tmp_path):
    serve = deployment('serve_and_roll')
    source = tmp_path / 'changed.jsonl'
    source.write_bytes(serve.DATASET.read_bytes() + b'\n')
    monkeypatch.setattr(serve, 'DATASET', source)
    with pytest.raises(ValueError, match='does not match the selected suite'):
        serve.main(0)


def test_settings_use_node_receipt_and_reject_changed_source(deployment, monkeypatch, tmp_path):
    common = deployment('common_ds')
    protocol = deployment('protocol')
    identity = deployment('recipe.common.runtime_identity')
    pack_io = deployment('agentic.tools.web_search.pack_io')
    records_module = deployment('pack_workflow_io')
    harness = tmp_path / 'harness'
    harness.mkdir()
    dataset = tmp_path / 'dataset.jsonl'
    dataset.write_text('{"task_id": "q0"}\n')
    receipt = tmp_path / 'node-release.json'
    receipt.write_text(json.dumps({'fingerprint': 'fixture-source'}))
    settings = dict(run_root=str(tmp_path / 'run'), local_root=str(tmp_path / 'work'),
                    harness=str(harness), dataset=str(dataset), template='unused.yaml',
                    judge_dir=str(tmp_path / 'judge'), gateway_url='http://127.0.0.1:33557',
                    pack_url='http://127.0.0.1:31981', pack_token='unused', judge_token='unused',
                    slot=0, model='fixture', weights='unused', effort=100,
                    release_fingerprint='fixture-source', release_receipt=str(receipt),
                    dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                    deployment_receipt='unused.json')
    path = tmp_path / 'settings.json'
    path.write_text(json.dumps(settings))
    monkeypatch.setattr(protocol, 'ROOT', settings['run_root'])
    monkeypatch.setattr(protocol, 'MODEL', 'fixture')
    monkeypatch.setattr(common, 'QUESTION_COUNT', 1)
    monkeypatch.setattr(identity, 'runtime_identity', lambda path: {'source_fingerprint': 'fixture-source'})
    monkeypatch.setattr(pack_io, 'backend', lambda root: 'fixture-backend')
    monkeypatch.setattr(records_module, 'Records', lambda root, backend: (root, backend))
    monkeypatch.setattr(common.sys, 'path', list(common.sys.path))
    for name in ('ICHNIA_PACK_SERVICE_URL', 'ICHNIA_PACK_TOKEN_FILE', 'ICHNIA_PACK_ALLOWED_ROOTS'):
        monkeypatch.setenv(name, '')
    loaded, rows, records = common.load(path)
    assert loaded == settings and rows == [{'task_id': 'q0'}]
    assert records[1] == 'fixture-backend'
    assert not (harness / 'TURN_CHECKPOINT_RELEASE.json').exists()
    monkeypatch.setattr(identity, 'runtime_identity', lambda path: {'source_fingerprint': 'changed-source'})
    with pytest.raises(ValueError, match='Frozen harness fingerprint mismatch'):
        common.load(path)
