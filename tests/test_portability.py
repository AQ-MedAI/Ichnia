"""Regressions for repository staging, configured paths and distributable assets."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]


def load_deployment(name, monkeypatch):
    monkeypatch.syspath_prepend(str(REPOSITORY / 'deployment'))
    spec = importlib.util.spec_from_file_location('test_ichnia_' + name, REPOSITORY / 'deployment' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_complete_repository_is_staged(tmp_path, monkeypatch):
    launcher = load_deployment('launch_node', monkeypatch)
    source = tmp_path / 'source'
    for relative in ['harness/rollout_runtime/runtime/claim_worker.py', 'deployment/config.py',
                     'variants/no_context/template.yaml', 'data/selected_inputs.jsonl']:
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('fixture')
    (source / 'deployment/.env').write_text('private fixture')
    staged = launcher.stage_repository(source, tmp_path / 'work')
    assert (staged / 'harness/rollout_runtime/runtime/claim_worker.py').read_text() == 'fixture'
    assert (staged / 'data/selected_inputs.jsonl').exists()
    assert (staged / 'variants/no_context/template.yaml').exists()
    assert not (staged / 'deployment/.env').exists()
    with pytest.raises(FileExistsError):
        launcher.stage_repository(source, tmp_path / 'work')


def test_host_paths_match_chroot_mounts(tmp_path, monkeypatch):
    launcher = load_deployment('launch_node', monkeypatch)
    repository = tmp_path / 'repository'
    work = tmp_path / 'work'
    shared = tmp_path / 'shared'
    assert launcher.container_path(repository / 'data/input.jsonl', repository=repository, work=work,
                                   shared_mount=shared) == '/work/runtime/data/input.jsonl'
    assert launcher.container_path(work / 'secrets/key', repository=repository, work=work,
                                   shared_mount=shared) == '/work/secrets/key'
    assert launcher.container_path(shared / 'weights', repository=repository, work=work,
                                   shared_mount=shared) == str(shared / 'weights')
    with pytest.raises(ValueError, match='outside'):
        launcher.container_path(tmp_path / 'unmounted/weights', repository=repository, work=work,
                                shared_mount=shared)


def test_all_configured_runtime_paths_are_translated(tmp_path, monkeypatch):
    launcher = load_deployment('launch_node', monkeypatch)
    repository = tmp_path / 'repository'
    work = tmp_path / 'work'
    shared = tmp_path / 'shared'
    config = SimpleNamespace(HARNESS_DIR=str(repository / 'harness'),
                             VARIANT_DIR=str(repository / 'variants/incremental_state'),
                             DATASET=str(repository / 'data/input.jsonl'),
                             JUDGE_DIR=str(repository / 'deployment/judge'), ROOT=str(shared / 'run'),
                             WEIGHTS=str(shared / 'weights'), GENERAL_ROOT=str(shared / 'cache'),
                             SECRETS_DIR=str(work / 'secrets'), PACK_TOKEN_FILE=str(work / 'pack.token'))
    monkeypatch.setattr(launcher, 'config', config)
    for key in ['ICHNIA_SUITE', 'ICHNIA_KEY_POOL_FILE', 'ICHNIA_JUDGE_TOKEN_FILE',
                'ICHNIA_LLM_TOKEN_FILE', 'ICHNIA_SEARCH_TOKEN_FILE']:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('ICHNIA_KEY_POOL_FILE', str(work / 'keys.json'))
    value = launcher.runtime_environment(repository, work, shared)
    assert value['ICHNIA_HARNESS_DIR'] == '/work/runtime/harness'
    assert value['ICHNIA_VARIANT_DIR'] == '/work/runtime/variants/incremental_state'
    assert value['ICHNIA_DATASET'] == '/work/runtime/data/input.jsonl'
    assert value['ICHNIA_WEIGHTS'] == str(shared / 'weights')
    assert value['ICHNIA_PACK_TOKEN_FILE'] == '/work/pack.token'
    assert value['ICHNIA_KEY_POOL_FILE'] == '/work/keys.json'
    assert value['ICHNIA_WORK_DIR'] == '/work'
    assert value['PYTHONPATH'] == '/work/runtime/deployment:/work/runtime/harness'


def test_mount_script_quotes_paths_and_parses(tmp_path, monkeypatch):
    runtime = load_deployment('prepare_runtime', monkeypatch)
    work = tmp_path / "work with ' quotes"
    shared = tmp_path / 'shared data'
    script = runtime.entry_script(work / 'rootfs', work, shared)
    path = tmp_path / 'enter.sh'
    path.write_text(script)
    subprocess.run(['bash', '-n', str(path)], check=True)
    assert 'mount --bind' in script
    assert 'mount --make-rprivate /' in script
    assert 'CUDA_VISIBLE_DEVICES=' not in script


@pytest.mark.parametrize('variant', ['no_context', 'incremental_state', 'incremental_state_self_verify'])
def test_config_preflight_uses_current_layout(variant):
    env = dict(os.environ, ICHNIA_VARIANT_DIR=str(REPOSITORY / 'variants' / variant),
               ICHNIA_DATASET=str(REPOSITORY / 'data/selected_inputs.jsonl'),
               ICHNIA_HARNESS_DIR=str(REPOSITORY / 'harness'), ICHNIA_NODE_COUNT='2',
               PYTHONDONTWRITEBYTECODE='1')
    env.pop('ICHNIA_SUITE', None)
    result = subprocess.run([sys.executable, str(REPOSITORY / 'deployment/cpu_preflight.py'), '--config-only'],
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt['passed'] and receipt['scope'] == 'configuration'
    assert receipt['questions'] == 100
    assert set(receipt['slots']) == {str(i) for i in range(8)}
    assert receipt['variant'] == variant


def test_wheel_contains_task_pool_and_model_assets(tmp_path):
    source = tmp_path / 'harness'
    shutil.copytree(REPOSITORY / 'harness', source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.egg-info'))
    output = tmp_path / 'wheel'
    result = subprocess.run([sys.executable, 'setup.py', 'bdist_wheel', '--dist-dir', str(output)],
                            cwd=source, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    wheel = next(output.glob('*.whl'))
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert 'rollout_runtime/runtime/claim_worker.py' in names
        assert 'rollout_runtime/runtime/task_pool_server.py' in names
        assert 'agentic/model_assets/manifest.yaml' in names
        metadata = archive.read(next(name for name in names if name.endswith('.dist-info/METADATA'))).decode()
        for dependency in ['psutil', 'aiohttp', 'requests']:
            assert 'Requires-Dist: ' + dependency in metadata
        assert 'Provides-Extra: serving' in metadata
