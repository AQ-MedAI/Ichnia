"""Regression checks for published inputs, variant isolation and recovery identity."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("no_context", "incremental_state", "incremental_state_self_verify")


def test_published_sample_and_all_suites_agree():
    raw = (ROOT / "data/selected_inputs.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(rows) == 100
    assert len({row["task_id"] for row in rows}) == 100
    assert all(row["task_question"].strip() and row["ground_truth"].strip() for row in rows)
    for variant in VARIANTS:
        suite = json.loads((ROOT / "variants" / variant / "suite.json").read_text())
        assert suite["question_count"] == len(rows)
        assert suite["dataset_sha256"] == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("node_count", (1, 3))
def test_variant_contract_and_fixed_node_assignment(variant, node_count):
    script = """
import collections, json
from pathlib import Path
import yaml
import protocol
from recipe.web_search.config import WebSearchEvalConfig
variant = protocol.VARIANTS[0]
template = yaml.safe_load((Path(protocol.SUITE_PATH).parent / 'template.yaml').read_text())
# A reused template must not enable self-verification in another variant.
template['agent']['self_verification'] = {'enabled': True}
values = protocol.config(template, variant=variant, endpoint='http://localhost:33557',
    summary_endpoint='http://localhost:33557', effort=100, dataset_path='sample.jsonl')
parsed = WebSearchEvalConfig.model_validate(values, strict=True)
env = protocol.environment({}, trial=1, variant=variant,
    pack_endpoint='http://localhost:31981', pack_token='fixture.token')
rows = json.loads(__import__('os').environ['TEST_ROWS'])
tasks = protocol.task_plan(rows)
print(json.dumps(dict(turns=parsed.agent.max_turns,
    verify=parsed.agent.self_verification.enabled,
    retries=parsed.agent.retry.max_task_retries,
    sweep=parsed.agent.retry.attempt_budget_sweep_enabled,
    state=env.get('DEEPSEARCH_RESEARCH_STATE'), delta=env.get('DEEPSEARCH_STATE_DELTA'),
    answer_at=env['DEEPSEARCH_ANSWER_AT_TOKENS'],
    slots=protocol.SLOTS, assignment=[t['server_slot'] for t in tasks])))
"""
    rows = [json.loads(line) for line in (ROOT / "data/selected_inputs.jsonl").read_text().splitlines()]
    env = dict(os.environ, ICHNIA_VARIANT_DIR=str(ROOT / "variants" / variant),
               ICHNIA_NODE_COUNT=str(node_count), TEST_ROWS=json.dumps(rows),
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join([str(ROOT / "deployment"), str(ROOT / "harness")]))
    env.pop("ICHNIA_SUITE", None)
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
    value = json.loads(result.stdout)
    assert value["turns"] == (650 if variant == "no_context" else 300)
    assert value["verify"] == (variant == "incremental_state_self_verify")
    assert value["retries"] == 0 and not value["sweep"]
    assert value["state"] == (None if variant == "no_context" else "autonomous")
    assert value["delta"] == (None if variant == "no_context" else "1")
    assert value["answer_at"] == ("196608" if variant == "no_context" else "0")
    assert value["slots"] == node_count * 4
    assert value["assignment"] == [index % (node_count * 4) for index in range(100)]


@pytest.mark.parametrize("relative", (
    "recipe/web_search/agent/research_state.py",
    "recipe/web_search/agent/state_delta.py",
))
def test_folding_changes_invalidate_runtime_identity(tmp_path, relative):
    path = ROOT / "harness/recipe/common/runtime_identity.py"
    spec = importlib.util.spec_from_file_location("tested_runtime_identity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path / "harness"
    for name in module.RUNTIME_FILES:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "harness" / name, destination)
    before = module.runtime_identity(target)["source_fingerprint"]
    source = target / relative
    source.write_bytes(source.read_bytes() + b"\n# regression fixture\n")
    after = module.runtime_identity(target)["source_fingerprint"]
    assert before != after


def test_runtime_identity_records_state_configuration(monkeypatch):
    path = ROOT / "harness/recipe/common/runtime_identity.py"
    spec = importlib.util.spec_from_file_location("tested_runtime_env", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = {"DEEPSEARCH_RESEARCH_STATE": "autonomous", "DEEPSEARCH_STATE_DELTA": "1",
                "DEEPSEARCH_STATE_AT_TOKENS": "196608", "DEEPSEARCH_ANSWER_AT_TOKENS": "0",
                "ICHNIA_FIND_READ_PRESERVE": "1"}
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    identity = module.runtime_identity(ROOT / "harness")
    assert all(identity["public_tool_env"][name] == value for name, value in settings.items())
