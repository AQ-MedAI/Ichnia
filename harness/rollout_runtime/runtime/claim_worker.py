#!/usr/bin/env python3
# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Claim benchmark units, run each in Ichnia, and report completion."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml


ERROR_PATTERNS = {
    # Match an observed response/error, not configuration prose such as
    # "rate limit retries enabled". Keep Jina throttling separately visible.
    "rate_limit": (
        r"(?:HTTP(?:StatusError)?[^\n]{0,80}\b429\b|status(?:_code)?\s*[:=]\s*429|"
        r"provider error code=429|body\s+429|RateLimitError)"
    ),
    "jina_rate_limit": (
        r"(?:_JinaSearchRateLimitError|Jina Search[^\n]{0,160}(?:code=429|rate limit)|"
        r"Jina Search rate limited)"
    ),
    "timeout": r"(?:timed?\s*out|timeout(?:error)?)",
    "summary_content_none": r"(?:content\s*=\s*None|['\"]content['\"]\s*:\s*None)",
    "json_extra_data": r"(?:JSONDecodeError.*Extra data|Extra data: line)",
    "jina_error": r"jina[^\n]{0,120}(?:error|failed|exception)",
    "serper_error": r"serper[^\n]{0,120}(?:error|failed|exception)",
    "tool_error": r"(?:tool[^\n]{0,80}(?:error|failed)|(?:error|failed)[^\n]{0,80}tool)",
}


def request_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def extract_item(source: Path, index: int, destination: Path) -> None:
    if source.suffix.lower() == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            row = next((item for current, item in enumerate(reader) if current == index), None)
            fieldnames = reader.fieldnames
        if row is None or not fieldnames:
            raise IndexError(f"row {index} not found in {source}")
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(row)
        return
    with source.open(encoding="utf-8") as handle:
        line = next((value for current, value in enumerate(line for line in handle if line.strip()) if current == index), None)
    if line is None:
        raise IndexError(f"line {index} not found in {source}")
    destination.write_text(line if line.endswith("\n") else line + "\n", encoding="utf-8")


class Heartbeat:
    def __init__(self, pool_url: str, owner: str, unit_id: int) -> None:
        self.pool_url = pool_url
        self.owner = owner
        self.unit_id = unit_id
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop.wait(300):
            try:
                request_json(f"{self.pool_url}/heartbeat", {"owner": self.owner, "unit_id": self.unit_id})
            except Exception as exc:
                print(f"heartbeat failed for unit {self.unit_id}: {exc}", flush=True)

    def __enter__(self) -> "Heartbeat":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join(timeout=2)


def unit_root_for(task: dict[str, Any], output_root: Path) -> Path:
    return output_root / task["policy"] / task["benchmark"] / f"unit-{int(task['unit_id']):06d}"


def publish_tree(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        staging = destination.parent / f".{destination.name}.publish-{os.getpid()}-{attempt}"
        try:
            shutil.rmtree(staging, ignore_errors=True)
            shutil.copytree(source, staging)
            if destination.exists():
                shutil.rmtree(destination)
            os.replace(staging, destination)
            return
        except OSError:
            shutil.rmtree(staging, ignore_errors=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


@contextmanager
def unit_execution_lock(unit_root: Path, owner: str):
    """Serialize resumed attempts that target the same shared result directory."""
    unit_root.parent.mkdir(parents=True, exist_ok=True)
    lock_root = unit_root.parent / ".locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / f"{unit_root.name}.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        # Blocking is intentional: the surrounding heartbeat keeps this
        # worker's lease alive while an older attempt drains.
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"owner": owner, "pid": os.getpid(), "acquired_at": time.time()}))
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def tail_text(path: Path, *, max_bytes: int = 32768) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - max_bytes))
        content = handle.read(max_bytes)
    return content.decode("utf-8", errors="replace")


def normalize_model_name(value: Any) -> str:
    return str(value or "").strip().rstrip("/").rsplit("/", 1)[-1].lower()


def is_self_judge(judge: dict[str, Any], model_id: str) -> bool:
    """Return whether the tested model also graded its own answer."""
    judge_model = normalize_model_name(judge.get("judge_model"))
    target_model = normalize_model_name(model_id)
    return bool(judge_model and target_model and judge_model == target_model)


def validate_benchmark_results(unit_root: Path) -> None:
    """Reject runner-level task errors before publishing a unit as completed."""
    result_paths = sorted(unit_root.glob("run/run_*/benchmark_results.jsonl"))
    if not result_paths:
        raise RuntimeError("benchmark runner produced no benchmark_results.jsonl")

    rows = 0
    for path in result_paths:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            rows += 1
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid benchmark result at {path}:{line_number}: {exc}") from exc
            if result.get("error"):
                raise RuntimeError(
                    f"benchmark task {result.get('task_id', '<unknown>')} failed: {result['error']}"
                )
            output = result.get("output")
            if output is None or (isinstance(output, str) and not output.strip()):
                raise RuntimeError(
                    f"benchmark task {result.get('task_id', '<unknown>')} produced an empty output"
                )
    if rows == 0:
        raise RuntimeError("benchmark_results.jsonl contained no result rows")


def write_unit_summary(unit_root: Path, task: dict[str, Any], model_id: str) -> None:
    raw_evaluated = 0
    raw_correct = 0
    independent_evaluated = 0
    independent_correct = 0
    self_judged_items = 0
    judge_models: set[str] = set()
    unknown_judged_items = 0
    for path in unit_root.glob("run/run_*/llm_judge_summary.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            evaluated = int(value.get("num_items", 0))
            correct = int(value.get("llm_judge_correct", 0))
            raw_evaluated += evaluated
            raw_correct += correct
            judge_model = str(value.get("judge_model") or "unknown")
            judge_models.add(judge_model)
            if judge_model == "unknown":
                unknown_judged_items += evaluated
            elif is_self_judge(value, model_id):
                self_judged_items += evaluated
            else:
                independent_evaluated += evaluated
                independent_correct += correct
        except (OSError, ValueError, TypeError):
            continue
    # EM and semantic judging are different metrics. Missing judge != zero accuracy.
    em_rows: dict[str, float] = {}
    for path in sorted(unit_root.glob("run/run_*/benchmark_results.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if task["benchmark"] == "browsecomp" and isinstance(row.get("score"), (int, float)):
                    em_rows[str(row["task_id"])] = float(row["score"])
    log = tail_text(unit_root / "worker.log", max_bytes=256 * 1024)
    payload = {
        "schema_version": 3,
        "unit_id": int(task["unit_id"]),
        "policy": str(task["policy"]),
        "benchmark": str(task["benchmark"]),
        # The unqualified score is deliberately independent-only.  A model
        # grading itself remains useful diagnostics, but is not comparable to
        # an official benchmark score and must never silently enter it.
        "evaluated": independent_evaluated,
        "correct": independent_correct,
        "accuracy": independent_correct / independent_evaluated if independent_evaluated else None,
        "independent_evaluated": independent_evaluated,
        "independent_correct": independent_correct,
        "independent_accuracy": (
            independent_correct / independent_evaluated if independent_evaluated else None
        ),
        "raw_evaluated": raw_evaluated,
        "raw_correct": raw_correct,
        "raw_accuracy": raw_correct / raw_evaluated if raw_evaluated else None,
        "self_judged_items": self_judged_items,
        "unknown_judged_items": unknown_judged_items,
        "judge_models": sorted(judge_models),
        "em_evaluated": len(em_rows),
        "em_correct": sum(score == 1.0 for score in em_rows.values()),
        "em_accuracy": sum(score == 1.0 for score in em_rows.values()) / len(em_rows) if em_rows else None,
        # A different judge model alone does not establish the official protocol.
        "official_comparable": False,
        "official_comparability_reason": "Official judge prompt/model/protocol have not been attested by this worker.",
        "error_counts_kind": "log_pattern_matches_in_last_256KiB_not_requests_or_tasks",
        "error_counts": {
            name: len(re.findall(pattern, log, flags=re.IGNORECASE))
            for name, pattern in ERROR_PATTERNS.items()
        },
    }
    (unit_root / "UNIT_SUMMARY.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def failure_detail(task: dict[str, Any], args: argparse.Namespace, owner: str, exc: BaseException) -> str:
    unit_root = unit_root_for(task, args.local_output_root) / owner
    detail = {
        "schema_version": 1,
        "unit_id": int(task["unit_id"]),
        "owner": owner,
        "exception_type": type(exc).__name__,
        "exception": str(exc),
        "traceback": traceback.format_exc(limit=20),
        "worker_log": str(unit_root / "worker.log"),
        "worker_log_tail": tail_text(unit_root / "worker.log"),
    }
    return json.dumps(detail, ensure_ascii=False)


def run_unit(task: dict[str, Any], args: argparse.Namespace, *, owner: str) -> Path:
    unit_id = int(task["unit_id"])
    destination = unit_root_for(task, args.output_root)
    unit_root = unit_root_for(task, args.local_output_root) / owner
    with unit_execution_lock(destination, owner):
        if (destination / "COMPLETED").exists():
            return destination
        shutil.rmtree(unit_root, ignore_errors=True)
        unit_root.mkdir(parents=True, exist_ok=True)
        source = Path(task["data_path"])
        subset = unit_root / f"input{source.suffix}"
        extract_item(source, int(task["item_index"]), subset)

        config_path = Path(task["config_path"])
        if not config_path.is_file():
            # Older manifests embedded rank-0's node-local /tmp config path.
            # Every run also publishes the tiny YAMLs beside the shared result
            # tree, so remote ranks can repair those stale records safely.
            shared_config = (
                args.output_root.parent
                / "configs"
                / str(task["policy"])
                / f"{task['benchmark']}.yaml"
            )
            if shared_config.is_file():
                config_path = shared_config
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config["model"]["openai_base_url"] = args.model_base_url
        config["model"]["openai_model"] = args.model_id
        config["model"]["api_key_env"] = "LOCAL_VLLM_API_KEY"
        config["benchmark"]["data_path"] = str(subset)
        config["benchmark"]["max_tasks"] = 1
        config["benchmark"]["max_concurrent"] = 1
        config["run"]["output_dir"] = str(unit_root / "run")
        config["run"]["resume"] = True
        judge = config.get("judge") or config.get("eval")
        if judge is not None:
            local_summary_judge = bool(
                args.summary_model_id
                and args.summary_base_url
                and normalize_model_name(args.summary_model_id) != normalize_model_name(args.model_id)
            )
            judge_model = (
                os.environ.get("JUDGE_MODEL")
                or (args.summary_model_id if local_summary_judge else None)
                or judge.get("judge_model")
            )
            judge_base_url = (
                os.environ.get("JUDGE_BASE_URL")
                or (args.summary_base_url if local_summary_judge else None)
                or judge.get("judge_base_url")
            )
            judge_api_key_env = "LOCAL_VLLM_API_KEY" if local_summary_judge else str(
                judge.get("api_key_env") or "JUDGE_API_KEY"
            )
            has_independent_judge = bool(
                os.environ.get('DEEPSEARCH_DISABLE_ONLINE_JUDGE') != '1'
                and judge_model
                and judge_base_url
                and (local_summary_judge or os.environ.get(judge_api_key_env))
                and normalize_model_name(judge_model) != normalize_model_name(args.model_id)
            )
            # WideSearch's EvalConfig does not define the web-search runner's
            # ``online`` switch.  Injecting it makes every WideSearch unit fail
            # strict Pydantic validation before inference starts.
            if task["benchmark"] != "widesearch":
                judge["online"] = has_independent_judge
            if has_independent_judge:
                judge["judge_model"] = judge_model
                judge["judge_base_url"] = judge_base_url
                judge["api_key_env"] = judge_api_key_env
                # One independent pass is enough for the live score curve and
                # keeps judge traffic bounded while thousands of units finish.
                judge["judge_times"] = 1
                judge["max_concurrent"] = 1
        summary = config["tools"]["summary_llm"]
        summary["base_url"] = args.summary_base_url or args.model_base_url
        summary["model_name"] = args.summary_model_id or args.model_id
        summary["api_key_env"] = "LOCAL_VLLM_API_KEY"
        # A 200k-character chunk is a conservative <=200k-token upper bound
        # for CJK-heavy pages and is substantially fewer tokens for English.
        # Recursive map-reduce preserves every chunk instead of dropping the
        # tail, while two map calls per page bounds pressure on the dedicated
        # summary fleet.
        config["tools"]["max_content_length"] = max(
            int(config["tools"].get("max_content_length") or 0), 8_000_000
        )
        summary["chunked_extraction"] = True
        summary["chunk_strategy"] = "recursive"
        summary["max_input_chars"] = 200_000
        summary["chunk_overlap_chars"] = 2_000
        summary["max_chunks"] = 64
        summary["chunk_max_concurrent"] = 2
        # The summary model performs structured page extraction. Force Qwen's
        # non-thinking template even when an older benchmark YAML omitted it.
        # This also prevents successful responses whose payload is only in
        # ``reasoning_content`` and ``content`` is null.
        summary_extra_body = dict(summary.get("request_extra_body") or {})
        chat_template_kwargs = dict(summary_extra_body.get("chat_template_kwargs") or {})
        chat_template_kwargs["enable_thinking"] = False
        summary_extra_body["chat_template_kwargs"] = chat_template_kwargs
        summary["request_extra_body"] = summary_extra_body
        summary_timeout = summary.setdefault("timeout", {})
        summary_timeout["connect_seconds"] = max(float(summary_timeout.get("connect_seconds") or 0), 60.0)
        summary_timeout["read_seconds"] = max(float(summary_timeout.get("read_seconds") or 0), 900.0)
        summary_timeout["total_seconds"] = None
        compression = config["agent"].get("context_compression") or {}
        if compression.get("enabled") and compression.get("llm"):
            compression["llm"].update(
                {
                    "base_url": args.summary_base_url or args.model_base_url,
                    "model_name": args.summary_model_id or args.model_id,
                    "api_key_env": "LOCAL_VLLM_API_KEY",
                }
            )
        config_path = unit_root / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        module = "recipe.wide_search.runners.run_eval_config" if task["benchmark"] == "widesearch" else "recipe.web_search.runners.run_eval_config"
        log_path = unit_root / "worker.log"
        environment = os.environ.copy()
        import hashlib
        checkpoint_root = unit_root_for(task, args.output_root.parent / 'checkpoints')
        release = Path(getattr(args, 'release_receipt', None) or args.harness_root / 'TURN_CHECKPOINT_RELEASE.json')
        identity = {
            'release': hashlib.sha256(release.read_bytes()).hexdigest(),
            'source_config': hashlib.sha256(Path(task['config_path']).read_bytes()).hexdigest(),
            'input': hashlib.sha256(subset.read_bytes()).hexdigest(),
            'model': args.model_id, 'summary_model': args.summary_model_id,
            'ichnia': {k:v for k,v in environment.items() if k.startswith('ICHNIA_')},
        }
        environment['DEEPSEARCH_CHECKPOINT_ROOT'] = str(checkpoint_root)
        environment['DEEPSEARCH_LOCAL_LOG_ROOT'] = str(unit_root)
        environment['DEEPSEARCH_CHECKPOINT_IDENTITY'] = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        environment.pop('DEEPSEARCH_CHECKPOINT_PREVIOUS_IDENTITY', None)
        migration = json.loads(release.read_text()).get('checkpoint_migration')
        if migration:
            previous = migration['previous_release_sha256']
            if len(previous) != 64 or any(c not in '0123456789abcdef' for c in previous):
                raise ValueError('Invalid checkpoint migration release')
            old_identity = dict(identity, release=previous)
            environment['DEEPSEARCH_CHECKPOINT_PREVIOUS_IDENTITY'] = hashlib.sha256(json.dumps(old_identity,sort_keys=True).encode()).hexdigest()
        # Self-hosted vLLM accepts the default placeholder, while remote
        # OpenAI-compatible endpoints can inject a real key into the worker
        # manager environment without it being overwritten here.
        environment.setdefault("LOCAL_VLLM_API_KEY", "EMPTY")
        environment["JUDGE_DISABLE_THINKING"] = "1"
        environment["ICHNIA_CONTEXT_FOLDING"] = "1" if task["policy"] == "folding" else "0"
        if environment.get('ICHNIA_COMPRESS_200K') == '1':
            environment['ICHNIA_CONTEXT_FOLDING'] = '0'
        with log_path.open("ab") as log:
            subprocess.run(
                [args.python, "-m", module, "--config", str(config_path), "--resume"],
                cwd=args.harness_root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        validate_benchmark_results(unit_root)
        write_unit_summary(unit_root, task, args.model_id)
        (unit_root / "COMPLETED").write_text(json.dumps({"unit_id": unit_id, "owner": owner, "time": time.time()}), encoding="utf-8")
        publish_tree(unit_root, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-url", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--model-base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--summary-base-url")
    parser.add_argument("--summary-model-id")
    parser.add_argument("--harness-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--local-output-root", type=Path, required=True)
    parser.add_argument("--python", required=True)
    args = parser.parse_args()
    idle_polls = 0
    while True:
        try:
            response = request_json(f"{args.pool_url}/claim", {"owner": args.owner})
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"claim failed: {exc}; retrying", flush=True)
            time.sleep(10)
            continue
        task = response.get("task")
        if task is None:
            stats = response["stats"]
            if stats["pending"] == 0 and stats["leased"] == 0:
                print(f"pool drained: {stats}", flush=True)
                return
            idle_polls += 1
            time.sleep(min(30, 2 + idle_polls))
            continue
        idle_polls = 0
        unit_id = int(task["unit_id"])
        try:
            with Heartbeat(args.pool_url, args.owner, unit_id):
                result_path = run_unit(task, args, owner=args.owner)
            request_json(
                f"{args.pool_url}/finish",
                {"owner": args.owner, "unit_id": unit_id, "ok": True, "result_path": str(result_path)},
            )
        except Exception as exc:
            print(f"unit {unit_id} failed: {exc}", flush=True)
            request_json(
                f"{args.pool_url}/finish",
                {
                    "owner": args.owner,
                    "unit_id": unit_id,
                    "ok": False,
                    "error": failure_detail(task, args, args.owner, exc),
                },
            )


if __name__ == "__main__":
    main()
