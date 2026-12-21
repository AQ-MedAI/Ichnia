#!/usr/bin/env python3
# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""One frozen BrowseComp judge, with exact-input verdict reuse across runs.

Input manifest: {"baseline": "label", "runs": [{"label": "label",
"path": "/absolute/normalized.jsonl", "sha256": "...", "total": 100}]}.
Each JSONL row must contain exactly the saved task_id, question, ground_truth,
prediction (all strings). Additional metadata is ignored, never sent to judge.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
import time

BASE_PROTOCOL_SHA256 = "671abb45ce1ec95b47aa616c669c932c968790fcb5c9b1862d64d9dc85909366"
PROTOCOL_SHA256 = BASE_PROTOCOL_SHA256
ROOT = Path(__file__).resolve().parent
FIELDS = ("task_id", "question", "ground_truth", "prediction")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_rows(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"Incomplete JSONL tail: {path}; do not silently discard it")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def publish(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("x", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def append(path, value):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(canonical(value) + "\n")
        f.flush()
        os.fsync(f.fileno())


def protocol():
    global PROTOCOL_SHA256
    config = json.loads((ROOT / "protocol.json").read_text())
    if digest(canonical(config).encode()) != BASE_PROTOCOL_SHA256:
        raise ValueError("Base protocol changed: freeze a new base protocol explicitly")
    raw = (ROOT / config["prompt_file"]).read_bytes()
    if digest(raw) != config["prompt_sha256"]:
        raise ValueError("Judge prompt hash mismatch")
    endpoint = os.environ.get("ICHNIA_JUDGE_ENDPOINT", config["endpoint"])
    model = os.environ.get("ICHNIA_JUDGE_MODEL", config["request"]["model"])
    parsed = urlsplit(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("Judge endpoint must be an HTTP(S) URL without embedded credentials")
    if not model.strip():
        raise ValueError("Judge model must be nonempty")
    config["endpoint"] = endpoint
    config["request"]["model"] = model
    config["accepted_response_models"] = [model]
    # Every effective endpoint/model combination has a distinct cache identity.
    PROTOCOL_SHA256 = digest(canonical(config).encode())
    return config, raw.decode().strip()


def persist_bytes(path, body):
    """Create an immutable shared artifact and verify readback before acknowledging."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Durable artifact symlink rejected")
    try:
        with path.open("xb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        pass
    if path.read_bytes() != body:
        raise ValueError("Incomplete or conflicting durable artifact: " + str(path))
    return path


def persist_json(path, value):
    return persist_bytes(path, (canonical(value) + "\n").encode())


def durable_verdicts(directory, config):
    """Replay individually acknowledged verdicts after a node-local cache loss."""
    if directory is None or not directory.exists():
        return {}
    cache = {}
    for path in sorted(directory.glob("*.json")):
        row = json.loads(path.read_bytes())
        key = row["key"]
        if path.stem != key or row["protocol_sha256"] != PROTOCOL_SHA256 or key != item_key(row["input"]):
            raise ValueError("Durable verdict identity mismatch")
        if parse_response(row["response"], config) != row["score"]:
            raise ValueError("Corrupt durable verdict")
        cache[key] = row
    return cache


def persist_report(directory, summary):
    if directory is None:
        return None
    body = (canonical(summary) + "\n").encode()
    return persist_bytes(directory / ("summary-" + digest(body) + ".json"), body)


def item_key(item):
    return digest(canonical({"protocol_sha256": PROTOCOL_SHA256,
                             "benchmark": "browsecomp", **item}).encode())


def inputs(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    groups, unique, questions = {}, {}, {}
    for run in manifest["runs"]:
        label = run["label"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", label) or label in groups:
            raise ValueError("Invalid or duplicate run label")
        path = Path(run["path"])
        if not path.is_absolute() or digest(path.read_bytes()) != run["sha256"]:
            raise ValueError(f"Input path/hash mismatch: {label}")
        data = read_rows(path)
        if len(data) != run["total"]:
            raise ValueError(f"Input coverage mismatch: {label}")
        by_id = {}
        for row in data:
            item = {k: row[k] for k in FIELDS}
            if not all(isinstance(x, str) for x in item.values()):
                raise ValueError("Judge input fields must be strings; no implicit conversions")
            if any(not item[k].strip() for k in FIELDS if k != "prediction"):
                raise ValueError("Missing question, task ID or reference answer")
            tid = item["task_id"]
            if tid in by_id:
                raise ValueError(f"Duplicate task_id: {label}/{tid}")
            qref = (item["question"], item["ground_truth"])
            if tid in questions and questions[tid] != qref:
                raise ValueError(f"Question/reference mismatch across runs: {tid}")
            questions[tid] = qref
            key = item_key(item)
            unique[key] = item
            by_id[tid] = key
        groups[label] = by_id
    if not groups or manifest.get("baseline") not in groups:
        raise ValueError("Manifest must identify its baseline")
    return manifest, groups, unique


def request_body(item, config, template):
    return {**config["request"], "messages": [{"role": "user", "content": template.format(
        question=item["question"], correct_answer=item["ground_truth"], response=item["prediction"])}]}


def parse_response(body, config):
    if body.get("model") not in config["accepted_response_models"]:
        raise ModelMismatch("Provider returned an unpinned model; refuse fallback or silent drift")
    choices = body.get("choices", [])
    if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        raise ValueError("Incomplete or multiple-choice judge response")
    message = choices[0].get("message", {})
    if message.get("refusal") or message.get("tool_calls"):
        raise ValueError("Judge refusal/tool call is not a verdict")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("Empty judge content")
    matches = re.findall(r"(?im)^correct:[ \t]*(yes|no)[ \t]*$", content)
    if len(matches) != 1:
        raise ValueError("Expected exactly one complete correct: yes/no line")
    for field in ("extracted_final_answer", "reasoning", "confidence"):
        if len(re.findall(r"(?im)^" + field + r":[ \t]*\S", content)) != 1:
            raise ValueError(f"Missing or duplicated judge field: {field}")
    return int(matches[0].lower() == "yes")


class ModelMismatch(RuntimeError):
    pass


class FatalAPIError(RuntimeError):
    pass


def load_cache(path, config):
    cache = {}
    if not path.exists():
        return cache
    for row in read_rows(path):
        key = row["key"]
        item = row["input"]
        if row["protocol_sha256"] != PROTOCOL_SHA256 or key != item_key(item):
            raise ValueError("Cache identity/protocol mismatch")
        if key in cache or parse_response(row["response"], config) != row["score"]:
            raise ValueError("Duplicate or corrupt cached verdict")
        cache[key] = row
    return cache


class InputRejected400(Exception):
    pass


class RateLimiter:
    """One process-wide sliding window AND evenly paced request admission."""
    def __init__(self, rpm, *, clock=time.monotonic, sleep=asyncio.sleep):
        self.rpm, self.clock, self.sleep = rpm, clock, sleep
        self.lock = asyncio.Lock()
        self.starts = collections.deque()
        self.next_start = 0.0

    async def acquire(self):
        async with self.lock:
            while True:
                now = self.clock()
                while self.starts and self.starts[0] <= now - 60:
                    self.starts.popleft()
                delay = max(0.0, self.next_start - now)
                if len(self.starts) >= self.rpm:
                    delay = max(delay, self.starts[0] + 60 - now)
                if delay <= 0:
                    self.starts.append(now)
                    self.next_start = now + 60 / self.rpm
                    return
                await self.sleep(delay)


async def call_judge(client, payload, config, log_attempt, limiter, log_request=None):
    for attempt in range(1, config["max_attempts"] + 1):
        body = None
        try:
            await limiter.acquire()
            if log_request is not None:
                log_request({"attempt": attempt, "at": utcnow(), "monotonic": time.monotonic()})
            response = await asyncio.wait_for(client.post(config["endpoint"], json=payload),
                                              timeout=config["timeout_seconds"])
            if response.status_code != 200:
                if response.status_code == 400:
                    try:
                        detail = response.json()
                    except ValueError:
                        detail = {'body_preview': response.text[:1500]}
                    log_attempt({'attempt': attempt, 'error_type': 'InputRejected400', 'response': detail, 'at': utcnow()})
                    raise InputRejected400('HTTP 400; isolated as unjudged')
                if response.status_code not in (408, 409, 429, 500, 502, 503, 504):
                    raise FatalAPIError(f"HTTP {response.status_code}; no model/credential fallback")
                raise ValueError(f"Transient HTTP {response.status_code}")
            body = response.json()
            score = parse_response(body, config)
            return score, body, attempt
        except (FatalAPIError, ModelMismatch, InputRejected400):
            raise
        except Exception as exc:
            # Never log authorization headers or transport exceptions containing credentials.
            log_attempt({"attempt": attempt, "error_type": type(exc).__name__,
                         "response": body, "at": utcnow()})
            if attempt == config["max_attempts"]:
                raise RuntimeError("Judge attempts exhausted; unjudged, not incorrect") from None
            await asyncio.sleep(min(2 ** (attempt - 1), 30))


def summarize(groups, cache, baseline):
    summary = {"protocol_sha256": PROTOCOL_SHA256, "at": utcnow(), "runs": {}, "pairs": {}}
    for label, ids in groups.items():
        done = {t: cache[k]["score"] for t, k in ids.items() if k in cache}
        complete = len(done) == len(ids)
        correct = sum(done.values())
        summary["runs"][label] = dict(total=len(ids), judged=len(done), unjudged=len(ids)-len(done),
            correct=correct, accuracy=correct/len(ids) if complete and ids else None, complete=complete)
    base = groups[baseline]
    for label, ids in groups.items():
        if label == baseline:
            continue
        common = sorted(set(base) & set(ids))
        if any(base[t] not in cache or ids[t] not in cache for t in common):
            summary["pairs"][label] = {"status": "judge_incomplete", "common_questions": len(common)}
            continue
        wins = sum(cache[base[t]]["score"] == 0 and cache[ids[t]]["score"] == 1 for t in common)
        losses = sum(cache[base[t]]["score"] == 1 and cache[ids[t]]["score"] == 0 for t in common)
        summary["pairs"][label] = dict(baseline=baseline, total=len(common), wrong_to_right=wins,
            right_to_wrong=losses, delta_correct=wins-losses,
            baseline_correct=sum(cache[base[t]]["score"] for t in common),
            treatment_correct=sum(cache[ids[t]]["score"] for t in common),
            delta_pp=100*(wins-losses)/len(common) if common else None,
            identical_predictions=sum(base[t] == ids[t] for t in common), identical_verdict_disagreements=0)
    common_all = sorted(set.intersection(*(set(ids) for ids in groups.values())))
    summary["common_all"] = {"total": len(common_all), "runs": {}}
    for label, ids in groups.items():
        values = [cache[ids[t]]["score"] for t in common_all if ids[t] in cache]
        summary["common_all"]["runs"][label] = dict(judged=len(values), correct=sum(values),
            accuracy=sum(values)/len(common_all) if common_all and len(values) == len(common_all) else None)
    return summary


async def run(args):
    import httpx
    config, template = protocol()
    manifest, groups, unique = inputs(args.manifest)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache.resolve() / PROTOCOL_SHA256
    cache_dir.mkdir(parents=True, exist_ok=True)
    durable_root = getattr(args, "durable_cache", None)
    durable_dir = durable_root.resolve() / PROTOCOL_SHA256 if durable_root is not None else None
    durable_output = getattr(args, "durable_output", None)
    with (cache_dir / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {"protocol_sha256": PROTOCOL_SHA256, "manifest": manifest,
                    "manifest_sha256": digest(args.manifest.read_bytes()),
                    "script_sha256": digest(Path(__file__).read_bytes())}
        frozen = out / "identity.json"
        if frozen.exists() and json.loads(frozen.read_text()) != identity:
            raise ValueError("Output belongs to another input/protocol/script; choose a new directory")
        if not frozen.exists():
            publish(frozen, identity)
            publish(out / "protocol.json", config)
        cache_file = cache_dir / "verdicts.jsonl"
        cache = load_cache(cache_file, config)
        for key, row in durable_verdicts(durable_dir, config).items():
            if key in cache and cache[key] != row:
                raise ValueError("Local and durable verdicts disagree")
            if key not in cache:
                append(cache_file, row)
                cache[key] = row
        if durable_dir is not None:
            for key, row in cache.items():
                persist_json(durable_dir / (key + ".json"), row)
        if args.report_only:
            summary = summarize(groups, cache, manifest["baseline"])
            publish(out / "summary.json", summary)
            persist_report(durable_output, summary)
            return
        if not args.key_file:
            raise ValueError("--key-file is required; no implicit credential fallback")
        key = args.key_file.read_text().strip()
        if not key:
            raise ValueError("Empty key file")
        pending = [k for k in unique if k not in cache]
        limiter = RateLimiter(config["requests_per_minute"])
        publish(out / "progress.json", {"total_run_rows": sum(map(len, groups.values())),
            "unique_inputs": len(unique), "pending_unique": len(pending), "at": utcnow()})
        print(canonical({"event": "prepared", "run_rows": sum(map(len, groups.values())),
                         "unique_inputs": len(unique), "pending_unique": len(pending)}), flush=True)
        if pending:
            if (out / "requests.jsonl").exists() or cache:
                print(canonical({"event": "resume_rate_limit_cooldown", "seconds": 60}), flush=True)
                await asyncio.sleep(60)
            async with httpx.AsyncClient(headers={"Authorization": "Bearer " + key},
                    timeout=httpx.Timeout(config["timeout_seconds"], connect=20),
                    limits=httpx.Limits(max_connections=config["concurrency"],
                                       max_keepalive_connections=config["concurrency"])) as client:
                # One synthetic request gates access before dispatching any benchmark answers.
                smoke = dict(task_id="preflight", question="What is 2 + 2?", ground_truth="4", prediction="4")
                score, body, attempts = await call_judge(client, request_body(smoke, config, template), config,
                    lambda row: append(out / "preflight_attempts.jsonl", row), limiter,
                    lambda row: append(out / "requests.jsonl", {"key": "preflight", **row}))
                if score != 1:
                    raise RuntimeError("Synthetic preflight failed; no benchmark requests dispatched")
                append(out / "preflight.jsonl", {"response": body, "attempts": attempts, "at": utcnow()})
                sem = asyncio.Semaphore(config["concurrency"])
                failures = []

                async def one(k):
                    async with sem:
                        try:
                            score, body, attempt = await call_judge(client,
                                request_body(unique[k], config, template), config,
                                lambda row: append(out / "attempts.jsonl", {"key": k, **row}), limiter,
                                lambda row: append(out / "requests.jsonl", {"key": k, **row}))
                        except (FatalAPIError, ModelMismatch):
                            raise
                        except Exception as exc:
                            failures.append(k)
                            append(out / "failures.jsonl", {"key": k, "error_type": type(exc).__name__, "at": utcnow()})
                            return
                        row = dict(key=k, protocol_sha256=PROTOCOL_SHA256, input=unique[k],
                                   score=score, response=body, attempts_used=attempt, at=utcnow())
                        if durable_dir is not None:
                            persist_json(durable_dir / (k + ".json"), row)
                        append(cache_file, row)
                        cache[k] = row
                        completed = sum(k in cache for k in unique)
                        if completed % 50 == 0 or completed == len(unique):
                            progress = {"unique_inputs": len(unique), "judged_unique": completed,
                                        "failed_unique": len(failures), "at": utcnow()}
                            publish(out / "progress.json", progress)
                            print(canonical(progress), flush=True)

                tasks = [asyncio.create_task(one(k)) for k in pending]
                try:
                    await asyncio.gather(*tasks)
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        summary = summarize(groups, cache, manifest["baseline"])
        publish(out / "summary.json", summary)
        persist_report(durable_output, summary)
        for label, ids in groups.items():
            rows = [dict(**unique[k], judge_score=cache[k]["score"], cache_key=k,
                         protocol_sha256=PROTOCOL_SHA256) for k in ids.values() if k in cache]
            publish(out / (label + ".results.json"), rows)
        if any(not r["complete"] for r in summary["runs"].values()):
            raise RuntimeError("Some judgments are missing; summary has no final accuracy")
        publish(out / "FINISHED.json", {"at": utcnow(), "protocol_sha256": PROTOCOL_SHA256})
        print(canonical(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True, help="Local filesystem, not a live shared SQLite mount")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--durable-cache", type=Path, help="Shared directory for immutable per-verdict recovery records")
    parser.add_argument("--durable-output", type=Path, help="Shared directory for immutable summary snapshots")
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except Exception as exc:
        print(canonical({"status": "blocked_or_failed", "error_type": type(exc).__name__, "message": str(exc)}), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
