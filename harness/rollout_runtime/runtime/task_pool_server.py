#!/usr/bin/env python3
# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Lease-based HTTP task pool used by all rollout workers in one AIS job."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


def is_provider_rejection(error: str | None) -> bool:
    """Inspect the reported exception, not quoted content in worker log tails."""
    detail = error or ""
    try:
        parsed = json.loads(detail)
    except (ValueError, TypeError):
        parsed = None
    if isinstance(parsed, dict):
        detail = str(parsed.get("exception", ""))
    # Exception-only HTTP rejection survives intermediate RuntimeError wrapping.
    statuses = re.findall(r"(?:HTTP\s+|client error\s+['\"]?)(4\d\d)\b", detail, flags=re.I)
    statuses += re.findall(r"\b(4\d\d)\s+(?:Bad Request|Forbidden|Unauthorized|Unprocessable)", detail, flags=re.I)
    return any(int(status) not in (408, 429) for status in statuses) or any(marker in detail.lower() for marker in (
        "data_inspection_failed", "dataleakprotection",
    ))


class TaskStore:
    def __init__(
        self,
        db_path: Path,
        manifest_path: Path,
        *,
        lease_seconds: int,
        max_attempts: int,
        max_terminal_failures: int = 100,
        failure_ledger: Path | None = None,
        results_root: Path | None = None,
        preserve_leases: bool = False,
    ) -> None:
        self.db_path = db_path
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.max_terminal_failures = max_terminal_failures
        self.failure_ledger = failure_ledger
        self.results_root = results_root
        self.results_cache_time = 0.0
        self.results_cache: dict[str, Any] | None = None
        self.lock = threading.Lock()
        self.connection = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY,
                payload TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending',
                owner TEXT,
                lease_until REAL,
                attempts INTEGER NOT NULL DEFAULT 0,
                result_path TEXT,
                error TEXT,
                updated_at REAL NOT NULL
            )"""
        )
        # Claims include administrative checkpoint resumes; only confirmed
        # failed finishes consume the failure budget. Migrate once, atomically.
        if 'failure_count' not in {r[1] for r in self.connection.execute('PRAGMA table_info(tasks)')}:
            existing = self.connection.execute('SELECT COUNT(*) FROM tasks').fetchone()[0]
            counts: dict[int, set[str]] = {}
            if existing:
                if self.failure_ledger is None or not self.failure_ledger.exists():
                    raise RuntimeError('Existing pool requires failure ledger for audited migration')
                for line in self.failure_ledger.read_text().splitlines():
                    if line.strip():
                        e = json.loads(line)
                        counts.setdefault(int(e['unit_id']), set()).add(str(e['owner']))
            self.connection.execute('BEGIN IMMEDIATE')
            try:
                self.connection.execute('ALTER TABLE tasks ADD COLUMN failure_count INTEGER NOT NULL DEFAULT 0')
                self.connection.executemany('UPDATE tasks SET failure_count=? WHERE id=?',
                                           [(len(owners), unit) for unit, owners in counts.items()])
                self.connection.execute('COMMIT')
            except BaseException:
                self.connection.execute('ROLLBACK')
                raise
        if self.connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0:
            now = time.time()
            records = []
            with manifest_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        payload = json.loads(line)
                        records.append((int(payload["unit_id"]), json.dumps(payload), now))
            self.connection.executemany("INSERT INTO tasks(id, payload, updated_at) VALUES (?, ?, ?)", records)
        elif not preserve_leases:
            self._recover_interrupted_run()

    def _recover_interrupted_run(self) -> None:
        """Recover work whose owners died with the previous pool process.

        run_job_once terminates all claim workers before starting a new pool,
        so any lease persisted in this SQLite database is stale by definition.
        Compatibility failures are retried only when they match the dependency
        issue fixed by the current release; unrelated terminal sample failures
        remain terminal and cannot enter an infinite retry loop.
        """
        now = time.time()
        with self.lock:
            self.connection.execute(
                """UPDATE tasks SET state='pending', owner=NULL, lease_until=NULL, updated_at=?
                   WHERE state='leased'""",
                (now,),
            )
            self.connection.execute(
                """UPDATE tasks SET state='pending', owner=NULL, lease_until=NULL,
                          attempts=0, error=NULL, updated_at=?
                   WHERE state='failed'
                     AND (error LIKE '%ModuleNotFoundError%'
                          OR error LIKE '%No module named ''dateparser''%'
                          OR (error LIKE '%WideSearchEvalConfig%'
                              AND error LIKE '%eval.online%'))""",
                (now,),
            )

    def claim(self, owner: str) -> dict[str, Any] | None:
        now = time.time()
        with self.lock:
            failed, completed = self.connection.execute(
                "SELECT SUM(state='failed'), SUM(state='completed') FROM tasks"
            ).fetchone()
            # Stop distributing new work when a fresh run is clearly failing
            # before producing any valid unit.  Existing leases may finish,
            # while /stats exposes bounded examples for remote diagnosis.
            if int(failed or 0) >= self.max_terminal_failures and int(completed or 0) == 0:
                return None
            self.connection.execute("BEGIN IMMEDIATE")
            row = self.connection.execute(
                """SELECT id, payload FROM tasks
                   WHERE state = 'pending'
                      OR (state = 'leased' AND lease_until < ? AND failure_count < ?)
                   ORDER BY id LIMIT 1""",
                (now, self.max_attempts),
            ).fetchone()
            if row is None:
                self.connection.execute("COMMIT")
                return None
            self.connection.execute(
                """UPDATE tasks SET state='leased', owner=?, lease_until=?, attempts=attempts+1,
                   updated_at=? WHERE id=?""",
                (owner, now + self.lease_seconds, now, row["id"]),
            )
            self.connection.execute("COMMIT")
            return json.loads(row["payload"])

    def heartbeat(self, unit_id: int, owner: str) -> bool:
        now = time.time()
        with self.lock:
            cursor = self.connection.execute(
                """UPDATE tasks SET lease_until=?, updated_at=?
                   WHERE id=? AND state='leased' AND owner=?""",
                (now + self.lease_seconds, now, unit_id, owner),
            )
        return cursor.rowcount == 1

    def finish(self, unit_id: int, owner: str, *, ok: bool, result_path: str | None, error: str | None) -> bool:
        now = time.time()
        with self.lock:
            row = self.connection.execute("SELECT attempts, failure_count FROM tasks WHERE id=? AND owner=? AND state='leased'", (unit_id, owner)).fetchone()
            if row is None:
                return False
            # A provider refusal must not be retried by an outer scheduler.
            # Preserve checkpoint-based recovery for other existing failures.
            failure_count = row['failure_count'] + int(not ok)
            terminal = is_provider_rejection(error) or failure_count >= self.max_attempts
            state = "completed" if ok else ("failed" if terminal else "pending")
            cursor = self.connection.execute(
                """UPDATE tasks SET state=?, owner=NULL, lease_until=NULL, result_path=?, error=?, updated_at=?, failure_count=?
                   WHERE id=? AND owner=?""",
                (state, result_path, error, now, failure_count, unit_id, owner),
            )
            if cursor.rowcount == 1 and not ok and self.failure_ledger is not None:
                self.failure_ledger.parent.mkdir(parents=True, exist_ok=True)
                event = {
                    "unit_id": unit_id,
                    "owner": owner,
                    "attempt": int(row["attempts"]),
                    "failure_count": failure_count,
                    "state": state,
                    "error": error,
                    "updated_at": now,
                }
                with self.failure_ledger.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                    handle.flush()
        return cursor.rowcount == 1

    def failures(self, *, limit: int = 100, offset: int = 0, terminal_only: bool = True) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 1000))
        offset = max(0, offset)
        where = "WHERE state='failed'" if terminal_only else "WHERE error IS NOT NULL"
        rows = self.connection.execute(
            f"""SELECT id, payload, state, attempts, result_path, error, updated_at
                FROM tasks {where} ORDER BY updated_at DESC LIMIT ? OFFSET ?""",  # noqa: S608
            (limit, offset),
        ).fetchall()
        return [
            {
                "unit_id": row["id"],
                "task": json.loads(row["payload"]),
                "state": row["state"],
                "attempts": row["attempts"],
                "result_path": row["result_path"],
                "error": row["error"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def stats(self, *, include_results: bool = True) -> dict[str, Any]:
        rows = self.connection.execute("SELECT state, COUNT(*) AS count FROM tasks GROUP BY state").fetchall()
        stats: dict[str, Any] = {"pending": 0, "leased": 0, "completed": 0, "failed": 0}
        stats.update({row["state"]: row["count"] for row in rows})
        stats["total"] = sum(int(stats[name]) for name in ("pending", "leased", "completed", "failed"))
        samples = self.connection.execute(
            "SELECT id, attempts, error FROM tasks WHERE error IS NOT NULL ORDER BY updated_at DESC LIMIT 3"
        ).fetchall()
        stats["failure_samples"] = [
            {"unit_id": row["id"], "attempts": row["attempts"], "error": str(row["error"] or "")[-4000:]}
            for row in samples
        ]
        stats["circuit_open"] = int(stats["failed"]) >= self.max_terminal_failures and int(stats["completed"]) == 0
        if include_results:
            results = self.result_summary()
            if results is not None:
                stats["results"] = results
        return stats

    def result_summary(self) -> dict[str, Any] | None:
        now = time.time()
        if self.results_cache is not None and now - self.results_cache_time < 60:
            return self.results_cache
        if self.results_root is None or not self.results_root.is_dir():
            return None
        benchmarks: dict[str, dict[str, Any]] = {}
        error_counts: dict[str, int] = {}
        summarized_units = 0
        for path in self.results_root.glob("*/*/unit-*/UNIT_SUMMARY.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                relative = path.relative_to(self.results_root)
                key = f"{relative.parts[0]}/{relative.parts[1]}"
                row = benchmarks.setdefault(
                    key,
                    {
                        "completed_units": 0,
                        "evaluated": 0,
                        "correct": 0,
                        "raw_evaluated": 0,
                        "raw_correct": 0,
                        "self_judged_items": 0,
                        "judge_models": set(),
                    },
                )
                row["completed_units"] += 1
                if int(value.get("schema_version", 1)) >= 2:
                    row["evaluated"] += int(value.get("independent_evaluated", 0))
                    row["correct"] += int(value.get("independent_correct", 0))
                    row["raw_evaluated"] += int(value.get("raw_evaluated", 0))
                    row["raw_correct"] += int(value.get("raw_correct", 0))
                    row["self_judged_items"] += int(value.get("self_judged_items", 0))
                    row["judge_models"].update(str(name) for name in value.get("judge_models", []))
                else:
                    # Legacy summaries did not preserve judge provenance.
                    # Keep them as raw diagnostics instead of treating them as
                    # independent/official scores.
                    row["raw_evaluated"] += int(value.get("evaluated", 0))
                    row["raw_correct"] += int(value.get("correct", 0))
                for name, count in (value.get("error_counts") or {}).items():
                    error_counts[str(name)] = error_counts.get(str(name), 0) + int(count)
                summarized_units += 1
            except (OSError, ValueError, TypeError):
                continue
        for row in benchmarks.values():
            evaluated = int(row["evaluated"])
            row["accuracy"] = round(int(row["correct"]) / evaluated, 4) if evaluated else None
            raw_evaluated = int(row["raw_evaluated"])
            row["raw_accuracy"] = (
                round(int(row["raw_correct"]) / raw_evaluated, 4) if raw_evaluated else None
            )
            row["judge_models"] = sorted(row["judge_models"])
            row["official_comparable"] = bool(evaluated)
        self.results_cache = {
            "summarized_units": summarized_units,
            "benchmarks": benchmarks,
            "error_counts": error_counts,
        }
        self.results_cache_time = now
        return self.results_cache


def make_handler(store: TaskStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _json_body(self) -> dict[str, Any]:
            size = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(size) or b"{}")

        def _reply(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._reply(200, {"ok": True})
            elif parsed.path == "/stats":
                query = parse_qs(parsed.query)
                include_results = query.get("include_results", ["1"])[0].lower() not in {"0", "false", "no"}
                self._reply(200, store.stats(include_results=include_results))
            elif parsed.path == "/failures":
                query = parse_qs(parsed.query)
                try:
                    limit = int(query.get("limit", ["100"])[0])
                    offset = int(query.get("offset", ["0"])[0])
                except ValueError:
                    self._reply(400, {"error": "limit and offset must be integers"})
                    return
                terminal_only = query.get("terminal_only", ["true"])[0].lower() not in {"0", "false", "no"}
                failures = store.failures(limit=limit, offset=offset, terminal_only=terminal_only)
                self._reply(
                    200,
                    {
                        "failures": failures,
                        "count": len(failures),
                        "stats": store.stats(include_results=False),
                    },
                )
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            body = self._json_body()
            if self.path == "/claim":
                task = store.claim(str(body["owner"]))
                # Claim traffic is proportional to worker count. Never make
                # this hot path scan the shared result tree.
                self._reply(200, {"task": task, "stats": store.stats(include_results=False)})
                return
            if self.path == "/heartbeat":
                ok = store.heartbeat(int(body["unit_id"]), str(body["owner"]))
                self._reply(200 if ok else 409, {"ok": ok})
                return
            if self.path == "/finish":
                ok = store.finish(
                    int(body["unit_id"]),
                    str(body["owner"]),
                    ok=bool(body["ok"]),
                    result_path=body.get("result_path"),
                    error=body.get("error"),
                )
                # Finish can arrive concurrently from hundreds of workers.
                # Keep result aggregation on the explicit GET /stats path.
                self._reply(
                    200 if ok else 409,
                    {"ok": ok, "stats": store.stats(include_results=False)},
                )
                return
            self._reply(404, {"error": "not found"})

        def log_message(self, fmt: str, *args: object) -> None:
            print(f"task-pool {self.address_string()} {fmt % args}", flush=True)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7800)
    parser.add_argument("--lease-seconds", type=int, default=3600)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-terminal-failures", type=int, default=100)
    parser.add_argument("--failure-ledger", type=Path)
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--preserve-leases", action="store_true",
                        help="Restart only the pool while existing workers remain alive; retain owners and failures.")
    args = parser.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    store = TaskStore(
        args.db,
        args.manifest,
        lease_seconds=args.lease_seconds,
        max_attempts=args.max_attempts,
        max_terminal_failures=args.max_terminal_failures,
        failure_ledger=args.failure_ledger,
        results_root=args.results_root,
        preserve_leases=args.preserve_leases,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(
        f"task pool listening on {args.host}:{args.port}: "
        f"{store.stats(include_results=False)}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
