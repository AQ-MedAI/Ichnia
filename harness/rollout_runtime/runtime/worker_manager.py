#!/usr/bin/env python3
# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Manage a dynamic set of external claim workers for one task pool.

The task pool is deliberately independent from worker processes.  A manager
starts the initial workers and watches a small JSON control file for a larger
``desired_workers`` value.  New workers can therefore join an already-running
pool without restarting the vLLM servers or recreating the SQLite queue.

The manager is local to one node.  To add another node, start another manager
with that node's model endpoints and the same ``--pool-url``/persistent
results root.  Worker owners are namespaced by ``--owner-prefix`` so two
managers never claim the same identity.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _split_urls(values: Sequence[str]) -> list[str]:
    """Expand repeated or comma-separated URL arguments.

    Repeated endpoints are intentional: they represent independent worker
    slots that should be counted separately when a caller supplies the same
    URL more than once (and preserve round-robin summary endpoint layouts).
    """
    result: list[str] = []
    for value in values:
        for item in str(value).split(","):
            item = item.strip()
            if item:
                result.append(item)
    return result


def desired_workers_from_control(path: Path, fallback: int) -> int:
    """Read the desired worker count, retaining the last value on bad input."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return fallback
    if isinstance(value, int):
        desired = value
    elif isinstance(value, dict):
        desired = value.get("desired_workers", value.get("workers", fallback))
    else:
        desired = fallback
    try:
        return max(0, int(desired))
    except (TypeError, ValueError):
        return fallback


def _endpoint(urls: Sequence[str], index: int, *, label: str) -> str:
    if not urls:
        raise ValueError(f"at least one {label} endpoint is required")
    if len(urls) == 1:
        return urls[0]
    if index >= len(urls):
        raise ValueError(
            f"worker server index {index} has no {label} endpoint; "
            f"provide one endpoint or exactly one per model endpoint"
        )
    return urls[index]


@dataclass
class WorkerHandle:
    index: int
    owner: str
    server_index: int
    slot: int
    process: subprocess.Popen[bytes]
    started_at: float
    restarts: int = 0
    restart_after: float = 0.0


@dataclass
class WorkerManager:
    pool_url: str
    model_id: str
    summary_model_id: str
    harness_root: Path
    output_root: Path
    local_output_root: Path
    python: str
    worker_script: Path
    model_base_urls: list[str]
    summary_base_urls: list[str]
    dedicated_summary_urls: list[str]
    owner_prefix: str
    workers_per_server: int
    desired_workers: int
    worker_index_offset: int = 0
    control_file: Path | None = None
    status_file: Path | None = None
    log_dir: Path | None = None
    poll_seconds: float = 5.0
    workers: dict[int, WorkerHandle] = field(default_factory=dict)
    finished_workers: set[int] = field(default_factory=set)
    stopping: bool = False
    drained: bool = False
    last_control_mtime_ns: int | None = None
    last_error: str | None = None

    def __post_init__(self) -> None:
        if self.workers_per_server < 1:
            raise ValueError("workers_per_server must be positive")
        if self.worker_index_offset < 0:
            raise ValueError("worker_index_offset must be non-negative")
        if not self.model_base_urls:
            raise ValueError("at least one model endpoint is required")
        if self.summary_model_id == "":
            self.summary_model_id = self.model_id
        self.desired_workers = max(0, int(self.desired_workers))
        self.log_dir = self.log_dir or (self.local_output_root.parent / "worker-logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if self.status_file is not None:
            self.status_file.parent.mkdir(parents=True, exist_ok=True)

    @property
    def capacity(self) -> int:
        return len(self.model_base_urls) * self.workers_per_server

    def owner_for(self, index: int) -> tuple[str, int, int]:
        server_index, slot = divmod(index, self.workers_per_server)
        return f"{self.owner_prefix}-s{server_index}-w{slot}", server_index, slot

    def command_for(self, index: int) -> list[str]:
        owner, server_index, _slot = self.owner_for(index)
        model_url = _endpoint(self.model_base_urls, server_index, label="model")
        if self.dedicated_summary_urls:
            summary_url = self.dedicated_summary_urls[
                (index + self.worker_index_offset) % len(self.dedicated_summary_urls)
            ]
        else:
            summary_url = _endpoint(self.summary_base_urls or self.model_base_urls, server_index, label="summary")
        return [
            self.python,
            str(self.worker_script),
            "--pool-url",
            self.pool_url,
            "--owner",
            owner,
            "--model-base-url",
            model_url,
            "--model-id",
            self.model_id,
            "--summary-base-url",
            summary_url,
            "--summary-model-id",
            self.summary_model_id,
            "--harness-root",
            str(self.harness_root),
            "--output-root",
            str(self.output_root),
            "--local-output-root",
            str(self.local_output_root),
            "--python",
            self.python,
        ]

    def _spawn(self, index: int, *, restarts: int = 0) -> WorkerHandle:
        if index >= self.capacity:
            raise ValueError(
                f"requested worker index {index}, but configured endpoint capacity is {self.capacity}; "
                "start another worker manager on an additional node or add endpoints"
            )
        owner, server_index, slot = self.owner_for(index)
        log_path = self.log_dir / f"{owner}.log"
        log = log_path.open("ab")
        try:
            process = subprocess.Popen(
                self.command_for(index),
                cwd=self.harness_root,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            log.close()
            raise
        # The child owns the file descriptor after fork; keeping the parent
        # descriptor open is unnecessary and would delay log rotation.
        log.close()
        handle = WorkerHandle(
            index=index,
            owner=owner,
            server_index=server_index,
            slot=slot,
            process=process,
            started_at=time.time(),
            restarts=restarts,
        )
        self.workers[index] = handle
        return handle

    def _terminate(self, handle: WorkerHandle, *, timeout: float = 15.0) -> None:
        process = handle.process
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    def _read_control(self) -> None:
        if self.control_file is None:
            return
        try:
            stat = self.control_file.stat()
        except OSError:
            return
        if stat.st_mtime_ns == self.last_control_mtime_ns:
            return
        self.last_control_mtime_ns = stat.st_mtime_ns
        new_value = desired_workers_from_control(self.control_file, self.desired_workers)
        if new_value < self.desired_workers:
            # Scale-down would terminate a leased task and make it wait for
            # lease expiry.  Keep this first version add-only and explicit.
            self.last_error = (
                f"ignored scale-down from {self.desired_workers} to {new_value}; "
                "worker manager supports safe scale-up only"
            )
            return
        if new_value > self.desired_workers:
            self.desired_workers = new_value
            self.last_error = None

    def _reap(self) -> None:
        for index, handle in list(self.workers.items()):
            return_code = handle.process.poll()
            if return_code is None:
                continue
            self.workers.pop(index, None)
            if return_code == 0:
                self.finished_workers.add(index)
                self.drained = True
                continue
            # Preserve the logical worker index so a transient crash does not
            # create duplicate owners.  Backoff prevents a broken endpoint
            # from hot-looping while other workers continue making progress.
            handle.restart_after = time.time() + min(60.0, 2.0 ** min(handle.restarts, 5))
            self.workers[index] = handle

    def _restarts(self) -> None:
        now = time.time()
        for index, handle in list(self.workers.items()):
            if handle.process.poll() is not None and handle.process.returncode not in (None, 0):
                if now < handle.restart_after:
                    continue
                self.workers.pop(index, None)
                try:
                    self._spawn(index, restarts=handle.restarts + 1)
                except Exception as exc:  # keep manager alive for diagnostics
                    self.last_error = f"worker {index} restart failed: {exc}"
                    handle.restart_after = now + 30.0
                    self.workers[index] = handle

    def _scale_up(self) -> None:
        active_or_reserved = set(self.workers) | self.finished_workers
        for index in sorted(range(self.desired_workers), key=lambda i: (i % self.workers_per_server, i // self.workers_per_server)):
            if index in active_or_reserved:
                continue
            try:
                self._spawn(index)
            except Exception as exc:
                self.last_error = str(exc)
                break

    def status(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "time": time.time(),
            "owner_prefix": self.owner_prefix,
            "desired_workers": self.desired_workers,
            "capacity": self.capacity,
            "active_workers": sum(handle.process.poll() is None for handle in self.workers.values()),
            "finished_workers": len(self.finished_workers),
            "drained": self.drained,
            "last_error": self.last_error,
            "workers": [
                {
                    "index": handle.index,
                    "owner": handle.owner,
                    "server_index": handle.server_index,
                    "slot": handle.slot,
                    "pid": handle.process.pid,
                    "returncode": handle.process.poll(),
                    "restarts": handle.restarts,
                    "started_at": handle.started_at,
                }
                for handle in sorted(self.workers.values(), key=lambda item: item.index)
            ],
        }

    def write_status(self) -> None:
        if self.status_file is None:
            return
        temporary = self.status_file.parent / f".{self.status_file.name}.{uuid.uuid4().hex}.tmp"
        temporary.write_text(json.dumps(self.status(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, self.status_file)

    def stop(self) -> None:
        self.stopping = True
        for handle in list(self.workers.values()):
            self._terminate(handle)

    def run(self) -> int:
        self._scale_up()
        self.write_status()
        while not self.stopping:
            self._read_control()
            self._reap()
            self._restarts()
            self._scale_up()
            self.write_status()

            # Every worker only exits with code 0 after observing an empty
            # pool.  Once all spawned workers have done that there is nothing
            # left for a later scale-up to process, so terminate cleanly.
            if self.finished_workers and not self.workers:
                return 0
            time.sleep(max(0.2, self.poll_seconds))
        self.write_status()
        return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--summary-model-id", default="")
    parser.add_argument("--harness-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--local-output-root", type=Path, required=True)
    parser.add_argument("--python", default=os.environ.get("PYTHON", "python3"))
    parser.add_argument("--worker-script", type=Path, default=Path(__file__).with_name("claim_worker.py"))
    parser.add_argument("--model-base-url", action="append", required=True)
    parser.add_argument("--summary-base-url", action="append", default=[])
    parser.add_argument("--dedicated-summary-url", action="append", default=[])
    parser.add_argument("--owner-prefix", required=True)
    parser.add_argument("--workers-per-server", type=_positive_int, default=16)
    parser.add_argument("--initial-workers", type=_positive_int, default=0)
    parser.add_argument("--worker-index-offset", type=_positive_int, default=0)
    parser.add_argument("--control-file", type=Path)
    parser.add_argument("--status-file", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_urls = _split_urls(args.model_base_url)
    summary_urls = _split_urls(args.summary_base_url)
    dedicated_urls = _split_urls(args.dedicated_summary_url)
    initial = max(0, args.initial_workers)
    if initial > len(model_urls) * args.workers_per_server:
        raise SystemExit(
            f"initial-workers={initial} exceeds endpoint capacity "
            f"{len(model_urls) * args.workers_per_server}"
        )
    manager = WorkerManager(
        pool_url=args.pool_url,
        model_id=args.model_id,
        summary_model_id=args.summary_model_id,
        harness_root=args.harness_root,
        output_root=args.output_root,
        local_output_root=args.local_output_root,
        python=args.python,
        worker_script=args.worker_script,
        model_base_urls=model_urls,
        summary_base_urls=summary_urls,
        dedicated_summary_urls=dedicated_urls,
        owner_prefix=args.owner_prefix,
        workers_per_server=args.workers_per_server,
        desired_workers=initial,
        worker_index_offset=args.worker_index_offset,
        control_file=args.control_file,
        status_file=args.status_file,
        log_dir=args.log_dir,
        poll_seconds=args.poll_seconds,
    )

    def request_stop(_signum: int, _frame: object) -> None:
        manager.stop()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        return manager.run()
    finally:
        # Also reap children when status/control I/O raises unexpectedly; the
        # parent shell should never leave claim workers behind as orphans.
        manager.stop()


if __name__ == "__main__":
    raise SystemExit(main())
