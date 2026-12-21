# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Low-overhead, node-local provider request event recorder."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import time
from pathlib import Path


def _limiter_enabled() -> bool:
    return os.environ.get("JINA_TENANT_LIMITER_ENABLED", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }


def _provider_limiter_settings(provider: str) -> tuple[float, Path]:
    if provider not in {"search", "read"}:
        raise ValueError(f"unsupported Jina provider: {provider}")
    prefix = f"JINA_{provider.upper()}_TENANT"
    rpm = float(os.environ.get(f"{prefix}_RPM", os.environ.get("JINA_TENANT_RPM", "950")))
    if rpm <= 0:
        raise ValueError(f"{prefix}_RPM must be positive")
    legacy_root = os.environ.get("JINA_TENANT_LIMITER_DIR", "/tmp/jina-tenant-limiter")
    default_root = f"{legacy_root}-{provider}"
    return rpm, Path(os.environ.get(f"{prefix}_LIMITER_DIR", default_root))


def _reserve_tenant_slot(provider: str) -> float:
    """Reserve one request in the provider-specific process-shared queue."""
    if not _limiter_enabled():
        return 0.0
    rpm, root = _provider_limiter_settings(provider)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "queue.lock"
    state_path = root / "next-slot-monotonic"
    interval = 60.0 / rpm
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = time.monotonic()
        try:
            next_slot = float(state_path.read_text(encoding="utf-8").strip())
        except (FileNotFoundError, OSError, ValueError):
            next_slot = now
        # A stale /tmp state after an unusual clock reset must not create an
        # unbounded wait. Normal queued reservations are intentionally kept.
        if next_slot < now - 60.0:
            next_slot = now
        reserved = max(now, next_slot)
        state_path.write_text(f"{reserved + interval:.9f}\n", encoding="utf-8")
        fcntl.flock(lock, fcntl.LOCK_UN)
    return max(0.0, reserved - time.monotonic())


async def acquire_jina_tenant_slot(provider: str) -> float:
    """Queue until a slot is available under Search or Read's independent cap."""
    wait_seconds = await asyncio.to_thread(_reserve_tenant_slot, provider)
    if wait_seconds > 0:
        await asyncio.sleep(wait_seconds)
    return wait_seconds


def record_provider_request(
    provider: str,
    *,
    success: bool,
    status_code: int | None,
    elapsed_seconds: float,
) -> None:
    """Append one bounded event without recording query, URL, content, or keys."""
    root_value = os.environ.get("JINA_PROVIDER_METRICS_DIR", "").strip()
    if not root_value or provider not in {"search", "read"}:
        return
    try:
        root = Path(root_value)
        root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "time": time.time(),
                "provider": provider,
                "success": bool(success),
                "status_code": status_code,
                "elapsed_seconds": round(max(0.0, elapsed_seconds), 6),
            },
            separators=(",", ":"),
        ).encode() + b"\n"
        descriptor = os.open(
            root / f"{provider}-{os.getpid()}.jsonl",
            os.O_APPEND | os.O_CREAT | os.O_WRONLY,
            0o600,
        )
        try:
            os.write(descriptor, payload)
        finally:
            os.close(descriptor)
    except OSError:
        # Metrics are best-effort and must never break a benchmark request.
        return
