# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0

"""Web search tool powered by the Serper Google Search API.

Provides a general-purpose ``web_search`` tool for agentic pipelines.
The tool queries the Serper API and returns structured JSON with organic results.

Key capabilities beyond a naive wrapper:

* Automatic retry with exponential back-off on transient HTTP errors.
* Quote-retry logic: when the initial query yields no organic results and contains double-quotes, a second attempt strips the quotes automatically.
* Filtering of banned URLs (e.g. HuggingFace dataset/spaces pages that leak benchmark answers).
* Safe URL-decoding that preserves RFC 3986 reserved characters.
* Rich metadata (per-attempt timing, request count, decode latency).
"""

from __future__ import annotations

import asyncio
import copy
import fcntl
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx

from agentic.contracts.messages import ToolResultStatus
from agentic.tools.base import CallableTool, ToolResult
from agentic.tools.web_search._retry import (
    RetryConfig,
    TimeoutConfig,
    coerce_timeout,
    compute_backoff,
    default_search_retry,
    default_search_timeout,
    parse_retry_after,
    should_retry_transport_error,
)
from agentic.tools.web_search._provider_metrics import (
    acquire_jina_tenant_slot,
    record_provider_request,
)
from agentic.tools.web_search._utils import DEFAULT_HTTP_LIMITS, create_async_client, is_banned_url

logger = logging.getLogger(__name__)

_DEFAULT_SERPER_BASE_URL = "https://google.serper.dev"
_DEFAULT_JINA_SEARCH_BASE_URL = "http://127.0.0.1:8165/genericCall"


class _JinaSearchProviderError(RuntimeError):
    """A bounded provider error, including errors inside HTTP-200 envelopes."""

    def __init__(self, message: str, code: str = "unknown", *, transient: bool = False):
        self.code = code
        self.status_code = int(code) if code.isdigit() else None
        self.transient = transient
        super().__init__(f"Jina Search provider error code={code}: {str(message)[:500]}")


class _JinaSearchRateLimitError(_JinaSearchProviderError):
    """The search provider reports throttling inside an HTTP-200 JSON envelope."""

    def __init__(self, message: str):
        super().__init__(message, "429", transient=True)


# ---------------------------------------------------------------------------
# URL decode helpers
# ---------------------------------------------------------------------------

_RESERVED_PERCENT_ENCODINGS = frozenset(
    {
        "%2f",
        "%2F",  # /
        "%3f",
        "%3F",  # ?
        "%23",  # #
        "%26",  # &
        "%3d",
        "%3D",  # =
        "%40",  # @
        "%3a",
        "%3A",  # :
        "%5b",
        "%5B",  # [
        "%5d",
        "%5D",  # ]
        "%21",  # !
        "%24",  # $
        "%27",  # '
        "%28",  # (
        "%29",  # )
        "%2a",
        "%2A",  # *
        "%2b",
        "%2B",  # +
        "%2c",
        "%2C",  # ,
        "%3b",
        "%3B",  # ;
        "%25",  # %
        "%20",  # space
    }
)


def _safe_unquote(url: str) -> str:
    """Decode percent-encoded characters that don't alter URL semantics."""
    if not url:
        return url

    result: list[str] = []
    i = 0
    n = len(url)

    while i < n:
        if url[i] == "%" and i + 2 < n:
            hex_chars = url[i + 1 : i + 3]
            if all(c in "0123456789ABCDEFabcdef" for c in hex_chars):
                percent_encoded = url[i : i + 3]
                if percent_encoded in _RESERVED_PERCENT_ENCODINGS:
                    result.append(percent_encoded)
                    i += 3
                    continue

                encoded_sequence = percent_encoded
                j = i + 3
                while j + 2 < n and url[j] == "%":
                    next_hex = url[j + 1 : j + 3]
                    if all(c in "0123456789ABCDEFabcdef" for c in next_hex):
                        next_encoded = url[j : j + 3]
                        if next_encoded in _RESERVED_PERCENT_ENCODINGS:
                            break
                        encoded_sequence += next_encoded
                        j += 3
                    else:
                        break

                try:
                    decoded = unquote(encoded_sequence)
                    result.append(decoded)
                    i = j
                    continue
                except Exception:
                    result.append(percent_encoded)
                    i += 3
                    continue

        result.append(url[i])
        i += 1

    return "".join(result)


def _decode_urls_in_data(data: Any) -> Any:
    """Recursively decode percent-encoded HTTP URLs in nested structures."""
    if isinstance(data, str):
        if "%" in data and "http" in data:
            return _safe_unquote(data)
        return data
    if isinstance(data, list):
        return [_decode_urls_in_data(item) for item in data]
    if isinstance(data, dict):
        return {key: _decode_urls_in_data(value) for key, value in data.items()}
    return data


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_payload(
    query: str,
    *,
    num: int,
    gl: str,
    hl: str,
    location: str | None,
    time_range: str | None,
    page: int | None,
    autocorrect: bool | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "q": query.strip(),
        "gl": gl,
        "hl": hl,
        "num": num,
    }
    if location is not None:
        payload["location"] = location
    if time_range is not None:
        payload["tbs"] = time_range
    if page is not None:
        payload["page"] = page
    if autocorrect is not None:
        payload["autocorrect"] = autocorrect
    return payload


def _filter_organic(data: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    organic: list[dict[str, Any]] = []
    filtered = 0
    for item in data.get("organic", []):
        if is_banned_url(item.get("link", "")):
            filtered += 1
            continue
        organic.append(item)
    return organic, filtered


def _format_results_text(data: dict[str, Any]) -> str:
    """Format search results into a concise readable text block."""
    parts: list[str] = []

    kg = data.get("knowledgeGraph")
    if isinstance(kg, dict):
        title = kg.get("title", "")
        desc = kg.get("description", "")
        if title:
            parts.append(f"Knowledge Graph: {title}")
        if desc:
            parts.append(f"  {desc}")

    organic = data.get("organic", [])
    if organic:
        parts.append("Organic Results:")
        for idx, item in enumerate(organic, start=1):
            title = item.get("title", "")
            link = item.get("link", "")
            snippet = item.get("snippet", "")
            parts.append(f"  [{idx}] {title}")
            if link:
                parts.append(f"      URL: {link}")
            if snippet:
                parts.append(f"      {snippet}")

    paa = data.get("peopleAlsoAsk", [])
    if paa:
        parts.append("People Also Ask:")
        for item in paa:
            q = item.get("question", "")
            s = item.get("snippet", "")
            if q:
                parts.append(f"  Q: {q}")
            if s:
                parts.append(f"  A: {s}")

    if not parts:
        return json.dumps(data, ensure_ascii=False, indent=2)
    return "\n".join(parts)


_JINA_RESULT_RE = re.compile(
    r"^\[(?P<index>\d+)\] Title:\s*(?P<title>.*?)\n"
    r"\[(?P=index)\] URL Source:\s*(?P<link>.*?)\n"
    r"\[(?P=index)\] Description:\s*(?P<snippet>.*?)(?=\n\n\[\d+\] Title:|\Z)",
    re.MULTILINE | re.DOTALL,
)


def _parse_jina_search_response(text: str) -> list[dict[str, Any]]:
    """Normalize the ``jina-search`` provider text into Serper-compatible organic rows."""
    organic: list[dict[str, Any]] = []
    for match in _JINA_RESULT_RE.finditer(text.strip()):
        link = _safe_unquote(match.group("link").strip())
        if not link or is_banned_url(link):
            continue
        organic.append(
            {
                "title": match.group("title").strip(),
                "link": _safe_unquote(link),
                "snippet": " ".join(match.group("snippet").split()),
                "position": int(match.group("index")),
            }
        )
    return organic


def _unwrap_jina_search_response(text: str) -> str:
    """Return the provider text and surface errors hidden in a 200 response."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text
    if not isinstance(payload, dict):
        return text
    code = str(payload.get("code", "")).strip()
    if code == "429" or str(payload.get("type", "")).lower() == "rate_limit":
        raise _JinaSearchRateLimitError(payload.get("message") or "Jina Search rate limit exceeded")
    if code and code not in {"0", "200"}:
        raise _JinaSearchProviderError(
            payload.get("message", ""), code,
            transient=str(payload.get("type", "")).lower() == "upstream_error",
        )
    if str(payload.get("type", "")).lower() in {"error", "upstream_error"}:
        raise _JinaSearchProviderError(
            payload.get("message", ""), code or "unknown",
            transient=str(payload.get("type", "")).lower() == "upstream_error",
        )
    for key in ("data", "result", "output", "content", "text"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            for nested_key in ("content", "text", "output"):
                nested = value.get(nested_key)
                if isinstance(nested, str):
                    return nested
    return text


def _jina_search_query_candidates(query: str) -> list[str]:
    """Only relax phrase quotes; never silently remove site/Boolean constraints."""
    original = " ".join(query.split())
    candidates = [original]

    # Jina Search is substantially stricter than Google/Serper for quoted
    # phrases.  Preserve all terms while first relaxing exact-phrase matching.
    dequoted = re.sub(r'["\u201c\u201d]', "", original)
    dequoted = " ".join(dequoted.split())
    if dequoted and dequoted not in candidates:
        candidates.append(dequoted)

    return candidates[:2]


def _is_jina_zero_result_error(exc: Exception) -> bool:
    if isinstance(exc, _JinaSearchProviderError) and exc.status_code != 422:
        return False
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code != 422:
        return False
    message = str(exc).lower()
    if isinstance(exc, httpx.HTTPStatusError):
        message += " " + exc.response.text.lower()
    return "no search results available" in message or "no results found" in message


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_DEFAULT_WEB_SEARCH_DESCRIPTION: str = (
    "Search the web using Google and return relevant results. "
    "Use this tool to find up-to-date information, verify facts, or discover URLs for further investigation.\n"
    "\n"
    "Returns structured search results including organic results, knowledge graph, and related questions."
)

DEFAULT_WEB_SEARCH_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "The search query string.",
        },
        "num": {
            "type": "integer",
            "description": "Number of results to return (default: 10, max: 100).",
            "default": 10,
        },
        "gl": {
            "type": "string",
            "description": "Country code for localised results, e.g., 'us', 'gb', (ISO 3166-1 alpha-2, default: 'us').",
            "default": "us",
        },
        "hl": {
            "type": "string",
            "description": "Language code for results, e.g., 'en', 'zh', (ISO 639-1, default: 'en').",
            "default": "en",
        },
        "location": {
            "type": "string",
            "description": "Freeform location string, e.g. 'New York, United States'.",
        },
        "time_range": {
            "type": "string",
            "description": "Recency filter: 'qdr:h' (hour), 'qdr:d' (day), 'qdr:w' (week), 'qdr:m' (month), 'qdr:y' (year).",
        },
        "page": {
            "type": "integer",
            "description": "Page number for pagination (default: 1).",
        },
        "autocorrect": {
            "type": "boolean",
            "description": "Whether the search provider may autocorrect the query spelling.",
        },
    },
    "required": ["query"],
}

SIMPLE_WEB_SEARCH_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "The search query string.",
        },
        "num": {
            "type": "integer",
            "description": "Number of results to return (default: 10, max: 100).",
            "default": 10,
        },
        "gl": {
            "type": "string",
            "description": "Country code for localised results, e.g., 'us', 'gb', (ISO 3166-1 alpha-2, default: 'us').",
            "default": "us",
        },
        "hl": {
            "type": "string",
            "description": "Language code for results, e.g., 'en', 'zh', (ISO 639-1, default: 'en').",
            "default": "en",
        },
    },
    "required": ["query"],
}

SEARCH_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "The web search query.",
        },
        "num": {
            "type": "integer",
            "description": "Number of results to return (default: 10, max: 100).",
            "default": 10,
        },
        "gl": {
            "type": "string",
            "description": "Country code for localized results, e.g. 'us' or 'gb'.",
            "default": "us",
        },
        "hl": {
            "type": "string",
            "description": "Language code for results, e.g. 'en' or 'zh'.",
            "default": "en",
        },
        "location": {
            "type": "string",
            "description": "Optional free-form location, e.g. 'London, United Kingdom'.",
        },
        "time_range": {
            "type": "string",
            "description": "Recency filter: qdr:h, qdr:d, qdr:w, qdr:m, or qdr:y.",
        },
        "page": {
            "type": "integer",
            "description": "Search result page number (default: 1).",
        },
        "autocorrect": {
            "type": "boolean",
            "description": "Whether the search provider may autocorrect the query spelling.",
        },
    },
    "required": ["query"],
}


def create_web_search_tool(
    *,
    name: str = "web_search",
    description: str = _DEFAULT_WEB_SEARCH_DESCRIPTION,
    parameters: dict[str, Any] = DEFAULT_WEB_SEARCH_PARAMETERS,
    server_name: str | None = None,
    serper_api_key: str | None = None,
    serper_base_url: str | None = None,
    max_calls_per_task: int | None = None,
    max_consecutive_calls_with_same_args: int | None = 2,
    timeout: float | TimeoutConfig | None = None,
    retry: RetryConfig | None = None,
    output_format: str = "json",
    include_search_parameters_in_content: bool = False,
    quote_retry_enabled: bool = True,
) -> CallableTool:
    """Create a web search tool backed by the Serper Google Search API.

    Args:
        name: Tool name exposed to the model.
        description: Tool description exposed to the model.
        parameters: Tool parameters schema.
        server_name: Optional MCP server name for grouping.
        serper_api_key: Serper API key. Falls back to ``SERPER_API_KEY`` env.
        serper_base_url: Serper base URL. Falls back to ``SERPER_BASE_URL`` env.
        max_calls_per_task: Per-task call budget for this tool.
        max_consecutive_calls_with_same_args: Block repeated identical queries.
        timeout: Per-request timeout budget. Accepts a ``TimeoutConfig``, a bare
            number of seconds (legacy), or ``None`` (reproduces the prior 30s default).
        retry: Transient-error retry policy. None reproduces the prior behavior
            (3 attempts, exponential backoff) but only retries connection errors,
            timeouts, and the configured retryable status codes (no longer every 4xx).
        output_format: ``"json"`` returns structured JSON, ``"text"`` returns human-readable text.
        include_search_parameters_in_content: Include Serper's ``searchParameters`` in JSON output.
    """
    api_key = serper_api_key or os.environ.get("SERPER_API_KEY", "")
    base_url = serper_base_url or os.environ.get("SERPER_BASE_URL", _DEFAULT_SERPER_BASE_URL)
    resolved_timeout = coerce_timeout(timeout) or default_search_timeout()
    resolved_retry = retry or default_search_retry()
    shared_client = create_async_client(timeout=resolved_timeout.to_httpx(), limits=DEFAULT_HTTP_LIMITS)

    async def _serper_request(payload: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        for attempt in range(1, resolved_retry.max_attempts + 1):
            try:
                response = await shared_client.post(f"{base_url}/search", json=payload, headers=headers)
                response.raise_for_status()
                return response
            except httpx.RequestError as exc:
                if should_retry_transport_error(exc, resolved_retry) and attempt < resolved_retry.max_attempts:
                    delay = compute_backoff(attempt, resolved_retry)
                    logger.info("web_search: %s, retry in %.1fs (attempt %d)", type(exc).__name__, delay, attempt + 1)
                    await asyncio.sleep(delay)
                    continue
                raise
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if resolved_retry.is_retryable_status(status) and attempt < resolved_retry.max_attempts:
                    delay = compute_backoff(attempt, resolved_retry, retry_after=parse_retry_after(e.response.headers))
                    logger.info("web_search: HTTP %d, retry in %.1fs", status, delay)
                    await asyncio.sleep(delay)
                    continue
                raise
        msg = "web_search: all retries exhausted"
        raise RuntimeError(msg)

    async def _do_search(
        query: str,
        *,
        num: int,
        gl: str,
        hl: str,
        location: str | None,
        time_range: str | None,
        page: int | None,
        autocorrect: bool | None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        payload = _build_payload(
            query,
            num=num,
            gl=gl,
            hl=hl,
            location=location,
            time_range=time_range,
            page=page,
            autocorrect=autocorrect,
        )
        headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}

        t0 = time.perf_counter()
        response = await _serper_request(payload, headers)
        request_ms = (time.perf_counter() - t0) * 1000.0

        data = response.json()
        if not isinstance(data, dict) or 'error' in data or 'message' in data and 'organic' not in data:
            raise ValueError('Invalid Serper search response (not treated as empty results)')
        if ('organic' in data and not isinstance(data['organic'], list)) or ('organic' not in data and not isinstance(data.get('searchParameters'), dict)):
            raise ValueError('Missing or invalid Serper organic results')
        organic, filtered = _filter_organic(data)

        return (
            organic,
            data.get("searchParameters", {}),
            {
                "query": query,
                "request_ms": round(request_ms, 1),
                "raw_organic_count": len(data.get("organic", [])),
                "organic_count": len(organic),
                "filtered_count": filtered,
            },
        )

    async def _search(
        query: str = "",
        q: str | None = None,
        num: int = 10,
        gl: str = "us",
        hl: str = "en",
        location: str | None = None,
        time_range: str | None = None,
        page: int | None = None,
        autocorrect: bool | None = None,  # noqa: FBT001
    ) -> ToolResult:
        search_started = time.perf_counter()
        if not query and q:
            query = q

        if not api_key:
            return ToolResult(
                content="SERPER_API_KEY not set",
                status=ToolResultStatus.FAILED,
                metadata={"success": False, "error": "SERPER_API_KEY not set"},
            )

        if not query or not query.strip():
            return ToolResult(
                content="Search query cannot be empty",
                status=ToolResultStatus.FAILED,
                metadata={"success": False, "error": "Search query cannot be empty"},
            )

        try:
            kwargs = dict(
                num=num,
                gl=gl,
                hl=hl,
                location=location,
                time_range=time_range,
                page=page,
                autocorrect=autocorrect,
            )
            attempts: list[dict[str, Any]] = []
            quote_retry = False

            organic, search_params, attempt_meta = await _do_search(query.strip(), **kwargs)
            attempts.append(attempt_meta)

            # Quote-retry: strip double-quotes and retry when no results
            if quote_retry_enabled and not organic and '"' in query:
                stripped = query.replace('"', "").strip()
                if stripped:
                    quote_retry = True
                    organic, search_params, retry_meta = await _do_search(stripped, **kwargs)
                    attempts.append(retry_meta)

            response_data: dict[str, Any] = {
                "organic": organic,
            }
            if include_search_parameters_in_content:
                response_data["searchParameters"] = search_params
            response_data = _decode_urls_in_data(response_data)
            search_params = _decode_urls_in_data(search_params)

            if output_format == "text":
                content = _format_results_text(response_data)
            else:
                content = json.dumps(response_data, ensure_ascii=False)

            total_ms = round((time.perf_counter() - search_started) * 1000.0, 1)
            return ToolResult(
                content=content,
                metadata={
                    "success": True,
                    "timing_ms": total_ms,
                    "search_parameters": search_params,
                    "request_count": len(attempts),
                    "quote_retry_used": quote_retry,
                    "attempts": attempts,
                },
            )

        except Exception as exc:
            logger.warning("Web search failed: %s", exc)
            return ToolResult(
                content=f"Search failed: {exc}",
                status=ToolResultStatus.FAILED,
                metadata={"success": False, "error": f"Search failed: {exc}"},
            )

    return CallableTool(
        name=name,
        description=description,
        server_name=server_name,
        parameters=parameters,
        strict_mode=False,
        fn=_search,
        max_calls_per_task=max_calls_per_task,
        max_consecutive_calls_with_same_args=max_consecutive_calls_with_same_args,
        emoji="🔍",
    )


def create_jina_search_tool(
    *,
    name: str = "search",
    description: str = _DEFAULT_WEB_SEARCH_DESCRIPTION,
    parameters: dict[str, Any] = SEARCH_PARAMETERS,
    server_name: str | None = None,
    jina_api_key: str | None = None,
    jina_base_url: str | None = None,
    max_calls_per_task: int | None = None,
    max_consecutive_calls_with_same_args: int | None = 2,
    timeout: float | TimeoutConfig | None = None,
    retry: RetryConfig | None = None,
    output_format: str = "json",
    **_ignored_serper_options: Any,
) -> CallableTool:
    """Create a search tool backed by the ``jina-search`` provider's genericCall."""
    api_key = jina_api_key or os.environ.get("JINA_SEARCH_API_KEY", "")
    base_url = jina_base_url or os.environ.get("JINA_SEARCH_BASE_URL", _DEFAULT_JINA_SEARCH_BASE_URL)
    default_num = int(os.environ.get("JINA_SEARCH_DEFAULT_NUM", "10"))
    if not 1 <= default_num <= 50:
        raise ValueError("JINA_SEARCH_DEFAULT_NUM must be between 1 and 50")
    wall_timeout = float(os.environ.get("JINA_SEARCH_WALL_TIMEOUT_SECONDS", "180"))
    if wall_timeout <= 0:
        raise ValueError("JINA_SEARCH_WALL_TIMEOUT_SECONDS must be positive")
    parameters = copy.deepcopy(parameters)
    if "num" in parameters.get("properties", {}):
        parameters["properties"]["num"].update({
            "default": default_num, "minimum": 1, "maximum": 50,
            "description": f"Maximum unique results (default: {default_num}, max: 50). "
            "Requests above 20 fetch sequential pages of 10; fewer results may be available.",
        })
    resolved_timeout = coerce_timeout(timeout) or default_search_timeout()
    resolved_retry = retry or default_search_retry()
    http_client_limits_disabled = os.environ.get(
        "JINA_SEARCH_DISABLE_CLIENT_LIMITS", "1"
    ).strip().lower() not in {"0", "false", "no", "off"}
    unlimited_limits = httpx.Limits(
        max_connections=None,
        max_keepalive_connections=None,
        keepalive_expiry=None,
    )
    shared_client = create_async_client(
        timeout=resolved_timeout.to_httpx(),
        limits=unlimited_limits if http_client_limits_disabled else DEFAULT_HTTP_LIMITS,
    )
    cache_dir_value = os.environ.get("JINA_SEARCH_CACHE_DIR", "").strip()
    cache_dir = Path(cache_dir_value) if cache_dir_value else None
    max_inflight = max(1, int(os.environ.get("JINA_SEARCH_MAX_INFLIGHT_PER_NODE", "4")))
    limiter_dir = Path(os.environ.get("JINA_SEARCH_LOCAL_LIMITER_DIR", "/tmp/jina-search-limiter"))
    client_limits_disabled = os.environ.get(
        "JINA_SEARCH_DISABLE_CLIENT_LIMITS", "1"
    ).strip().lower() not in {"0", "false", "no"}
    min_interval = max(0.0, float(os.environ.get("JINA_SEARCH_MIN_INTERVAL_PER_NODE_S", "4.5")))
    pace_state = limiter_dir / "pace-state"

    def _cache_path(payload: dict[str, Any]) -> Path | None:
        if cache_dir is None:
            return None
        digest = hashlib.sha256(json.dumps({"schema": 2, "payload": payload}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return cache_dir / "responses" / f"{digest}.json"

    def _read_cache(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], int] | None:
        path = _cache_path(payload)
        if path is None:
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        organic = value.get("organic") if isinstance(value, dict) else None
        if not isinstance(organic, list) or not isinstance(value.get("raw_count"), int):
            return None
        safe_rows = [row for row in organic if isinstance(row, dict) and not is_banned_url(_safe_unquote(row.get("link", "")))]
        return safe_rows, value["raw_count"]

    def _write_cache(payload: dict[str, Any], organic: list[dict[str, Any]], raw_count: int) -> None:
        path = _cache_path(payload)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps({"organic": organic, "raw_count": raw_count}, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)

    def _pace_node_request() -> None:
        """Pace one node without reserving a backlog of future timestamps."""
        if min_interval <= 0:
            return
        limiter_dir.mkdir(parents=True, exist_ok=True)
        with pace_state.open("a+", encoding="utf-8") as state:
            fcntl.flock(state, fcntl.LOCK_EX)
            try:
                state.seek(0)
                try:
                    next_request = float(state.read().strip())
                except ValueError:
                    next_request = 0.0
                wait = max(0.0, next_request - time.time())
                if wait:
                    time.sleep(wait)
                next_request = time.time() + min_interval
                state.seek(0)
                state.truncate()
                state.write(str(next_request))
                state.flush()
            finally:
                fcntl.flock(state, fcntl.LOCK_UN)

    def _acquire_node_request_slot() -> Path:
        """Bound provider concurrency without pre-booking distant future slots."""
        limiter_dir.mkdir(parents=True, exist_ok=True)
        while True:
            for index in range(max_inflight):
                slot = limiter_dir / f"slot-{index}"
                try:
                    slot.mkdir()
                    return slot
                except FileExistsError:
                    try:
                        if time.time() - slot.stat().st_mtime > 180:
                            slot.rmdir()
                    except OSError:
                        pass
                time.sleep(0.05)

    def _release_node_request_slot(slot: Path) -> None:
        try:
            slot.rmdir()
        except OSError:
            pass

    async def _request(payload: dict[str, Any], events: list[dict[str, Any]]) -> str:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/plain, application/json",
        }
        for attempt in range(1, resolved_retry.max_attempts + 1):
            try:
                slot = None
                if not client_limits_disabled:
                    slot = await asyncio.to_thread(_acquire_node_request_slot)
                request_started = time.perf_counter()
                event: dict[str, Any] | None = None
                try:
                    if not client_limits_disabled:
                        await asyncio.to_thread(_pace_node_request)
                    await acquire_jina_tenant_slot("search")
                    event = {"page": payload.get("page", 1), "attempt": attempt, "success": False}
                    events.append(event)  # Include failed attempts, not just successful returns.
                    response = await shared_client.post(base_url, json=payload, headers=headers)
                    response.raise_for_status()
                    response_text = _unwrap_jina_search_response(response.text)
                except (Exception, asyncio.CancelledError) as request_error:
                    status_code = (
                        request_error.response.status_code
                        if isinstance(request_error, httpx.HTTPStatusError)
                        else request_error.status_code if isinstance(request_error, _JinaSearchProviderError) else None
                    )
                    if event is not None:
                        event.update(status_code=status_code, error_type=type(request_error).__name__)
                        if isinstance(request_error, Exception) and _is_jina_zero_result_error(request_error):
                            event.update(success=True, outcome="empty")
                            event.pop("error_type", None)
                            return ""  # Provider-specific exhaustion, not an infrastructure failure.
                    raise
                else:
                    event.update(success=True, status_code=response.status_code)
                    return response_text
                finally:
                    if event is not None:
                        elapsed = time.perf_counter() - request_started
                        event["elapsed_ms"] = round(elapsed * 1000, 1)
                        record_provider_request("search", success=event["success"], status_code=event.get("status_code"), elapsed_seconds=elapsed)
                    if slot is not None:
                        await asyncio.to_thread(_release_node_request_slot, slot)
            except _JinaSearchRateLimitError:
                if attempt < resolved_retry.max_attempts:
                    await asyncio.sleep(max(10.0 * attempt, compute_backoff(attempt, resolved_retry)))
                    continue
                raise
            except _JinaSearchProviderError as exc:
                retryable = exc.transient or (exc.status_code is not None and resolved_retry.is_retryable_status(exc.status_code))
                if retryable and attempt < resolved_retry.max_attempts:
                    await asyncio.sleep(compute_backoff(attempt, resolved_retry))
                    continue
                raise
            except httpx.RequestError as exc:
                if should_retry_transport_error(exc, resolved_retry) and attempt < resolved_retry.max_attempts:
                    await asyncio.sleep(compute_backoff(attempt, resolved_retry))
                    continue
                raise
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if resolved_retry.is_retryable_status(status) and attempt < resolved_retry.max_attempts:
                    delay = compute_backoff(
                        attempt,
                        resolved_retry,
                        retry_after=parse_retry_after(exc.response.headers),
                    )
                    await asyncio.sleep(delay)
                    continue
                raise
        raise RuntimeError("jina-search: all retries exhausted")

    async def _search(
        query: str = "",
        q: str | None = None,
        min: int = 1,
        max: int = 10,
        gl: str = "us",
        hl: str = "en",
        location: str | None = None,
        time_range: str | None = None,
        autocorrect: bool | None = None,  # noqa: FBT001
        **_unused: Any,
    ) -> ToolResult:
        started = time.perf_counter()
        query = query or q or ""
        if not api_key:
            error = "JINA_SEARCH_API_KEY not set"
            return ToolResult(content=error, status=ToolResultStatus.FAILED, metadata={"success": False, "error": error})
        if not query.strip():
            error = "Search query cannot be empty"
            return ToolResult(content=error, status=ToolResultStatus.FAILED, metadata={"success": False, "error": error})

        if type(min) is not int or type(max) is not int or min < 1 or max < min or max - min + 1 > 50 or 'num' in _unused or 'page' in _unused:
            return ToolResult(content="Use integer min/max result ranks: 1 <= min <= max; max - min + 1 <= 50. Defaults: min=1, max=10. num and page are not supported.", status=ToolResultStatus.FAILED, metadata={"success": False})
        requested_num = max - min + 1
        first_page = (min - 1) // 10 + 1
        last_page = (max - 1) // 10 + 1
        page_limit = last_page - first_page + 1
        paginated = True
        provider_num = 10
        payload: dict[str, Any] = {
            "model": "jina-search",
            "method": "/search",
            "q": query.strip(),
            "num": provider_num,  # The provider rejects direct num=50 (provider maximum is 20).
        }
        if gl:
            payload["country"] = gl
        if hl:
            payload["language"] = hl
        if location:
            payload["location"] = location
        if time_range:
            payload["tbs"] = time_range
        if autocorrect is not None:
            payload["autocorrect"] = autocorrect

        organic: list[dict[str, Any]] = []
        seen: set[str] = set()
        events: list[dict[str, Any]] = []
        page_events: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        effective_query = query.strip()
        fallback_count = 0
        raw_total = 0
        deadline = started + wall_timeout
        for fallback_count, effective_query in enumerate(_jina_search_query_candidates(query)):
            for offset in range(page_limit):
                page_number = first_page + offset
                candidate_payload = {**payload, "q": effective_query}
                candidate_payload["page"] = page_number
                cache_hit = False
                try:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        raise TimeoutError("logical search deadline exceeded")
                    cached = await asyncio.to_thread(_read_cache, candidate_payload)
                    cache_hit = cached is not None
                    if cached is None:
                        response_text = await asyncio.wait_for(_request(candidate_payload, events), timeout=remaining)
                        raw_count = len(list(_JINA_RESULT_RE.finditer(response_text.strip())))
                        rows = _parse_jina_search_response(response_text)
                        if raw_count == 0 and response_text.strip() and not re.search(r"no (?:search )?results(?: (?:found|available))?", response_text, re.I):
                            raise ValueError("Unrecognized Jina result format (not treated as zero results)")
                        await asyncio.to_thread(_write_cache, candidate_payload, rows, raw_count)
                    else:
                        rows, raw_count = cached
                except Exception as exc:
                    if _is_jina_zero_result_error(exc):
                        rows, raw_count = [], 0
                    else:
                        error = str(exc)[:700] or type(exc).__name__
                        errors.append({"page": page_number, "error": error})
                        page_events.append({"page": page_number, "query": effective_query, "status": "failed", "cache_hit": cache_hit})
                        break
                raw_total += raw_count
                page_events.append({"page": page_number, "query": effective_query, "status": "ok", "cache_hit": cache_hit, "raw_count": raw_count, "returned_count": len(rows)})
                for row in rows:
                    link = row["link"]
                    # Preserve provider slots, including gaps from filtered/duplicate URLs.
                    local_rank = int(row['position'])
                    rank = (page_number - 1) * 10 + local_rank
                    if not 1 <= local_rank <= 10:
                        errors.append({'page': page_number, 'error': 'Unexpected provider page-local rank'})
                        continue
                    if min <= rank <= max and link not in seen:
                        seen.add(link)
                        normalized = dict(row)
                        normalized.update(position=rank, source_page=page_number)
                        organic.append(normalized)
                # A filtered page is not empty; continue pagination without changing the query.
                if raw_count == 0 or len(organic) >= requested_num:
                    break
            if organic or raw_total or errors:
                break

        partial = bool(errors and organic)
        success = not errors or bool(organic)
        status = "partial" if partial else "failed" if errors else "ok" if organic else "empty"
        metadata = {
            "success": success, "provider": "jina-search", "partial": partial,
            "timing_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "request_count": len(events), "failed_request_count": sum(not x["success"] for x in events),
            "request_events": events, "pages": page_events,
            "pages_fetched": sum(x["status"] == "ok" for x in page_events),
            "organic_count": len(organic), "requested_num": requested_num,
            "requested_min": min, "requested_max": max,
            "cache_hit": bool(page_events) and all(x["cache_hit"] for x in page_events),
            "original_query": query.strip(), "effective_query": effective_query,
            "query_fallback_count": fallback_count, "errors": errors,
        }
        response_data: dict[str, Any] = {"organic": organic}
        if paginated or errors or not organic or effective_query != query.strip():
            response_data["search_status"] = {
                "status": status, "min": min, "max": max, "returned_num": len(organic),
                "effective_query": effective_query, "errors": errors,
            }
        if errors:
            metadata["error"] = errors[-1]["error"]
        if output_format == "text":
            content = _format_results_text(response_data)
            if "search_status" in response_data and organic:
                content += "\nSearch status: " + json.dumps(response_data["search_status"], ensure_ascii=False)
        else:
            content = json.dumps(response_data, ensure_ascii=False)
        return ToolResult(content=content, status=ToolResultStatus.SUCCESS if success else ToolResultStatus.FAILED, metadata=metadata)

    return CallableTool(
        name=name,
        description=description,
        server_name=server_name,
        parameters=parameters,
        strict_mode=False,
        fn=_search,
        max_calls_per_task=max_calls_per_task,
        max_consecutive_calls_with_same_args=max_consecutive_calls_with_same_args,
        emoji="🔍",
    )


def _merge_batch_urls(queries: list[str], results: list[Any]) -> tuple[str, dict[str, int]]:
    """Deduplicate exact URLs within this batch, retaining per-query evidence.

    Never canonicalize paths/query parameters: they may identify different pages.
    Unrecognized responses remain verbatim, so a parser failure cannot erase data.
    """
    by_url: dict[str, tuple[int, int, dict[str, Any]]] = {}
    query_results: list[dict[str, Any]] = []
    occurrences = 0
    for index, (query, result) in enumerate(zip(queries, results, strict=True), 1):
        entry: dict[str, Any] = {'query': query}
        query_results.append(entry)
        if isinstance(result, BaseException):
            if not isinstance(result, Exception):
                raise result
            entry.update(status='failed', error=type(result).__name__)
            continue
        if result.status == ToolResultStatus.FAILED:
            entry['status'] = 'failed'
        try:
            payload = json.loads(result.content)
            rows = payload['organic']
            if not isinstance(rows, list) or any(
                not isinstance(row, dict) or not isinstance(row.get('link'), str) or not row['link']
                for row in rows
            ):
                raise ValueError('Invalid organic rows')
        except (ValueError, TypeError, KeyError):
            entry['raw_response'] = result.content
            continue
        entry['response'] = {k: v for k, v in payload.items() if k != 'organic'}
        entry['response']['organic'] = []
        for row_index, row in enumerate(rows, 1):
            occurrences += 1
            url = row['link']
            previous = by_url.get(url)
            if previous is None:
                by_url[url] = (index, row_index, row)
                entry['response']['organic'].append(row)
            else:
                qi, ri, first = previous
                # Exact reconstruction: omitted fields inherit, removed fields are explicit.
                delta = {k: v for k, v in row.items() if k not in first or first[k] != v}
                replacement = {'same_url_as': [qi, ri], 'changes': delta}
                removed = [k for k in first if k not in row]
                if removed:
                    replacement['removed_fields'] = removed
                entry['response']['organic'].append(replacement)
    stats = {'url_occurrences': occurrences, 'unique_urls': len(by_url),
             'duplicate_url_occurrences': occurrences - len(by_url)}
    payload = {'queries': query_results}
    if stats['duplicate_url_occurrences']:
        payload['reference_note'] = 'same_url_as=[1-based query index,1-based result index]; inherit that result, apply changes, then remove removed_fields. Rankings remain query-specific.'
    return json.dumps(payload, ensure_ascii=False, separators=(',', ':')), stats


def create_search_tool(**kwargs: Any) -> CallableTool:
    """Search a 1-based inclusive result-rank window, with concurrent queries."""
    name = kwargs.pop("name", "search")
    parameters = copy.deepcopy(kwargs.pop("parameters", SEARCH_PARAMETERS))
    parameters['properties']['query'] = {
        'anyOf': [{'type': 'string'}, {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 10}],
        'description': 'One search query or up to 10 queries executed concurrently. The same rank window and other options apply independently to each query.'}
    parameters['properties'].pop('num', None)
    parameters['properties'].pop('page', None)
    parameters['properties']['min'] = {'type': 'integer', 'minimum': 1, 'default': 1,
        'description': 'First result rank to return, inclusive and 1-based. Default: 1. This is a rank, not a minimum result count.'}
    parameters['properties']['max'] = {'type': 'integer', 'minimum': 1, 'default': 10,
        'description': 'Last result rank to return, inclusive and 1-based. Default: 10. Must be >= min, with max - min + 1 <= 50. This is a rank, not a maximum result count. Higher rank windows request later search results.'}
    parameters['additionalProperties'] = False
    server_name = kwargs.pop('server_name', None)
    max_calls = kwargs.pop('max_calls_per_task', None)
    max_same = kwargs.pop('max_consecutive_calls_with_same_args', 2)
    description = kwargs.pop('description', None)
    factory = create_jina_search_tool if os.environ.get('SEARCH_BACKEND','jina').lower() in {'jina','jina-search'} else create_web_search_tool
    requested_output_format = kwargs.get('output_format', 'json')
    if factory is not create_jina_search_tool:
        kwargs['output_format']='json'
        kwargs['quote_retry_enabled']=False
    single = factory(name=name+'_single',parameters=parameters,server_name=server_name,
        max_calls_per_task=None,max_consecutive_calls_with_same_args=None,**kwargs)
    if factory is not create_jina_search_tool:
        serper_single = single._fn
        async def serper_range(query='', min=1, max=10, _batch_structured=False, **options):
            if type(min) is not int or type(max) is not int or min < 1 or max < min or max-min+1 > 50:
                return ToolResult(content='Invalid inclusive result-rank window.',status=ToolResultStatus.FAILED,metadata={'success':False})
            pages=list(range((min-1)//10+1,(max-1)//10+2))
            responses=await asyncio.gather(*(serper_single(query=query,num=10,page=p,**options) for p in pages), return_exceptions=True)
            # A rank window belongs to one query. Never relax only an empty page.
            can_relax = bool(responses) and all(
                not isinstance(r, BaseException) and r.metadata.get('success') is True
                and r.metadata.get('attempts') and r.metadata['attempts'][-1].get('organic_count') == 0
                for r in responses)
            stripped = query.replace('"', '').strip()
            if can_relax and '"' in query and stripped:
                original_responses = responses
                responses = await asyncio.gather(*(serper_single(query=stripped,num=10,page=p,**options) for p in pages), return_exceptions=True)
                for first, second in zip(original_responses, responses):
                    if not isinstance(second, BaseException):
                        second.metadata['attempts'] = first.metadata.get('attempts', []) + second.metadata.get('attempts', [])
                        second.metadata['request_count'] = first.metadata.get('request_count', 0) + second.metadata.get('request_count', 0)
                        second.metadata['quote_retry_used'] = True
            rows=[];seen=set();errors=[];page_events=[];request_count=0
            for page,result in zip(pages,responses):
                if isinstance(result, BaseException):
                    if not isinstance(result, Exception):
                        raise result
                    errors.append({'page':page,'error':type(result).__name__})
                    page_events.append({'page':page,'status':'failed'})
                    continue
                request_count += result.metadata.get('request_count', 0)
                event = {'page':page,'status':'ok','metadata':result.metadata}
                page_events.append(event)
                if result.metadata.get('success') is not True:
                    event['status']='failed'
                    errors.append({'page':page,'error':result.metadata.get('error',result.content)})
                    continue
                try:
                    raw=json.loads(result.content)
                    organic=raw['organic']
                    if not isinstance(organic,list):
                        raise ValueError('Invalid organic results')
                    if any(not isinstance(item,dict) or not isinstance(item.get('link'),str) or not item['link'] or type(item.get('position')) is not int or not 1 <= item['position'] <= 10 for item in organic):
                        raise ValueError('Invalid provider page-local rank or URL')
                except (ValueError,KeyError,TypeError) as exc:
                    event['status']='failed'
                    errors.append({'page':page,'error':str(exc)})
                    continue
                for i,item in enumerate(organic):
                    rank=(page-1)*10+item['position']
                    link=item.get('link','')
                    if min<=rank<=max and link not in seen:
                        seen.add(link);rows.append(dict(item,position=rank,source_page=page))
            success=bool(rows) or not errors
            partial=bool(rows and errors)
            state='partial' if partial else 'failed' if errors else 'ok' if rows else 'empty'
            effective_queries=[]
            for event in page_events:
                meta=event.get('metadata',{})
                attempts=meta.get('attempts',[])
                effective=attempts[-1].get('query',query.strip()) if attempts else query.strip()
                if effective not in effective_queries: effective_queries.append(effective)
            search_status={'status':state,'min':min,'max':max,'returned_num':len(rows),'errors':errors,
                'effective_query':effective_queries[0] if len(effective_queries)==1 else None,
                'effective_queries':effective_queries}
            payload={'organic':rows,'search_status':search_status}
            content=json.dumps(payload,ensure_ascii=False)
            if requested_output_format=='text' and not _batch_structured:
                # Preserve actual rank slots; filtered results must not be renumbered.
                lines=['Organic Results:'] if rows else []
                for item in rows:
                    lines.extend([f"  [{item['position']}] {item.get('title','')}",f"      URL: {item['link']}",f"      {item.get('snippet','')}"])
                content='\n'.join(lines)+'\nSearch status: '+json.dumps(search_status,ensure_ascii=False)
            return ToolResult(content=content,status=ToolResultStatus.SUCCESS if success else ToolResultStatus.FAILED,
                metadata={'success':success,'partial':partial,'provider':'serper','requested_min':min,'requested_max':max,
                    'returned_num':len(rows),'request_count':request_count,'pages':page_events,'errors':errors,
                    'original_query':query.strip(),'effective_queries':effective_queries,
                    'quote_retry_used':any(e.get('metadata',{}).get('quote_retry_used',False) for e in page_events)})
        single._fn=serper_range
    async def _batch(query='', **options):
        normalized_array_string = False
        if isinstance(query, str) and query.lstrip().startswith('['):
            try:
                decoded = json.loads(query)
            except (ValueError, TypeError):
                return ToolResult(content='Invalid Search query array string. Send query as a JSON array of 1..10 non-empty strings, or a plain single query. No search was executed.', status=ToolResultStatus.FAILED, metadata={'success':False,'error':'invalid_search_batch_string'})
            if not isinstance(decoded, list):
                return ToolResult(content='Search query array string must decode to a list of strings. No search was executed.', status=ToolResultStatus.FAILED, metadata={'success':False,'error':'invalid_search_batch_string'})
            query = decoded
            normalized_array_string = True
        if isinstance(query,str): return await single._fn(query=query,**options)
        if not isinstance(query,list) or not 1<=len(query)<=10 or any(not isinstance(q,str) or not q.strip() for q in query):
            return ToolResult(content='Search expects a string or 1..10 non-empty query strings.',status=ToolResultStatus.FAILED,metadata={'success':False,'error':'invalid_search_batch'})
        queries=[q.strip() for q in query]
        batch_options = dict(options)
        if factory is not create_jina_search_tool:
            batch_options['_batch_structured'] = True
        results=await asyncio.gather(*(single._fn(query=q,**batch_options) for q in queries),return_exceptions=True)
        items=[]; sections=[];successes=0
        for q,r in zip(queries,results,strict=True):
            if isinstance(r,Exception):
                items.append({'query':q,'success':False,'error':type(r).__name__});sections.append(f'Query: {q}\nSearch failed: {type(r).__name__}');continue
            if isinstance(r,BaseException):raise r
            ok=r.status!=ToolResultStatus.FAILED and r.metadata.get('success') is not False
            successes+=int(ok);items.append({'query':q,'success':ok,'metadata':r.metadata});sections.append(f'Query: {q}\n{r.content}')
        merged_content, dedup_stats = _merge_batch_urls(queries, results)
        return ToolResult(content=merged_content,status=ToolResultStatus.SUCCESS if successes else ToolResultStatus.FAILED,
            metadata={'success':successes>0,'partial':0<successes<len(queries),'query_count':len(queries),'success_count':successes,'failure_count':len(queries)-successes,'items':items,'normalized_array_string':normalized_array_string,'url_dedup':dedup_stats})
    return CallableTool(name=name,description=(description + ' ' if description else '') +
        'Search one query or up to 10 queries concurrently. min and max select the inclusive, 1-based result-rank window, not a count interval or web-page text range. Defaults: min=1, max=10. If the current results lack the information you need, repeat the same query and search options with min greater than the previous max and set max to the end of the next desired window. You may instead revise the query when the results are off-topic. A call may request at most 50 rank positions per query; later windows are allowed beyond rank 50. Filtering, duplicate URLs, missing results, or provider errors may yield fewer results; inspect search_status. Search rankings can change between calls. All options apply independently to each query. Use min/max rather than num or page.',
        parameters=parameters,fn=_batch,server_name=server_name,max_calls_per_task=max_calls,max_consecutive_calls_with_same_args=max_same,strict_mode=False,emoji='🔍')
