# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Hash the actual execution tree, not an inherited Git revision or run name."""
import hashlib
import json
import os
from pathlib import Path


RUNTIME_FILES = (
    "recipe/common/runtime_identity.py",
    "recipe/web_search/agent/research_state.py",
    "recipe/web_search/agent/state_delta.py",
    "recipe/web_search/agent/candidate_selection.py",
    "agentic/tools/web_search/pack_io.py", "recipe/web_search/agent/pack_checkpoint.py",
    "agentic/request_identity.py", "agentic/tools/web_search/extraction_recovery.py",
    "rollout_runtime/runtime/task_pool_server.py",
    "recipe/web_search/agent/turn_checkpoint.py",
    "recipe/web_search/agent/periodic_think.py",
    "recipe/web_search/agent/compress_200k.py", "agentic/model_clients/retry_wrapper.py",
    "agentic/tools/web_search/documents.py", "recipe/web_search/agent/source_guard.py",
    "agentic/tools/web_search/search.py", "agentic/tools/web_search/scrape.py",
    "agentic/tools/web_search/_scrape_utils.py", "agentic/tools/web_search/_utils.py",
    "agentic/tools/web_search/_retry.py", "agentic/tools/manager.py",
    "agentic/conversations/conversation_runtime.py", "agentic/model_clients/openai_client.py",
    "recipe/web_search/agent/prompts.py", "recipe/web_search/agent/runtime.py",
    "recipe/web_search/agent/orchestrator.py", "recipe/web_search/agent/context_compression_manager.py",
    "recipe/web_search/agent/context_compression_tool.py", "recipe/web_search/runners/run_eval_config.py",
    "recipe/web_search/runners/evaluate_benchmark.py", "recipe/web_search/config.py",
    "rollout_runtime/runtime/claim_worker.py", "rollout_runtime/runtime/worker_manager.py",
)
PUBLIC_ENV = (
    "DEEPSEARCH_RESEARCH_STATE", "DEEPSEARCH_STATE_DELTA", "DEEPSEARCH_STATE_AT_TOKENS",
    "DEEPSEARCH_ANSWER_AT_TOKENS", "ICHNIA_FIND_READ_PRESERVE",
    "ICHNIA_THINK",
    "ICHNIA_COMPRESS_200K", "ICHNIA_CONTEXT_FOLDING",
    "ICHNIA_FIND_READ",
    "SEARCH_BACKEND", "JINA_SEARCH_DEFAULT_NUM", "JINA_SEARCH_WALL_TIMEOUT_SECONDS",
    "JINA_DIRECT_HTTP_FALLBACK", "JINA_PUBLIC_FALLBACK", "JINA_TENANT_LIMITER_ENABLED",
    "JINA_SEARCH_DISABLE_CLIENT_LIMITS", "JINA_READ_DISABLE_CLIENT_LIMITS",
)


def runtime_identity(root: Path) -> dict:
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() if (root / name).is_file() else None for name in RUNTIME_FILES}
    return {
        "root": str(root.resolve()), "files_sha256": files,
        "source_fingerprint": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "public_tool_env": {name: os.environ.get(name) for name in PUBLIC_ENV},
    }
