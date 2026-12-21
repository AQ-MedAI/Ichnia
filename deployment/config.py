# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Repository paths, service topology and credentials resolved from the environment."""
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent

# --- Repository layout (override to relocate harness / variant / data) -------
HARNESS_DIR = os.environ.get("ICHNIA_HARNESS_DIR", str(_REPO / "harness"))
VARIANT_DIR = os.environ.get(
    "ICHNIA_VARIANT_DIR", str(_REPO / "variants" / "incremental_state_self_verify")
)
DATASET = os.environ.get("ICHNIA_DATASET", str(_REPO / "data" / "selected_inputs.jsonl"))
JUDGE_DIR = os.environ.get("ICHNIA_JUDGE_DIR", str(Path(__file__).resolve().parent / "judge"))

# --- Run + artifact roots (host-specific; must be set for a real run) --------
ROOT = os.environ.get("ICHNIA_ROOT", "/path/to/run-root")
WEIGHTS = os.environ.get("ICHNIA_WEIGHTS", "/path/to/model-weights")
GENERAL_ROOT = os.environ.get("ICHNIA_CACHE_DIR", str(Path(ROOT) / "cache" / "reader_url"))

# --- Credentials (files live outside the repo; never commit them) ------------
# Directory holding the per-service token files referenced below.
SECRETS_DIR = os.environ.get("ICHNIA_SECRETS_DIR", str(Path(ROOT) / "secrets"))
# Bearer token for the artifact-pack service.
PACK_TOKEN_FILE = os.environ.get("ICHNIA_PACK_TOKEN_FILE", str(Path(ROOT) / "pack.token"))
# Credential file names inside SECRETS_DIR.
LLM_TOKEN_FILE = os.environ.get("ICHNIA_LLM_TOKEN_FILE", "llm_token")
SEARCH_TOKEN_FILE = os.environ.get("ICHNIA_SEARCH_TOKEN_FILE", "search_token")

# --- Model identities (set to your served / judge model names) ---------------
MODEL = os.environ.get("ICHNIA_MODEL", "ichnia-agent")
SUMMARY = os.environ.get("ICHNIA_SUMMARY_MODEL", "ichnia-summary")
JUDGE_MODEL = os.environ.get("ICHNIA_JUDGE_MODEL", "ichnia-judge")

# --- Upstream service endpoints (your own LLM / web-search gateways) ---------
LLM_ENDPOINT = os.environ.get(
    "ICHNIA_LLM_ENDPOINT", "http://127.0.0.1:8165/v1/chat/completions"
)
SEARCH_ENDPOINT = os.environ.get("ICHNIA_SEARCH_ENDPOINT", "http://127.0.0.1:8165/genericCall")

# --- Node-local services and a fixed task assignment across all nodes --------
WORK_DIR = os.environ.get("ICHNIA_WORK_DIR", "/tmp/ichnia-work")
NODE_COUNT = int(os.environ.get("ICHNIA_NODE_COUNT", "1"))
SERVICES_PER_NODE = 4
if NODE_COUNT < 1:
    raise ValueError("ICHNIA_NODE_COUNT must be a positive integer")

BIND_HOST = os.environ.get("ICHNIA_BIND_HOST", "127.0.0.1")
GATEWAY_PORT_BASE = int(os.environ.get("ICHNIA_GATEWAY_PORT_BASE", "33557"))
MODEL_PORT_BASE = int(os.environ.get("ICHNIA_MODEL_PORT_BASE", "31817"))
HELPER_PORT = int(os.environ.get("ICHNIA_HELPER_PORT", "31980"))
PACK_PORT = int(os.environ.get("ICHNIA_PACK_PORT", "31981"))

_ports = [
    *range(GATEWAY_PORT_BASE, GATEWAY_PORT_BASE + SERVICES_PER_NODE),
    *range(MODEL_PORT_BASE, MODEL_PORT_BASE + SERVICES_PER_NODE),
    HELPER_PORT,
    PACK_PORT,
]
if any(port < 1 or port > 65535 for port in _ports) or len(set(_ports)) != len(_ports):
    raise ValueError("Ichnia service ports must be distinct values between 1 and 65535")
