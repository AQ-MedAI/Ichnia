# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Shared request/source capacity policy; counts already include tokenizer guard."""
import json

MIN_SOURCE_OUTPUT = 4096

def output_budget(prompt_tokens, requested_tokens, context_window, safety_margin=0):
    margin = max(1024, int(safety_margin or 0))
    remaining = int(context_window) - int(prompt_tokens) - margin
    return max(0, min(int(requested_tokens), remaining))

def history_requires_final(messages):
    for message in reversed(messages):
        if str(message.role) not in ('tool', 'MessageRole.TOOL'):
            break
        try:
            value = json.loads(message.content or '')
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict) and value.get('reason') == 'HISTORY_BUDGET_EXHAUSTED':
            return True
    return False
