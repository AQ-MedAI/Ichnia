# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Qwen family local estimate, including template and tools; never an API call."""
import json, math
from pathlib import Path
from transformers import AutoTokenizer
from jinja2 import TemplateError

class LocalCounter:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)

    def count(self, body):
        messages = body.get('messages')
        if not isinstance(messages, list) or not messages:
            raise ValueError('messages must be a nonempty list')
        tools = body.get('tools') or None
        mode = 'chat_template'
        try:
            rendered = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                add_generation_prompt=body.get('add_generation_prompt', True),
                enable_thinking=(body.get('chat_template_kwargs') or {}).get('enable_thinking', True))
            raw = len(self.tokenizer.encode(rendered, add_special_tokens=False))
        except (ValueError, TypeError, KeyError, TemplateError):
            # Unsupported shapes remain fully represented, not silently dropped.
            mode = 'serialized_messages_and_tools'
            rendered = json.dumps({'messages': messages, 'tools': tools}, ensure_ascii=False)
            raw = len(self.tokenizer.encode(rendered, add_special_tokens=False)) + 16 * len(messages)
        return {'count': math.ceil(raw * 1.05) + 1024, 'raw_count': raw,
                'source': 'qwen35_merged_native_local_estimate', 'exact': False,
                'safety_fraction': .05, 'safety_tokens': 1024, 'mode': mode}
