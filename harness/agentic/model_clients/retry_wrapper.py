# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any

from agentic.model_clients.base import ModelClient

if TYPE_CHECKING:
    from collections.abc import Callable

    from agentic.contracts import ConversationMessage, ModelResponse
    from agentic.model_clients.request_logger import ModelRequestLogger

logger = logging.getLogger(__name__)


class RetryingModelClient(ModelClient):
    """Model-client wrapper for provider-neutral response retries.

    The wrapper keeps native structured tool calling intact. Length-limited
    responses are returned once; severe repeated text retains bounded retries.
    Explicit prompt counts always enforce the context window, independently of
    the legacy provider-error detection setting.
    """

    def __init__(
        self,
        inner: ModelClient,
        *,
        max_retries: int = 10,
        retry_wait_seconds: float = 30.0,
        length_retry_scale: float = 1.1,
        repeat_tail_chars: int = 50,
        repeat_threshold: int = 5,
        continue_final_message: bool = True,
        context_safety_margin: int = 0,
        context_token_estimator: Callable[[list[ConversationMessage]], int] | None = None,
        cap_max_tokens_for_context: bool = True,
    ) -> None:
        super().__init__(
            context_window=inner.context_window,
            max_output_tokens=inner.max_output_tokens,
            enable_tool_calls=inner.enable_tool_calls,
        )
        self._inner = inner
        self.max_retries = max(1, max_retries)
        self.retry_wait_seconds = retry_wait_seconds
        self.length_retry_scale = length_retry_scale
        self.repeat_tail_chars = repeat_tail_chars
        self.repeat_threshold = repeat_threshold
        self.continue_final_message = continue_final_message
        self.context_safety_margin = max(0, context_safety_margin)
        self.context_token_estimator = context_token_estimator
        self.cap_max_tokens_for_context = cap_max_tokens_for_context

    def set_request_logger(self, request_logger: ModelRequestLogger | None) -> None:
        super().set_request_logger(request_logger)
        self._inner.set_request_logger(request_logger)

    def set_context_token_estimator(self, estimator: Callable[[list[ConversationMessage]], int] | None) -> None:
        self.context_token_estimator = estimator

    async def acomplete(
        self,
        messages: list[ConversationMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> ModelResponse:
        raw_messages = [message.to_model_message() for message in messages]
        return await self._call_with_retries(raw_messages, tools=tools, tool_choice=tool_choice)

    async def acomplete_with_prompt_tokens(
        self, messages: list[ConversationMessage], *, prompt_tokens: int,
        tools: list[dict[str, Any]] | None = None, tool_choice: str | None = None,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        """Use the caller's calibrated request budget, scoped to this call."""
        return await self._call_with_retries(
            [m.to_model_message() for m in messages], tools=tools,
            tool_choice=tool_choice, estimated_prompt_tokens=prompt_tokens,
            passthrough_kwargs={"max_tokens_override": max_tokens} if max_tokens is not None else None,
        )

    async def acomplete_raw(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        return await self._call_with_retries(messages, tools=tools, tool_choice=tool_choice, passthrough_kwargs=kwargs)

    async def _call_with_retries(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        passthrough_kwargs: dict[str, Any] | None = None,
        estimated_prompt_tokens: int | None = None,
    ) -> ModelResponse:
        requested = min(self._inner.max_output_tokens, (passthrough_kwargs or {}).get("max_tokens_override") or self._inner.max_output_tokens)
        current_max_tokens = self._cap_max_tokens_for_context(messages, requested, estimated_prompt_tokens=estimated_prompt_tokens)
        extra_body_override: dict[str, Any] = {}
        if self.continue_final_message and messages and messages[-1].get("role") == "assistant":
            extra_body_override["continue_final_message"] = True
            extra_body_override["add_generation_prompt"] = False

        response: ModelResponse | None = None
        for attempt in range(self.max_retries):
            kwargs = dict(passthrough_kwargs or {})
            kwargs["max_tokens_override"] = current_max_tokens
            if extra_body_override:
                caller_extra = kwargs.get("extra_body_override")
                merged_extra = dict(caller_extra) if isinstance(caller_extra, dict) else {}
                merged_extra.update(extra_body_override)
                kwargs["extra_body_override"] = merged_extra

            response = await self._inner.acomplete_raw(
                messages,
                tools=tools,
                tool_choice=tool_choice,
                **kwargs,
            )

            if response.finish_reason == "length":
                logger.warning("Response truncated (finish_reason=length); no budget expansion or regeneration")
                return response

            text = response.message.content or ""
            if self._has_severe_repeat(text):
                if attempt < self.max_retries - 1:
                    logger.warning(
                        "Severe repeat detected, retrying response (attempt %d/%d)",
                        attempt + 1,
                        self.max_retries,
                    )
                    await asyncio.sleep(self.retry_wait_seconds)
                    continue
                logger.warning("Severe repeat persists after %d attempts, returning as-is", self.max_retries)

            return response

        assert response is not None
        return response

    def _has_severe_repeat(self, text: str) -> bool:
        if self.repeat_tail_chars <= 0 or self.repeat_threshold <= 0:
            return False
        if len(text) < self.repeat_tail_chars:
            return False
        tail = text[-self.repeat_tail_chars :]
        return text.count(tail) > self.repeat_threshold

    def _cap_max_tokens_for_context(self, messages: list[dict[str, Any]], requested_max_tokens: int, *, estimated_prompt_tokens: int | None = None) -> int:
        if not self.cap_max_tokens_for_context and estimated_prompt_tokens is None:
            return max(1, requested_max_tokens)
        if estimated_prompt_tokens is None:
            estimated_prompt_tokens = self._estimate_raw_messages_tokens(messages)
        from agentic.model_clients.context_budget import output_budget
        remaining = output_budget(estimated_prompt_tokens, requested_max_tokens, self._inner.context_window, self.context_safety_margin)
        if remaining <= 0:
            from agentic.model_clients.errors import ModelContextLimitError
            raise ModelContextLimitError(
                "No output budget remains after prompt and safety margin",
                input_tokens=estimated_prompt_tokens, requested_output_tokens=requested_max_tokens,
                context_window=self._inner.context_window,
            )
        return min(requested_max_tokens, remaining)

    def _estimate_raw_messages_tokens(self, messages: list[dict[str, Any]]) -> int:
        try:
            from agentic.contracts import ConversationMessage, ToolCall, ToolCallSpec

            converted: list[ConversationMessage] = []
            for raw in messages:
                payload = dict(raw)
                raw_tool_calls = payload.get("tool_calls")
                if raw_tool_calls:
                    tool_calls: list[ToolCall] = []
                    for tool_call in raw_tool_calls:
                        function = dict(tool_call.get("function", {}))
                        arguments = function.get("arguments", {})
                        raw_arguments = arguments if isinstance(arguments, str) else None
                        parse_error = None
                        if isinstance(arguments, str):
                            try:
                                arguments = json.loads(arguments)
                            except json.JSONDecodeError as exc:
                                parse_error = str(exc)
                                arguments = {}
                        if not isinstance(arguments, dict):
                            parse_error = "Tool arguments must be a JSON object"
                            arguments = {}
                        tool_calls.append(
                            ToolCall(
                                id=tool_call.get("id", ""),
                                type=tool_call.get("type", "function"),
                                function=ToolCallSpec(
                                    name=function.get("name", ""), arguments=arguments,
                                    raw_arguments=raw_arguments if parse_error else None,
                                    arguments_parse_error=parse_error,
                                ),
                            )
                        )
                    payload["tool_calls"] = tool_calls
                converted.append(ConversationMessage(**payload))
            if self.context_token_estimator is not None:
                return self.context_token_estimator(converted)
            return self._inner.estimate_tokens(converted)
        except Exception as exc:
            if self.context_token_estimator is not None:
                raise RuntimeError("Configured context estimator failed; refusing silent character fallback") from exc
            logger.warning("Context estimation failed; using approximate character fallback: %s", type(exc).__name__)
            serialized = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            return max(1, len(serialized) // 3)

    def estimate_tokens(self, messages: list[ConversationMessage]) -> int:
        return self._inner.estimate_tokens(messages)
