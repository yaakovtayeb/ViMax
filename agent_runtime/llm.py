from __future__ import annotations

import asyncio
import json
import logging
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import anthropic
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI

from .config import bedrock_model_family, bedrock_openai_base_url, bedrock_uses_responses_api, is_bedrock, llm_api_key, llm_base_url, llm_effort, llm_model, llm_region, narrative_max_tokens
from .models import ToolCall


LLM_MAX_ATTEMPTS = 3
LLM_RETRY_BACKOFF_SECONDS = (1.0, 4.0)
LLM_REQUEST_TIMEOUT_SECONDS = 300.0


def _is_retryable_llm_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status is not None:
        try:
            status = int(status)
        except (TypeError, ValueError):
            return False
        return status == 429 or status >= 500
    return isinstance(exc, (APIConnectionError, APITimeoutError, anthropic.APIConnectionError))


class LLMResponseShapeError(RuntimeError):
    pass


class LLMRefusalError(RuntimeError):
    pass


class LLMTruncatedError(RuntimeError):
    pass


@dataclass(slots=True)
class AssistantMessage:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: dict[str, Any] = field(default_factory=dict)
    provider_content: list[dict[str, Any]] | None = None


class OpenAICompatibleLLM:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 token_provider: Callable[..., str] | None = None) -> None:
        self.model = model or llm_model()
        self.base_url = base_url or llm_base_url()
        self.token_provider = token_provider
        # A token provider is read per request, so a cached Bedrock token renews without a new client.
        self.api_key = self._token if token_provider else api_key or llm_api_key()
        if not self.api_key:
            raise RuntimeError("VIMAX_LLM_API_KEY is required for the agent LLM client")
        self.client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url, timeout=LLM_REQUEST_TIMEOUT_SECONDS)

    async def _token(self, refresh: bool = False) -> str:
        return await asyncio.to_thread(self.token_provider, refresh=refresh)

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantMessage:
        shape_attempts = [
            {"tools": tools or None, "tool_choice": "auto" if tools else None},
            {"tools": tools or None, "tool_choice": "auto" if tools else None},
        ]
        if tools:
            shape_attempts.append({"tools": None, "tool_choice": None})

        last_shape_error: Exception | None = None
        for attempt in shape_attempts:
            try:
                response = await self._create_completion_with_retries(messages, attempt["tools"], attempt["tool_choice"])
                return self._to_assistant(response)
            except LLMResponseShapeError as exc:
                last_shape_error = exc
                continue
        assert last_shape_error is not None
        raise last_shape_error

    async def _create_completion_with_retries(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, tool_choice: str | None) -> Any:
        for attempt in range(LLM_MAX_ATTEMPTS):
            try:
                return await self._create_completion(messages, tools, tool_choice)
            except Exception as exc:
                if isinstance(exc, LLMResponseShapeError) or attempt == LLM_MAX_ATTEMPTS - 1 or not _is_retryable_llm_error(exc):
                    raise
                delay = LLM_RETRY_BACKOFF_SECONDS[min(attempt, len(LLM_RETRY_BACKOFF_SECONDS) - 1)]
                logging.warning("LLM call failed (%s); retrying in %.1fs (attempt %d/%d)", exc, delay, attempt + 1, LLM_MAX_ATTEMPTS)
                await asyncio.sleep(delay)

    async def _create_completion(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, tool_choice: str | None) -> Any:
        request = self._request(messages, tools, tool_choice)
        try:
            return await self._send(request)
        except Exception as exc:
            if self.token_provider is None or getattr(exc, "status_code", None) not in (401, 403):
                raise
            await self._token(refresh=True)
            return await self._send(request)

    def _request(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, tool_choice: str | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        return kwargs

    def _send(self, request: dict[str, Any]) -> Any:
        return self.client.chat.completions.create(**request)

    def _to_assistant(self, response: Any) -> AssistantMessage:
        return _assistant_message_from_response(response)


def _assistant_message_from_response(response: Any) -> AssistantMessage:
    message = _extract_message(response)
    text = _message_value(message, "content") or ""
    calls: list[ToolCall] = []
    for call in _message_value(message, "tool_calls") or []:
        function = _message_value(call, "function") or {}
        try:
            arguments = json.loads(_message_value(function, "arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        google = _message_value(_message_value(call, "extra_content"), "google")
        signature = _message_value(google, "thought_signature")
        calls.append(ToolCall(
            id=_message_value(call, "id") or f"tool-{uuid4().hex[:12]}",
            name=_message_value(function, "name"), arguments=arguments,
            thought_signature=signature if isinstance(signature, str) else None,
        ))
    return AssistantMessage(text=text, tool_calls=calls, raw_message=_dump_message(message))


def _extract_message(response: Any) -> Any:
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError as exc:
            raise LLMResponseShapeError(f"LLM provider returned a string instead of a chat completion object: {response[:300]}") from exc
    choices = _message_value(response, "choices")
    if not choices:
        raise LLMResponseShapeError(f"LLM provider response missing choices: {str(response)[:500]}")
    first_choice = choices[0]
    message = _message_value(first_choice, "message")
    if message is None:
        raise LLMResponseShapeError(f"LLM provider response missing choice.message: {str(response)[:500]}")
    return message


def _message_value(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _dump_message(message: Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return message
    if hasattr(message, "model_dump"):
        return message.model_dump()
    return {"content": str(message)}


def build_llm(workspace_root: str | Path = ".") -> Any:
    """Select the agent chat client from configs/agent.local.yaml llm.model_provider."""
    if not is_bedrock(workspace_root):
        return OpenAICompatibleLLM()
    model = llm_model(workspace_root)
    region = llm_region(workspace_root)
    if bedrock_model_family(model) == "anthropic":
        return BedrockClaudeLLM(model, region, llm_effort(workspace_root), narrative_max_tokens(workspace_root))
    from .bedrock_token import bedrock_bearer_token
    token_provider = partial(bedrock_bearer_token, region)
    if bedrock_uses_responses_api(model):
        return BedrockResponsesLLM(model, bedrock_openai_base_url(region), token_provider, llm_effort(workspace_root), narrative_max_tokens(workspace_root))
    return OpenAICompatibleLLM(model=model, base_url=bedrock_openai_base_url(region), token_provider=token_provider)


class BedrockClaudeLLM:
    """Claude on Amazon Bedrock via the Anthropic Messages API, using the AWS default credential chain."""

    def __init__(self, model: str, region: str, effort: str, max_tokens: int) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = anthropic.AsyncAnthropicBedrock(aws_region=region, timeout=LLM_REQUEST_TIMEOUT_SECONDS)

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantMessage:
        system, anthropic_messages = to_anthropic_messages(messages)
        anthropic_tools = [_anthropic_tool(tool) for tool in tools]
        shape_attempts = [anthropic_tools, anthropic_tools] + ([[]] if anthropic_tools else [])
        last_shape_error: Exception | None = None
        for attempt_tools in shape_attempts:
            request = self._request(system, anthropic_messages, attempt_tools)
            try:
                return _assistant_message_from_anthropic(await self._create_with_retries(request))
            except LLMResponseShapeError as exc:
                last_shape_error = exc
        assert last_shape_error is not None
        raise last_shape_error

    def _request(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        # Claude 5.x rejects sampling params, disabled thinking, and forced tool choice (R1-R3).
        request: dict[str, Any] = {"model": self.model, "max_tokens": self.max_tokens, "messages": messages, "output_config": {"effort": self.effort}}
        if system:
            request["system"] = system
        if tools:
            request["tools"] = tools
            request["tool_choice"] = {"type": "auto"}
        return request

    async def _create_with_retries(self, request: dict[str, Any]) -> Any:
        for attempt in range(LLM_MAX_ATTEMPTS):
            try:
                return await self.client.messages.create(**request)
            except Exception as exc:
                if attempt == LLM_MAX_ATTEMPTS - 1 or not _is_retryable_llm_error(exc):
                    raise
                delay = LLM_RETRY_BACKOFF_SECONDS[min(attempt, len(LLM_RETRY_BACKOFF_SECONDS) - 1)]
                logging.warning("LLM call failed (%s); retrying in %.1fs (attempt %d/%d)", exc, delay, attempt + 1, LLM_MAX_ATTEMPTS)
                await asyncio.sleep(delay)


def to_anthropic_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Translate the loop's OpenAI-shaped history into an Anthropic (system, messages) pair."""
    system: list[str] = []
    out: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            system.append(_text_content(message.get("content")))
        elif role == "assistant":
            blocks = message.get("provider_content")
            if blocks is None:
                blocks = _assistant_blocks(message)
            if not out:
                # The first message must be a user turn; compaction can leave an earlier reply first.
                system.extend(block["text"] for block in blocks if block.get("type") == "text")
            elif blocks:
                out.append({"role": "assistant", "content": deepcopy(blocks)})
        elif role == "tool":
            _append_user(out, [{"type": "tool_result", "tool_use_id": message["tool_call_id"], "content": _text_content(message.get("content"))}])
        else:
            _append_user(out, _user_blocks(message.get("content")))
    if out and out[-1]["role"] == "assistant":
        raise ValueError("Claude on Bedrock does not accept a conversation that ends with an assistant message")
    return "\n\n".join(part for part in system if part), out


def _append_user(out: list[dict[str, Any]], blocks: list[dict[str, Any]]) -> None:
    # Anthropic expects all tool results for one assistant turn in a single user message.
    if out and out[-1]["role"] == "user":
        out[-1]["content"].extend(blocks)
    else:
        out.append({"role": "user", "content": blocks})


def _assistant_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    text = _text_content(message.get("content"))
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        blocks.append({"type": "tool_use", "id": call["id"], "name": function.get("name"), "input": arguments})
    return blocks


def _user_blocks(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return [{"type": "text", "text": _text_content(content)}]
    blocks: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            blocks.append(_image_block(str((part.get("image_url") or {}).get("url", ""))))
        elif isinstance(part, dict) and part.get("type") == "text":
            blocks.append({"type": "text", "text": part.get("text", "")})
        else:
            blocks.append({"type": "text", "text": _text_content(part)})
    return blocks


def _image_block(url: str) -> dict[str, Any]:
    if url.startswith("data:") and ";base64," in url:
        media_type, data = url[5:].split(";base64,", 1)
        return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
    return {"type": "image", "source": {"type": "url", "url": url}}


def _text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return "" if content is None else json.dumps(content, ensure_ascii=False, default=str)


def _anthropic_tool(tool: dict[str, Any]) -> dict[str, Any]:
    function = tool.get("function", tool)
    return {
        "name": function["name"],
        "description": function.get("description", ""),
        "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
    }


def _assistant_message_from_anthropic(response: Any) -> AssistantMessage:
    stop_reason = _message_value(response, "stop_reason")
    if stop_reason == "refusal":
        raise LLMRefusalError("The model declined this request.")
    if stop_reason == "max_tokens":
        raise LLMTruncatedError("The model response was truncated at llm.max_completion_tokens; raise it and retry.")
    content = _message_value(response, "content")
    if not isinstance(content, list):
        raise LLMResponseShapeError(f"Bedrock response missing content blocks: {str(response)[:500]}")
    blocks = [block.model_dump(mode="json", exclude_none=True) if hasattr(block, "model_dump") else dict(block) for block in content]
    text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
    calls = [ToolCall(id=block["id"], name=block["name"], arguments=block.get("input") or {}) for block in blocks if block.get("type") == "tool_use"]
    return AssistantMessage(text=text, tool_calls=calls, raw_message={"role": "assistant", "content": blocks, "stop_reason": stop_reason}, provider_content=deepcopy(blocks))


class BedrockResponsesLLM(OpenAICompatibleLLM):
    """GPT-6.x Astra on Bedrock via the Responses API, stateless: every output item is replayed unchanged."""

    def __init__(self, model: str, base_url: str, token_provider: Callable[..., str], effort: str, max_tokens: int) -> None:
        super().__init__(model=model, base_url=base_url, token_provider=token_provider)
        self.effort = effort
        self.max_tokens = max_tokens

    def _request(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, tool_choice: str | None) -> dict[str, Any]:
        instructions, items = to_responses_input(messages)
        request: dict[str, Any] = {
            "model": self.model, "input": items, "reasoning": {"effort": self.effort}, "max_output_tokens": self.max_tokens,
            # With store off, reasoning only survives the tool loop as encrypted content we send back.
            "store": False, "include": ["reasoning.encrypted_content"],
        }
        if instructions:
            request["instructions"] = instructions
        if tools:
            request["tools"] = [_responses_tool(tool) for tool in tools]
        if tool_choice:
            request["tool_choice"] = tool_choice
        return request

    def _send(self, request: dict[str, Any]) -> Any:
        return self.client.responses.create(**request)

    def _to_assistant(self, response: Any) -> AssistantMessage:
        return _assistant_message_from_responses(response)


def to_responses_input(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Translate the loop's OpenAI chat history into a Responses API (instructions, input) pair."""
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            instructions.append(_text_content(message.get("content")))
        elif role == "assistant":
            output = message.get("provider_content")
            items.extend(deepcopy(output) if output is not None else _responses_assistant_items(message))
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": _text_content(message.get("content"))})
        else:
            items.append({"role": "user", "content": _responses_user_content(message.get("content"))})
    return "\n\n".join(part for part in instructions if part), items


def _responses_assistant_items(message: dict[str, Any]) -> list[dict[str, Any]]:
    text = _text_content(message.get("content"))
    items: list[dict[str, Any]] = [{"role": "assistant", "content": text}] if text else []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        items.append({"type": "function_call", "call_id": call["id"], "name": function.get("name"), "arguments": function.get("arguments") or "{}"})
    return items


def _responses_user_content(content: Any) -> Any:
    if not isinstance(content, list):
        return _text_content(content)
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            parts.append({"type": "input_image", "image_url": str((part.get("image_url") or {}).get("url", "")), "detail": "auto"})
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append({"type": "input_text", "text": part.get("text", "")})
        else:
            parts.append({"type": "input_text", "text": _text_content(part)})
    return parts


def _responses_tool(tool: dict[str, Any]) -> dict[str, Any]:
    function = tool.get("function", tool)
    return {
        "type": "function", "name": function["name"], "description": function.get("description", ""),
        "parameters": function.get("parameters") or {"type": "object", "properties": {}}, "strict": False,
    }


def _assistant_message_from_responses(response: Any) -> AssistantMessage:
    status = _message_value(response, "status")
    reason = _message_value(_message_value(response, "incomplete_details"), "reason")
    if status == "incomplete" and reason == "max_output_tokens":
        raise LLMTruncatedError("The model response was truncated at llm.max_completion_tokens; raise it and retry.")
    output = _message_value(response, "output")
    if not isinstance(output, list):
        raise LLMResponseShapeError(f"Bedrock response missing output items: {str(response)[:500]}")
    items = [item.model_dump(mode="json", exclude_none=True) if hasattr(item, "model_dump") else dict(item) for item in output]
    parts = [part for item in items if item.get("type") == "message" for part in item.get("content") or []]
    if reason == "content_filter" or any(part.get("type") == "refusal" for part in parts):
        raise LLMRefusalError("The model declined this request.")
    text = "".join(part.get("text", "") for part in parts if part.get("type") == "output_text")
    calls: list[ToolCall] = []
    for item in items:
        if item.get("type") != "function_call":
            continue
        try:
            arguments = json.loads(item.get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        calls.append(ToolCall(id=item["call_id"], name=item["name"], arguments=arguments))
    return AssistantMessage(text=text, tool_calls=calls, raw_message={"role": "assistant", "output": items, "status": status}, provider_content=deepcopy(items))
