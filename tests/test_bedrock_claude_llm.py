import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from anthropic.types import Message

from agent_runtime.config import load_agent_config
from agent_runtime.llm import BedrockClaudeLLM, LLMRefusalError, LLMTruncatedError, OpenAICompatibleLLM, to_anthropic_messages
from agent_runtime.loop import AgentLoop, build_runtime
from agent_runtime.models import ToolResult
from agent_runtime.prompts import PromptBuilder
from agent_runtime.session_index import SessionIndex
from agent_runtime.tool_executor import ToolExecutor
from agent_runtime.tools import ToolRegistry, ToolSpec

PIXEL = "iVBORw0KGgo="
TOOL = {"type": "function", "function": {"name": "ping", "description": "Ping", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}}
BEDROCK_ENV = {"VIMAX_LLM_MODEL_PROVIDER": "bedrock", "VIMAX_LLM_MODEL": "us.anthropic.claude-sonnet-5-6", "VIMAX_LLM_EFFORT": "high"}


def message(content, stop_reason="end_turn"):
    return Message.model_validate({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude", "content": content,
        "stop_reason": stop_reason, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
    })


def stub_llm(*responses):
    llm = BedrockClaudeLLM("us.anthropic.claude-sonnet-5-6", "us-west-2", "high", 4096)
    requests = []

    async def create(**request):
        requests.append(deepcopy(request))
        return responses[len(requests) - 1]

    llm.client = SimpleNamespace(messages=SimpleNamespace(create=create))
    return llm, requests


class BedrockClaudeTranslationTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_history_becomes_anthropic_request(self):
        history = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Look"}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PIXEL}"}}]},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "ping", "arguments": '{"x": 1}'}},
                {"id": "b", "type": "function", "function": {"name": "ping", "arguments": '{"x": 2}'}},
            ]},
            {"role": "tool", "tool_call_id": "a", "name": "ping", "content": "one"},
            {"role": "tool", "tool_call_id": "b", "name": "ping", "content": "two"},
        ]
        llm, requests = stub_llm(message([{"type": "text", "text": "done"}]))
        reply = await llm.complete(history, [TOOL])
        self.assertEqual(reply.text, "done")
        self.assertEqual(requests[0]["system"], "Be brief.")
        self.assertEqual(requests[0]["messages"], [
            {"role": "user", "content": [
                {"type": "text", "text": "Look"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PIXEL}},
            ]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "a", "name": "ping", "input": {"x": 1}},
                {"type": "tool_use", "id": "b", "name": "ping", "input": {"x": 2}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "one"},
                {"type": "tool_result", "tool_use_id": "b", "content": "two"},
            ]},
        ])
        self.assertEqual(requests[0]["tools"], [{"name": "ping", "description": "Ping", "input_schema": TOOL["function"]["parameters"]}])

    async def test_request_follows_claude_5_rules(self):
        llm, requests = stub_llm(message([{"type": "text", "text": "ok"}]), message([{"type": "text", "text": "ok"}]))
        await llm.complete([{"role": "user", "content": "hi"}], [TOOL])
        await llm.complete([{"role": "user", "content": "hi"}], [])
        for request in requests:
            self.assertIn(request.get("tool_choice", {"type": "auto"}), [{"type": "auto"}])
            for key in ("temperature", "top_p", "top_k"):
                self.assertNotIn(key, request)
            self.assertNotIn("budget_tokens", json.dumps(request))
            self.assertNotEqual(request.get("thinking", {}).get("type"), "disabled")
            self.assertEqual(request["output_config"], {"effort": "high"})
        self.assertNotIn("tool_choice", requests[1])

    def test_leading_assistant_reply_after_compaction_moves_to_system(self):
        system, messages = to_anthropic_messages([
            {"role": "system", "content": "Summary."}, {"role": "assistant", "content": "Earlier reply."}, {"role": "user", "content": "next"},
        ])
        self.assertEqual(system, "Summary.\n\nEarlier reply.")
        self.assertEqual(messages, [{"role": "user", "content": [{"type": "text", "text": "next"}]}])

    async def test_tool_arguments_do_not_alias_replayed_blocks(self):
        llm, _ = stub_llm(message([{"type": "tool_use", "id": "t1", "name": "ping", "input": {"items": [1]}}], "tool_use"))
        reply = await llm.complete([{"role": "user", "content": "hi"}], [TOOL])
        reply.tool_calls[0].arguments["items"].append(2)
        self.assertEqual(reply.provider_content[0]["input"], {"items": [1]})

    def test_conversation_never_ends_with_an_assistant_message(self):
        with self.assertRaisesRegex(ValueError, "ends with an assistant message"):
            to_anthropic_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "prefill"}])

    async def test_tool_use_returns_tool_calls_with_parsed_arguments(self):
        llm, _ = stub_llm(message([{"type": "tool_use", "id": "t1", "name": "ping", "input": {"x": 3}}], "tool_use"))
        reply = await llm.complete([{"role": "user", "content": "hi"}], [TOOL])
        self.assertEqual([(c.id, c.name, c.arguments) for c in reply.tool_calls], [("t1", "ping", {"x": 3})])

    async def test_refusal_and_max_tokens_raise_without_retry(self):
        for stop_reason, error, text in [("refusal", LLMRefusalError, "The model declined this request."), ("max_tokens", LLMTruncatedError, "truncated")]:
            with self.subTest(stop_reason=stop_reason):
                llm, requests = stub_llm(message([{"type": "text", "text": "partial"}], stop_reason))
                with self.assertRaisesRegex(error, text):
                    await llm.complete([{"role": "user", "content": "hi"}], [])
                self.assertEqual(len(requests), 1)

    async def test_thinking_and_tool_use_blocks_are_replayed_unchanged(self):
        first = [
            {"type": "thinking", "thinking": "I should ping.", "signature": "sig-123"},
            {"type": "text", "text": "Pinging."},
            {"type": "tool_use", "id": "t1", "name": "ping", "input": {"x": 1}},
        ]
        llm, requests = stub_llm(message(first, "tool_use"), message([{"type": "text", "text": "pong"}]))
        with tempfile.TemporaryDirectory() as tmp:
            index = SessionIndex(tmp)
            registry = ToolRegistry([ToolSpec("ping", "Ping", lambda args: ToolResult("ping", True, "ok"), schema={})])
            loop = AgentLoop(index, PromptBuilder(f"{tmp}/prompts", index, registry), registry, ToolExecutor(registry, index), llm)
            events = [event async for event in loop.stream_events("ping")]
            self.assertEqual(events[-2]["assistant"], "pong")
            replayed = requests[1]["messages"]
            self.assertEqual(replayed[:len(requests[0]["messages"])], requests[0]["messages"])
            self.assertEqual(replayed[-2], {"role": "assistant", "content": first})
            self.assertEqual(replayed[-1]["role"], "user")
            self.assertEqual([block["type"] for block in replayed[-1]["content"]], ["tool_result"])
            self.assertNotIn("sig-123", (index.logs_dir / "loop_history.jsonl").read_text())


class BedrockClientSelectionTests(unittest.TestCase):
    def setUp(self):
        load_agent_config.cache_clear()
        self.addCleanup(load_agent_config.cache_clear)

    def test_build_runtime_selects_bedrock_without_api_key(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, BEDROCK_ENV, clear=True):
            self.assertIsInstance(build_runtime(tmp, adapter_specs=[]).llm, BedrockClaudeLLM)

    def test_other_providers_keep_openai_compatible_client(self):
        for provider in ("openai", "minimax", ""):
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, {"VIMAX_LLM_MODEL_PROVIDER": provider, "VIMAX_LLM_API_KEY": "k"}, clear=True
            ):
                self.assertIsInstance(build_runtime(tmp, adapter_specs=[]).llm, OpenAICompatibleLLM)

    def test_mcp_agent_turn_selects_bedrock_without_api_key(self):
        import asyncio
        from agent_runtime import mcp_agent

        captured = {}

        class FakeLoop:
            def __init__(self, *args):
                captured["llm"] = args[4]

            async def stream_events(self, prompt, **kwargs):
                yield {"type": "done", "assistant": "ok"}

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, BEDROCK_ENV, clear=True), \
                patch.object(mcp_agent, "AgentLoop", FakeLoop), patch.object(mcp_agent, "_ProjectSessionIndex"), \
                patch.object(mcp_agent, "_artifact_tools"), patch.object(mcp_agent, "_DelegatedPrompt"), patch.object(mcp_agent, "ToolExecutor"):
            jobs = SimpleNamespace(workspace=Path(tmp), write=lambda state: None, sessions=SimpleNamespace(create=lambda **kw: {"session_id": "s"}))
            state = {}
            asyncio.run(mcp_agent.run_agent_turn(jobs, state, {"session_id": "", "prompt": "hi"}))
        self.assertEqual(state.get("status"), "succeeded")
        self.assertIsInstance(captured["llm"], BedrockClaudeLLM)


if __name__ == "__main__":
    unittest.main()
