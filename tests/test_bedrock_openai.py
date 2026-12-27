import json
import logging
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

from langchain_aws import ChatBedrockConverse

from agent_runtime import bedrock_token
from agent_runtime.config import bedrock_model_family, load_agent_config
from agent_runtime.llm import OpenAICompatibleLLM, build_llm

BASE_URL = "https://bedrock-runtime.eu-west-1.amazonaws.com/openai/v1"
GPT_ENV = {"VIMAX_LLM_MODEL_PROVIDER": "bedrock", "VIMAX_LLM_MODEL": "us.openai.gpt-5.5", "VIMAX_LLM_REGION": "eu-west-1"}
CLAUDE_ENV = {**GPT_ENV, "VIMAX_LLM_MODEL": "us.anthropic.claude-sonnet-5-6"}


class FakeTokens:
    def __init__(self):
        self.issued = 0

    def __call__(self, region):
        self.issued += 1
        return f"token-{self.issued}"


class BedrockTestCase(unittest.TestCase):
    def setUp(self):
        load_agent_config.cache_clear()
        bedrock_token._cache.clear()
        self.addCleanup(load_agent_config.cache_clear)
        self.addCleanup(bedrock_token._cache.clear)
        self.tokens = FakeTokens()
        token_patch = patch.object(bedrock_token, "provide_token", side_effect=lambda region: self.tokens(region))
        token_patch.start()
        self.addCleanup(token_patch.stop)


class BedrockModelFamilyTests(unittest.TestCase):
    def test_family_comes_from_model_id(self):
        for model, family in [("us.anthropic.claude-opus-5-5", "anthropic"), ("anthropic.claude-sonnet-5-6", "anthropic"),
                              ("us.openai.gpt-5.5", "openai"), ("openai.gpt-5.5", "openai")]:
            self.assertEqual(bedrock_model_family(model), family)
        with self.assertRaisesRegex(RuntimeError, r"Anthropic \(\*\.anthropic\.\*\) or OpenAI \(\*\.openai\.\*\)"):
            bedrock_model_family("us.meta.llama-5")


class BedrockTokenTests(BedrockTestCase):
    def test_token_is_cached_and_regenerated_after_ten_minutes(self):
        clock = [1000.0]
        with patch.object(bedrock_token.time, "monotonic", lambda: clock[0]):
            self.assertEqual(bedrock_token.bedrock_bearer_token("eu-west-1"), "token-1")
            clock[0] += 599
            self.assertEqual(bedrock_token.bedrock_bearer_token("eu-west-1"), "token-1")
            clock[0] += 2
            self.assertEqual(bedrock_token.bedrock_bearer_token("eu-west-1"), "token-2")
            self.assertEqual(bedrock_token.bedrock_bearer_token("eu-west-1", refresh=True), "token-3")


class BedrockOpenAIClientTests(BedrockTestCase, unittest.IsolatedAsyncioTestCase):
    async def run_requests(self, statuses, calls=1, clock=None):
        seen = []

        def respond(request):
            seen.append((str(request.url), request.headers["authorization"]))
            status = statuses.pop(0) if statuses else 200
            body = {"error": {"message": "expired"}} if status != 200 else {"choices": [{"message": {"content": "ok", "tool_calls": []}}]}
            return httpx.Response(status, json=body)

        def client(**kwargs):
            return AsyncOpenAI(**kwargs, max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GPT_ENV, clear=True), patch("agent_runtime.llm.AsyncOpenAI", side_effect=client):
            llm = build_llm(tmp)
            self.assertIsInstance(llm, OpenAICompatibleLLM)
            for _ in range(calls):
                await llm.complete([], [])
                if clock:
                    clock[0] += 601
        return seen

    async def test_requests_use_derived_base_url_and_token_without_api_key(self):
        clock = [1000.0]
        with patch.object(bedrock_token.time, "monotonic", lambda: clock[0]):
            seen = await self.run_requests([], calls=2, clock=clock)
        self.assertEqual(seen, [(BASE_URL + "/chat/completions", "Bearer token-1"), (BASE_URL + "/chat/completions", "Bearer token-2")])

    async def test_auth_failure_regenerates_token_once(self):
        for status in (401, 403):
            with self.subTest(status=status):
                bedrock_token._cache.clear()
                self.tokens.issued = 0
                seen = await self.run_requests([status])
                self.assertEqual([auth for _, auth in seen], ["Bearer token-1", "Bearer token-2"])
        bedrock_token._cache.clear()
        self.tokens.issued = 0
        with self.assertRaises(Exception) as caught:
            await self.run_requests([401, 403])
        self.assertEqual(caught.exception.status_code, 403)
        self.assertEqual(self.tokens.issued, 2)


class BedrockCrewTests(BedrockTestCase, unittest.IsolatedAsyncioTestCase):
    def test_gpt_chat_model_gets_derived_base_url_and_token(self):
        calls = []
        with patch.dict(os.environ, GPT_ENV, clear=True), patch("agent_runtime.vimax_adapters.init_chat_model", lambda **kw: calls.append(kw)):
            from agent_runtime.vimax_adapters import _build_chat_model
            _build_chat_model()
        self.assertEqual((calls[0]["model_provider"], calls[0]["base_url"]), ("openai", BASE_URL))
        self.assertEqual(calls[0]["api_key"](), "token-1")

    def test_claude_chat_model_uses_bedrock_runtime_without_key_or_sampling(self):
        with patch.dict(os.environ, {**CLAUDE_ENV, "VIMAX_LLM_EFFORT": "low"}, clear=True):
            from agent_runtime.vimax_adapters import _build_chat_model
            model = _build_chat_model()
        self.assertIsInstance(model, ChatBedrockConverse)
        self.assertEqual((model.model_id, model.region_name, model.temperature), ("us.anthropic.claude-sonnet-5-6", "eu-west-1", None))
        self.assertEqual(model.additional_model_request_fields, {"output_config": {"effort": "low"}})

    def claude_model(self, text):
        from agent_runtime.vimax_adapters import _build_chat_model

        requests = []

        def converse(**request):
            requests.append(request)
            content = [{"reasoningContent": {"reasoningText": {"text": "thinking", "signature": "sig"}}}, {"text": text}]
            return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": "end_turn",
                    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}

        with patch.dict(os.environ, CLAUDE_ENV, clear=True):
            model = _build_chat_model()
        model.client = SimpleNamespace(converse=converse)
        return model, requests

    async def test_storyboard_structured_output_uses_prompt_parser_on_claude(self):
        from agents.storyboard_artist import StoryboardArtist

        shot = {"idx": 0, "is_last": True, "cam_idx": 0, "visual_desc": "A lighthouse.", "audio_desc": "Waves."}
        model, requests = self.claude_model(json.dumps({"storyboard": [shot]}))
        storyboard = await StoryboardArtist(model).design_storyboard("A lighthouse at night.", [])
        self.assertEqual([s.model_dump() for s in storyboard], [shot])
        self.assertEqual(len(requests), 1)
        self.assertNotIn("toolConfig", requests[0])
        self.assertNotIn("temperature", requests[0]["inferenceConfig"])

    async def test_claude_crew_replies_are_plain_text(self):
        from agents.screenwriter import Screenwriter

        model, _ = self.claude_model("A keeper tends the light.")
        self.assertEqual(await Screenwriter(model).develop_story("lighthouse"), "A keeper tends the light.")


class BedrockPiPayloadTests(BedrockTestCase):
    def test_begin_payload_carries_base_url_and_fresh_token_but_logs_none(self):
        from agent_runtime import experimental

        with patch.dict(os.environ, GPT_ENV, clear=True), self.assertLogs(level=logging.DEBUG) as logs:
            logging.getLogger().debug("begin")
            first = experimental._chat_model_payload()
            second = experimental._chat_model_payload()
        self.assertEqual((first["baseUrl"], first["apiKey"], second["apiKey"]), (BASE_URL, "token-1", "token-2"))
        self.assertEqual((first["provider"], first["family"]), ("bedrock", "openai"))
        self.assertFalse(any("token-" in line for line in logs.output))

    def test_claude_begin_payload_sends_region_and_effort_without_key(self):
        from agent_runtime import experimental

        with patch.dict(os.environ, CLAUDE_ENV, clear=True):
            payload = experimental._chat_model_payload()
        self.assertEqual({k: payload[k] for k in ("provider", "family", "region", "effort")},
                         {"provider": "bedrock", "family": "anthropic", "region": "eu-west-1", "effort": "medium"})
        self.assertNotIn("apiKey", payload)
        self.assertEqual(self.tokens.issued, 0)


if __name__ == "__main__":
    unittest.main()
