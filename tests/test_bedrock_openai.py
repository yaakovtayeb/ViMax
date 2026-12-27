import json
import logging
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage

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
    def test_build_llm_uses_derived_base_url_and_token_without_api_key(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GPT_ENV, clear=True):
            llm = build_llm(tmp)
        self.assertIsInstance(llm, OpenAICompatibleLLM)
        self.assertEqual((llm.model, llm.base_url, llm.api_key), ("us.openai.gpt-5.5", BASE_URL, "token-1"))

    async def test_auth_failure_regenerates_token_once(self):
        for statuses, succeeds in [([401], True), ([403], True), ([401, 403], False)]:
            with self.subTest(statuses=statuses):
                bedrock_token._cache.clear()
                self.tokens.issued = 0
                clients = []
                errors = list(statuses)

                async def create(**request):
                    if errors:
                        error = RuntimeError("auth")
                        error.status_code = errors.pop(0)
                        raise error
                    return {"choices": [{"message": {"content": "ok", "tool_calls": []}}]}

                def make_client(api_key, **kwargs):
                    clients.append(SimpleNamespace(api_key=api_key, chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=create)))))
                    return clients[-1]

                with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GPT_ENV, clear=True), \
                        patch("agent_runtime.llm.AsyncOpenAI", side_effect=make_client):
                    llm = build_llm(tmp)
                    if succeeds:
                        self.assertEqual((await llm.complete([], [])).text, "ok")
                        self.assertEqual(llm.api_key, "token-2")
                    else:
                        with self.assertRaisesRegex(RuntimeError, "auth"):
                            await llm.complete([], [])
                calls = sum(c.chat.completions.create.await_count for c in clients)
                self.assertEqual(calls, 2)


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

    async def test_storyboard_structured_output_uses_prompt_parser_on_claude(self):
        from agents.storyboard_artist import StoryboardArtist

        shot = {"idx": 0, "is_last": True, "cam_idx": 0, "visual_desc": "A lighthouse.", "audio_desc": "Waves."}
        model = ChatBedrockConverse(model="us.anthropic.claude-sonnet-5-6", region_name="eu-west-1")
        reply = AIMessage(content=[{"type": "reasoning_content", "reasoning_content": {"text": "hm"}}, {"type": "text", "text": json.dumps({"storyboard": [shot]})}])
        with patch.object(ChatBedrockConverse, "ainvoke", AsyncMock(return_value=reply)) as ainvoke, \
                patch.object(ChatBedrockConverse, "with_structured_output", side_effect=AssertionError("forced tool choice")), \
                patch.object(ChatBedrockConverse, "bind_tools", side_effect=AssertionError("forced tool choice")):
            storyboard = await StoryboardArtist(model).design_storyboard("A lighthouse at night.", [])
        self.assertEqual([s.model_dump() for s in storyboard], [shot])
        self.assertIn("storyboard", str(ainvoke.await_args.args[0]))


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
