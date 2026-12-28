import json
import os
import tempfile
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI, OpenAI
from openai.types.responses import Response

from agent_runtime import bedrock_token
from agent_runtime.config import bedrock_uses_responses_api, load_agent_config
from agent_runtime.llm import BedrockResponsesLLM, LLMRefusalError, LLMTruncatedError, OpenAICompatibleLLM, build_llm
from agent_runtime.loop import AgentLoop
from agent_runtime.models import ToolResult
from agent_runtime.prompts import PromptBuilder
from agent_runtime.session_index import SessionIndex
from agent_runtime.tool_executor import ToolExecutor
from agent_runtime.tools import ToolRegistry, ToolSpec

BASE_URL = "https://bedrock-runtime.eu-west-1.amazonaws.com/openai/v1"
ASTRA = "global.openai.gpt-6.3-astra"
ASTRA_ENV = {"VIMAX_LLM_MODEL_PROVIDER": "bedrock", "VIMAX_LLM_MODEL": ASTRA, "VIMAX_LLM_REGION": "eu-west-1", "VIMAX_LLM_EFFORT": "xhigh"}
GPT_ENV = {**ASTRA_ENV, "VIMAX_LLM_MODEL": "us.openai.gpt-5.5"}
TOOL = {"type": "function", "function": {"name": "ping", "description": "Ping", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}}
REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque-1"}


def call(call_id, x):
    return {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": "ping", "arguments": json.dumps({"x": x}), "status": "completed"}


def text(value):
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": value, "annotations": []}]}


def response(output, status="completed", reason=None):
    return Response.model_validate({
        "id": "resp_1", "object": "response", "created_at": 0, "model": ASTRA, "status": status, "output": output,
        "incomplete_details": {"reason": reason} if reason else None, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
    })


def stub_llm(*responses):
    llm = BedrockResponsesLLM(ASTRA, BASE_URL, lambda refresh=False: "token", "high", 4096)
    requests = []

    async def create(**request):
        requests.append(deepcopy(request))
        return responses[len(requests) - 1]

    llm.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return llm, requests


class AstraRoutingTests(unittest.TestCase):
    def test_only_gpt6_astra_ids_use_responses(self):
        for model in (ASTRA, "global.openai.gpt-6.2-astra", "openai.gpt-6.3-astra"):
            self.assertTrue(bedrock_uses_responses_api(model), model)
        for model in ("us.openai.gpt-5.5", "us.anthropic.claude-sonnet-5-6", "global.openai.gpt-6.3", "openai/gpt-6.3-astra"):
            self.assertFalse(bedrock_uses_responses_api(model), model)


class AstraTranslationTests(unittest.IsolatedAsyncioTestCase):
    async def test_history_with_parallel_calls_becomes_responses_input(self):
        history = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": [{"type": "text", "text": "Look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "ping", "arguments": '{"x": 1}'}},
                {"id": "b", "type": "function", "function": {"name": "ping", "arguments": '{"x": 2}'}},
            ]},
            {"role": "tool", "tool_call_id": "a", "name": "ping", "content": "one"},
            {"role": "tool", "tool_call_id": "b", "name": "ping", "content": "two"},
        ]
        llm, requests = stub_llm(response([text("done")]))
        reply = await llm.complete(history, [TOOL])
        self.assertEqual(reply.text, "done")
        self.assertEqual(requests[0], {
            "model": ASTRA, "instructions": "Be brief.", "reasoning": {"effort": "high"}, "max_output_tokens": 4096,
            "store": False, "include": ["reasoning.encrypted_content"], "tool_choice": "auto",
            "tools": [{"type": "function", "name": "ping", "description": "Ping", "parameters": TOOL["function"]["parameters"], "strict": False}],
            "input": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": [{"type": "input_text", "text": "Look"},
                                             {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "auto"}]},
                {"type": "function_call", "call_id": "a", "name": "ping", "arguments": '{"x": 1}'},
                {"type": "function_call", "call_id": "b", "name": "ping", "arguments": '{"x": 2}'},
                {"type": "function_call_output", "call_id": "a", "output": "one"},
                {"type": "function_call_output", "call_id": "b", "output": "two"},
            ],
        })

    async def test_parallel_calls_are_parsed_and_kept_with_reasoning(self):
        llm, _ = stub_llm(response([REASONING, call("a", 1), call("b", 2)]))
        reply = await llm.complete([{"role": "user", "content": "go"}], [TOOL])
        self.assertEqual([(c.id, c.name, c.arguments) for c in reply.tool_calls], [("a", "ping", {"x": 1}), ("b", "ping", {"x": 2})])
        self.assertEqual(reply.provider_content, [REASONING, call("a", 1), call("b", 2)])

    async def test_truncation_and_refusal_fail_the_turn(self):
        llm, _ = stub_llm(response([REASONING], "incomplete", "max_output_tokens"))
        with self.assertRaises(LLMTruncatedError):
            await llm.complete([{"role": "user", "content": "go"}], [])
        refusal = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "refusal", "refusal": "no"}]}
        for reply in (response([refusal]), response([], "incomplete", "content_filter")):
            llm, _ = stub_llm(reply)
            with self.subTest(reply=reply.status), self.assertRaises(LLMRefusalError):
                await llm.complete([{"role": "user", "content": "go"}], [])

    async def test_loop_replays_reasoning_and_calls_unchanged_in_order(self):
        first = [REASONING, call("a", 1), call("b", 2)]
        llm, requests = stub_llm(response(first), response([text("pong")]))
        with tempfile.TemporaryDirectory() as tmp:
            index = SessionIndex(tmp)
            registry = ToolRegistry([ToolSpec("ping", "Ping", lambda args: ToolResult("ping", True, "ok"), schema={})])
            loop = AgentLoop(index, PromptBuilder(f"{tmp}/prompts", index, registry), registry, ToolExecutor(registry, index), llm)
            events = [event async for event in loop.stream_events("ping")]
        self.assertEqual(events[-2]["assistant"], "pong")
        sent, before = requests[1]["input"], requests[0]["input"]
        self.assertEqual(sent[:len(before)], before)
        outputs = [{"type": "function_call_output", "call_id": c, "output": json.dumps(ToolResult("ping", True, "ok").as_dict(), ensure_ascii=False)} for c in "ab"]
        self.assertEqual(sent[len(before):], first + outputs)


class AstraEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        load_agent_config.cache_clear()
        bedrock_token._cache.clear()
        self.addCleanup(load_agent_config.cache_clear)
        self.addCleanup(bedrock_token._cache.clear)
        self.tokens = 0

        def provide(region):
            self.tokens += 1
            return f"token-{self.tokens}"

        token_patch = patch.object(bedrock_token, "provide_token", side_effect=provide)
        token_patch.start()
        self.addCleanup(token_patch.stop)

    async def send(self, env, statuses=()):
        statuses, seen = list(statuses), []

        def respond(request):
            seen.append((str(request.url), request.headers["authorization"], json.loads(request.content)))
            status = statuses.pop(0) if statuses else 200
            if status != 200:
                return httpx.Response(status, json={"error": {"message": "expired"}})
            if request.url.path.endswith("/responses"):
                return httpx.Response(200, json=response([text("ok")]).model_dump(mode="json"))
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok", "tool_calls": []}}]})

        def client(**kwargs):
            return AsyncOpenAI(**kwargs, max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, env, clear=True), patch("agent_runtime.llm.AsyncOpenAI", side_effect=client):
            reply = await build_llm(tmp).complete([{"role": "user", "content": "hi"}], [TOOL])
        self.assertEqual(reply.text, "ok")
        return seen

    async def test_astra_goes_to_responses_with_configured_effort(self):
        [(url, auth, body)] = await self.send(ASTRA_ENV)
        self.assertEqual((url, auth), (BASE_URL + "/responses", "Bearer token-1"))
        self.assertEqual((body["reasoning"], body["store"], body["max_output_tokens"]), ({"effort": "xhigh"}, False, 16384))
        self.assertNotIn("reasoning_effort", body)

    async def test_astra_auth_failure_refreshes_the_token_once(self):
        seen = await self.send(ASTRA_ENV, [401])
        self.assertEqual([auth for _, auth, _ in seen], ["Bearer token-1", "Bearer token-2"])

    async def test_gpt55_stays_on_chat_completions_without_effort(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GPT_ENV, clear=True):
            self.assertIs(type(build_llm(tmp)), OpenAICompatibleLLM)
        [(url, _, body)] = await self.send(GPT_ENV)
        self.assertEqual(url, BASE_URL + "/chat/completions")
        self.assertFalse({"reasoning", "reasoning_effort"} & body.keys())

    def test_pi_payload_marks_astra_for_responses_with_effort(self):
        from agent_runtime import experimental

        with patch.dict(os.environ, ASTRA_ENV, clear=True):
            astra = experimental._chat_model_payload()
        with patch.dict(os.environ, GPT_ENV, clear=True):
            gpt = experimental._chat_model_payload()
        self.assertEqual({k: astra[k] for k in ("responses", "effort", "maxTokens", "baseUrl")}, {"responses": True, "effort": "xhigh", "maxTokens": 16384, "baseUrl": BASE_URL})
        self.assertFalse({"responses", "effort", "maxTokens"} & gpt.keys())


class AstraCrewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        load_agent_config.cache_clear()
        self.addCleanup(load_agent_config.cache_clear)

    def astra_model(self, reply, env=ASTRA_ENV):
        from agent_runtime.vimax_adapters import _build_chat_model

        requests = []

        def respond(request):
            requests.append((str(request.url), json.loads(request.content)))
            return httpx.Response(200, json=response([REASONING, text(reply)]).model_dump(mode="json"))

        with patch.dict(os.environ, env, clear=True):
            model = _build_chat_model()
        model.root_async_client = AsyncOpenAI(api_key="t", base_url=BASE_URL, http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
        model.root_client = OpenAI(api_key="t", base_url=BASE_URL, http_client=httpx.Client(transport=httpx.MockTransport(respond)))
        return model, requests

    def test_only_astra_crew_model_uses_responses_with_effort(self):
        from agent_runtime.vimax_adapters import _build_chat_model

        with patch.dict(os.environ, ASTRA_ENV, clear=True):
            model = _build_chat_model()
        self.assertEqual((model.use_responses_api, model.reasoning, model.store, model.openai_api_base),
                         (True, {"effort": "xhigh"}, False, BASE_URL))
        calls = []
        with patch.dict(os.environ, GPT_ENV, clear=True), patch("agent_runtime.vimax_adapters.init_chat_model", lambda **kw: calls.append(kw)):
            _build_chat_model()
        self.assertFalse({"use_responses_api", "reasoning"} & calls[0].keys())

    async def test_storyboard_structured_output_parses_on_astra(self):
        from agents.storyboard_artist import StoryboardArtist

        shot = {"idx": 0, "is_last": True, "cam_idx": 0, "visual_desc": "A lighthouse.", "audio_desc": "Waves."}
        model, requests = self.astra_model(json.dumps({"storyboard": [shot]}))
        storyboard = await StoryboardArtist(model).design_storyboard("A lighthouse at night.", [])
        self.assertEqual([s.model_dump() for s in storyboard], [shot])
        self.assertEqual({(url, body["reasoning"]["effort"]) for url, body in requests}, {(BASE_URL + "/responses", "xhigh")})

    async def test_astra_crew_replies_are_plain_text(self):
        from agents.screenwriter import Screenwriter

        model, _ = self.astra_model("A keeper tends the light.")
        self.assertEqual(await Screenwriter(model).develop_story("lighthouse"), "A keeper tends the light.")
        self.assertEqual(model.invoke("lighthouse").content, "A keeper tends the light.")


if __name__ == "__main__":
    unittest.main()
