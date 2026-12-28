from __future__ import annotations

from typing import Any

from langchain_aws import ChatBedrockConverse
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI


def _plain_text(result: ChatResult) -> ChatResult:
    result.generations = [
        ChatGeneration(message=generation.message.model_copy(update={"content": generation.message.text}), generation_info=generation.generation_info)
        for generation in result.generations
    ]
    return result


class ClaudeBedrockChat(ChatBedrockConverse):
    """Converse chat model whose replies are plain text; crew callers expect string content, not thinking blocks."""

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        return _plain_text(super()._generate(*args, **kwargs))


class AstraBedrockChat(ChatOpenAI):
    """Responses API chat model whose replies are plain text; crew callers expect string content, not reasoning items."""

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        return _plain_text(super()._generate(*args, **kwargs))

    async def _agenerate(self, *args: Any, **kwargs: Any) -> ChatResult:
        return _plain_text(await super()._agenerate(*args, **kwargs))
