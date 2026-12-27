from __future__ import annotations

from typing import Any

from langchain_aws import ChatBedrockConverse
from langchain_core.outputs import ChatGeneration, ChatResult


class ClaudeBedrockChat(ChatBedrockConverse):
    """Converse chat model whose replies are plain text; crew callers expect string content, not thinking blocks."""

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        result = super()._generate(*args, **kwargs)
        result.generations = [
            ChatGeneration(message=generation.message.model_copy(update={"content": generation.message.text}), generation_info=generation.generation_info)
            for generation in result.generations
        ]
        return result
