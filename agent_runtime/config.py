from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from utils.image_selection import image_candidate_count_from_config

DEFAULT_LLM_MODEL = "gpt-6.3-astra"
DEFAULT_LLM_MODEL_PROVIDER = "openai"
DEFAULT_NARRATIVE_MAX_TOKENS = 16_384
DEFAULT_LLM_BASE_URL = "https://yunwu.ai/v1"
DEFAULT_LLM_REGION = "us-west-2"
DEFAULT_LLM_EFFORT = "medium"
LLM_EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_IMAGE_MODEL = "gemini-3.1-flash-image-preview"
DEFAULT_IMAGE_BASE_URL = "https://yunwu.ai"
DEFAULT_SAGEMAKER_IMAGE_MODEL = "black-forest-labs/FLUX.2-klein-4B"
DEFAULT_SAGEMAKER_REGION = "us-east-1"
DEFAULT_VIDEO_MODEL = "veo3.1-fast"
DEFAULT_VIDEO_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_MODEL_PROVIDER = "openai"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


@lru_cache(maxsize=4)
def load_agent_config(workspace_root: str | Path = ".") -> dict[str, Any]:
    path = Path(workspace_root).resolve() / "configs" / "agent.local.yaml"
    if not path.exists():
        # Only new workspaces inherit the template; keep existing private provider/key pairs intact.
        path = Path(__file__).resolve().parents[1] / "configs" / "agent.example.yaml"
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise RuntimeError(f"Invalid configs/agent.local.yaml: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("configs/agent.local.yaml must be a YAML mapping")
    return payload


def config_value(section: str, key: str, env_names: list[str], default: str = "", workspace_root: str | Path = ".") -> str:
    for env_name in env_names:
        value = os.environ.get(env_name)
        if value:
            return value
    section_payload = load_agent_config(workspace_root).get(section, {})
    if isinstance(section_payload, dict):
        value = section_payload.get(key)
        if isinstance(value, str) and value:
            return value
    return default


def llm_model(workspace_root: str | Path = ".") -> str:
    default = DEFAULT_LLM_MODEL
    if api_provider_from_base_url(llm_base_url(workspace_root)) == "openrouter":
        default = "openai/" + default
    return config_value("llm", "model", ["VIMAX_LLM_MODEL"], default, workspace_root)


def narrative_max_tokens(workspace_root: str | Path = ".") -> int:
    raw = os.environ.get("VIMAX_NARRATIVE_MAX_TOKENS")
    if raw is None:
        section = load_agent_config(workspace_root).get("llm", {})
        raw = section.get("max_completion_tokens") if isinstance(section, dict) else None
    if not isinstance(raw, (str, int)) or isinstance(raw, bool):
        return DEFAULT_NARRATIVE_MAX_TOKENS
    try:
        return max(256, int(raw))
    except ValueError:
        return DEFAULT_NARRATIVE_MAX_TOKENS


def llm_model_provider(workspace_root: str | Path = ".") -> str:
    return config_value("llm", "model_provider", ["VIMAX_LLM_MODEL_PROVIDER"], DEFAULT_LLM_MODEL_PROVIDER, workspace_root)


def llm_base_url(workspace_root: str | Path = ".") -> str:
    return config_value("llm", "base_url", ["VIMAX_LLM_BASE_URL"], DEFAULT_LLM_BASE_URL, workspace_root)


def llm_api_key(workspace_root: str | Path = ".") -> str:
    return config_value("llm", "api_key", ["VIMAX_LLM_API_KEY", "VIMAX_API_KEY"], "", workspace_root)


def is_bedrock(workspace_root: str | Path = ".") -> bool:
    return llm_model_provider(workspace_root).strip().lower() == "bedrock"


def llm_region(workspace_root: str | Path = ".") -> str:
    return config_value("llm", "region", ["VIMAX_LLM_REGION"], DEFAULT_LLM_REGION, workspace_root)


def llm_effort(workspace_root: str | Path = ".") -> str:
    effort = config_value("llm", "effort", ["VIMAX_LLM_EFFORT"], DEFAULT_LLM_EFFORT, workspace_root).strip().lower()
    if effort not in LLM_EFFORTS:
        raise RuntimeError(f"Invalid llm.effort {effort!r}; expected one of: {', '.join(LLM_EFFORTS)}")
    return effort


def bedrock_model_family(model: str) -> str:
    model = model.strip().lower()
    for family in ("anthropic", "openai"):
        if f".{family}." in model or model.startswith(f"{family}."):
            return family
    raise RuntimeError(f"Unsupported Bedrock model {model!r}; llm.model must be an Anthropic (*.anthropic.*) or OpenAI (*.openai.*) model ID")


def bedrock_uses_responses_api(model: str) -> bool:
    """GPT-6.x Astra on Bedrock can only call tools through the Responses API."""
    return re.fullmatch(r"(?:[a-z0-9-]+\.)?openai\.gpt-6\.\d+-astra", model.strip().lower()) is not None


def bedrock_openai_base_url(region: str) -> str:
    return f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"


def image_provider(workspace_root: str | Path = ".") -> str:
    """Explicit image provider; empty means infer it from image.base_url."""
    return config_value("image", "provider", ["VIMAX_IMAGE_PROVIDER"], "", workspace_root).strip().lower()


def image_model(workspace_root: str | Path = ".") -> str:
    if image_provider(workspace_root) == "sagemaker":
        # image.model belongs to the base_url providers (the template ships one), and the endpoint rejects any other model.
        return os.environ.get("VIMAX_IMAGE_MODEL") or DEFAULT_SAGEMAKER_IMAGE_MODEL
    return config_value("image", "model", ["VIMAX_IMAGE_MODEL"], DEFAULT_IMAGE_MODEL, workspace_root)


def image_endpoint_name(workspace_root: str | Path = ".") -> str:
    return config_value("image", "endpoint_name", ["VIMAX_IMAGE_ENDPOINT_NAME"], "", workspace_root)


def image_region(workspace_root: str | Path = ".") -> str:
    return config_value("image", "region", ["VIMAX_IMAGE_REGION"], DEFAULT_SAGEMAKER_REGION, workspace_root)


def image_base_url(workspace_root: str | Path = ".") -> str:
    return config_value("image", "base_url", ["VIMAX_IMAGE_BASE_URL"], DEFAULT_IMAGE_BASE_URL, workspace_root)


def image_api_key(workspace_root: str | Path = ".") -> str:
    return config_value("image", "api_key", ["VIMAX_IMAGE_API_KEY", "VIMAX_LLM_API_KEY", "VIMAX_API_KEY"], llm_api_key(workspace_root), workspace_root)


def image_num_candidates(workspace_root: str | Path = ".") -> int:
    return image_candidate_count_from_config(load_agent_config(workspace_root))



def embedding_model(workspace_root: str | Path = ".") -> str:
    return config_value("embedding", "model", ["VIMAX_EMBEDDING_MODEL"], DEFAULT_EMBEDDING_MODEL, workspace_root)


def embedding_model_provider(workspace_root: str | Path = ".") -> str:
    return config_value("embedding", "model_provider", ["VIMAX_EMBEDDING_MODEL_PROVIDER"], DEFAULT_EMBEDDING_MODEL_PROVIDER, workspace_root)


def embedding_base_url(workspace_root: str | Path = ".") -> str:
    return config_value("embedding", "base_url", ["VIMAX_EMBEDDING_BASE_URL"], "", workspace_root)


def embedding_api_key(workspace_root: str | Path = ".") -> str:
    return config_value("embedding", "api_key", ["VIMAX_EMBEDDING_API_KEY"], "", workspace_root)


def reranker_model(workspace_root: str | Path = ".") -> str:
    return config_value("reranker", "model", ["VIMAX_RERANKER_MODEL"], DEFAULT_RERANKER_MODEL, workspace_root)


def reranker_base_url(workspace_root: str | Path = ".") -> str:
    return config_value("reranker", "base_url", ["VIMAX_RERANKER_BASE_URL"], "", workspace_root)


def reranker_api_key(workspace_root: str | Path = ".") -> str:
    return config_value("reranker", "api_key", ["VIMAX_RERANKER_API_KEY"], "", workspace_root)


def video_model(workspace_root: str | Path = ".") -> str:
    return config_value("video", "model", ["VIMAX_VIDEO_MODEL"], DEFAULT_VIDEO_MODEL, workspace_root)


def video_base_url(workspace_root: str | Path = ".") -> str:
    return config_value("video", "base_url", ["VIMAX_VIDEO_BASE_URL"], DEFAULT_VIDEO_BASE_URL, workspace_root)


def video_api_key(workspace_root: str | Path = ".") -> str:
    return config_value("video", "api_key", ["VIMAX_VIDEO_API_KEY", "VIMAX_LLM_API_KEY", "VIMAX_API_KEY"], llm_api_key(workspace_root), workspace_root)


def api_provider_from_base_url(base_url: str) -> str:
    normalized = base_url.strip().lower()
    if normalized.rstrip("/") in {"https://generativelanguage.googleapis.com", "https://generativelanguage.googleapis.com/v1beta"}:
        return "google"
    if "openrouter.ai" in normalized:
        return "openrouter"
    if "yunwu.ai" in normalized:
        return "yunwu"
    return ""


def video_provider(workspace_root: str | Path = ".") -> str:
    """Infer the video API relay/provider from video.base_url.

    This is not a model provider setting. OpenRouter/Yunwu are transport/API
    gateways here, so users should configure base_url and let the adapter pick
    the matching implementation.
    """
    return api_provider_from_base_url(video_base_url(workspace_root))
