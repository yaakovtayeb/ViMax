from __future__ import annotations

import threading
import time

from aws_bedrock_token_generator import provide_token

TOKEN_MAX_AGE_SECONDS = 600.0

_lock = threading.Lock()
_cache: dict[str, tuple[str, float]] = {}


def bedrock_bearer_token(region: str, *, refresh: bool = False) -> str:
    """Return an in-memory Bedrock bearer token signed with the AWS default credential chain."""
    with _lock:
        cached = _cache.get(region)
        if cached and not refresh and time.monotonic() - cached[1] < TOKEN_MAX_AGE_SECONDS:
            return cached[0]
        token = provide_token(region=region)
        _cache[region] = (token, time.monotonic())
        return token
