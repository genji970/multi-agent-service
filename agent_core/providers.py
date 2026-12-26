"""Both providers implement Chat Completions, with independent credentials."""

import os

from .gateway import OpenAIGateway
from .settings import settings


def make_gateway(key=""):
    if settings.MODEL_PROVIDER == "local":
        # The SDK requires a nonempty key even for an unauthenticated server.
        api_key = os.getenv("SGLANG_API_KEY") or "local"
    else:
        api_key = key or os.getenv("OPENAI_API_KEY", "")
    return OpenAIGateway(
        api_key=api_key,
        model=settings.model,
        base_url=settings.endpoint,
        timeout=settings.MODEL_TIMEOUT_SECONDS,
    )
