from __future__ import annotations

from xiaobrain.config import Settings
from xiaobrain.llm.base import LLM, ChatMessage, LLMError, LLMRefused, SystemBlock

__all__ = ["LLM", "ChatMessage", "LLMError", "LLMRefused", "SystemBlock", "get_llm"]


def get_llm(settings: Settings) -> LLM:
    """Build the backend for ``settings.provider``.

    Backends are imported lazily so only the chosen provider's SDK is loaded.
    """
    if settings.provider == "claude":
        from xiaobrain.llm.claude import ClaudeLLM

        return ClaudeLLM(settings)
    from xiaobrain.llm.openai import OpenAILLM

    return OpenAILLM(settings)
