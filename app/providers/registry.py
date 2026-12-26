from functools import lru_cache

from app.config import get_settings
from app.providers.base import BaseProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.openai_prov import OpenAIProvider
from app.providers.openrouter import OpenRouterProvider


@lru_cache(maxsize=1)
def _get_providers() -> dict[str, BaseProvider]:
    settings = get_settings()
    providers: dict[str, BaseProvider] = {}
    if settings.gemini_api_key:
        providers["gemini"] = GeminiProvider()
    if settings.groq_api_key:
        providers["groq"] = GroqProvider()
    if settings.openai_api_key:
        providers["openai"] = OpenAIProvider()
    if settings.openrouter_api_key:
        providers["openrouter"] = OpenRouterProvider()
    return providers


async def close_provider_clients() -> None:
    cache_info = getattr(_get_providers, "cache_info", None)
    if cache_info is None or cache_info().currsize == 0:
        return
    for provider in _get_providers().values():
        close = getattr(provider, "aclose", None)
        if close is not None:
            await close()
    _get_providers.cache_clear()