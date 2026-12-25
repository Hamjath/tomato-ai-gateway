from openai import AsyncOpenAI

from app.config import get_settings
from app.providers.openai_prov import OpenAIProvider


class OpenRouterProvider(OpenAIProvider):
    name = "openrouter"

    def __init__(self) -> None:
        settings = get_settings()
        self.default_model = settings.openrouter_model
        self.client = AsyncOpenAI(
            api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
        )

    def _validate_model(self, model: str) -> None:
        if model.casefold() != "openrouter/free" and not model.casefold().endswith(":free"):
            raise ValueError("OpenRouter provider is restricted to free models")
