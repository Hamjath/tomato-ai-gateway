from openai import AsyncOpenAI

from app.config import get_settings
from app.providers.openai_prov import OpenAIProvider


class GroqProvider(OpenAIProvider):
    name = "groq"

    def __init__(self) -> None:
        settings = get_settings()
        self.default_model = settings.groq_model
        self.client = AsyncOpenAI(
            api_key=settings.groq_api_key,
            base_url="https://api.groq.com/openai/v1",
        )
