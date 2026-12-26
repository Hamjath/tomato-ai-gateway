import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from app.config import get_settings
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.openai_prov import OpenAIProvider
from app.providers.openrouter import OpenRouterProvider
from app.schemas import ChatMessage


def test_gemini_converts_system_and_function_messages(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "gemini_api_key", "test-gemini-key")
    captured: dict[str, Any] = {}

    class ClientStub:
        def __init__(self, api_key: str) -> None:
            captured["api_key"] = api_key

    monkeypatch.setattr("app.providers.gemini.genai.Client", ClientStub)
    provider = GeminiProvider()
    system, contents = provider._build_contents(
        [
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Find order TOM-1001."),
            ChatMessage(
                role="assistant",
                tool_calls=[
                    {
                        "id": "call_lookup",
                        "type": "function",
                        "function": {
                            "name": "lookup_order",
                            "arguments": '{"order_id":"TOM-1001"}',
                        },
                    }
                ],
            ),
            ChatMessage(
                role="tool",
                name="lookup_order",
                content='{"status":"delivered"}',
            ),
        ]
    )

    assert captured["api_key"] == "test-gemini-key"
    assert system == "Be concise."
    assert contents[0].role == "user"
    assert contents[0].parts[0].text == "Find order TOM-1001."
    assert contents[1].role == "model"
    assert contents[1].parts[0].function_call.name == "lookup_order"
    assert contents[1].parts[0].function_call.args == {"order_id": "TOM-1001"}
    assert contents[2].parts[0].function_response.response == {
        "result": '{"status":"delivered"}'
    }


def test_openai_generation_forwards_request_and_maps_response(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "openai_api_key", "test-openai-key")
    captured: dict[str, Any] = {}

    async def create_completion(**request: Any) -> Any:
        captured.update(request)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Ready.", tool_calls=None)
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=4,
                completion_tokens=2,
                total_tokens=6,
            ),
        )

    class ClientStub:
        def __init__(self, **options: Any) -> None:
            captured["client_options"] = options
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=create_completion)
            )

    monkeypatch.setattr("app.providers.openai_prov.AsyncOpenAI", ClientStub)
    provider = OpenAIProvider()
    result = asyncio.run(
        provider.generate(
            messages=[ChatMessage(role="user", content="Say ready.")],
            model="gpt-4.1-mini",
            max_tokens=12,
        )
    )

    assert captured["client_options"]["api_key"] == "test-openai-key"
    assert captured["model"] == "gpt-4.1-mini"
    assert captured["messages"] == [{"role": "user", "content": "Say ready."}]
    assert captured["max_tokens"] == 12
    assert result.provider == "openai"
    assert result.content == "Ready."
    assert result.usage is not None
    assert result.usage.total_tokens == 6


def test_groq_uses_openai_compatible_endpoint_and_tool_model(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "groq_api_key", "test-groq-key")
    captured: dict[str, Any] = {}

    class ClientStub:
        def __init__(self, **options: Any) -> None:
            captured.update(options)

    monkeypatch.setattr("app.providers.groq.AsyncOpenAI", ClientStub)
    provider = GroqProvider()

    assert captured["base_url"] == "https://api.groq.com/openai/v1"
    assert captured["api_key"] == "test-groq-key"
    assert provider.default_model == "openai/gpt-oss-20b"


def test_openrouter_restricts_models_to_free(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "openrouter_api_key", "test-openrouter-key")
    provider = OpenRouterProvider()

    provider._validate_model("openrouter/free")
    provider._validate_model("meta-llama/llama-3.3-70b-instruct:free")
    with pytest.raises(ValueError, match="restricted to free models"):
        provider._validate_model("openai/gpt-4o")
