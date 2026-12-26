from fastapi.testclient import TestClient
from app.main import app
from app.providers.base import BaseProvider
from app.routes import chat as chat_routes
from app.schemas import ChatMessage, ChatResponse
from app.config import get_settings

client = TestClient(app)


class DummyProvider(BaseProvider):
    name = "gemini"

    async def generate(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
    ) -> ChatResponse:
        return ChatResponse(
            request_id=request_id,
            provider=self.name,
            model=model or "gemini-3.5-flash-lite",
            content=f"echo: {messages[-1].content}",
        )

    async def stream(self, messages, model=None, temperature=0.7, request_id=""):
        yield "echo"


def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(get_settings(), "groq_api_key", "test-groq-key")
    monkeypatch.setattr(get_settings(), "openrouter_api_key", "test-openrouter-key")
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["providers"]["groq"] is True
    assert response.json()["providers"]["openrouter"] is True


def test_chat_endpoint_with_mock(monkeypatch):
    monkeypatch.setattr(
        chat_routes,
        "_get_providers",
        lambda: {"gemini": DummyProvider()},
    )

    response = client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "provider": "gemini",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "gemini"
    assert data["content"] == "echo: hello"
    assert "X-Request-ID" in response.headers