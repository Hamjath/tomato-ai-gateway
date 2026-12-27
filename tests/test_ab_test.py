from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import get_settings
from app.middleware.logging import RequestLoggingMiddleware
from app.platform.store import Team
from app.providers.base import BaseProvider
from app.routes import gateway as gateway_routes
from app.routes.gateway import router as gateway_router
from app.routes.platform import get_authenticated_team, get_platform_store
from app.schemas import ChatMessage, ChatResponse


class EchoProvider(BaseProvider):
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    async def generate(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        **options: Any,
    ) -> ChatResponse:
        self.calls += 1
        return ChatResponse(
            request_id=request_id,
            provider=self.name,
            model=model or "test-model",
            content=f"{self.name} response",
            usage={"input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        **options: Any,
    ) -> AsyncIterator[str | dict[str, Any]]:
        self.calls += 1
        yield f"{self.name} stream"


class MemoryStore:
    def consume_request(self, team: Team) -> bool:
        return True

    def reserve_budget(self, team_id: str, amount: float) -> bool:
        return True

    def settle_budget(
        self, team_id: str, reserved_inr: float, actual_cost_inr: float
    ) -> None:
        return None


class MemoryQueue:
    def __init__(self) -> None:
        self.traces: list[dict[str, Any]] = []

    async def enqueue_trace(self, trace: dict[str, Any]) -> None:
        self.traces.append(dict(trace))


def _client(store: MemoryStore, queue: MemoryQueue, team: Team) -> TestClient:
    app = FastAPI()
    app.add_middleware(RequestLoggingMiddleware)
    app.include_router(gateway_router)
    app.state.job_queue = queue
    app.dependency_overrides[get_authenticated_team] = lambda: team
    app.dependency_overrides[get_platform_store] = lambda: store
    return TestClient(app)


@pytest.mark.parametrize("stream", [False, True])
def test_opted_in_candidate_routes_and_records_variant(
    monkeypatch, stream: bool
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "ab_test_candidate_model", "groq")
    monkeypatch.setattr(settings, "ab_test_candidate_percentage", 100.0)
    monkeypatch.setattr(settings, "shadow_candidate_model", "gemini")
    monkeypatch.setattr(settings, "semantic_cache_enabled", False)
    providers = {
        "gemini": EchoProvider("gemini"),
        "groq": EchoProvider("groq"),
    }
    monkeypatch.setattr(gateway_routes, "_get_providers", lambda: providers)
    store = MemoryStore()
    queue = MemoryQueue()
    team = Team("team-id", "test", 60, 1000, 0, [], "cheapest")

    with _client(store, queue, team) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={
                "X-Tomato-AB-Test": "true",
                "X-Tomato-Shadow": "true",
            },
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": stream,
            },
        )

    assert response.status_code == 200, response.text
    assert response.headers["X-Tomato-AB-Variant"] == "candidate"
    assert response.headers["X-Tomato-Shadow"] == "skipped-ab-test"
    assert providers["groq"].calls == 1
    assert providers["gemini"].calls == 0
    if stream:
        assert "groq stream" in response.text
    else:
        assert response.headers["X-Tomato-Provider"] == "groq"
        assert response.json()["choices"][0]["message"]["content"] == "groq response"
    assert queue.traces[-1]["ab_experiment"] == "groq"
    assert queue.traces[-1]["ab_variant"] == "candidate"


def test_zero_candidate_percentage_keeps_control_route(monkeypatch) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "ab_test_candidate_model", "groq")
    monkeypatch.setattr(settings, "ab_test_candidate_percentage", 0.0)
    monkeypatch.setattr(settings, "semantic_cache_enabled", False)
    providers = {
        "gemini": EchoProvider("gemini"),
        "groq": EchoProvider("groq"),
    }
    monkeypatch.setattr(gateway_routes, "_get_providers", lambda: providers)
    store = MemoryStore()
    queue = MemoryQueue()
    team = Team("team-id", "test", 60, 1000, 0, [], "cheapest")

    with _client(store, queue, team) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"X-Tomato-AB-Test": "true"},
            json={
                "model": "auto",
                "provider": "gemini",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert response.status_code == 200, response.text
    assert response.headers["X-Tomato-AB-Variant"] == "control"
    assert response.headers["X-Tomato-Provider"] == "gemini"
    assert queue.traces[-1]["ab_variant"] == "control"
