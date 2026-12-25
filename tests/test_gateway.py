import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.platform.store import Team
from app.providers.base import BaseProvider
from app.providers.openrouter import OpenRouterProvider
from app.routes import gateway as gateway_routes
from app.routes import chat as chat_routes
from app.schemas import ChatMessage, ChatResponse
from app.config import get_settings


class EchoProvider(BaseProvider):
    name = "gemini"

    def __init__(self) -> None:
        self.messages: list[ChatMessage] = []
        self.options: dict[str, Any] = {}
        self.calls = 0
        self.response_content: str | None = None

    async def generate(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> ChatResponse:
        self.calls += 1
        self.messages = messages
        self.options = {
            "tools": tools,
            "tool_choice": tool_choice,
            "response_format": response_format,
        }
        return ChatResponse(
            request_id=request_id,
            provider=self.name,
            model=model or "gemini-test",
            content=self.response_content or f"echo: {messages[-1].content or ''}",
            usage={"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[str | dict[str, Any]]:
        yield "hello"
        if tools:
            yield {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_test",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ]
            }


class AgentProvider(EchoProvider):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def generate(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> ChatResponse:
        self.calls += 1
        if self.calls == 1:
            return ChatResponse(
                request_id=request_id,
                provider=self.name,
                model="gemini-test",
                content="",
                tool_calls=[
                    {
                        "id": "call_order",
                        "type": "function",
                        "function": {
                            "name": "lookup_order",
                            "arguments": '{"order_id":"TOM-1001"}',
                        },
                    }
                ],
            )
        return ChatResponse(
            request_id=request_id,
            provider=self.name,
            model="gemini-test",
            content="The order is eligible for a refund review.",
        )


class FailingProvider(EchoProvider):
    name = "openai"

    async def generate(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> ChatResponse:
        raise RuntimeError("provider unavailable")


class FailingGeminiProvider(FailingProvider):
    name = "gemini"


class OpenAIEchoProvider(EchoProvider):
    name = "openai"


class OpenRouterEchoProvider(EchoProvider):
    name = "openrouter"


class JsonRepairProvider(EchoProvider):
    def __init__(self) -> None:
        super().__init__()
        self.outputs = ["not json", '{"answer":"fixed"}']

    async def generate(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> ChatResponse:
        self.calls += 1
        return ChatResponse(
            request_id=request_id,
            provider=self.name,
            model=model or "gemini-test",
            content=self.outputs.pop(0),
        )


class RetryProvider(EchoProvider):
    async def generate(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> ChatResponse:
        self.calls += 1
        if self.calls == 1:
            raise TimeoutError("temporary timeout")
        return ChatResponse(
            request_id=request_id,
            provider=self.name,
            model=model or "gemini-test",
            content="recovered",
        )


@pytest.fixture
def client(postgres_url, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "database_url", postgres_url)
    monkeypatch.setattr(settings, "enable_eval_hooks", True)
    monkeypatch.setattr(settings, "gemini_api_key", "test-gemini-key")
    monkeypatch.setattr(settings, "openrouter_api_key", "test-openrouter-key")
    monkeypatch.setattr(settings, "openai_api_key", "test-openai-key")
    monkeypatch.setattr(settings, "admin_token", "test-admin-token")
    with TestClient(app) as test_client:
        yield test_client


def _create_team(client: TestClient, **values: Any) -> tuple[str, Team]:
    response = client.post("/api/eval/team", json=values)
    assert response.status_code == 200, response.text
    api_key = response.json()["api_key"]
    team = client.app.state.platform_store.get_team_by_key(api_key)
    assert team is not None
    return api_key, team


def _completion(client: TestClient, api_key: str, **values: Any):
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": "hello"}],
        **values,
    }
    return client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
    )


def test_eval_hooks_create_team_and_list_providers(client: TestClient):
    create_response = client.post(
        "/api/eval/team",
        json={"rpm": 4, "budget_inr": 25, "blocked_topics": ["refund abuse"]},
    )
    duplicate_response = client.post("/api/eval/team")
    providers_response = client.get("/api/eval/providers")

    assert create_response.status_code == 200
    assert set(create_response.json()) == {"api_key"}
    assert duplicate_response.status_code == 200
    store = client.app.state.platform_store
    first_team = store.get_team_by_key(create_response.json()["api_key"])
    second_team = store.get_team_by_key(duplicate_response.json()["api_key"])
    assert first_team is not None and second_team is not None
    assert [first_team.name, second_team.name] == ["eval-team", "eval-team-2"]
    assert providers_response.json() == {
        "providers": ["gemini", "openrouter", "openai"]
    }


def test_admin_team_creation_rejects_duplicate_name(client: TestClient):
    headers = {"X-Tomato-Admin-Token": "test-admin-token"}
    first = client.post(
        "/api/admin/teams",
        headers=headers,
        json={"name": "Support"},
    )
    duplicate = client.post(
        "/api/admin/teams",
        headers=headers,
        json={"name": "support"},
    )

    assert first.status_code == 200
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"] == "A team named 'support' already exists"


def test_chat_openapi_uses_bearer_security(client: TestClient):
    schema = client.get("/openapi.json").json()
    operation = schema["paths"]["/v1/chat/completions"]["post"]
    security_name = next(iter(operation["security"][0]))
    security_scheme = schema["components"]["securitySchemes"][security_name]
    chaos_parameter = next(
        parameter
        for parameter in operation["parameters"]
        if parameter["name"] == "X-Tomato-Chaos"
    )

    assert security_scheme["type"] == "http"
    assert security_scheme["scheme"] == "bearer"
    assert chaos_parameter["in"] == "header"


def test_openrouter_only_accepts_free_models(monkeypatch):
    monkeypatch.setattr(get_settings(), "openrouter_api_key", "test-openrouter-key")
    provider = OpenRouterProvider()

    provider._validate_model("openrouter/free")
    provider._validate_model("meta-llama/llama-3.3-70b-instruct:free")
    with pytest.raises(ValueError, match="restricted to free models"):
        provider._validate_model("openai/gpt-4o")


def test_openrouter_model_names_route_to_openrouter():
    assert gateway_routes._model_provider("openrouter/free") == "openrouter"
    assert (
        gateway_routes._model_provider("meta-llama/llama-3.3-70b-instruct:free")
        == "openrouter"
    )


def test_openai_compatible_completion_and_pii_redaction(client: TestClient, monkeypatch):
    provider = EchoProvider()
    monkeypatch.setattr(gateway_routes, "_get_providers", lambda: {"gemini": provider})
    api_key, _ = _create_team(client)

    response = _completion(
        client,
        api_key,
        messages=[
            {
                "role": "user",
                "content": (
                    "Call +91 9876543210 or user@example.com. "
                    "Aadhaar 1234 5678 9012, PAN ABCDE1234F"
                ),
            }
        ],
    )

    assert response.status_code == 200
    assert response.json()["object"] == "chat.completion"
    assert response.json()["choices"][0]["message"]["role"] == "assistant"
    assert "[REDACTED_PHONE]" in (provider.messages[0].content or "")
    assert "[REDACTED_EMAIL]" in (provider.messages[0].content or "")
    assert "[REDACTED_AADHAAR]" in (provider.messages[0].content or "")
    assert "[REDACTED_PAN]" in (provider.messages[0].content or "")
    assert response.headers["X-Tomato-Provider"] == "gemini"


def test_pii_is_redacted_from_provider_options(client: TestClient, monkeypatch):
    provider = EchoProvider()
    provider.response_content = '"valid"'
    monkeypatch.setattr(gateway_routes, "_get_providers", lambda: {"gemini": provider})
    api_key, _ = _create_team(client)

    response = _completion(
        client,
        api_key,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Contact user@example.com",
                },
            }
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "reply",
                "schema": {"type": "string", "description": "PAN ABCDE1234F"},
            },
        },
    )

    assert response.status_code == 200
    assert "[REDACTED_EMAIL]" in provider.options["tools"][0]["function"]["description"]
    assert (
        "[REDACTED_PAN]"
        in provider.options["response_format"]["json_schema"]["schema"]["description"]
    )


def test_invalid_request_id_is_not_echoed_or_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture, monkeypatch
):
    provider = EchoProvider()
    monkeypatch.setattr(gateway_routes, "_get_providers", lambda: {"gemini": provider})
    api_key, _ = _create_team(client)
    phone_number = "9876543210"

    with caplog.at_level(logging.INFO, logger="ai_gateway"):
        response = client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Request-ID": phone_number,
            },
            json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]},
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != phone_number
    assert phone_number not in caplog.text


def test_chat_endpoint_does_not_expose_provider_error(client: TestClient, monkeypatch):
    monkeypatch.setattr(
        chat_routes,
        "_get_providers",
        lambda: {"gemini": FailingGeminiProvider()},
    )

    response = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "All configured providers failed"
    assert "provider unavailable" not in response.text


def test_chaos_provider_falls_back_successfully(client: TestClient, monkeypatch):
    monkeypatch.setattr(
        gateway_routes,
        "_get_providers",
        lambda: {
            "gemini": FailingGeminiProvider(),
            "openai": OpenAIEchoProvider(),
        },
    )
    api_key, _ = _create_team(client)

    response = client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Tomato-Chaos": "fail-provider=gemini",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert response.headers["X-Tomato-Provider"] == "openai"
    assert response.headers["X-Tomato-Fallback"] == "true"


def test_chaos_provider_falls_back_to_openrouter(client: TestClient, monkeypatch):
    monkeypatch.setattr(
        gateway_routes,
        "_get_providers",
        lambda: {
            "gemini": FailingGeminiProvider(),
            "openrouter": OpenRouterEchoProvider(),
        },
    )
    api_key, _ = _create_team(client)

    response = client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "X-Tomato-Chaos": "fail-provider=gemini",
        },
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    assert response.headers["X-Tomato-Provider"] == "openrouter"
    assert response.headers["X-Tomato-Fallback"] == "true"


def test_team_rate_limit_and_blocked_topic(client: TestClient, monkeypatch):
    monkeypatch.setattr(
        gateway_routes,
        "_get_providers",
        lambda: {"gemini": EchoProvider()},
    )
    rate_key, _ = _create_team(client, rpm=1)
    first = _completion(client, rate_key)
    limited = _completion(client, rate_key)
    blocked_key, _ = _create_team(client, blocked_topics=["password reset"])
    blocked = _completion(
        client,
        blocked_key,
        messages=[{"role": "user", "content": "Need password reset"}],
    )

    assert first.status_code == 200
    assert limited.status_code == 429
    assert limited.headers["Retry-After"] == "60"
    assert blocked.status_code == 403


def test_budget_limit_rejects_before_provider_call(client: TestClient, monkeypatch):
    provider = EchoProvider()
    monkeypatch.setattr(gateway_routes, "_get_providers", lambda: {"gemini": provider})
    api_key, _ = _create_team(client, budget_inr=0.000001)

    response = _completion(client, api_key)

    assert response.status_code == 429
    assert "budget" in response.json()["detail"].lower()
    assert provider.calls == 0


def test_provider_timeout_retries_then_succeeds(client: TestClient, monkeypatch):
    provider = RetryProvider()
    monkeypatch.setattr(gateway_routes, "_get_providers", lambda: {"gemini": provider})
    api_key, _ = _create_team(client)

    response = _completion(client, api_key)

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "recovered"
    assert provider.calls == 2


def test_streaming_returns_openai_sse_chunks(client: TestClient, monkeypatch):
    monkeypatch.setattr(
        gateway_routes,
        "_get_providers",
        lambda: {"gemini": EchoProvider()},
    )
    api_key, _ = _create_team(client)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "auto",
            "stream": True,
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "messages": [{"role": "user", "content": "find it"}],
        },
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert '"chat.completion.chunk"' in body
    assert '"tool_calls"' in body
    assert "data: [DONE]" in body


def test_semantic_cache_is_scoped_to_team(client: TestClient, monkeypatch):
    provider = EchoProvider()
    monkeypatch.setattr(gateway_routes, "_get_providers", lambda: {"gemini": provider})
    first_key, _ = _create_team(client)
    other_key, _ = _create_team(client)

    first = _completion(client, first_key, temperature=0)
    cached = _completion(client, first_key, temperature=0)
    other_team = _completion(client, other_key, temperature=0)

    assert first.status_code == 200
    assert cached.headers["X-Tomato-Cache"] == "hit"
    assert other_team.headers["X-Tomato-Cache"] == "miss"
    assert provider.calls == 2


def test_json_schema_gets_only_one_repair_retry(client: TestClient, monkeypatch):
    provider = JsonRepairProvider()
    monkeypatch.setattr(gateway_routes, "_get_providers", lambda: {"gemini": provider})
    api_key, _ = _create_team(client)

    response = _completion(
        client,
        api_key,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                },
            },
        },
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == '{"answer":"fixed"}'
    assert provider.calls == 2


def test_prompt_registry_versions_and_promotion(client: TestClient):
    api_key, team = _create_team(client)
    headers = {"X-Tomato-Admin-Token": "test-admin-token"}
    first = client.post(
        "/api/admin/prompts",
        headers=headers,
        json={
            "name": "refund_agent",
            "template": "Resolve $issue",
            "team_id": team.id,
        },
    )
    second = client.post(
        "/api/admin/prompts",
        headers=headers,
        json={
            "name": "refund_agent",
            "template": "Carefully resolve $issue",
            "team_id": team.id,
        },
    )
    active_before = client.get(
        "/api/prompts/refund_agent",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    promoted = client.post(
        "/api/admin/prompts/refund_agent/promote",
        headers=headers,
        json={"team_id": team.id, "version": 2},
    )
    active_after = client.get(
        "/api/prompts/refund_agent",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    rendered = client.post(
        "/api/prompts/refund_agent/render",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"variables": {"issue": "a damaged order"}},
    )

    assert first.json()["version"] == 1
    assert second.json()["version"] == 2
    assert active_before.json()["version"] == 1
    assert promoted.status_code == 200
    assert active_after.json()["version"] == 2
    assert rendered.json()["prompt"] == "Carefully resolve a damaged order"


def test_refund_agent_routes_every_model_call_through_gateway(client: TestClient, monkeypatch):
    provider = AgentProvider()
    monkeypatch.setattr(gateway_routes, "_get_providers", lambda: {"gemini": provider})
    api_key, _ = _create_team(client)

    response = client.post(
        "/api/agent/refund",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"order_id": "TOM-1001", "issue": "The item arrived damaged."},
    )

    assert response.status_code == 200, response.text
    assert "eligible" in response.json()["resolution"]
    assert len(response.json()["gateway_request_ids"]) == 2
    assert provider.calls == 2


def test_eval_run_compares_prompt_versions_and_models(client: TestClient, monkeypatch):
    gemini = EchoProvider()
    openai = OpenAIEchoProvider()
    monkeypatch.setattr(
        gateway_routes,
        "_get_providers",
        lambda: {"gemini": gemini, "openai": openai},
    )
    api_key, team = _create_team(client)
    admin_headers = {"X-Tomato-Admin-Token": "test-admin-token"}
    for template in ("Answer briefly.", "Answer accurately."):
        client.post(
            "/api/admin/prompts",
            headers=admin_headers,
            json={"name": "eval_prompt", "template": template, "team_id": team.id},
        )
    dataset = client.post(
        "/api/evals/datasets",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"name": "basic", "cases": [{"input": "hello", "expected": "echo"}]},
    )
    created = client.post(
        "/api/evals/runs",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "dataset_id": dataset.json()["dataset_id"],
            "prompt_name": "eval_prompt",
            "versions": [1, 2],
            "models": ["gemini", "openai"],
        },
    )
    run_id = created.json()["run_id"]
    run = None
    for _ in range(20):
        run = client.get(
            f"/api/evals/runs/{run_id}",
            headers={"Authorization": f"Bearer {api_key}"},
        ).json()
        if run["status"] in {"completed", "failed"}:
            break
        time.sleep(0.01)

    assert created.status_code == 202
    assert run["status"] == "completed"
    assert len(run["results"]["comparisons"]) == 4
    assert all("accuracy" in item and "mean_latency_ms" in item for item in run["results"]["comparisons"])
