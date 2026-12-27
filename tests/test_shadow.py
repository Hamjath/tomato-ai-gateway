import asyncio
from collections.abc import Coroutine
from typing import Any

from starlette.background import BackgroundTasks

from app.config import get_settings
from app.providers.base import BaseProvider
from app.routes.gateway import _schedule_shadow_comparison
from app.schemas import ChatMessage, ChatRequest, ChatResponse, UsageInfo
from app.platform.store import Team


class CandidateProvider(BaseProvider):
    name = "groq"

    def __init__(self, *, failure: bool = False) -> None:
        self.failure = failure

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
        if self.failure:
            raise RuntimeError("candidate failed")
        return ChatResponse(
            request_id=request_id,
            provider=self.name,
            model=model or "groq-test",
            content="a different answer",
            usage=UsageInfo(input_tokens=4, output_tokens=3, total_tokens=7),
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ):
        yield "unused"


class MemoryShadowStore:
    def __init__(self) -> None:
        self.reports: list[dict[str, Any]] = []
        self.reservations: list[tuple[str, float]] = []
        self.settlements: list[tuple[str, float, float]] = []

    def reserve_budget(self, team_id: str, amount_inr: float) -> bool:
        self.reservations.append((team_id, amount_inr))
        return True

    def settle_budget(
        self, team_id: str, reserved_inr: float, actual_cost_inr: float
    ) -> None:
        self.settlements.append((team_id, reserved_inr, actual_cost_inr))

    def save_shadow_report(self, report: dict[str, Any]) -> dict[str, Any]:
        saved = dict(report)
        self.reports.append(saved)
        return saved


def _schedule(
    store: MemoryShadowStore,
    provider: CandidateProvider,
    background_tasks: BackgroundTasks,
) -> Coroutine[Any, Any, str]:
    return _schedule_shadow_comparison(
        background_tasks=background_tasks,
        store=store,  # type: ignore[arg-type]
        providers={"groq": provider},
        team=Team(
            id="team-1",
            name="support",
            rpm=60,
            budget_inr=10,
            budget_used_inr=0,
            blocked_topics=[],
            route_policy="cheapest",
        ),
        payload=ChatRequest(
            model="gemini",
            messages=[ChatMessage(role="user", content="private prompt")],
        ),
        messages=[ChatMessage(role="user", content="[REDACTED_EMAIL]")],
        request_id="request-1",
        primary_content="primary answer",
        primary_provider="gemini",
        primary_model="gemini-test",
        primary_latency_ms=25,
        primary_prompt_tokens=4,
        primary_completion_tokens=2,
        primary_cost_inr=0.1,
        prompt_tokens_estimate=4,
        reserved_tokens=100,
    )


def test_shadow_comparison_persists_metadata_only(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "shadow_candidate_model", "groq")
    store = MemoryShadowStore()
    tasks = BackgroundTasks()

    async def run() -> str:
        status = await _schedule(store, CandidateProvider(), tasks)
        await tasks()
        return status

    assert asyncio.run(run()) == "queued"
    report = store.reports[0]
    assert report["status"] == "completed"
    assert 0 <= report["text_similarity"] <= 1
    assert "private prompt" not in str(report)
    assert "[REDACTED_EMAIL]" not in str(report)
    assert "primary answer" not in str(report)
    assert "a different answer" not in str(report)
    assert len(store.reservations) == 1
    assert len(store.settlements) == 1


def test_shadow_failure_is_recorded_without_raising(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "shadow_candidate_model", "groq")
    store = MemoryShadowStore()
    tasks = BackgroundTasks()

    async def run() -> str:
        status = await _schedule(store, CandidateProvider(failure=True), tasks)
        await tasks()
        return status

    assert asyncio.run(run()) == "queued"
    assert store.reports[0]["status"] == "failed"
    assert store.reports[0]["error_type"] == "RuntimeError"
    assert store.settlements[0][2] == 0
