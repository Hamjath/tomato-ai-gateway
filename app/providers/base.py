from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any
from app.schemas import ChatMessage, ChatResponse


class BaseProvider(ABC):
    name: str

    @abstractmethod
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
        raise NotImplementedError

    @abstractmethod
    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> AsyncIterator[str | dict[str, Any]]:
        raise NotImplementedError