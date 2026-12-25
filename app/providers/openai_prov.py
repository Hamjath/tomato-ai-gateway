from collections.abc import AsyncIterator
from typing import Any
from openai import AsyncOpenAI
from app.config import get_settings
from app.providers.base import BaseProvider
from app.schemas import ChatMessage, ChatResponse, UsageInfo


class OpenAIProvider(BaseProvider):
    name = "openai"

    def _validate_model(self, model: str) -> None:
        return None

    def __init__(self) -> None:
        settings = get_settings()
        self.default_model = settings.openai_model
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def aclose(self) -> None:
        await self.client.close()

    @staticmethod
    def _build_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
        payload = []
        for message in messages:
            item: dict[str, Any] = {"role": message.role, "content": message.content}
            if message.name:
                item["name"] = message.name
            if message.tool_call_id:
                item["tool_call_id"] = message.tool_call_id
            if message.tool_calls:
                item["tool_calls"] = message.tool_calls
            payload.append(item)
        return payload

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
        target_model = model or self.default_model
        self._validate_model(target_model)
        payload = self._build_messages(messages)

        options: dict[str, Any] = {}
        if tools:
            options["tools"] = tools
        if tool_choice is not None:
            options["tool_choice"] = tool_choice
        if response_format is not None:
            options["response_format"] = response_format
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        if top_p is not None:
            options["top_p"] = top_p

        response = await self.client.chat.completions.create(
            model=target_model,
            messages=payload,
            temperature=temperature,
            **options,
        )

        usage_obj = response.usage
        usage = (
            UsageInfo(
                input_tokens=usage_obj.prompt_tokens,
                output_tokens=usage_obj.completion_tokens,
                total_tokens=usage_obj.total_tokens,
            )
            if usage_obj
            else None
        )

        content = response.choices[0].message.content or "" if response.choices else ""
        tool_calls = None
        if response.choices and response.choices[0].message.tool_calls:
            tool_calls = [
                call.model_dump(exclude_none=True)
                for call in response.choices[0].message.tool_calls
            ]

        return ChatResponse(
            request_id=request_id,
            provider=self.name,
            model=target_model,
            content=content,
            usage=usage,
            tool_calls=tool_calls,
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
    ) -> AsyncIterator[str | dict[str, Any]]:
        target_model = model or self.default_model
        self._validate_model(target_model)
        payload = self._build_messages(messages)

        options: dict[str, Any] = {"stream": True, "stream_options": {"include_usage": True}}
        if tools:
            options["tools"] = tools
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        if top_p is not None:
            options["top_p"] = top_p
        stream = await self.client.chat.completions.create(
            model=target_model,
            messages=payload,
            temperature=temperature,
            **options,
        )

        async for chunk in stream:
            if chunk.usage:
                yield {
                    "usage": {
                        "input_tokens": chunk.usage.prompt_tokens,
                        "output_tokens": chunk.usage.completion_tokens,
                        "total_tokens": chunk.usage.total_tokens,
                    }
                }
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if delta.content:
                yield delta.content
            for tool_call in delta.tool_calls or []:
                yield {
                    "tool_calls": [
                        {
                            "index": tool_call.index,
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments,
                            },
                        }
                    ]
                }
            if choice.finish_reason:
                yield {"finish_reason": choice.finish_reason}