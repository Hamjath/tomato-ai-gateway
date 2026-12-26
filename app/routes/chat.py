import json
import logging
from functools import lru_cache
from collections.abc import AsyncIterator
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from app.config import get_settings
from app.providers.base import BaseProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.openai_prov import OpenAIProvider
from app.providers.openrouter import OpenRouterProvider
from app.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])
logger = logging.getLogger("ai_gateway.chat")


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


def _resolve_order(requested: str | None, providers: dict[str, BaseProvider]) -> list[str]:
    settings = get_settings()
    primary = requested or settings.default_provider
    order = [
        name
        for name in [
            primary,
            "gemini",
            "openrouter",
            "groq",
            "openai",
        ]
        if name in providers
    ]
    deduped: list[str] = []
    for name in order:
        if name not in deduped:
            deduped.append(name)
    return deduped


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    request_id = getattr(request.state, "request_id", "")
    providers = _get_providers()
    order = _resolve_order(payload.provider, providers)

    if not order:
        raise HTTPException(status_code=503, detail="No LLM providers are configured")

    for name in order:
        provider = providers[name]
        try:
            return await provider.generate(
                messages=payload.messages,
                model=payload.model,
                temperature=payload.temperature,
                request_id=request_id,
            )
        except Exception as exc:
            logger.warning(
                "provider_attempt_failed request_id=%s provider=%s error=%s",
                request_id,
                name,
                type(exc).__name__,
            )

    raise HTTPException(status_code=502, detail="All configured providers failed")


@router.post("/chat/stream")
async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
    request_id = getattr(request.state, "request_id", "")
    providers = _get_providers()
    order = _resolve_order(payload.provider, providers)

    if not order:
        raise HTTPException(status_code=503, detail="No LLM providers are configured")

    provider = providers[order[0]]

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for chunk in provider.stream(
                messages=payload.messages,
                model=payload.model,
                temperature=payload.temperature,
                request_id=request_id,
            ):
                data = json.dumps({"request_id": request_id, "delta": chunk})
                yield f"data: {data}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.warning(
                "provider_stream_failed request_id=%s error=%s",
                request_id,
                type(exc).__name__,
            )
            err = json.dumps({"request_id": request_id, "error": "Provider stream failed"})
            yield f"event: error\ndata: {err}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")