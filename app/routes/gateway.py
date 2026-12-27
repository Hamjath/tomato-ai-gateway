import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from difflib import SequenceMatcher
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    Header,
    HTTPException,
    Request,
    Response,
)
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.platform.guardrails import (
    contains_blocked_topic,
    estimate_tokens,
    redact_nested,
    redact_pii,
    response_schema,
    validate_json_response,
)
from app.platform.embeddings import embed_text
from app.platform.store import PlatformStore, Team
from app.platform.tracing import RedisStreamQueue
from app.providers.base import BaseProvider
from app.providers.registry import _get_providers
from app.routes.platform import get_authenticated_team, get_platform_store
from app.schemas import ChatMessage, ChatRequest, ChatResponse, UsageInfo
from redis.exceptions import RedisError

router = APIRouter(tags=["gateway"])
logger = logging.getLogger("ai_gateway.gateway")

_PRICING_INR_PER_MILLION: dict[str, tuple[float, float]] = {
    "gemini": (8.0, 32.0),
    "groq": (13.6, 28.8),
    "openai": (12.0, 48.0),
    "openrouter": (0.0, 0.0),
}
_CIRCUIT_FAILURES: dict[str, int] = {}
_CIRCUIT_OPENED_AT: dict[str, float] = {}
_PROVIDER_LATENCY_MS: dict[str, float] = {
    "gemini": 150.0,
    "groq": 120.0,
    "openai": 200.0,
    "openrouter": 220.0,
}
_CIRCUIT_FAILURE_THRESHOLD = 3
_CIRCUIT_RESET_SECONDS = 30.0
_MAX_PROVIDER_RETRIES = 1
_AB_TEST_BUCKET_COUNT = 10_000


def _estimated_provider_cost(
    provider: str, input_tokens: int, output_tokens: int
) -> float:
    rates = _PRICING_INR_PER_MILLION.get(provider)
    if rates is None:
        return float("inf")
    return input_tokens * rates[0] + output_tokens * rates[1]


def _policy_order(
    policy: str,
    *,
    input_tokens: int,
    output_tokens: int,
    quality_scores: dict[str, float] | None = None,
) -> list[str]:
    providers = list(_PROVIDER_LATENCY_MS)
    if policy == "fastest":
        return sorted(providers, key=lambda provider: _PROVIDER_LATENCY_MS[provider])
    if policy == "best_quality":
        scores = quality_scores or {}
        return sorted(
            providers,
            key=lambda provider: (
                provider not in scores,
                -scores.get(provider, 0.0),
                _estimated_provider_cost(provider, input_tokens, output_tokens),
                provider,
            ),
        )
    return sorted(
        providers,
        key=lambda provider: (
            _estimated_provider_cost(provider, input_tokens, output_tokens),
            provider,
        ),
    )


def _model_provider(model: str | None) -> str | None:
    if not model or model == "auto":
        return None
    normalized = model.casefold()
    if normalized == "gemini" or normalized.startswith("gemini"):
        return "gemini"
    if normalized == "openai" or normalized.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if normalized == "groq" or normalized == get_settings().groq_model.casefold():
        return "groq"
    if normalized == "openrouter" or normalized == "openrouter/free":
        return "openrouter"
    if "/" in normalized or normalized.endswith(":free"):
        return "openrouter"
    return None


def _ab_test_variant(
    team_id: str, request_id: str, candidate_percentage: float
) -> str:
    if candidate_percentage <= 0:
        return "control"
    if candidate_percentage >= 100:
        return "candidate"
    digest = hashlib.sha256(f"{team_id}:{request_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % _AB_TEST_BUCKET_COUNT
    return (
        "candidate"
        if bucket < round(candidate_percentage * 100)
        else "control"
    )


def _provider_order(
    team: Team,
    payload: ChatRequest,
    providers: dict[str, BaseProvider],
    store: PlatformStore,
    *,
    input_tokens: int,
    output_tokens: int,
) -> list[str]:
    preferred = payload.provider if payload.provider in providers else _model_provider(payload.model)
    quality_scores = (
        store.get_latest_provider_quality_scores(team.id)
        if team.route_policy == "best_quality"
        else None
    )
    policy_order = _policy_order(
        team.route_policy,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        quality_scores=quality_scores,
    )
    order = [preferred] if preferred else policy_order.copy()
    order.extend(name for name in policy_order if name not in order)
    return [name for name in order if name in providers]


def _request_text(messages: list[ChatMessage]) -> str:
    return "\n".join(message.content or "" for message in messages)


def _safe_messages(messages: list[ChatMessage]) -> list[ChatMessage]:
    return [
        message.model_copy(
            update={
                "content": redact_pii(message.content) if message.content else None,
                "tool_calls": redact_nested(message.tool_calls) if message.tool_calls else None,
            }
        )
        for message in messages
    ]


def _cache_key(payload: ChatRequest, messages: list[ChatMessage]) -> str:
    identity = {
        "messages": [message.model_dump(exclude_none=True) for message in messages],
        "model": payload.model or "auto",
        "temperature": payload.temperature,
        "top_p": payload.top_p,
        "max_tokens": payload.max_tokens,
        "response_format": payload.response_format,
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _cost_inr(provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_rate, output_rate = _PRICING_INR_PER_MILLION.get(provider, (0.0, 0.0))
    return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000


def _estimated_cost(provider: str, input_tokens: int, output_tokens: int) -> float:
    return _cost_inr(provider, input_tokens, output_tokens)


def _circuit_allows(provider: str, now: float | None = None) -> bool:
    opened_at = _CIRCUIT_OPENED_AT.get(provider)
    if opened_at is None:
        return True
    current_time = now if now is not None else time.monotonic()
    if current_time - opened_at >= _CIRCUIT_RESET_SECONDS:
        _CIRCUIT_OPENED_AT.pop(provider, None)
        _CIRCUIT_FAILURES[provider] = 0
        return True
    return False


def _record_provider_result(provider: str, succeeded: bool) -> None:
    if succeeded:
        _CIRCUIT_FAILURES[provider] = 0
        _CIRCUIT_OPENED_AT.pop(provider, None)
        return
    failures = _CIRCUIT_FAILURES.get(provider, 0) + 1
    _CIRCUIT_FAILURES[provider] = failures
    if failures >= _CIRCUIT_FAILURE_THRESHOLD:
        _CIRCUIT_OPENED_AT[provider] = time.monotonic()


def _record_provider_latency(provider: str, elapsed_ms: float) -> None:
    previous = _PROVIDER_LATENCY_MS.get(provider, elapsed_ms)
    _PROVIDER_LATENCY_MS[provider] = previous * 0.8 + elapsed_ms * 0.2


def _openai_response(
    completion: ChatResponse,
    request_id: str,
    created: int,
) -> dict[str, Any]:
    usage = completion.usage
    prompt_tokens = usage.input_tokens if usage and usage.input_tokens is not None else 0
    completion_tokens = (
        usage.output_tokens if usage and usage.output_tokens is not None else 0
    )
    result: dict[str, Any] = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "created": created,
        "model": completion.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": completion.content,
                    **({"tool_calls": completion.tool_calls} if completion.tool_calls else {}),
                },
                "finish_reason": "tool_calls" if completion.tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": (
                usage.total_tokens
                if usage and usage.total_tokens is not None
                else prompt_tokens + completion_tokens
            ),
        },
    }
    return result


async def _submit_trace(
    request: Request,
    trace: dict[str, Any],
) -> None:
    queue: RedisStreamQueue | None = getattr(request.app.state, "job_queue", None)
    if queue is None:
        logger.error("trace_queue_unavailable request_id=%s", trace.get("request_id"))
        return
    trace.setdefault("trace_id", str(uuid.uuid4()))
    try:
        await queue.enqueue_trace(trace)
    except RedisError:
        logger.exception("trace_enqueue_failed request_id=%s", trace.get("request_id"))


def _provider_model(name: str, requested: str | None) -> str | None:
    if requested and requested.casefold() == name:
        return None
    if requested and _model_provider(requested) == name:
        return requested
    if requested and requested not in {"auto"} and _model_provider(requested) is None:
        return None
    return None


def _provider_failure_details(
    exc: Exception,
) -> tuple[str, int | None, str | None]:
    status_code = getattr(exc, "status_code", None)
    if not isinstance(status_code, int):
        status_code = None
    if isinstance(exc, TypeError):
        detail = str(exc)
    else:
        detail = getattr(exc, "api_message", None)
        if not isinstance(detail, str):
            body = getattr(exc, "body", None)
            error_body = body.get("error") if isinstance(body, dict) else None
            detail = (
                error_body.get("message")
                if isinstance(error_body, dict)
                else None
            )
        if not isinstance(detail, str):
            detail = None
    if detail is not None:
        detail = detail[:500]
    return type(exc).__name__, status_code, detail


def _provider_call_options(payload: ChatRequest) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if payload.tools:
        options["tools"] = redact_nested(payload.tools)
    if payload.tool_choice is not None:
        options["tool_choice"] = redact_nested(payload.tool_choice)
    if payload.response_format is not None:
        options["response_format"] = redact_nested(payload.response_format)
    if payload.max_tokens is not None:
        options["max_tokens"] = payload.max_tokens
    if payload.top_p is not None:
        options["top_p"] = payload.top_p
    return options


def _validate_completion(
    completion: ChatResponse,
    schema: dict[str, Any] | None,
) -> bool:
    if schema is None or completion.tool_calls:
        return True
    valid, _ = validate_json_response(completion.content, schema)
    return valid


async def _generate_with_fallback(
    *,
    order: list[str],
    providers: dict[str, BaseProvider],
    payload: ChatRequest,
    messages: list[ChatMessage],
    request_id: str,
    chaos_provider: str | None,
) -> tuple[ChatResponse, bool]:
    schema = response_schema(payload.response_format)
    last_error: Exception | None = None
    fallback = False
    call_options = _provider_call_options(payload)

    for provider_index, name in enumerate(order):
        provider = providers[name]
        if chaos_provider == name or not _circuit_allows(name):
            fallback = True
            if chaos_provider == name:
                logger.warning("chaos_provider_failed provider=%s request_id=%s", name, request_id)
            continue

        model = _provider_model(name, payload.model)
        for attempt in range(_MAX_PROVIDER_RETRIES + 1):
            attempt_started = time.perf_counter()
            try:
                completion = await asyncio.wait_for(
                    provider.generate(
                        messages=messages,
                        model=model,
                        temperature=payload.temperature,
                        request_id=request_id,
                        **call_options,
                    ),
                    timeout=get_settings().request_timeout_seconds,
                )
            except Exception as exc:
                last_error = exc
                _record_provider_result(name, False)
                error_type, status_code, detail = _provider_failure_details(exc)
                logger.warning(
                    "provider_attempt_failed request_id=%s provider=%s "
                    "attempt=%s error_type=%s status_code=%s detail=%s",
                    request_id,
                    name,
                    attempt + 1,
                    error_type,
                    status_code,
                    detail,
                )
                if attempt < _MAX_PROVIDER_RETRIES:
                    await asyncio.sleep(0.05 * (attempt + 1))
                else:
                    fallback = True
                continue

            if not _validate_completion(completion, schema):
                initial_completion = completion
                repair_messages = [
                    ChatMessage(
                        role="system",
                        content=(
                            "Repair your previous response. Return only valid JSON "
                            "that conforms to this JSON Schema: "
                            + json.dumps(schema, separators=(",", ":"))
                        ),
                    ),
                    *messages,
                    ChatMessage(role="assistant", content=completion.content),
                ]
                try:
                    completion = await asyncio.wait_for(
                        provider.generate(
                            messages=repair_messages,
                            model=model,
                            temperature=0,
                            request_id=request_id,
                            **call_options,
                        ),
                        timeout=get_settings().request_timeout_seconds,
                    )
                except Exception as exc:
                    last_error = exc
                    _record_provider_result(name, False)
                    fallback = True
                    break
                if not _validate_completion(completion, schema):
                    last_error = ValueError(
                        "Provider response did not match the JSON schema after repair"
                    )
                    _record_provider_result(name, False)
                    fallback = True
                    break
                first_usage = initial_completion.usage
                repair_usage = completion.usage
                if first_usage or repair_usage:
                    input_tokens = (first_usage.input_tokens or 0) if first_usage else 0
                    input_tokens += (repair_usage.input_tokens or 0) if repair_usage else 0
                    output_tokens = (first_usage.output_tokens or 0) if first_usage else 0
                    output_tokens += (
                        (repair_usage.output_tokens or 0) if repair_usage else 0
                    )
                    total_tokens = (first_usage.total_tokens or 0) if first_usage else 0
                    total_tokens += (
                        (repair_usage.total_tokens or 0) if repair_usage else 0
                    )
                    completion = completion.model_copy(
                        update={
                            "usage": UsageInfo(
                                input_tokens=input_tokens,
                                output_tokens=output_tokens,
                                total_tokens=total_tokens,
                            )
                        }
                    )

            _record_provider_result(name, True)
            _record_provider_latency(
                name,
                (time.perf_counter() - attempt_started) * 1000,
            )
            return completion, fallback or provider_index > 0

    if last_error:
        raise HTTPException(status_code=502, detail="All configured providers failed") from last_error
    if chaos_provider:
        raise HTTPException(status_code=502, detail="All available providers failed for this request")
    raise HTTPException(status_code=503, detail="No provider is available for this request")


def _shadow_text(content: str | None, tool_calls: list[dict[str, Any]] | None) -> str:
    if tool_calls:
        return json.dumps(tool_calls, sort_keys=True, separators=(",", ":"))
    return content or ""


async def _run_shadow_comparison(
    *,
    store: PlatformStore,
    team_id: str,
    request_id: str,
    provider_name: str,
    provider: BaseProvider,
    candidate_model: str | None,
    payload: ChatRequest,
    messages: list[ChatMessage],
    primary_content: str,
    primary_provider: str,
    primary_model: str,
    primary_latency_ms: float,
    primary_prompt_tokens: int,
    primary_completion_tokens: int,
    primary_cost_inr: float,
    prompt_tokens_estimate: int,
    reserved_inr: float,
) -> None:
    started = time.perf_counter()
    report: dict[str, Any] = {
        "team_id": team_id,
        "request_id": request_id,
        "primary_provider": primary_provider,
        "primary_model": primary_model,
        "shadow_provider": provider_name,
        "shadow_model": candidate_model
        or getattr(provider, "default_model", provider_name),
        "primary_latency_ms": primary_latency_ms,
        "primary_prompt_tokens": primary_prompt_tokens,
        "primary_completion_tokens": primary_completion_tokens,
        "primary_cost_inr": primary_cost_inr,
    }

    try:
        options = _provider_call_options(payload)
        options.pop("tools", None)
        options.pop("tool_choice", None)
        completion = await asyncio.wait_for(
            provider.generate(
                messages=messages,
                model=candidate_model,
                temperature=payload.temperature,
                request_id=request_id,
                **options,
            ),
            timeout=get_settings().request_timeout_seconds,
        )
    except asyncio.CancelledError:
        await asyncio.to_thread(store.settle_budget, team_id, reserved_inr, 0)
        raise
    except Exception as exc:
        await asyncio.to_thread(store.settle_budget, team_id, reserved_inr, 0)
        report.update(
            {
                "shadow_latency_ms": (time.perf_counter() - started) * 1000,
                "status": "failed",
                "error_type": type(exc).__name__,
            }
        )
        logger.warning(
            "shadow_comparison_failed request_id=%s provider=%s error_type=%s",
            request_id,
            provider_name,
            type(exc).__name__,
        )
        try:
            await asyncio.to_thread(store.save_shadow_report, report)
        except Exception:
            logger.exception("shadow_report_save_failed request_id=%s", request_id)
        return

    usage = completion.usage
    shadow_prompt_tokens = (
        usage.input_tokens
        if usage and usage.input_tokens is not None
        else prompt_tokens_estimate
    )
    shadow_output = _shadow_text(completion.content, completion.tool_calls)
    shadow_completion_tokens = (
        usage.output_tokens
        if usage and usage.output_tokens is not None
        else estimate_tokens(shadow_output)
    )
    shadow_cost_inr = _cost_inr(
        completion.provider,
        shadow_prompt_tokens,
        shadow_completion_tokens,
    )
    await asyncio.to_thread(
        store.settle_budget,
        team_id,
        reserved_inr,
        shadow_cost_inr,
    )
    primary_normalized = " ".join(primary_content.casefold().split())
    shadow_normalized = " ".join(shadow_output.casefold().split())
    report.update(
        {
            "shadow_latency_ms": (time.perf_counter() - started) * 1000,
            "shadow_prompt_tokens": shadow_prompt_tokens,
            "shadow_completion_tokens": shadow_completion_tokens,
            "shadow_cost_inr": shadow_cost_inr,
            "text_similarity": SequenceMatcher(
                None,
                primary_normalized,
                shadow_normalized,
            ).ratio(),
            "status": "completed",
        }
    )
    try:
        await asyncio.to_thread(store.save_shadow_report, report)
    except Exception:
        logger.exception("shadow_report_save_failed request_id=%s", request_id)


async def _schedule_shadow_comparison(
    *,
    background_tasks: BackgroundTasks,
    store: PlatformStore,
    providers: dict[str, BaseProvider],
    team: Team,
    payload: ChatRequest,
    messages: list[ChatMessage],
    request_id: str,
    primary_content: str,
    primary_provider: str,
    primary_model: str,
    primary_latency_ms: float,
    primary_prompt_tokens: int,
    primary_completion_tokens: int,
    primary_cost_inr: float,
    prompt_tokens_estimate: int,
    reserved_tokens: int,
) -> str:
    candidate_model = get_settings().shadow_candidate_model
    if not candidate_model:
        return "not-configured"

    provider_name = _model_provider(candidate_model)
    provider = providers.get(provider_name or "")
    report: dict[str, Any] = {
        "team_id": team.id,
        "request_id": request_id,
        "primary_provider": primary_provider,
        "primary_model": primary_model,
        "shadow_provider": provider_name,
        "shadow_model": candidate_model,
        "primary_latency_ms": primary_latency_ms,
        "primary_prompt_tokens": primary_prompt_tokens,
        "primary_completion_tokens": primary_completion_tokens,
        "primary_cost_inr": primary_cost_inr,
    }

    async def save_skipped(status: str, error_type: str | None = None) -> str:
        report["status"] = status
        if error_type:
            report["error_type"] = error_type
        try:
            await asyncio.to_thread(store.save_shadow_report, report)
        except Exception:
            logger.exception("shadow_report_save_failed request_id=%s", request_id)
            return "report-error"
        return status

    if payload.tools:
        return await save_skipped("skipped_tools")
    if provider is None or provider_name is None:
        return await save_skipped("unavailable", "CandidateProviderUnavailable")

    resolved_model = _provider_model(provider_name, candidate_model)
    target_model = resolved_model or getattr(provider, "default_model", provider_name)
    if (
        primary_provider == provider_name
        and primary_model.casefold() == str(target_model).casefold()
    ):
        return await save_skipped("skipped_same_model")

    reserved_inr = _estimated_cost(
        provider_name,
        prompt_tokens_estimate,
        reserved_tokens,
    )
    try:
        reserved = await asyncio.to_thread(
            store.reserve_budget,
            team.id,
            reserved_inr,
        )
    except Exception:
        logger.exception("shadow_budget_reservation_failed request_id=%s", request_id)
        return "shadow-error"
    if not reserved:
        return await save_skipped("skipped_budget")

    background_tasks.add_task(
        _run_shadow_comparison,
        store=store,
        team_id=team.id,
        request_id=request_id,
        provider_name=provider_name,
        provider=provider,
        candidate_model=resolved_model,
        payload=payload,
        messages=messages,
        primary_content=primary_content,
        primary_provider=primary_provider,
        primary_model=primary_model,
        primary_latency_ms=primary_latency_ms,
        primary_prompt_tokens=primary_prompt_tokens,
        primary_completion_tokens=primary_completion_tokens,
        primary_cost_inr=primary_cost_inr,
        prompt_tokens_estimate=prompt_tokens_estimate,
        reserved_inr=reserved_inr,
    )
    return "queued"


@router.post("/v1/chat/completions")
async def chat_completions(
    payload: Annotated[
        ChatRequest,
        Body(
            openapi_examples={
                "simple": {
                    "summary": "Simple chat request",
                    "value": {
                        "model": "auto",
                        "messages": [
                            {
                                "role": "user",
                                "content": "Reply with: gateway works",
                            }
                        ],
                        "stream": False,
                    },
                }
            }
        ),
    ],
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    chaos_header: str | None = Header(default=None, alias="X-Tomato-Chaos"),
    shadow_header: str | None = Header(default=None, alias="X-Tomato-Shadow"),
    ab_test_header: str | None = Header(default=None, alias="X-Tomato-AB-Test"),
    team: Team = Depends(get_authenticated_team),
    store: PlatformStore = Depends(get_platform_store),
) -> Any:
    started = time.perf_counter()
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    raw_text = json.dumps(
        [message.model_dump(exclude_none=True) for message in payload.messages],
        ensure_ascii=False,
    )
    route_name = "/v1/chat/completions"
    shadow_requested = (shadow_header or "").strip().casefold() == "true"
    shadow_configured = bool(get_settings().shadow_candidate_model)
    ab_test_requested = (ab_test_header or "").strip().casefold() == "true"
    ab_experiment: str | None = None
    ab_variant: str | None = None
    ab_response_variant: str | None = None
    call_payload = payload

    def ab_trace_fields() -> dict[str, str]:
        if ab_experiment is None or ab_variant is None:
            return {}
        return {
            "ab_experiment": ab_experiment,
            "ab_variant": ab_variant,
        }

    if shadow_requested:
        response.headers["X-Tomato-Shadow"] = (
            "pending" if shadow_configured else "not-configured"
        )

    async def trace_rejection(status_code: int) -> None:
        await _submit_trace(
            request,
            {
                "team_id": team.id,
                "request_id": request_id,
                "route": route_name,
                "provider": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_inr": 0,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "status_code": status_code,
                **ab_trace_fields(),
            },
        )

    if contains_blocked_topic(raw_text, team.blocked_topics):
        await trace_rejection(403)
        raise HTTPException(status_code=403, detail="Request blocked by team topic policy")
    if not await asyncio.to_thread(store.consume_request, team):
        await trace_rejection(429)
        raise HTTPException(
            status_code=429,
            detail="Team request rate limit exceeded",
            headers={"Retry-After": "60"},
        )
    messages = _safe_messages(payload.messages)
    prompt_tokens_estimate = estimate_tokens(_request_text(messages))
    providers = _get_providers()
    reserved_tokens = payload.max_tokens or 1024
    if payload.response_format:
        reserved_tokens *= 2
    order = await asyncio.to_thread(
        _provider_order,
        team,
        payload,
        providers,
        store,
        input_tokens=prompt_tokens_estimate,
        output_tokens=reserved_tokens,
    )
    if not order:
        await trace_rejection(503)
        raise HTTPException(status_code=503, detail="No LLM providers are configured")

    call_order = order
    if ab_test_requested:
        settings = get_settings()
        candidate_model = settings.ab_test_candidate_model
        candidate_provider = _model_provider(candidate_model)
        if candidate_model and candidate_provider in providers:
            ab_experiment = candidate_model
            ab_variant = _ab_test_variant(
                team.id,
                request_id,
                settings.ab_test_candidate_percentage,
            )
            response.headers["X-Tomato-AB-Variant"] = ab_variant
            ab_response_variant = ab_variant
            if shadow_requested:
                response.headers["X-Tomato-Shadow"] = "skipped-ab-test"
            if ab_variant == "candidate":
                call_payload = payload.model_copy(
                    update={
                        "model": candidate_model,
                        "provider": candidate_provider,
                    }
                )
                call_order = [candidate_provider] + [
                    name for name in order if name != candidate_provider
                ]
        else:
            response.headers["X-Tomato-AB-Variant"] = "not-configured"
            ab_response_variant = "not-configured"

    chaos_provider = None
    chaos_header = chaos_header or ""
    prefix = "fail-provider="
    if chaos_header.startswith(prefix):
        chaos_provider = chaos_header[len(prefix):].strip().lower() or None

    can_cache = (
        get_settings().semantic_cache_enabled
        and not payload.stream
        and not payload.tools
        and payload.temperature == 0
        and payload.response_format is None
        and not (shadow_requested and shadow_configured)
        and ab_experiment is None
    )
    cache_key = _cache_key(payload, messages)
    cache_scope = json.dumps(
        {
            "model": payload.model or "auto",
            "policy": team.route_policy,
            "provider": payload.provider or _model_provider(payload.model) or order[0],
            "top_p": payload.top_p,
            "max_tokens": payload.max_tokens,
            "embedding_provider": get_settings().embedding_provider,
            "embedding_model": get_settings().embedding_model,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    embedding: list[float] | None = None
    if can_cache:
        if await asyncio.to_thread(
            store.has_cached_entries, team.id, cache_scope
        ):
            try:
                embedding = await embed_text(_request_text(messages))
                cached = await asyncio.to_thread(
                    store.find_cached_response,
                    team.id,
                    embedding,
                    cache_scope,
                    get_settings().semantic_cache_threshold,
                )
            except Exception as exc:
                logger.warning(
                    "semantic_cache_lookup_failed request_id=%s error=%s",
                    request_id,
                    type(exc).__name__,
                )
                cached = None
            if cached is not None:
                cached_response, similarity = cached
                completion = ChatResponse.model_validate(cached_response)
                response.headers["X-Tomato-Cache"] = "hit"
                response.headers["X-Tomato-Cache-Similarity"] = f"{similarity:.4f}"
                response.headers["X-Tomato-Provider"] = completion.provider
                response.headers["X-Tomato-Fallback"] = "false"
                response_data = _openai_response(completion, request_id, int(time.time()))
                await _submit_trace(
                    request,
                    {
                        "team_id": team.id,
                        "request_id": request_id,
                        "route": route_name,
                        "provider": completion.provider,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cost_inr": 0,
                        "latency_ms": (time.perf_counter() - started) * 1000,
                        "cache_hit": True,
                        "status_code": 200,
                    },
                )
                return response_data
    response.headers["X-Tomato-Cache"] = "miss"

    reserved_inr = max(
        _estimated_cost(name, prompt_tokens_estimate, reserved_tokens)
        for name in call_order
    )
    if not await asyncio.to_thread(store.reserve_budget, team.id, reserved_inr):
        await trace_rejection(429)
        raise HTTPException(status_code=429, detail="Request would exceed the team budget")

    if payload.stream:
        return _stream_completion(
            request=request,
            response=response,
            team=team,
            store=store,
            providers=providers,
            order=call_order,
            messages=messages,
            payload=call_payload,
            request_id=request_id,
            started=started,
            prompt_tokens_estimate=prompt_tokens_estimate,
            chaos_provider=chaos_provider,
            route_name=route_name,
            reserved_inr=reserved_inr,
            reserved_tokens=reserved_tokens,
            background_tasks=background_tasks,
            shadow_requested=shadow_requested,
            ab_experiment=ab_experiment,
            ab_variant=ab_variant,
            ab_response_variant=ab_response_variant,
        )

    try:
        primary_started = time.perf_counter()
        completion, fallback = await _generate_with_fallback(
            order=call_order,
            providers=providers,
            payload=call_payload,
            messages=messages,
            request_id=request_id,
            chaos_provider=chaos_provider,
        )
        primary_latency_ms = (time.perf_counter() - primary_started) * 1000
    except HTTPException as exc:
        await asyncio.to_thread(store.settle_budget, team.id, reserved_inr, 0)
        await _submit_trace(
            request,
            {
                "team_id": team.id,
                "request_id": request_id,
                "route": route_name,
                "provider": None,
                "prompt_tokens": prompt_tokens_estimate,
                "completion_tokens": 0,
                "cost_inr": 0,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "fallback": bool(chaos_provider),
                "status_code": exc.status_code,
                **ab_trace_fields(),
            },
        )
        raise
    except Exception:
        await asyncio.to_thread(store.settle_budget, team.id, reserved_inr, 0)
        raise

    prompt_tokens = (
        completion.usage.input_tokens
        if completion.usage and completion.usage.input_tokens is not None
        else prompt_tokens_estimate
    )
    completion_tokens = (
        completion.usage.output_tokens
        if completion.usage and completion.usage.output_tokens is not None
        else estimate_tokens(
            completion.content
            or json.dumps(completion.tool_calls, separators=(",", ":"))
        )
    )
    total_tokens = (
        completion.usage.total_tokens
        if completion.usage and completion.usage.total_tokens is not None
        else prompt_tokens + completion_tokens
    )
    completion = completion.model_copy(
        update={
            "usage": UsageInfo(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                total_tokens=total_tokens,
            )
        }
    )
    cost = _cost_inr(completion.provider, prompt_tokens, completion_tokens)
    await asyncio.to_thread(store.settle_budget, team.id, reserved_inr, cost)
    response.headers["X-Tomato-Provider"] = completion.provider
    response.headers["X-Tomato-Fallback"] = str(fallback).lower()
    if can_cache and not fallback:
        try:
            if embedding is None:
                embedding = await embed_text(_request_text(messages))
            cache_scope = json.dumps(
                {
                    "model": payload.model or "auto",
                    "policy": team.route_policy,
                    "provider": completion.provider,
                    "top_p": payload.top_p,
                    "max_tokens": payload.max_tokens,
                    "embedding_provider": get_settings().embedding_provider,
                    "embedding_model": get_settings().embedding_model,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            await asyncio.to_thread(
                store.save_cached_response,
                team.id,
                cache_key,
                _request_text(messages),
                completion.model_dump(),
                time.time() + get_settings().semantic_cache_ttl_seconds,
                embedding=embedding,
                scope=cache_scope,
            )
        except Exception as exc:
            logger.warning(
                "semantic_cache_write_failed request_id=%s error=%s",
                request_id,
                type(exc).__name__,
            )

    await _submit_trace(
        request,
        {
            "team_id": team.id,
            "request_id": request_id,
            "route": route_name,
            "provider": completion.provider,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_inr": cost,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "fallback": fallback,
            "status_code": 200,
            **ab_trace_fields(),
        },
    )
    if shadow_requested and ab_experiment is None:
        response.headers["X-Tomato-Shadow"] = await _schedule_shadow_comparison(
            background_tasks=background_tasks,
            store=store,
            providers=providers,
            team=team,
            payload=call_payload,
            messages=messages,
            request_id=request_id,
            primary_content=_shadow_text(completion.content, completion.tool_calls),
            primary_provider=completion.provider,
            primary_model=completion.model,
            primary_latency_ms=primary_latency_ms,
            primary_prompt_tokens=prompt_tokens,
            primary_completion_tokens=completion_tokens,
            primary_cost_inr=cost,
            prompt_tokens_estimate=prompt_tokens_estimate,
            reserved_tokens=reserved_tokens,
        )
    return _openai_response(completion, request_id, int(time.time()))


def _stream_completion(
    *,
    request: Request,
    response: Response,
    team: Team,
    store: PlatformStore,
    providers: dict[str, BaseProvider],
    order: list[str],
    messages: list[ChatMessage],
    payload: ChatRequest,
    request_id: str,
    started: float,
    prompt_tokens_estimate: int,
    chaos_provider: str | None,
    route_name: str,
    reserved_inr: float,
    reserved_tokens: int,
    background_tasks: BackgroundTasks,
    shadow_requested: bool,
    ab_experiment: str | None,
    ab_variant: str | None,
    ab_response_variant: str | None,
) -> StreamingResponse:
    created = int(time.time())
    headers = {
        "X-Request-ID": request_id,
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "X-Tomato-Cache": "miss",
    }
    if shadow_requested:
        headers["X-Tomato-Shadow"] = (
            "skipped-ab-test"
            if ab_experiment is not None
            else (
                "requested"
                if get_settings().shadow_candidate_model
                else "not-configured"
            )
        )
    if ab_response_variant is not None:
        headers["X-Tomato-AB-Variant"] = ab_response_variant

    def ab_trace_fields() -> dict[str, str]:
        if ab_experiment is None or ab_variant is None:
            return {}
        return {
            "ab_experiment": ab_experiment,
            "ab_variant": ab_variant,
        }

    async def event_generator() -> AsyncIterator[str]:
        final_status = 200
        selected_provider: str | None = None
        fallback = False
        public_model = payload.model or "auto"
        prompt_tokens = prompt_tokens_estimate
        completion_tokens = 0
        primary_provider_latency_ms = 0.0
        finish_reason = "stop"
        yielded_content = False
        role_sent = False
        streamed_content: list[str] = []
        stream_completed = False

        def chunk(delta: dict[str, Any], reason: str | None = None) -> str:
            return "data: " + json.dumps(
                {
                    "id": f"chatcmpl-{request_id}",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": public_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": reason,
                        }
                    ],
                },
                separators=(",", ":"),
            ) + "\n\n"

        try:
            for provider_index, name in enumerate(order):
                if chaos_provider == name or not _circuit_allows(name):
                    fallback = True
                    continue
                provider = providers[name]
                selected_provider = name
                model = _provider_model(name, payload.model)
                public_model = model or getattr(
                    provider, "default_model", payload.model or "auto"
                )
                stream_options: dict[str, Any] = {}
                if payload.tools:
                    stream_options["tools"] = payload.tools
                if payload.max_tokens is not None:
                    stream_options["max_tokens"] = payload.max_tokens
                if payload.top_p is not None:
                    stream_options["top_p"] = payload.top_p
                provider_succeeded = False
                terminal_stream_error = False
                for attempt in range(_MAX_PROVIDER_RETRIES + 1):
                    provider_started = time.perf_counter()
                    try:
                        async for piece in provider.stream(
                            messages=messages,
                            model=model,
                            temperature=payload.temperature,
                            request_id=request_id,
                            **stream_options,
                        ):
                            if isinstance(piece, str):
                                if piece:
                                    if not role_sent:
                                        yield chunk({"role": "assistant"})
                                        role_sent = True
                                    yielded_content = True
                                    streamed_content.append(piece)
                                    completion_tokens += estimate_tokens(piece)
                                    yield chunk({"content": piece})
                            elif "usage" in piece:
                                usage = piece["usage"]
                                prompt_tokens = usage.get("input_tokens", prompt_tokens)
                                completion_tokens = usage.get(
                                    "output_tokens", completion_tokens
                                )
                            elif "tool_calls" in piece:
                                if not role_sent:
                                    yield chunk({"role": "assistant"})
                                    role_sent = True
                                yielded_content = True
                                finish_reason = "tool_calls"
                                yield chunk({"tool_calls": piece["tool_calls"]})
                            elif "finish_reason" in piece:
                                finish_reason = piece["finish_reason"]
                        _record_provider_result(name, True)
                        primary_provider_latency_ms = (
                            time.perf_counter() - provider_started
                        ) * 1000
                        _record_provider_latency(name, primary_provider_latency_ms)
                        fallback = fallback or provider_index > 0
                        provider_succeeded = True
                        if not role_sent:
                            yield chunk({"role": "assistant"})
                            role_sent = True
                        break
                    except Exception as exc:
                        _record_provider_result(name, False)
                        error_type, status_code, detail = _provider_failure_details(exc)
                        logger.warning(
                            "provider_stream_failed request_id=%s provider=%s "
                            "attempt=%s error_type=%s status_code=%s detail=%s",
                            request_id,
                            name,
                            attempt + 1,
                            error_type,
                            status_code,
                            detail,
                        )
                        fallback = True
                        if yielded_content:
                            final_status = 502
                            yield "data: " + json.dumps(
                                {"error": {"message": "Provider stream failed"}}
                            ) + "\n\n"
                            terminal_stream_error = True
                            break
                        if attempt < _MAX_PROVIDER_RETRIES:
                            await asyncio.sleep(0.05 * (attempt + 1))
                        else:
                            selected_provider = None
                if provider_succeeded or terminal_stream_error:
                    break
            else:
                final_status = 502
                yield "data: " + json.dumps(
                    {"error": {"message": "All configured providers failed"}}
                ) + "\n\n"
            yield chunk({}, finish_reason)
            yield "data: [DONE]\n\n"
            stream_completed = True
        finally:
            cost = (
                _cost_inr(selected_provider, prompt_tokens, completion_tokens)
                if selected_provider
                else 0.0
            )
            if selected_provider:
                await asyncio.to_thread(
                    store.settle_budget, team.id, reserved_inr, cost
                )
            else:
                await asyncio.to_thread(
                    store.settle_budget, team.id, reserved_inr, 0
                )
            await _submit_trace(
                request,
                {
                    "team_id": team.id,
                    "request_id": request_id,
                    "route": route_name,
                    "provider": selected_provider,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cost_inr": cost,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "fallback": fallback,
                    "status_code": final_status,
                    **ab_trace_fields(),
                },
            )
            if (
                shadow_requested
                and ab_experiment is None
                and stream_completed
                and final_status == 200
                and selected_provider
            ):
                await _schedule_shadow_comparison(
                    background_tasks=background_tasks,
                    store=store,
                    providers=providers,
                    team=team,
                    payload=payload,
                    messages=messages,
                    request_id=request_id,
                    primary_content="".join(streamed_content),
                    primary_provider=selected_provider,
                    primary_model=public_model,
                    primary_latency_ms=primary_provider_latency_ms,
                    primary_prompt_tokens=prompt_tokens,
                    primary_completion_tokens=completion_tokens,
                    primary_cost_inr=cost,
                    prompt_tokens_estimate=prompt_tokens_estimate,
                    reserved_tokens=reserved_tokens,
                )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=headers,
        background=background_tasks,
    )
