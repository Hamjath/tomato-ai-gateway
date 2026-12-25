import asyncio
import json
import math
import os
import socket
import threading
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
import psycopg
import uvicorn
from psycopg import sql

from app import main as main_module
from app.config import get_settings
from app.platform.tracing import create_redis_client
from app.providers.base import BaseProvider
from app.routes import gateway as gateway_routes
from app.schemas import ChatMessage, ChatResponse

_CONCURRENCY = 50
_PROVIDER_DELAY_SECONDS = 0.1


class SyntheticProvider(BaseProvider):
    name = "gemini"

    def __init__(self) -> None:
        self.durations_ms: dict[str, float] = {}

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
        return ChatResponse(
            request_id=request_id,
            provider=self.name,
            model=model or "synthetic",
            content="synthetic benchmark response",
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
        started = asyncio.get_running_loop().time()
        await asyncio.sleep(_PROVIDER_DELAY_SECONDS)
        self.durations_ms[request_id] = (
            asyncio.get_running_loop().time() - started
        ) * 1000
        yield "synthetic benchmark response"


def _database_url_for_schema(base_url: str, schema_name: str) -> str:
    parsed = urlsplit(base_url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query["options"] = f"-csearch_path={schema_name}"
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(query), parsed.fragment)
    )


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(fraction * len(ordered)) - 1]


def _measure_store_operations(store: Any) -> tuple[dict[str, list[float]], threading.Lock]:
    durations: dict[str, list[float]] = {}
    lock = threading.Lock()
    for name in ("get_team_by_key", "consume_request", "reserve_budget", "settle_budget"):
        original = getattr(store, name)

        def measured(*args: Any, _name: str = name, _original: Any = original, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return _original(*args, **kwargs)
            finally:
                with lock:
                    durations.setdefault(_name, []).append(
                        (time.perf_counter() - started) * 1000
                    )

        setattr(store, name, measured)
    return durations, lock


async def _run_benchmark() -> None:
    base_database_url = os.getenv("TEST_DATABASE_URL")
    if not base_database_url:
        raise RuntimeError("Set TEST_DATABASE_URL to a disposable PostgreSQL database")

    schema_name = f"benchmark_{uuid.uuid4().hex}"
    settings = get_settings()
    previous_database_url = settings.database_url
    previous_redis_url = settings.redis_url
    previous_prefix = settings.job_queue_prefix
    previous_gateway_url = settings.gateway_base_url
    original_get_providers = gateway_routes._get_providers
    redis_url = os.getenv("REDIS_URL", previous_redis_url)
    queue_prefix = f"benchmark-{uuid.uuid4().hex}"
    server_task: asyncio.Task[None] | None = None
    server: uvicorn.Server | None = None
    schema_created = False
    redis_ready = False

    try:
        with psycopg.connect(base_database_url, autocommit=True) as connection:
            connection.execute(
                sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name))
            )
        schema_created = True
        isolated_database_url = _database_url_for_schema(
            base_database_url, schema_name
        )
        provider = SyntheticProvider()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]

        settings.database_url = isolated_database_url
        settings.redis_url = redis_url
        settings.job_queue_prefix = queue_prefix
        settings.gateway_base_url = f"http://127.0.0.1:{port}"
        gateway_routes._get_providers = lambda: {"gemini": provider}

        server = uvicorn.Server(
            uvicorn.Config(
                main_module.app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                access_log=False,
            )
        )
        server_task = asyncio.create_task(server.serve())
        while not server.started:
            if server_task.done():
                await server_task
                raise RuntimeError("Gateway server stopped before startup completed")
            await asyncio.sleep(0.05)
        redis_ready = True

        api_keys = [
            main_module.app.state.platform_store.create_team(
                name=f"stream-benchmark-{index}",
                rpm=1000,
                budget_inr=1000.0,
            )[1]
            for index in range(_CONCURRENCY)
        ]
        store_durations, store_durations_lock = _measure_store_operations(
            main_module.app.state.platform_store
        )

        async with httpx.AsyncClient(
            base_url=settings.gateway_base_url,
            timeout=30,
        ) as client:
            async def request_stream(api_key: str) -> tuple[float, float]:
                started = asyncio.get_running_loop().time()
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "gemini",
                        "messages": [{"role": "user", "content": "benchmark"}],
                        "stream": True,
                    },
                ) as response:
                    if response.status_code != 200:
                        await response.aread()
                        raise RuntimeError(
                            f"Benchmark request failed with HTTP {response.status_code}"
                        )
                    request_id = response.headers["X-Request-ID"]
                    async for _ in response.aiter_bytes():
                        pass
                total_ms = (asyncio.get_running_loop().time() - started) * 1000
                provider_ms = provider.durations_ms.pop(request_id)
                return total_ms, provider_ms

            await asyncio.gather(
                *(request_stream(api_key) for api_key in api_keys)
            )
            queue = main_module.app.state.job_queue
            await queue.redis.delete(queue.trace_stream)
            with store_durations_lock:
                store_durations.clear()
            measurements = await asyncio.gather(
                *(request_stream(api_key) for api_key in api_keys)
            )

        total_ms = [measurement[0] for measurement in measurements]
        overhead_ms = [
            total - provider_duration
            for total, provider_duration in measurements
        ]
        queued_traces = await queue.redis.xlen(queue.trace_stream)
        with store_durations_lock:
            store_operation_p95_ms = {
                name: round(_percentile(values, 0.95), 2)
                for name, values in store_durations.items()
            }
        p95_overhead_ms = _percentile(overhead_ms, 0.95)
        print(
            json.dumps(
                {
                    "concurrent_streams": _CONCURRENCY,
                    "warmup_streams": _CONCURRENCY,
                    "teams": len(api_keys),
                    "synthetic_provider_delay_ms": _PROVIDER_DELAY_SECONDS * 1000,
                    "p50_total_ms": round(_percentile(total_ms, 0.50), 2),
                    "p95_total_ms": round(_percentile(total_ms, 0.95), 2),
                    "p50_gateway_overhead_ms": round(
                        _percentile(overhead_ms, 0.50), 2
                    ),
                    "p95_gateway_overhead_ms": round(p95_overhead_ms, 2),
                    "queued_traces": queued_traces,
                    "store_operation_p95_ms": store_operation_p95_ms,
                    "p95_target_ms": 50,
                    "target_met": p95_overhead_ms < 50,
                },
                indent=2,
            )
        )
        if queued_traces != _CONCURRENCY:
            raise RuntimeError(
                f"Expected {_CONCURRENCY} trace jobs, observed {queued_traces}"
            )
        if p95_overhead_ms >= 50:
            raise RuntimeError("Gateway-overhead p95 did not meet the 50 ms target")
    finally:
        try:
            if server_task is not None and server is not None and not server_task.done():
                server.should_exit = True
                await server_task
        finally:
            settings.database_url = previous_database_url
            settings.redis_url = previous_redis_url
            settings.job_queue_prefix = previous_prefix
            settings.gateway_base_url = previous_gateway_url
            gateway_routes._get_providers = original_get_providers

            try:
                if redis_ready:
                    redis = create_redis_client(redis_url)
                    try:
                        await redis.delete(
                            f"{queue_prefix}:traces",
                            f"{queue_prefix}:evals",
                            f"{queue_prefix}:dead-letter",
                        )
                    finally:
                        await redis.aclose()
            finally:
                if schema_created:
                    with psycopg.connect(base_database_url, autocommit=True) as connection:
                        connection.execute(
                            sql.SQL("DROP SCHEMA {} CASCADE").format(
                                sql.Identifier(schema_name)
                            )
                        )


if __name__ == "__main__":
    asyncio.run(_run_benchmark())
