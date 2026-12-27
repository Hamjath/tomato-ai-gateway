import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import main


def test_inline_worker_starts_and_stops_with_gateway(monkeypatch) -> None:
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def fake_run_worker() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    @asynccontextmanager
    async def fake_queue_lifespan(_app):
        yield

    async def fake_close_provider_clients() -> None:
        pass

    @asynccontextmanager
    async def fake_mcp_lifespan():
        yield

    monkeypatch.setattr(main, "run_worker", fake_run_worker)
    monkeypatch.setattr(main, "queue_lifespan", fake_queue_lifespan)
    monkeypatch.setattr(main.mcp_server.session_manager, "run", fake_mcp_lifespan)
    monkeypatch.setattr(main.settings, "run_inline_worker", True)
    monkeypatch.setattr(main, "close_provider_clients", fake_close_provider_clients)

    async def exercise_lifespan() -> None:
        async with main.lifespan(FastAPI()):
            await asyncio.wait_for(started.wait(), timeout=1)

    asyncio.run(exercise_lifespan())

    assert stopped.is_set()


def test_inline_worker_restarts_after_unexpected_exit(monkeypatch) -> None:
    restarted = asyncio.Event()
    calls = 0

    async def flaky_run_worker() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary worker failure")
        restarted.set()
        await asyncio.Event().wait()

    @asynccontextmanager
    async def fake_queue_lifespan(_app):
        yield

    async def fake_close_provider_clients() -> None:
        pass

    @asynccontextmanager
    async def fake_mcp_lifespan():
        yield

    monkeypatch.setattr(main, "run_worker", flaky_run_worker)
    monkeypatch.setattr(main, "queue_lifespan", fake_queue_lifespan)
    monkeypatch.setattr(main.mcp_server.session_manager, "run", fake_mcp_lifespan)
    monkeypatch.setattr(main.settings, "run_inline_worker", True)
    monkeypatch.setattr(main, "_INLINE_WORKER_RESTART_DELAY_SECONDS", 0)
    monkeypatch.setattr(main, "close_provider_clients", fake_close_provider_clients)

    async def exercise_lifespan() -> None:
        async with main.lifespan(FastAPI()):
            await asyncio.wait_for(restarted.wait(), timeout=1)

    asyncio.run(exercise_lifespan())

    assert calls == 2
