import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import main
from app.routes import chat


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

    monkeypatch.setattr(main, "run_worker", fake_run_worker)
    monkeypatch.setattr(main, "queue_lifespan", fake_queue_lifespan)
    monkeypatch.setattr(main.settings, "run_inline_worker", True)
    monkeypatch.setattr(chat, "close_provider_clients", fake_close_provider_clients)

    async def exercise_lifespan() -> None:
        async with main.lifespan(FastAPI()):
            await asyncio.wait_for(started.wait(), timeout=1)

    asyncio.run(exercise_lifespan())

    assert stopped.is_set()
