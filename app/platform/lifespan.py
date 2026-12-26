import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.platform.store import PlatformStore
from app.platform.tracing import RedisStreamQueue, create_redis_client


def create_job_queue(redis_url: str, prefix: str) -> RedisStreamQueue:
    return RedisStreamQueue(create_redis_client(redis_url), prefix)


@asynccontextmanager
async def store_lifespan(app: FastAPI) -> AsyncIterator[None]:
    store = PlatformStore(get_settings().database_url)
    try:
        await asyncio.to_thread(store.initialize)
    except BaseException:
        await asyncio.to_thread(store.close)
        raise

    app.state.platform_store = store
    try:
        yield
    finally:
        await asyncio.to_thread(store.close)


@asynccontextmanager
async def queue_lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with store_lifespan(app):
        settings = get_settings()
        job_queue = create_job_queue(settings.redis_url, settings.job_queue_prefix)
        try:
            await job_queue.ping()
        except BaseException:
            await job_queue.close()
            raise

        app.state.job_queue = job_queue
        try:
            yield
        finally:
            await job_queue.close()
