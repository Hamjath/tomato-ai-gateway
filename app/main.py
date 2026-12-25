import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.config import get_settings
from app.middleware.logging import RequestLoggingMiddleware
from app.platform.store import PlatformStore
from app.platform.tracing import RedisStreamQueue, create_redis_client
from app.routes.chat import router as chat_router
from app.routes.agent import router as agent_router
from app.routes.gateway import router as gateway_router
from app.routes.health import router as health_router
from app.routes.platform import router as platform_router

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = PlatformStore(settings.database_url)
    job_queue = create_job_queue(settings.redis_url, settings.job_queue_prefix)
    try:
        await asyncio.to_thread(store.initialize)
        await job_queue.ping()
    except Exception:
        try:
            await job_queue.close()
        finally:
            await asyncio.to_thread(store.close)
        raise
    app.state.platform_store = store
    app.state.job_queue = job_queue
    try:
        yield
    finally:
        try:
            from app.routes.chat import close_provider_clients

            await close_provider_clients()
        finally:
            try:
                await job_queue.close()
            finally:
                await asyncio.to_thread(store.close)


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(RequestLoggingMiddleware)
app.include_router(health_router)
app.include_router(chat_router)
app.include_router(gateway_router)
app.include_router(platform_router)
app.include_router(agent_router)


def create_job_queue(redis_url: str, prefix: str) -> RedisStreamQueue:
    return RedisStreamQueue(create_redis_client(redis_url), prefix)