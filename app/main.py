import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.config import get_settings
from app.middleware.logging import RequestLoggingMiddleware
from app.platform.store import PlatformStore
from app.platform.tracing import TracePipeline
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
    await asyncio.to_thread(store.initialize)
    trace_pipeline = TracePipeline(store, settings.trace_queue_size)
    trace_pipeline.start()
    app.state.platform_store = store
    app.state.trace_pipeline = trace_pipeline
    try:
        yield
    finally:
        background_tasks = getattr(app.state, "background_tasks", set())
        if background_tasks:
            await asyncio.gather(*background_tasks, return_exceptions=True)
        try:
            from app.routes.chat import close_provider_clients

            await close_provider_clients()
        finally:
            await trace_pipeline.close()


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(RequestLoggingMiddleware)
app.include_router(health_router)
app.include_router(chat_router)
app.include_router(gateway_router)
app.include_router(platform_router)
app.include_router(agent_router)