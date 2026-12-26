import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.middleware.logging import RequestLoggingMiddleware
from app.platform.lifespan import queue_lifespan
from app.routes.agent import router as agent_router
from app.routes.chat import router as chat_router
from app.routes.gateway import router as gateway_router
from app.routes.health import router as health_router
from app.worker import run_worker

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with queue_lifespan(app):
        try:
            if settings.run_inline_worker:
                async with asyncio.TaskGroup() as tasks:
                    worker_task = tasks.create_task(run_worker())
                    try:
                        yield
                    finally:
                        worker_task.cancel()
            else:
                yield
        finally:
            from app.routes.chat import close_provider_clients

            await close_provider_clients()


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(RequestLoggingMiddleware)
app.include_router(health_router)
app.include_router(agent_router)
app.include_router(chat_router)
app.include_router(gateway_router)