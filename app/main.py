import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.config import get_settings
from app.middleware.logging import RequestLoggingMiddleware
from app.mcp_server import create_admin_mcp_app
from app.platform.lifespan import queue_lifespan
from app.providers.registry import close_provider_clients
from app.routes.agent import router as agent_router
from app.routes.gateway import router as gateway_router
from app.routes.health import router as health_router
from app.routes.platform import router as platform_router
from app.worker import run_worker

settings = get_settings()
_INLINE_WORKER_RESTART_DELAY_SECONDS = 5

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


async def _run_inline_worker() -> None:
    worker_logger = logging.getLogger("ai_gateway.worker")
    while True:
        try:
            await run_worker()
        except asyncio.CancelledError:
            raise
        except Exception:
            worker_logger.exception(
                "inline_worker_stopped; retrying_in_seconds=%s",
                _INLINE_WORKER_RESTART_DELAY_SECONDS,
            )
            await asyncio.sleep(_INLINE_WORKER_RESTART_DELAY_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp_server.session_manager.run():
        async with queue_lifespan(app):
            try:
                if settings.run_inline_worker:
                    async with asyncio.TaskGroup() as tasks:
                        worker_task = tasks.create_task(_run_inline_worker())
                        try:
                            yield
                        finally:
                            worker_task.cancel()
                else:
                    yield
            finally:
                await close_provider_clients()


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(RequestLoggingMiddleware)
app.include_router(health_router)
app.include_router(agent_router)
app.include_router(gateway_router)
app.include_router(platform_router)
mcp_server, mcp_app = create_admin_mcp_app(
    lambda: app.state.platform_store
)
app.mount("/mcp", mcp_app)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo_home() -> HTMLResponse:
    return HTMLResponse(
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Tomato AI Platform</title>
</head>
<body>
  <main>
    <h1>Tomato AI Platform</h1>
    <p>Explore the live gateway API and control plane:</p>
    <ul>
      <li><a href="/docs">Gateway API docs (chat and refund agent)</a></li>
      <li><a href="/admin">Control plane dashboard</a></li>
      <li><a href="/health">Service health</a></li>
    </ul>
  </main>
</body>
</html>"""
    )