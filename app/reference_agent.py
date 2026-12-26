import logging

from fastapi import FastAPI

from app.config import get_settings
from app.middleware.logging import RequestLoggingMiddleware
from app.platform.lifespan import store_lifespan
from app.routes.agent import router as agent_router

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

app = FastAPI(title=f"{settings.app_name} Refund Agent", lifespan=store_lifespan)
app.add_middleware(RequestLoggingMiddleware)
app.include_router(agent_router)
