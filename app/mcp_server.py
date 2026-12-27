import asyncio
import hmac
import os
from collections.abc import Callable
from datetime import datetime, time, timedelta, timezone
from typing import Any, Protocol
from urllib.parse import urlsplit

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import get_settings


class SpendStore(Protocol):
    def team_spend_between(
        self, start_time: float, end_time: float
    ) -> list[dict[str, Any]]: ...


class AdminTokenMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        expected = get_settings().admin_token
        if not expected:
            response = JSONResponse(
                {"detail": "Admin API is not configured"}, status_code=503
            )
        else:
            supplied = [
                value
                for name, value in scope.get("headers", [])
                if name.lower() == b"x-tomato-admin-token"
            ]
            if len(supplied) != 1 or not hmac.compare_digest(
                supplied[0], expected.encode("utf-8")
            ):
                response = JSONResponse(
                    {"detail": "Invalid admin token"}, status_code=401
                )
            else:
                await self.app(scope, receive, send)
                return

        await response(scope, receive, send)


def create_admin_mcp_app(
    get_store: Callable[[], SpendStore],
) -> tuple[MCPServer, ASGIApp]:
    server = MCPServer(
        name="tomato-admin",
        instructions="Read-only team spending reports for the Tomato AI Gateway.",
    )

    @server.tool()
    async def team_spend_yesterday() -> dict[str, Any]:
        """Return each team's spend for the previous UTC calendar day, ranked by spend."""
        yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
        start = datetime.combine(yesterday, time.min, tzinfo=timezone.utc)
        end = start + timedelta(days=1)
        spend = await asyncio.to_thread(
            get_store().team_spend_between, start.timestamp(), end.timestamp()
        )
        return {"date_utc": yesterday.isoformat(), "teams": spend}

    settings = get_settings()
    base_url = urlsplit(settings.gateway_base_url)
    if not base_url.hostname:
        raise ValueError(
            "GATEWAY_BASE_URL must contain a hostname for MCP transport security"
        )
    allowed_hosts = [base_url.netloc]
    allowed_origins = [f"{base_url.scheme}://{base_url.netloc}"]
    public_origin = getattr(settings, "mcp_public_origin", None) or os.getenv(
        "RENDER_EXTERNAL_URL"
    )
    if public_origin:
        public_url = urlsplit(public_origin)
        if (
            public_url.scheme not in {"http", "https"}
            or not public_url.hostname
            or public_url.path not in {"", "/"}
            or public_url.query
            or public_url.fragment
        ):
            raise ValueError(
                "MCP_PUBLIC_ORIGIN must be an HTTP(S) origin without a path"
            )
        allowed_hosts.append(public_url.netloc)
        allowed_origins.append(
            f"{public_url.scheme}://{public_url.netloc}"
        )
    mcp_app = server.streamable_http_app(
        streamable_http_path="/",
        transport_security=TransportSecuritySettings(
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        ),
    )
    return server, AdminTokenMiddleware(mcp_app)
