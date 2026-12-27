import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Mount, Route
from starlette.testclient import TestClient

from app.mcp_server import AdminTokenMiddleware, create_admin_mcp_app


def test_mcp_admin_middleware_requires_exactly_one_valid_token(monkeypatch):
    monkeypatch.setattr(
        "app.mcp_server.get_settings",
        lambda: SimpleNamespace(admin_token="test-admin-token"),
    )
    app = Starlette(
        routes=[
            Route("/", lambda _: PlainTextResponse("ok")),
        ]
    )
    client = TestClient(AdminTokenMiddleware(app))

    assert client.get("/").status_code == 401
    assert client.get("/", headers={"X-Tomato-Admin-Token": "wrong"}).status_code == 401
    duplicate = [
        ("X-Tomato-Admin-Token", "test-admin-token"),
        ("X-Tomato-Admin-Token", "test-admin-token"),
    ]
    assert client.get("/", headers=duplicate).status_code == 401
    response = client.get(
        "/", headers={"X-Tomato-Admin-Token": "test-admin-token"}
    )
    assert response.status_code == 200
    assert response.text == "ok"


def test_mcp_admin_middleware_fails_closed_when_admin_token_is_unconfigured(
    monkeypatch,
):
    monkeypatch.setattr(
        "app.mcp_server.get_settings",
        lambda: SimpleNamespace(admin_token=None),
    )
    app = Starlette(routes=[Route("/", lambda _: PlainTextResponse("ok"))])

    response = TestClient(AdminTokenMiddleware(app)).get(
        "/", headers={"X-Tomato-Admin-Token": "any-value"}
    )

    assert response.status_code == 503


def test_mcp_tool_is_authenticated_and_returns_yesterdays_team_spend(monkeypatch):
    monkeypatch.setattr(
        "app.mcp_server.get_settings",
        lambda: SimpleNamespace(
            admin_token="test-admin-token",
            gateway_base_url="http://testserver",
        ),
    )

    class FakeStore:
        def team_spend_between(self, start_time, end_time):
            assert end_time - start_time == 24 * 60 * 60
            return [{"team": "support", "spend_inr": 1.25}]

    server, mcp_app = create_admin_mcp_app(FakeStore)

    @asynccontextmanager
    async def lifespan(_):
        async with server.session_manager.run():
            yield

    app = Starlette(
        routes=[Mount("/mcp", app=mcp_app)],
        lifespan=lifespan,
    )
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "X-Tomato-Admin-Token": "test-admin-token",
    }

    with TestClient(app) as client:
        initialized = client.post(
            "/mcp/",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0"},
                },
            },
        )
        assert initialized.status_code == 200
        session_id = initialized.headers["mcp-session-id"]
        response = client.post(
            "/mcp/",
            headers={
                **headers,
                "Mcp-Session-Id": session_id,
                "Mcp-Protocol-Version": "2025-03-26",
            },
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "team_spend_yesterday",
                    "arguments": {},
                },
            },
        )
        assert response.status_code == 200
        payload = json.loads(
            next(
                line.removeprefix("data: ")
                for line in response.text.splitlines()
                if line.startswith("data: ")
            )
        )

    result = payload["result"]
    assert not result.get("isError", False)
    output = result.get("structuredContent")
    if output is None:
        output = json.loads(result["content"][0]["text"])
    assert output["date_utc"]
    assert output["teams"] == [{"team": "support", "spend_inr": 1.25}]
