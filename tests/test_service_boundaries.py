from fastapi import FastAPI

from app.control_plane import app as control_plane_app
from app.main import app as gateway_app
from app.reference_agent import app as reference_agent_app


def _paths(app: FastAPI) -> set[str]:
    return set(app.openapi()["paths"])


def test_gateway_exposes_gateway_and_control_plane_routes() -> None:
    gateway_paths = _paths(gateway_app)
    control_plane_paths = _paths(control_plane_app)
    agent_paths = _paths(reference_agent_app)
    gateway_route_paths = {
        path for route in gateway_app.routes if (path := getattr(route, "path", None))
    }

    assert "/v1/chat/completions" in gateway_paths
    assert "/chat" not in gateway_paths
    assert "/chat/stream" not in gateway_paths
    assert "/api/admin/teams" in gateway_paths
    assert "/admin" in gateway_paths
    assert "/api/agent/refund" in gateway_paths
    assert "/" in gateway_route_paths
    assert "/api/admin/teams" in control_plane_paths
    assert "/api/agent/refund" not in control_plane_paths
    assert "/api/agent/refund" in agent_paths
    assert "/v1/chat/completions" not in agent_paths


def test_gateway_landing_page_links_to_both_demo_surfaces() -> None:
    from app.main import demo_home

    response = demo_home()

    assert 'href="/docs"' in response.body.decode()
    assert 'href="/admin"' in response.body.decode()
