from fastapi import FastAPI

from app.control_plane import app as control_plane_app
from app.main import app as gateway_app
from app.reference_agent import app as reference_agent_app


def _paths(app: FastAPI) -> set[str]:
    return set(app.openapi()["paths"])


def test_gateway_control_plane_and_reference_agent_have_separate_routes() -> None:
    gateway_paths = _paths(gateway_app)
    control_plane_paths = _paths(control_plane_app)
    agent_paths = _paths(reference_agent_app)

    assert "/v1/chat/completions" in gateway_paths
    assert "/api/admin/teams" not in gateway_paths
    assert "/api/agent/refund" not in gateway_paths
    assert "/api/admin/teams" in control_plane_paths
    assert "/api/agent/refund" not in control_plane_paths
    assert "/api/agent/refund" in agent_paths
    assert "/v1/chat/completions" not in agent_paths
