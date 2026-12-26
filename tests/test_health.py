from fastapi.testclient import TestClient
from app.main import app
from app.config import get_settings

client = TestClient(app)


def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(get_settings(), "groq_api_key", "test-groq-key")
    monkeypatch.setattr(get_settings(), "openrouter_api_key", "test-openrouter-key")
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["providers"]["groq"] is True
    assert response.json()["providers"]["openrouter"] is True