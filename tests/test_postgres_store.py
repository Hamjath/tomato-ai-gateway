import uuid

from app.platform.store import PlatformStore


def test_postgres_store_round_trips_platform_data(postgres_url):
    store = PlatformStore(postgres_url)
    store.initialize()
    team, api_key = store.create_team(
        name=f"postgres-test-{uuid.uuid4()}",
        rpm=1,
        budget_inr=2.0,
    )
    try:
        assert store.get_team_by_key(api_key) == team
        assert store.consume_request(team, now=100)
        assert not store.consume_request(team, now=100)
        assert store.reserve_budget(team.id, 0.5)
        store.settle_budget(team.id, reserved_inr=0.5, actual_cost_inr=0.25)

        prompt = store.create_prompt("postgres-test", "Hello $name", team.id)
        assert store.get_prompt("postgres-test", team.id)["version"] == prompt["version"]
        assert store.promote_prompt("postgres-test", prompt["version"], team.id)

        store.save_cached_response(
            team.id,
            "cache-key",
            "hello",
            {"answer": "world"},
            expires_at=200,
            embedding=[1.0, 0.0],
            scope="test",
        )
        assert store.get_cached_response(team.id, "cache-key", now=100) == {
            "answer": "world"
        }

        store.save_trace(
            {
                "team_id": team.id,
                "request_id": "postgres-request",
                "route": "/v1/chat/completions",
                "latency_ms": 12,
                "status_code": 200,
            }
        )
        assert store.list_traces(team.id)[0]["request_id"] == "postgres-request"
    finally:
        with store._connect() as connection:
            for table in (
                "api_requests",
                "traces",
                "semantic_cache",
                "prompts",
                "eval_runs",
                "eval_datasets",
            ):
                connection.execute(f"DELETE FROM {table} WHERE team_id = ?", (team.id,))
            connection.execute("DELETE FROM teams WHERE id = ?", (team.id,))
