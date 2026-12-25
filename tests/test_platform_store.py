import asyncio

from app.platform.store import PlatformStore
from app.platform.tracing import TracePipeline


def test_budget_reservations_and_rpm_are_atomic(postgres_url):
    store = PlatformStore(postgres_url)
    store.initialize()
    team, _ = store.create_team(rpm=1, budget_inr=1.0)

    assert store.consume_request(team, now=100)
    assert not store.consume_request(team, now=100)
    assert store.reserve_budget(team.id, 0.6)
    assert not store.reserve_budget(team.id, 0.5)
    store.settle_budget(team.id, reserved_inr=0.6, actual_cost_inr=0.4)
    assert store.reserve_budget(team.id, 0.6)


def test_dashboard_reports_percentiles_spend_and_cache_hits(postgres_url):
    store = PlatformStore(postgres_url)
    store.initialize()
    team, _ = store.create_team(name="support")
    for index, latency in enumerate((10, 20, 30, 40)):
        store.save_trace(
            {
                "team_id": team.id,
                "request_id": f"req-{index}",
                "route": "/v1/chat/completions",
                "provider": "gemini",
                "latency_ms": latency,
                "cost_inr": 0.25,
                "cache_hit": index == 0,
                "status_code": 500 if index == 3 else 200,
            }
        )

    dashboard = store.dashboard()

    assert dashboard["requests_24h"] == 4
    assert dashboard["error_rate_24h"] == 0.25
    assert dashboard["p50_latency_ms_24h"] == 25
    assert dashboard["p95_latency_ms_24h"] == 40
    assert dashboard["cache_hit_rate_24h"] == 0.25
    assert dashboard["spend_by_team"] == [{"team": "support", "spend_inr": 1.0}]


def test_trace_pipeline_persists_without_inline_store_write(postgres_url):
    store = PlatformStore(postgres_url)
    store.initialize()
    team, _ = store.create_team()

    async def send_trace() -> None:
        pipeline = TracePipeline(store, maxsize=2)
        pipeline.start()
        pipeline.submit(
            {
                "team_id": team.id,
                "request_id": "request-1",
                "route": "/v1/chat/completions",
                "latency_ms": 12,
                "status_code": 200,
            }
        )
        await pipeline.queue.join()
        await pipeline.close()

    asyncio.run(send_trace())

    traces = store.list_traces(team_id=team.id)
    assert len(traces) == 1
    assert traces[0]["request_id"] == "request-1"
