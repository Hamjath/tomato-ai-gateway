import time

from app.platform.store import PlatformStore


def test_latest_provider_quality_scores_use_completed_team_evals(postgres_url):
    store = PlatformStore(postgres_url)
    store.initialize()
    team, _ = store.create_team()
    other_team, _ = store.create_team(name="other")
    dataset_id = store.create_eval_dataset(team.id, "quality", [])

    older_run_id = store.create_eval_run(
        team.id, dataset_id, "quality", [1], ["gemini", "openai"]
    )
    store.update_eval_run(
        older_run_id,
        "completed",
        {
            "comparisons": [
                {
                    "model": "gemini",
                    "cases": [{"provider": "gemini", "correct": True}],
                },
                {
                    "model": "openai",
                    "cases": [{"provider": "openai", "correct": True}],
                },
            ]
        },
    )
    time.sleep(0.01)
    latest_run_id = store.create_eval_run(
        team.id, dataset_id, "quality", [1], ["gemini"]
    )
    store.update_eval_run(
        latest_run_id,
        "completed",
        {
            "comparisons": [
                {
                    "model": "gemini",
                    "cases": [
                        {"provider": "gemini", "correct": False},
                        {
                            "provider": "gemini",
                            "correct": False,
                            "status_code": 503,
                        },
                    ],
                }
            ]
        },
    )

    assert store.get_latest_provider_quality_scores(team.id) == {
        "gemini": 0.0,
        "openai": 1.0,
    }
    assert store.get_latest_provider_quality_scores(other_team.id) == {}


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
    store.save_shadow_report(
        {
            "team_id": team.id,
            "request_id": "shadow-req",
            "primary_provider": "gemini",
            "primary_model": "gemini-test",
            "shadow_provider": "groq",
            "shadow_model": "groq-test",
            "primary_latency_ms": 20,
            "shadow_latency_ms": 30,
            "primary_cost_inr": 0.1,
            "shadow_cost_inr": 0.2,
            "text_similarity": 0.75,
            "status": "completed",
        }
    )

    dashboard = store.dashboard()

    assert dashboard["requests_24h"] == 4
    assert dashboard["error_rate_24h"] == 0.25
    assert dashboard["p50_latency_ms_24h"] == 25
    assert dashboard["p95_latency_ms_24h"] == 40
    assert dashboard["cache_hit_rate_24h"] == 0.25
    assert dashboard["spend_inr_24h"] == 1.2
    assert dashboard["spend_by_team"] == [{"team": "support", "spend_inr": 1.2}]


def test_trace_persistence_is_idempotent(postgres_url):
    store = PlatformStore(postgres_url)
    store.initialize()
    team, _ = store.create_team()
    trace = {
        "trace_id": "trace-1",
        "team_id": team.id,
        "request_id": "request-1",
        "route": "/v1/chat/completions",
        "latency_ms": 12,
        "status_code": 200,
    }
    store.save_trace(trace)
    store.save_trace(trace)

    traces = store.list_traces(team_id=team.id)
    assert len(traces) == 1
    assert traces[0]["request_id"] == "request-1"
