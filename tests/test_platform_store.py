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


def test_ab_test_report_aggregates_latency_errors_usage_and_spend(postgres_url):
    store = PlatformStore(postgres_url)
    store.initialize()
    team, _ = store.create_team()
    for index, (variant, latency, status_code) in enumerate(
        (
            ("control", 10, 200),
            ("control", 20, 500),
            ("candidate", 30, 200),
            ("candidate", 40, 200),
        )
    ):
        store.save_trace(
            {
                "team_id": team.id,
                "request_id": f"ab-{index}",
                "route": "/v1/chat/completions",
                "latency_ms": latency,
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "cost_inr": 0.1,
                "fallback": variant == "candidate" and index == 2,
                "ab_experiment": "groq",
                "ab_variant": variant,
                "status_code": status_code,
            }
        )

    report = store.ab_test_report("groq")

    assert report["window_hours"] == 24
    assert report["variants"] == [
        {
            "variant": "control",
            "requests": 2,
            "error_rate": 0.5,
            "p50_latency_ms": 15,
            "p95_latency_ms": 20.0,
            "spend_inr": 0.2,
            "prompt_tokens": 4,
            "completion_tokens": 6,
            "fallbacks": 0,
        },
        {
            "variant": "candidate",
            "requests": 2,
            "error_rate": 0.0,
            "p50_latency_ms": 35,
            "p95_latency_ms": 40.0,
            "spend_inr": 0.2,
            "prompt_tokens": 4,
            "completion_tokens": 6,
            "fallbacks": 1,
        },
    ]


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


def test_team_spend_between_includes_completed_shadow_costs_and_excludes_boundaries(
    postgres_url,
):
    store = PlatformStore(postgres_url)
    store.initialize()
    highest_spend, _ = store.create_team(name="highest")
    lower_spend, _ = store.create_team(name="lower")

    store.save_trace(
        {
            "team_id": highest_spend.id,
            "request_id": "inside",
            "route": "/v1/chat/completions",
            "latency_ms": 10,
            "cost_inr": 0.3,
            "status_code": 200,
            "created_at": 150,
        }
    )
    store.save_trace(
        {
            "team_id": lower_spend.id,
            "request_id": "end-boundary",
            "route": "/v1/chat/completions",
            "latency_ms": 10,
            "cost_inr": 5.0,
            "status_code": 200,
            "created_at": 200,
        }
    )
    store.save_shadow_report(
        {
            "team_id": highest_spend.id,
            "request_id": "shadow",
            "primary_provider": "gemini",
            "primary_model": "gemini-test",
            "shadow_model": "groq-test",
            "primary_latency_ms": 10,
            "primary_cost_inr": 0.1,
            "shadow_cost_inr": 0.2,
            "status": "completed",
            "created_at": 150,
        }
    )
    store.save_shadow_report(
        {
            "team_id": lower_spend.id,
            "request_id": "failed-shadow",
            "primary_provider": "gemini",
            "primary_model": "gemini-test",
            "shadow_model": "groq-test",
            "primary_latency_ms": 10,
            "shadow_cost_inr": 4.0,
            "status": "failed",
            "created_at": 150,
        }
    )

    assert store.team_spend_between(100, 200) == [
        {"team": "highest", "spend_inr": 0.5}
    ]
