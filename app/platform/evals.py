import asyncio
import json
import logging
import string
import time
from typing import Any

import httpx

from app.config import get_settings
from app.platform.store import PlatformStore

logger = logging.getLogger("ai_gateway.evals")


def _render(template: str, values: dict[str, Any], strict: bool = True) -> str:
    normalized = {key: str(value) for key, value in values.items()}
    parsed = string.Template(template)
    return parsed.substitute(normalized) if strict else parsed.safe_substitute(normalized)


async def run_eval(
    *,
    store: PlatformStore,
    team_id: str,
    run_id: str,
    dataset_id: str,
    prompt_name: str,
    versions: list[int],
    models: list[str],
    gateway_base_url: str,
    worker_token: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    store.update_eval_run(run_id, "running")
    results: list[dict[str, Any]] = []
    try:
        from app.routes.gateway import _cost_inr, _model_provider

        dataset = store.get_eval_dataset(team_id, dataset_id)
        if dataset is None:
            raise ValueError("Evaluation dataset no longer exists")
        async with httpx.AsyncClient(
            transport=transport,
            base_url=gateway_base_url,
            timeout=httpx.Timeout(get_settings().request_timeout_seconds + 5),
            headers={
                "X-Tomato-Internal-Token": worker_token,
                "X-Tomato-Team-ID": team_id,
            },
        ) as client:
            for version in versions:
                prompt = store.get_prompt(prompt_name, team_id, version)
                if prompt is None:
                    raise ValueError(f"Prompt version {version} does not exist")
                for model in models:
                    case_results = []
                    latencies: list[float] = []
                    correct_count = 0
                    total_cost = 0.0
                    for case in dataset["cases"]:
                        variables = case.get("variables", {})
                        system_prompt = _render(prompt["template"], variables)
                        user_input = _render(case["input"], variables, strict=False)
                        started = time.perf_counter()
                        response = await client.post(
                            "/v1/chat/completions",
                            json={
                                "model": model,
                                "messages": [
                                    {"role": "system", "content": system_prompt},
                                    {"role": "user", "content": user_input},
                                ],
                            },
                        )
                        elapsed_ms = (time.perf_counter() - started) * 1000
                        latencies.append(elapsed_ms)
                        provider = (
                            response.headers.get("X-Tomato-Provider")
                            or _model_provider(model)
                        )
                        if response.status_code != 200:
                            failed_case = {
                                "correct": False,
                                "latency_ms": elapsed_ms,
                                "status_code": response.status_code,
                            }
                            if provider:
                                failed_case["provider"] = provider
                            case_results.append(failed_case)
                            continue
                        body = response.json()
                        answer = body["choices"][0]["message"].get("content") or ""
                        expected = str(case.get("expected", "")).strip().casefold()
                        correct = bool(expected) and expected in answer.casefold()
                        correct_count += int(correct)
                        usage = body.get("usage", {})
                        cost = _cost_inr(
                            provider or "",
                            usage.get("prompt_tokens", 0),
                            usage.get("completion_tokens", 0),
                        )
                        total_cost += cost
                        successful_case = {
                            "correct": correct,
                            "latency_ms": elapsed_ms,
                            "prompt_tokens": usage.get("prompt_tokens", 0),
                            "completion_tokens": usage.get("completion_tokens", 0),
                            "cost_inr": cost,
                        }
                        if provider:
                            successful_case["provider"] = provider
                        case_results.append(successful_case)
                    results.append(
                        {
                            "prompt_version": version,
                            "model": model,
                            "accuracy": correct_count / len(case_results) if case_results else 0,
                            "mean_latency_ms": (
                                sum(latencies) / len(latencies) if latencies else 0
                            ),
                            "cost_inr": total_cost,
                            "cases": case_results,
                        }
                    )
        store.update_eval_run(run_id, "completed", {"comparisons": results})
    except Exception as exc:
        logger.exception("eval_run_failed run_id=%s", run_id)
        store.update_eval_run(
            run_id,
            "failed",
            {"error": type(exc).__name__, "comparisons": results},
        )
