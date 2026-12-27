from __future__ import annotations

import hashlib
import json
import math
import secrets
import statistics
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class Team:
    id: str
    name: str
    rpm: int
    budget_inr: float
    budget_used_inr: float
    blocked_topics: list[str]
    route_policy: str


class DuplicateTeamNameError(ValueError):
    pass


class _PostgresConnection:
    def __init__(self, connection_context: Any) -> None:
        self._connection_context = connection_context
        self._connection: Any = None

    def __enter__(self) -> _PostgresConnection:
        self._connection = self._connection_context.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Any:
        return self._connection_context.__exit__(exc_type, exc_value, traceback)

    def execute(self, query: str, parameters: Any = ()) -> Any:
        return self._connection.execute(query.replace("?", "%s"), parameters)

    def commit(self) -> None:
        self._connection.commit()

    def rollback(self) -> None:
        self._connection.rollback()


class PlatformStore:
    def __init__(self, dsn: str) -> None:
        if not dsn.startswith(("postgresql://", "postgres://")):
            raise ValueError("DATABASE_URL must use PostgreSQL")
        self.dsn = (
            "postgresql://" + dsn.removeprefix("postgres://")
            if dsn.startswith("postgres://")
            else dsn
        )
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self._pool = ConnectionPool(
            conninfo=self.dsn,
            min_size=0,
            max_size=50,
            timeout=10,
            kwargs={"connect_timeout": 10, "row_factory": dict_row},
            open=False,
        )

    def _connect(self) -> Any:
        return _PostgresConnection(self._pool.connection(timeout=10))

    def _execute(self, connection: Any, query: str, parameters: Any = ()) -> Any:
        return connection.execute(query, parameters)

    def _begin_write(self, connection: Any) -> None:
        self._execute(connection, "SELECT 1")

    def initialize(self) -> None:
        self._pool.open(wait=True)
        with self._connect() as connection:
            schema = """
                CREATE TABLE IF NOT EXISTS teams (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    api_key_hash TEXT NOT NULL UNIQUE,
                    rpm INTEGER NOT NULL,
                    budget_inr DOUBLE PRECISION NOT NULL,
                    budget_used_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
                    budget_reserved_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
                    blocked_topics_json TEXT NOT NULL DEFAULT '[]',
                    route_policy TEXT NOT NULL DEFAULT 'cheapest',
                    created_at DOUBLE PRECISION NOT NULL
                );
                CREATE TABLE IF NOT EXISTS api_requests (
                    id BIGSERIAL PRIMARY KEY,
                    team_id TEXT NOT NULL REFERENCES teams(id),
                    created_at DOUBLE PRECISION NOT NULL
                );
                CREATE INDEX IF NOT EXISTS api_requests_team_time
                    ON api_requests(team_id, created_at);
                CREATE TABLE IF NOT EXISTS traces (
                    id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL REFERENCES teams(id),
                    request_id TEXT NOT NULL,
                    route TEXT NOT NULL,
                    provider TEXT,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
                    latency_ms DOUBLE PRECISION NOT NULL,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    fallback INTEGER NOT NULL DEFAULT 0,
                    ab_experiment TEXT,
                    ab_variant TEXT,
                    status_code INTEGER NOT NULL,
                    created_at DOUBLE PRECISION NOT NULL
                );
                CREATE INDEX IF NOT EXISTS traces_team_time
                    ON traces(team_id, created_at);
                CREATE TABLE IF NOT EXISTS shadow_reports (
                    id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL REFERENCES teams(id),
                    request_id TEXT NOT NULL,
                    primary_provider TEXT NOT NULL,
                    primary_model TEXT NOT NULL,
                    shadow_provider TEXT,
                    shadow_model TEXT NOT NULL,
                    primary_latency_ms DOUBLE PRECISION NOT NULL,
                    shadow_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
                    primary_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    primary_completion_tokens INTEGER NOT NULL DEFAULT 0,
                    shadow_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    shadow_completion_tokens INTEGER NOT NULL DEFAULT 0,
                    primary_cost_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
                    shadow_cost_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
                    text_similarity DOUBLE PRECISION,
                    status TEXT NOT NULL,
                    error_type TEXT,
                    created_at DOUBLE PRECISION NOT NULL
                );
                CREATE INDEX IF NOT EXISTS shadow_reports_created_at
                    ON shadow_reports(created_at);
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    team_id TEXT NOT NULL REFERENCES teams(id),
                    cache_key TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL DEFAULT '[]',
                    scope TEXT NOT NULL DEFAULT '',
                    expires_at DOUBLE PRECISION NOT NULL,
                    PRIMARY KEY(team_id, cache_key)
                );
                CREATE TABLE IF NOT EXISTS prompts (
                    team_id TEXT NOT NULL DEFAULT '',
                    name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    template TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 0,
                    created_at DOUBLE PRECISION NOT NULL,
                    PRIMARY KEY(team_id, name, version)
                );
                CREATE TABLE IF NOT EXISTS eval_datasets (
                    id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL REFERENCES teams(id),
                    name TEXT NOT NULL,
                    cases_json TEXT NOT NULL,
                    created_at DOUBLE PRECISION NOT NULL
                );
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL REFERENCES teams(id),
                    dataset_id TEXT NOT NULL REFERENCES eval_datasets(id),
                    prompt_name TEXT NOT NULL,
                    versions_json TEXT NOT NULL,
                    models_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    results_json TEXT NOT NULL DEFAULT '{}',
                    created_at DOUBLE PRECISION NOT NULL,
                    updated_at DOUBLE PRECISION NOT NULL
                );
                """
            for statement in schema.split(";"):
                if statement.strip():
                    self._execute(connection, statement)
            self._execute(
                connection,
                "ALTER TABLE teams ADD COLUMN IF NOT EXISTS "
                "budget_reserved_inr DOUBLE PRECISION NOT NULL DEFAULT 0",
            )
            self._execute(
                connection,
                "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS "
                "embedding_json TEXT NOT NULL DEFAULT '[]'",
            )
            self._execute(
                connection,
                "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS "
                "scope TEXT NOT NULL DEFAULT ''",
            )
            self._execute(
                connection,
                "ALTER TABLE traces ADD COLUMN IF NOT EXISTS ab_experiment TEXT",
            )
            self._execute(
                connection,
                "ALTER TABLE traces ADD COLUMN IF NOT EXISTS ab_variant TEXT",
            )
            self._execute(
                connection,
                "CREATE INDEX IF NOT EXISTS traces_ab_experiment_time "
                "ON traces(ab_experiment, created_at)",
            )

    def close(self) -> None:
        self._pool.close()

    @staticmethod
    def _key_hash(api_key: str) -> str:
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()

    def create_team(
        self,
        *,
        name: str = "eval-team",
        rpm: int = 60,
        budget_inr: float = 1000.0,
        blocked_topics: list[str] | None = None,
        route_policy: str = "cheapest",
        name_collision: Literal["allow", "reject", "number"] = "allow",
    ) -> tuple[Team, str]:
        if route_policy not in {"cheapest", "fastest", "best_quality"}:
            raise ValueError("Unsupported route policy")
        if name_collision not in {"allow", "reject", "number"}:
            raise ValueError("Unsupported team name collision policy")
        api_key = f"tomato_sk_{secrets.token_urlsafe(32)}"
        with self._connect() as connection:
            if name_collision != "allow":
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(?))",
                    ("tomato:team-name-allocation",),
                )
                existing_names = {
                    row["name"].casefold()
                    for row in connection.execute("SELECT name FROM teams").fetchall()
                }
                if name_collision == "reject" and name.casefold() in existing_names:
                    raise DuplicateTeamNameError(
                        f"A team named '{name}' already exists"
                    )
                if name_collision == "number":
                    base_name = name
                    suffix = 2
                    while name.casefold() in existing_names:
                        name = f"{base_name}-{suffix}"
                        suffix += 1

            team = Team(
                id=str(uuid.uuid4()),
                name=name,
                rpm=rpm,
                budget_inr=budget_inr,
                budget_used_inr=0.0,
                blocked_topics=blocked_topics or [],
                route_policy=route_policy,
            )
            connection.execute(
                """
                INSERT INTO teams (
                    id, name, api_key_hash, rpm, budget_inr,
                    blocked_topics_json, route_policy, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    team.id,
                    team.name,
                    self._key_hash(api_key),
                    team.rpm,
                    team.budget_inr,
                    json.dumps(team.blocked_topics),
                    team.route_policy,
                    time.time(),
                ),
            )
        return team, api_key

    def get_team_by_key(self, api_key: str) -> Team | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM teams WHERE api_key_hash = ?",
                (self._key_hash(api_key),),
            ).fetchone()
        if row is None:
            return None
        return Team(
            id=row["id"],
            name=row["name"],
            rpm=row["rpm"],
            budget_inr=row["budget_inr"],
            budget_used_inr=row["budget_used_inr"],
            blocked_topics=json.loads(row["blocked_topics_json"]),
            route_policy=row["route_policy"],
        )

    def get_team_by_id(self, team_id: str) -> Team | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM teams WHERE id = ?",
                (team_id,),
            ).fetchone()
        if row is None:
            return None
        return Team(
            id=row["id"],
            name=row["name"],
            rpm=row["rpm"],
            budget_inr=row["budget_inr"],
            budget_used_inr=row["budget_used_inr"],
            blocked_topics=json.loads(row["blocked_topics_json"]),
            route_policy=row["route_policy"],
        )

    def list_teams(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, name, rpm, budget_inr, budget_used_inr,
                    blocked_topics_json, route_policy, created_at
                FROM teams ORDER BY created_at DESC
                """
            ).fetchall()
        teams = []
        for row in rows:
            team = dict(row)
            team["blocked_topics"] = json.loads(team.pop("blocked_topics_json"))
            teams.append(team)
        return teams

    def rotate_api_key(self, team_id: str) -> str | None:
        api_key = f"tomato_sk_{secrets.token_urlsafe(32)}"
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE teams SET api_key_hash = ? WHERE id = ?",
                (self._key_hash(api_key), team_id),
            )
        return api_key if cursor.rowcount == 1 else None

    def consume_request(self, team: Team, now: float | None = None) -> bool:
        current_time = now if now is not None else time.time()
        with self._connect() as connection:
            self._begin_write(connection)
            connection.execute(
                "SELECT id FROM teams WHERE id = ? FOR UPDATE",
                (team.id,),
            )
            connection.execute(
                "DELETE FROM api_requests WHERE team_id = ? AND created_at <= ?",
                (team.id, current_time - 60),
            )
            count = connection.execute(
                "SELECT COUNT(*) AS count FROM api_requests "
                "WHERE team_id = ? AND created_at > ?",
                (team.id, current_time - 60),
            ).fetchone()["count"]
            if count >= team.rpm:
                connection.rollback()
                return False
            connection.execute(
                "INSERT INTO api_requests(team_id, created_at) VALUES (?, ?)",
                (team.id, current_time),
            )
            connection.commit()
        return True

    def reserve_budget(self, team_id: str, amount_inr: float) -> bool:
        amount = max(0.0, amount_inr)
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE teams
                SET budget_reserved_inr = budget_reserved_inr + ?
                WHERE id = ? AND budget_used_inr + budget_reserved_inr + ? <= budget_inr
                """,
                (amount, team_id, amount),
            )
            connection.commit()
        return cursor.rowcount == 1

    def settle_budget(
        self, team_id: str, reserved_inr: float, actual_cost_inr: float
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE teams
                SET budget_reserved_inr = GREATEST(0, budget_reserved_inr - ?),
                    budget_used_inr = budget_used_inr + ?
                WHERE id = ?
                """,
                (max(0.0, reserved_inr), max(0.0, actual_cost_inr), team_id),
            )

    def update_route_policy(self, team_id: str, route_policy: str) -> bool:
        if route_policy not in {"cheapest", "fastest", "best_quality"}:
            raise ValueError("Unsupported route policy")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE teams SET route_policy = ? WHERE id = ?",
                (route_policy, team_id),
            )
        return cursor.rowcount == 1

    def update_team_settings(
        self,
        team_id: str,
        *,
        rpm: int | None = None,
        budget_inr: float | None = None,
        blocked_topics: list[str] | None = None,
        route_policy: str | None = None,
    ) -> bool:
        if route_policy is not None and route_policy not in {
            "cheapest",
            "fastest",
            "best_quality",
        }:
            raise ValueError("Unsupported route policy")
        updates: dict[str, Any] = {}
        if rpm is not None:
            updates["rpm"] = rpm
        if budget_inr is not None:
            updates["budget_inr"] = budget_inr
        if blocked_topics is not None:
            updates["blocked_topics_json"] = json.dumps(blocked_topics)
        if route_policy is not None:
            updates["route_policy"] = route_policy
        if not updates:
            return self.get_team_by_id(team_id) is not None
        clauses = ", ".join(f"{key} = ?" for key in updates)
        with self._connect() as connection:
            cursor = connection.execute(
                f"UPDATE teams SET {clauses} WHERE id = ?",
                [*updates.values(), team_id],
            )
        return cursor.rowcount == 1

    def create_prompt(
        self, name: str, template: str, team_id: str | None = None
    ) -> dict[str, Any]:
        scope = team_id or ""
        with self._connect() as connection:
            self._begin_write(connection)
            connection.execute(
                "SELECT pg_advisory_xact_lock(hashtext(?))",
                (f"{scope}:{name}",),
            )
            row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_version "
                "FROM prompts WHERE team_id = ? AND name = ?",
                (scope, name),
            ).fetchone()
            version = int(row["max_version"]) + 1
            active = int(version == 1)
            connection.execute(
                """
                INSERT INTO prompts(team_id, name, version, template, active, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (scope, name, version, template, active, time.time()),
            )
        return {
            "team_id": scope or None,
            "name": name,
            "version": version,
            "template": template,
            "active": bool(active),
        }

    def get_prompt(
        self, name: str, team_id: str | None = None, version: int | None = None
    ) -> dict[str, Any] | None:
        scopes = [team_id, None] if team_id else [None]
        with self._connect() as connection:
            for scope in scopes:
                scope_value = scope or ""
                if version is None:
                    row = connection.execute(
                        """
                        SELECT * FROM prompts
                        WHERE team_id = ? AND name = ? AND active = 1
                        ORDER BY version DESC LIMIT 1
                        """,
                        (scope_value, name),
                    ).fetchone()
                else:
                    row = connection.execute(
                        "SELECT * FROM prompts WHERE team_id = ? AND name = ? AND version = ?",
                        (scope_value, name, version),
                    ).fetchone()
                if row is not None:
                    result = dict(row)
                    result["active"] = bool(result["active"])
                    return result
        return None

    def promote_prompt(self, name: str, version: int, team_id: str | None = None) -> bool:
        scope = team_id or ""
        with self._connect() as connection:
            connection.execute(
                "UPDATE prompts SET active = 0 WHERE team_id = ? AND name = ?",
                (scope, name),
            )
            cursor = connection.execute(
                """
                UPDATE prompts SET active = 1
                WHERE team_id = ? AND name = ? AND version = ?
                """,
                (scope, name, version),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                return False
        return True

    def create_eval_dataset(
        self, team_id: str, name: str, cases: list[dict[str, Any]]
    ) -> str:
        dataset_id = str(uuid.uuid4())
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO eval_datasets(id, team_id, name, cases_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (dataset_id, team_id, name, json.dumps(cases), time.time()),
            )
        return dataset_id

    def get_eval_dataset(self, team_id: str, dataset_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM eval_datasets WHERE team_id = ? AND id = ?",
                (team_id, dataset_id),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["cases"] = json.loads(result.pop("cases_json"))
        return result

    def create_eval_run(
        self,
        team_id: str,
        dataset_id: str,
        prompt_name: str,
        versions: list[int],
        models: list[str],
    ) -> str:
        run_id = str(uuid.uuid4())
        now = time.time()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO eval_runs(
                    id, team_id, dataset_id, prompt_name, versions_json,
                    models_json, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?)
                """,
                (
                    run_id,
                    team_id,
                    dataset_id,
                    prompt_name,
                    json.dumps(versions),
                    json.dumps(models),
                    now,
                    now,
                ),
            )
        return run_id

    def update_eval_run(
        self, run_id: str, status: str, results: dict[str, Any] | None = None
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE eval_runs SET status = ?, results_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    json.dumps(results or {}),
                    time.time(),
                    run_id,
                ),
            )

    def get_eval_run(self, team_id: str, run_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM eval_runs WHERE team_id = ? AND id = ?",
                (team_id, run_id),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["versions"] = json.loads(result.pop("versions_json"))
        result["models"] = json.loads(result.pop("models_json"))
        result["results"] = json.loads(result.pop("results_json"))
        return result

    def get_latest_provider_quality_scores(self, team_id: str) -> dict[str, float]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT results_json FROM eval_runs
                WHERE team_id = ? AND status = 'completed'
                ORDER BY updated_at DESC, created_at DESC
                """,
                (team_id,),
            ).fetchall()

        scores: dict[str, float] = {}
        for row in rows:
            run_scores: dict[str, list[int]] = {}
            comparisons = json.loads(row["results_json"]).get("comparisons", [])
            for comparison in comparisons:
                for case in comparison.get("cases", []):
                    provider = case.get("provider")
                    correct = case.get("correct")
                    if not isinstance(provider, str) or not isinstance(correct, bool):
                        continue
                    totals = run_scores.setdefault(provider, [0, 0])
                    totals[0] += int(correct)
                    totals[1] += 1
            for provider, (correct_count, case_count) in run_scores.items():
                scores.setdefault(provider, correct_count / case_count)
        return scores

    def save_trace(self, trace: dict[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO traces (
                    id, team_id, request_id, route, provider, prompt_tokens,
                    completion_tokens, cost_inr, latency_ms, cache_hit,
                    fallback, ab_experiment, ab_variant, status_code, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (id) DO NOTHING
                """,
                (
                    trace.get("trace_id") or str(uuid.uuid4()),
                    trace["team_id"],
                    trace["request_id"],
                    trace["route"],
                    trace.get("provider"),
                    trace.get("prompt_tokens", 0),
                    trace.get("completion_tokens", 0),
                    trace.get("cost_inr", 0.0),
                    trace["latency_ms"],
                    int(trace.get("cache_hit", False)),
                    int(trace.get("fallback", False)),
                    trace.get("ab_experiment"),
                    trace.get("ab_variant"),
                    trace["status_code"],
                    trace.get("created_at", time.time()),
                ),
            )

    def save_shadow_report(self, report: dict[str, Any]) -> dict[str, Any]:
        saved = {
            "id": report.get("id") or str(uuid.uuid4()),
            "team_id": report["team_id"],
            "request_id": report["request_id"],
            "primary_provider": report["primary_provider"],
            "primary_model": report["primary_model"],
            "shadow_provider": report.get("shadow_provider"),
            "shadow_model": report["shadow_model"],
            "primary_latency_ms": report["primary_latency_ms"],
            "shadow_latency_ms": report.get("shadow_latency_ms", 0.0),
            "primary_prompt_tokens": report.get("primary_prompt_tokens", 0),
            "primary_completion_tokens": report.get("primary_completion_tokens", 0),
            "shadow_prompt_tokens": report.get("shadow_prompt_tokens", 0),
            "shadow_completion_tokens": report.get("shadow_completion_tokens", 0),
            "primary_cost_inr": report.get("primary_cost_inr", 0.0),
            "shadow_cost_inr": report.get("shadow_cost_inr", 0.0),
            "text_similarity": report.get("text_similarity"),
            "status": report["status"],
            "error_type": report.get("error_type"),
            "created_at": report.get("created_at", time.time()),
        }
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO shadow_reports (
                    id, team_id, request_id, primary_provider, primary_model,
                    shadow_provider, shadow_model, primary_latency_ms,
                    shadow_latency_ms, primary_prompt_tokens,
                    primary_completion_tokens, shadow_prompt_tokens,
                    shadow_completion_tokens, primary_cost_inr, shadow_cost_inr,
                    text_similarity, status, error_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    saved["id"],
                    saved["team_id"],
                    saved["request_id"],
                    saved["primary_provider"],
                    saved["primary_model"],
                    saved["shadow_provider"],
                    saved["shadow_model"],
                    saved["primary_latency_ms"],
                    saved["shadow_latency_ms"],
                    saved["primary_prompt_tokens"],
                    saved["primary_completion_tokens"],
                    saved["shadow_prompt_tokens"],
                    saved["shadow_completion_tokens"],
                    saved["primary_cost_inr"],
                    saved["shadow_cost_inr"],
                    saved["text_similarity"],
                    saved["status"],
                    saved["error_type"],
                    saved["created_at"],
                ),
            )
        return saved

    def list_shadow_reports(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM shadow_reports
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_cached_response(
        self, team_id: str, cache_key: str, now: float | None = None
    ) -> dict[str, Any] | None:
        current_time = now if now is not None else time.time()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT response_json, expires_at FROM semantic_cache
                WHERE team_id = ? AND cache_key = ?
                """,
                (team_id, cache_key),
            ).fetchone()
            if row is None:
                return None
            if row["expires_at"] <= current_time:
                connection.execute(
                    "DELETE FROM semantic_cache WHERE team_id = ? AND cache_key = ?",
                    (team_id, cache_key),
                )
                return None
            return json.loads(row["response_json"])

    def save_cached_response(
        self,
        team_id: str,
        cache_key: str,
        prompt: str,
        response: dict[str, Any],
        expires_at: float,
        embedding: list[float] | None = None,
        scope: str = "",
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO semantic_cache
                    (team_id, cache_key, prompt, response_json, embedding_json, scope, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(team_id, cache_key) DO UPDATE SET
                    prompt = excluded.prompt,
                    response_json = excluded.response_json,
                    embedding_json = excluded.embedding_json,
                    scope = excluded.scope,
                    expires_at = excluded.expires_at
                """,
                (
                    team_id,
                    cache_key,
                    prompt,
                    json.dumps(response),
                    json.dumps(embedding or []),
                    scope,
                    expires_at,
                ),
            )

    def find_cached_response(
        self,
        team_id: str,
        embedding: list[float],
        scope: str,
        threshold: float,
        now: float | None = None,
    ) -> tuple[dict[str, Any], float] | None:
        from app.platform.embeddings import cosine_similarity

        current_time = now if now is not None else time.time()
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM semantic_cache WHERE team_id = ? AND expires_at <= ?",
                (team_id, current_time),
            )
            rows = connection.execute(
                """
                SELECT response_json, embedding_json FROM semantic_cache
                WHERE team_id = ? AND scope = ? AND expires_at > ?
                """,
                (team_id, scope, current_time),
            ).fetchall()
        best: tuple[dict[str, Any], float] | None = None
        for row in rows:
            cached_embedding = json.loads(row["embedding_json"])
            similarity = cosine_similarity(embedding, cached_embedding)
            if similarity >= threshold and (best is None or similarity > best[1]):
                best = (json.loads(row["response_json"]), similarity)
        return best

    def has_cached_entries(self, team_id: str, scope: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1 FROM semantic_cache
                WHERE team_id = ? AND scope = ? AND expires_at > ?
                LIMIT 1
                """,
                (team_id, scope, time.time()),
            ).fetchone()
        return row is not None

    def list_traces(self, team_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if team_id:
                rows = connection.execute(
                    """
                    SELECT * FROM traces WHERE team_id = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (team_id, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def dashboard(self) -> dict[str, Any]:
        since = time.time() - 86400
        with self._connect() as connection:
            totals = connection.execute(
                """
                SELECT COUNT(*) AS requests,
                    SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END) AS errors,
                    SUM(cache_hit) AS cache_hits
                FROM traces WHERE created_at >= ?
                """,
                (since,),
            ).fetchone()
            spend_total = connection.execute(
                """
                SELECT
                    (SELECT COALESCE(SUM(cost_inr), 0) FROM traces
                     WHERE created_at >= ?) +
                    (SELECT COALESCE(SUM(shadow_cost_inr), 0) FROM shadow_reports
                     WHERE status = 'completed' AND created_at >= ?)
                    AS spend_inr
                """,
                (since, since),
            ).fetchone()["spend_inr"]
            latency_rows = connection.execute(
                "SELECT latency_ms FROM traces WHERE created_at >= ? ORDER BY latency_ms",
                (since,),
            ).fetchall()
            spends = connection.execute(
                """
                SELECT t.name AS team, SUM(s.cost_inr) AS spend_inr
                FROM (
                    SELECT team_id, cost_inr, created_at FROM traces
                    UNION ALL
                    SELECT team_id, shadow_cost_inr AS cost_inr, created_at
                    FROM shadow_reports WHERE status = 'completed'
                ) s JOIN teams t ON t.id = s.team_id
                WHERE s.created_at >= ?
                GROUP BY t.id ORDER BY spend_inr DESC
                """,
                (since,),
            ).fetchall()
        requests = totals["requests"] or 0
        latencies = [row["latency_ms"] for row in latency_rows]

        p95 = (
            float(latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)])
            if latencies
            else 0.0
        )

        return {
            "requests_24h": requests,
            "error_rate_24h": (totals["errors"] or 0) / requests if requests else 0.0,
            "p50_latency_ms_24h": statistics.median(latencies) if latencies else 0.0,
            "p95_latency_ms_24h": p95,
            "spend_inr_24h": spend_total or 0.0,
            "cache_hit_rate_24h": (
                (totals["cache_hits"] or 0) / requests if requests else 0.0
            ),
            "spend_by_team": [dict(row) for row in spends],
        }

    def ab_test_report(self, experiment: str) -> dict[str, Any]:
        since = time.time() - 86400
        with self._connect() as connection:
            totals = connection.execute(
                """
                SELECT ab_variant, COUNT(*) AS requests,
                    SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END) AS errors,
                    SUM(cost_inr) AS spend_inr,
                    SUM(prompt_tokens) AS prompt_tokens,
                    SUM(completion_tokens) AS completion_tokens,
                    SUM(fallback) AS fallbacks
                FROM traces
                WHERE ab_experiment = ? AND created_at >= ?
                GROUP BY ab_variant
                """,
                (experiment, since),
            ).fetchall()
            latency_rows = connection.execute(
                """
                SELECT ab_variant, latency_ms
                FROM traces
                WHERE ab_experiment = ? AND created_at >= ?
                ORDER BY ab_variant, latency_ms
                """,
                (experiment, since),
            ).fetchall()

        totals_by_variant = {row["ab_variant"]: row for row in totals}
        latencies_by_variant: dict[str, list[float]] = {
            "control": [],
            "candidate": [],
        }
        for row in latency_rows:
            variant = row["ab_variant"]
            if variant in latencies_by_variant:
                latencies_by_variant[variant].append(float(row["latency_ms"]))

        variants = []
        for variant in ("control", "candidate"):
            total = totals_by_variant.get(variant)
            requests = int(total["requests"]) if total else 0
            latencies = latencies_by_variant[variant]
            p95 = (
                latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)]
                if latencies
                else 0.0
            )
            variants.append(
                {
                    "variant": variant,
                    "requests": requests,
                    "error_rate": (
                        int(total["errors"] or 0) / requests if requests else 0.0
                    ),
                    "p50_latency_ms": (
                        statistics.median(latencies) if latencies else 0.0
                    ),
                    "p95_latency_ms": p95,
                    "spend_inr": float(total["spend_inr"] or 0.0) if total else 0.0,
                    "prompt_tokens": int(total["prompt_tokens"] or 0) if total else 0,
                    "completion_tokens": (
                        int(total["completion_tokens"] or 0) if total else 0
                    ),
                    "fallbacks": int(total["fallbacks"] or 0) if total else 0,
                }
            )
        return {
            "experiment": experiment,
            "window_hours": 24,
            "variants": variants,
        }

    def team_spend_between(
        self, start_time: float, end_time: float
    ) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT t.name AS team, SUM(spend.cost_inr) AS spend_inr
                FROM (
                    SELECT team_id, cost_inr, created_at FROM traces
                    WHERE created_at >= ? AND created_at < ?
                    UNION ALL
                    SELECT team_id, shadow_cost_inr AS cost_inr, created_at
                    FROM shadow_reports
                    WHERE status = 'completed' AND created_at >= ? AND created_at < ?
                ) spend JOIN teams t ON t.id = spend.team_id
                GROUP BY t.id, t.name
                ORDER BY spend_inr DESC, t.name ASC
                """,
                (start_time, end_time, start_time, end_time),
            ).fetchall()
        return [
            {"team": row["team"], "spend_inr": float(row["spend_inr"])}
            for row in rows
        ]
