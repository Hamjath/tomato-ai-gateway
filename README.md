# Tomato AI Platform

An OpenAI-shaped LLM gateway and local control plane built with FastAPI. The
gateway supports Gemini, OpenRouter, and OpenAI, team-scoped bearer keys,
policy-based routing, provider fallback, streaming/tool-call responses,
guardrails, budgets, rate limits, cache entries, prompt versions, eval runs,
traces, and a refund agent that calls the gateway rather than a provider
directly.

## Run locally

1. Copy `.env.example` to `.env`; add provider keys and set a private
   `ADMIN_TOKEN`.
2. Install dependencies with `pip install -r requirements.txt`.
3. Start the server with `uvicorn app.main:app --host 127.0.0.1 --port 8000`.
4. Open `http://127.0.0.1:8000/admin` for the admin dashboard or
   `http://127.0.0.1:8000/docs` for the API.

PostgreSQL is the platform's database. Start the local service with
`docker compose up -d postgres`; the app reads `DATABASE_URL` from `.env` and
creates/updates its tables at startup. The Compose database is for local
development only and binds to localhost; use managed PostgreSQL and a private
credential in deployments. API keys are stored as SHA-256 hashes; the clear key
is only returned when it is created or rotated.

## Gateway API

`POST /v1/chat/completions` accepts the common OpenAI chat fields including
`model`, `messages`, `stream`, `tools`, `tool_choice`, `response_format`,
`max_tokens`, and `top_p`. Send the team key as
`Authorization: Bearer <api_key>`. Unknown models and `"auto"` use the team's
routing policy. Supported policies are `cheapest`, `fastest`, and
`best_quality`.

```json
{
  "model": "auto",
  "messages": [{"role": "user", "content": "Summarize this order"}],
  "stream": false
}
```

For streaming, set `"stream": true`; the response is OpenAI-style SSE ending
with `data: [DONE]`. Tool calls are returned using OpenAI's `tool_calls`
message shape. The gateway returns 429 for team RPM/budget enforcement and
falls back on provider exceptions, timeouts, and the chaos hook:

```text
X-Tomato-Chaos: fail-provider=gemini
```

The simulated failure is scoped to that request; the other configured provider
is tried. `GET /health` reports provider availability without exposing keys.

OpenRouter is optional. Set `OPENROUTER_API_KEY` to enable it; by default it
uses `OPENROUTER_MODEL=openrouter/free`. The adapter only accepts that free
router or model IDs ending in `:free`, and rejects other model IDs before
sending a request. Free-model availability and rate limits are controlled by
OpenRouter and may vary.

## Test hooks

Set `ENABLE_EVAL_HOOKS=true` in the deployment environment to enable the exact
evaluation hooks:

- `POST /api/eval/team` with optional `rpm`, `budget_inr`, and `blocked_topics`
  returns `{"api_key":"..."}`. Repeated names created through this hook get a
  numeric suffix, such as `eval-team-2`.
- `GET /api/eval/providers` returns the configured provider names accepted by
  the chaos header.

## Control plane and observability

Admin requests use `X-Tomato-Admin-Token: <ADMIN_TOKEN>`.

- `/admin`: team creation, policy changes, API-key rotation, dashboard, traces.
- `/api/admin/teams`: list or create teams; admin creation rejects duplicate
  names regardless of capitalization. `PATCH /api/admin/teams/{team_id}` updates
  RPM, budget, blocked topics, and route policy.
- `/api/admin/dashboard`: request/error rate, p50/p95 latency, cache hit rate,
  and spend by team over the last 24 hours.
- `/api/admin/traces`: recent traces without request or response content.
- `/api/admin/prompts`: create a versioned prompt; the first version is active.
- `/api/admin/prompts/{name}/promote`: promote a version without a deploy.

Teams can read/render their active prompts with `/api/prompts/{name}` and
`POST /api/prompts/{name}/render`. Create an eval dataset with
`POST /api/evals/datasets`, then start a comparison using
`POST /api/evals/runs` with at least two prompt versions and two model names.
Poll `/api/evals/runs/{run_id}` for accuracy and latency results.

## Guardrails, cache, and reference agent

- Phone, email, Aadhaar, and PAN patterns are redacted before provider calls.
  Request logs and traces do not store prompt/response bodies.
- Team blocked-topic phrases are checked before provider routing.
- `response_format` JSON schemas are validated; the gateway makes one repair
  attempt when the first response is invalid.
- The semantic cache is team- and routing-scope isolated, TTL-bound, and only
  used for non-streaming, tool-free, zero-temperature requests. Its strict
  similarity threshold is configurable. `EMBEDDING_PROVIDER=local` uses a
  local hashed feature embedding; `openai` or `gemini` selects that provider's
  embedding API and requires its API key.
- `POST /api/agent/refund` runs the mock Tomato refund agent. It has
  `lookup_order` and `check_refund_eligibility` tools and sends every model
  turn through `/v1/chat/completions`; the mock tool never issues a real refund.

## Architecture and tests

The data plane is in `app/routes/gateway.py`; provider adapters live in
`app/providers/`. The control-plane APIs and PostgreSQL store are in
`app/routes/platform.py` and `app/platform/store.py`. The gateway enqueues
traces without waiting for persistence; a background worker writes them to the
configured database. Eval runs execute as background tasks and call the same
gateway API. The reference agent is in `app/routes/agent.py`.

Run the test suite with:

```powershell
$env:TEST_DATABASE_URL = "postgresql://tomato:tomato-local-password@127.0.0.1:5433/tomato"
.\venv\Scripts\python.exe -m pytest -q
```

The test fixtures create and drop isolated PostgreSQL schemas; set
`TEST_DATABASE_URL` to a disposable development/test database, not production.

The default setup is a single-process demo using PostgreSQL and an in-process
async queue. Traces and eval tasks still use an in-process queue/runner and need
a durable queue such as Redis Streams or Kafka for reliable multi-replica
deployment.
