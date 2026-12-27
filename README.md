# Tomato AI Platform

An OpenAI-shaped LLM gateway and local control plane built with FastAPI. The
gateway supports Gemini, Groq, OpenAI, and OpenRouter,
team-scoped bearer keys, policy-based routing, provider fallback,
streaming/tool-call responses, guardrails, budgets, rate limits, cache entries,
prompt versions, eval runs, traces, and a refund agent that calls the gateway
rather than a provider directly.

## Run locally

1. Copy `.env.example` to `.env`; add provider keys and set a private
   `ADMIN_TOKEN`.
2. Start PostgreSQL, Redis, the gateway, control plane, refund agent, and
   worker with
   `docker compose up --build`.
3. Open `http://127.0.0.1:8001/admin` for the admin dashboard,
   `http://127.0.0.1:8000/docs` for the gateway API, or
   `http://127.0.0.1:8002/docs` for the refund agent API.

PostgreSQL is the platform database and Redis Streams carries durable trace and
evaluation jobs. Compose persists both services in named volumes and binds
their ports to localhost. For a local Python run instead, install dependencies
with `pip install -r requirements.txt`, start PostgreSQL and Redis using
`docker compose up -d postgres redis`, set `REDIS_URL=redis://127.0.0.1:6380/0`
in `.env`, then run the gateway (`uvicorn app.main:app --host 127.0.0.1
--port 8000`), control plane (`uvicorn app.control_plane:app --host 127.0.0.1
--port 8001`), and reference agent (`uvicorn app.reference_agent:app --host
127.0.0.1 --port 8002`) in separate terminals. Run the background worker in
another terminal with `python -m app.worker`. The application creates/updates
database tables at startup. Use managed PostgreSQL/Redis and private
credentials in deployments. API keys are stored as SHA-256 hashes; the clear
key is only returned when it is created or rotated.

## Free demo deployment (Render)

The root `render.yaml` defines a free-tier demo with a public gateway, control
plane, and Redis-compatible Key Value. The gateway runs the queue worker
in-process for this deployment only; local Compose continues to use its
separate worker service. The demo uses an external Neon Free Postgres database
so its data store is not subject to Render Postgres's 30-day free-database
expiration.

1. Push the project, including `render.yaml`, to GitHub.
2. Create a Neon project on its Free plan and copy its pooled PostgreSQL
   connection string from the Neon Console.
3. In Render, set `DATABASE_URL` to that connection string on both the
   `tomato-gateway` and `tomato-control-plane` services. Keep the connection
   string private; do not commit it or share it in chat.
4. Add your provider API keys (for example, `GROQ_API_KEY`) to the gateway's
   environment in Render. Never put real keys in `render.yaml` or Git.
5. Submit the gateway's `https://<service>.onrender.com/` URL as the single
   live demo link. Its landing page links to `/docs` for chat and refund APIs
   and `/admin` for the control-plane dashboard. The Blueprint still runs a
   separate control-plane service; these routes are also exposed through the
   gateway host for a unified demo entry point.

After both services use Neon and `/health` is healthy, delete the unused
`tomato-postgres` resource manually in Render; removing it from the Blueprint
does not delete it automatically. Neon Free currently has 100 compute-unit
hours, 1 GB of database storage, and 5 GB of data transfer per project each
month; its compute scales to zero after 5 idle minutes. Check Neon's current
[Free plan limits](https://neon.com/docs/introduction/plans) before relying on
them. This is for an assignment demo, not production: Render's free web
services spin down when idle, free Key Value does not persist data across
restarts, and the inline worker only runs while the gateway is awake. Worker
errors are logged and retried, but queued traces or evaluations may still be
delayed or lost when free services restart.
Provider API usage can incur separate charges.

## Gateway API

`POST /v1/chat/completions` accepts the common OpenAI chat fields including
`model`, `messages`, `stream`, `tools`, `tool_choice`, `response_format`,
`max_tokens`, and `top_p`. Send the team key as
`Authorization: Bearer <api_key>`. Unknown models and `"auto"` use the team's
routing policy. `cheapest` ranks providers using the gateway's per-provider INR
rate table and the request's estimated input and reserved output tokens.
`fastest` uses observed provider latency. `best_quality` uses each team's latest
completed eval accuracy per provider; equal scores use estimated cost as a
tie-breaker, and providers without eval scores follow scored providers in cost
order. Until a team has eval scores, this policy uses cost order. The INR rates
are maintained in the gateway code and are not fetched live, so update them
before relying on production cost comparisons.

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

Providers are enabled when their API key is set: `GEMINI_API_KEY`,
`GROQ_API_KEY`, `OPENAI_API_KEY`, and `OPENROUTER_API_KEY`. Groq defaults to
`openai/gpt-oss-20b` and uses Groq's OpenAI-compatible chat endpoint. This model
supports tool use; current pricing is $0.17/M input tokens and $0.36/M output
tokens, with developer-plan rate limits. Check Groq's model and limits pages
for current availability and pricing.
OpenRouter defaults to `openrouter/free` and only accepts that free router or
model IDs ending in `:free`; free-model availability and rate limits may vary.

The routing cost table estimates default-model prices in INR using a fixed
₹80/USD conversion. Groq's current default-model rate is approximately
₹13.60/₹28.80 per million input/output tokens. These are estimates, not live
billing data; model pricing and token limits can change, so verify the
providers' current pricing before production use.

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
- `/api/admin/shadow-reports`: recent shadow comparisons (metadata and text
  similarity only; prompts and outputs are not retained).
- `/api/admin/ab-reports`: opt-in A/B request, error, latency, spend, token, and
  fallback metrics by variant for the last 24 hours.
- `/api/admin/prompts`: create a versioned prompt; the first version is active.
- `/api/admin/prompts/{name}/promote`: promote a version without a deploy.

Teams can read/render their active prompts with `/api/prompts/{name}` and
`POST /api/prompts/{name}/render`. Create an eval dataset with
`POST /api/evals/datasets`, then start a comparison using
`POST /api/evals/runs` with at least two prompt versions and two model names.
Poll `/api/evals/runs/{run_id}` for accuracy and latency results.

### Shadow traffic

Set `SHADOW_CANDIDATE_MODEL` to a configured model/provider alias (for example,
`groq` or `openrouter/free`). Shadowing is off by default. Add
`X-Tomato-Shadow: true` to an individual `/v1/chat/completions` request to run
the candidate after the primary response. Candidate failures do not change the
primary response; shadow usage is included in the team's budget and spend.
Requests with tool definitions are reported as skipped. The admin UI and
`GET /api/admin/shadow-reports` show provider/model, latency, token and cost
metadata, status, and normalized text similarity; raw prompts and outputs are
not stored. Similarity is a lexical comparison, not a quality judgment.

### Fixed-split A/B traffic

Set `AB_TEST_CANDIDATE_MODEL` to a configured provider/model alias and
`AB_TEST_CANDIDATE_PERCENTAGE` to a value from 0 to 100 (default 10). A request
opts in with `X-Tomato-AB-Test: true`. The gateway deterministically assigns
requests to control or candidate by team and request ID; control keeps the
team's normal route policy, while candidate tries the configured model first
and retains normal fallback behavior. The response includes
`X-Tomato-AB-Variant`. A/B requests bypass semantic-cache reads and writes so
the assigned variant actually runs; they skip shadow calls too, avoiding
confounded results and spend. This is a fixed experiment, not automatic model
optimization. The admin UI and `/api/admin/ab-reports` show the 24-hour
comparison.

### Read-only MCP spend report

The gateway exposes Streamable HTTP at `/mcp/`. Configure `ADMIN_TOKEN` and send
it as `X-Tomato-Admin-Token`; requests fail closed when no admin token is set.
Host and Origin validation stays enabled. On Render, the gateway allows the
platform-provided `RENDER_EXTERNAL_URL`; on other hosts, set `MCP_PUBLIC_ORIGIN`
to the public origin (scheme and hostname, without a path). The
`team_spend_yesterday` tool reports team spend for the previous UTC calendar
day, including completed shadow-call spend. It does not expose prompts,
completions, or keys.

## Guardrails, cache, and reference agent

- Phone, email, Aadhaar, and PAN patterns (including Devanagari phone/Aadhaar
  digits in Hindi text) are redacted before provider calls.
  Request logs and traces do not store prompt/response bodies.
- Team blocked-topic phrases are checked before provider routing.
- `response_format` JSON schemas are validated; the gateway makes one repair
  attempt when the first response is invalid.
- The semantic cache is team- and routing-scope isolated, TTL-bound, and only
  used for non-streaming, tool-free, zero-temperature requests. Its strict
  similarity threshold is configurable. `EMBEDDING_PROVIDER=local` uses a
  local hashed feature embedding; `openai` or `gemini` selects that provider's
  embedding API and requires its API key.
- `POST http://127.0.0.1:8002/api/agent/refund` runs the mock Tomato refund
  agent. It has `lookup_order` and `check_refund_eligibility` tools and sends
  every model turn through the gateway's `/v1/chat/completions`; the mock tool
  never issues a real refund.
- The mock order IDs are `TOM-1001` (delivered 4 days ago; eligible),
  `TOM-1002` (delivered 45 days ago; outside the 30-day window), and
  `TOM-1003` (cancelled; not refundable). Try `POST /api/agent/refund` with
  `{"order_id":"TOM-1001","issue":"The item arrived damaged."}` and your team
  API key as a bearer token. Unknown IDs return "Order not found".

## Architecture and tests

Compose runs the data plane (`app.main:app`), control plane and admin UI
(`app.control_plane:app`), refund agent (`app.reference_agent:app`), and
background worker (`app.worker`) as separate services, backed by PostgreSQL
and Redis. Provider adapters live in `app/providers/`; route modules live in
`app/routes/`. The gateway publishes traces to Redis Streams and a worker
persists them to PostgreSQL. Evaluation runs are queued without API keys and
the worker calls the gateway with a private internal token. The refund agent
calls the gateway over HTTP and never calls a provider directly.

Redis Streams use a consumer group. Unacknowledged jobs are reclaimed after
30 seconds, Redis uses a persistent volume with append-only logging, and the
worker restarts automatically after a process failure. To run two workers for
more capacity and redundancy, use `docker compose up -d --scale worker=2`.
Processing is at-least-once: trace writes are idempotent; an interrupted eval
may be retried and can repeat provider calls.

Run the test suite with:

```powershell
$env:TEST_DATABASE_URL = "postgresql://tomato:tomato-local-password@127.0.0.1:5433/tomato"
.\venv\Scripts\python.exe -m pytest -q
```

The test fixtures create and drop isolated PostgreSQL schemas; set
`TEST_DATABASE_URL` to a disposable development/test database, not production.

The 50-stream benchmark uses a synthetic provider, 50 disposable teams, a
unique PostgreSQL schema, and a unique Redis stream prefix. It warms up the
gateway before measuring. Run it in the Compose network so gateway, PostgreSQL,
and Redis communicate on the same local network:

```powershell
docker compose --profile benchmark run --build --rm benchmark
```

It reports gateway-overhead percentiles after subtracting measured provider
time, verifies all trace jobs reached Redis, and fails if gateway-overhead p95
is at least 50 ms. The isolated schema and Redis streams are removed afterward.
The latest local Compose run used 50 concurrent streams and a 100 ms synthetic
provider delay. It reported 50 queued traces, p95 total latency of 1,520.85 ms,
and gateway-overhead p95 of 1,405.63 ms (p50 overhead: 1,103.63 ms). The G2
target is not met. PostgreSQL operation p95s were 54.69 ms for team lookup,
86.53 ms for request consumption, 71.94 ms for budget reservation, and
178.33 ms for budget settlement. Treat this as a measured bottleneck, not a
passing result.
