# Technical reference

How Agent Model Router is built: stack, folder layout, request flow, API and configuration.
For the reasoning behind the routing decisions, see [LOGIC.md](LOGIC.md).

> Covers the backend API and the React dashboard.

## Stack

| Area | Technology |
|---|---|
| Language | Python 3.11+ |
| API | FastAPI, Uvicorn |
| Data models and settings | Pydantic v2, pydantic-settings |
| Model access | LiteLLM (one interface for Anthropic, OpenAI, Gemini, Groq) |
| HTTP client | httpx |
| Tests | pytest, pytest-asyncio |
| Lint | Ruff (rules E, F, I, UP, B; line length 100) |
| CI | GitHub Actions (backend tests, frontend build) |

The Beta-distribution maths and the benchmark statistics (Wilson interval, McNemar test) are
implemented directly, without SciPy, so every number can be audited.

## Folder layout

```
backend/
  app/
    main.py            ASGI entry point:  uvicorn app.main:app
    core/              config (Settings), shared enums (Tier, RiskLevel, AgentRole, ...), logging
    registry/          model catalog (models.json), pricing, capability profiles, Beta maths
    router/            the decision engine: request, constraints, policy, cascade, decision
    verification/      deterministic checks, LLM judge, pipeline, accept/escalate/abstain
    llm/               LLM client, backends (mock, LiteLLM), simulated LLM, errors
    agents/            planner, worker, synthesizer, shared verifier factory
    guardrails/        prompt-based personal-data detection
    workflow/          executor (one routed call), runner (multi-agent flow), budget, traces
    api/               FastAPI app factory, routes, schemas, serializers, services
    gateway/           OpenAI-compatible endpoints and request/response translation
    history/           SQLite request log and savings summary
    benchmark/         simulated world, tasks, grading, runner, statistics, CLI
    profiling/         live model profiling, judge evaluation, rate limiting, trace runs
  tests/               pytest suite
  pyproject.toml
  .env.example
data/                  generated profiles and benchmark results (repository root)
docs/                  documentation
```

## Request lifecycle

`POST /run` with a task:

1. `routes.run_workflow` asks `Services.plan_run` for a plan. This picks the models for the mode
   (`mock` or `live`), checks API keys for live mode, resolves the judge, builds the router,
   verifier factory and workflow.
2. A `Budget` is created from `max_cost_usd` and `max_calls`.
3. `MultiAgentWorkflow.run` calls the planner, then each worker step, then the synthesizer.
4. Each call goes through `RoutedExecutor.run`:
   1. Build a `RoutingRequest` (agent, category, risk, token estimate, constraints).
   2. `ModelRouter.route` returns a `RoutingDecision` (model, mode, fallbacks, candidates,
      rejections, reason).
   3. Pick the basic or judged verification pipeline from `requires_independent_verifier`.
   4. Loop: check budget, call the model, verify, then `decide` to accept, escalate or abstain.
5. The workflow result and budget are turned into a `RunResponse` by `serializers.py`.

## Main components

**Router** (`router/`)
- `RoutingRequest`: what an agent asks for. Frozen pydantic model.
- `constraints.filter_models`: Stage A, returns eligible models plus rejection reasons.
- `ModelRouter.route`: Stages B and C.
- `RoutingPolicy`: quality floors per risk level, expected output share, verification cost,
  maximum escalations. Validates its own values.
- `cascade`: expected-cost maths for cheap-first versus direct.

**Registry** (`registry/`)
- `ModelProfile`: id, provider, LiteLLM name, tier, prices, context window, capabilities,
  sensitive-data approval, enabled flag, price verification date. `cost()` accounts for cached
  input tokens.
- `ModelCatalog`: immutable lookup loaded from `models.json`. Rejects duplicate ids.
- `CapabilityRegistry`: success and failure counts per (model, agent, category), Beta estimate,
  save and load as JSON.

**Verification** (`verification/`)
- `Check` protocol with `SchemaCheck`, `RuleCheck` (`non_empty`, `contains_all`,
  `matches_regex`, `max_chars`) and `JudgeCheck`.
- `VerificationPipeline`: runs checks cheapest first and stops at the first non-pass.
- `outcome.decide`: turns a report into `ACCEPT`, `ESCALATE` or `ABSTAIN`.

**LLM layer** (`llm/`)
- `LLMClient`: the single entry point for model calls. Adds timeout, uniform error handling,
  measured latency and cost. Retries and fallbacks are deliberately **not** here; they are
  routing decisions made by the router.
- Backends: `MockBackend` (offline), `LiteLLMBackend` (real providers, imported lazily),
  `DispatchBackend` (mock-provider models go to the mock, everything else to LiteLLM).
- `SimulatedLLM`: deterministic responses for demos and tests. Whether a call is flawed is
  decided by hashing model and prompt, so the same input always gives the same output.

**Workflow** (`workflow/`)
- `RoutedExecutor`: one routed, verified call with a bounded escalation loop.
- `MultiAgentWorkflow`: planner, workers, synthesizer; stops on the first abstain.
- `Budget`: cost and call limits checked before every call.
- `CallTrace`, `AttemptTrace`, `WorkflowResult`: everything that happened, for the dashboard.

**Guardrails** (`guardrails/`)
- `detect_pii`: finds common email, phone, card, SSN, Aadhaar and PAN formats. It returns only
  the kinds found, never the values.
- The gateway forces sensitive-data routing whenever personal data is detected, even if the
  client did not send `x-router-sensitive`.

**History** (`history/`)
- `HistoryStore`: a local SQLite log of routed calls. Prompts and answers are never stored.
- `Services.record_call`: records source, mode, model, routing mode, cost, baseline cost,
  tokens, escalations and whether a judge ran. A history write failure is best effort and does
  not fail the caller.

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, version, configured providers, configured judge |
| GET | `/models` | Every model in the catalog, including disabled ones |
| POST | `/run` | Run the multi-agent workflow and return the full trace |
| GET | `/benchmark` | The latest saved benchmark results (404 if none) |
| GET | `/history/summary` | Totals and savings across delivered calls |
| GET | `/history/recent` | Latest calls, with no prompts or answers |

`POST /run` body (`RunRequest`):

| Field | Default | Limits |
|---|---|---|
| `task` | required | 1 to 4000 characters |
| `mode` | `mock` | `mock` or `live` |
| `risk` | `low` | `low`, `medium`, `high` |
| `category` | `reasoning` | extraction, summarization, reasoning, coding, tool_use |
| `contains_sensitive_data` | `false` | |
| `max_cost_usd` | 0.50 | above 0, at most 10 |
| `max_calls` | 20 | 1 to 50 |
| `max_steps` | 4 | 1 to 6 |
| `judge_model` | none | a catalog model id |

Error codes: `409` when no usable models exist for the mode (including missing API keys in live
mode), `422` when the requested judge cannot be used.

Interactive docs are served by FastAPI at `/docs` when the server runs.

## Configuration

Settings are read from environment variables or `backend/.env` (never commit this file).

| Variable | Meaning |
|---|---|
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | Provider keys; set only the ones you use |
| `JUDGE_MODEL` | Catalog model id to use as the dedicated judge. Empty means pick automatically |
| `CORS_ORIGINS` | Extra allowed browser origins, comma separated (the deployed dashboard) |
| `ENVIRONMENT` | `development`, `test` or `production` |
| `LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

Local origins `http://localhost:5173` and `http://127.0.0.1:5173` are always allowed.

## Data files

Written to `data/` at the repository root:

| File | Written by | Used for |
|---|---|---|
| `capability_profiles.json` | benchmark CLI | profiles of the simulated models (mock mode) |
| `benchmark_results.json` | benchmark CLI | served by `GET /benchmark` |
| `live_capability_profiles.json` | profiling CLI | profiles of real models (live mode) |
| `live_profile_report.json` | profiling CLI | profiling summary |
| `live_judge_eval.json` | judge CLI | judge comparison |
| `history.sqlite` | API and gateway calls | local request log and savings summary |

Simulated and live profiles are loaded into two separate registries on purpose.

## Commands

Run from the `backend/` folder.

```bash
pip install -e ".[dev]"                  # install
uvicorn app.main:app --reload            # start the API
pytest -q                                # run tests
ruff check .                             # lint

python -m app.benchmark.cli              # reproduce the simulated benchmark
python -m app.profiling.cli --models <ids> --dry-run     # estimate a live profiling run
python -m app.profiling.judge_cli --judges <ids>         # compare judges
python -m app.profiling.trace_cli --workers <ids> --judge <id> --dry-run
```

## Live profiling safety

Live profiling is built to be safe on free tiers (`profiling/`):

- calls are throttled per provider (requests and tokens per minute)
- spend and call counts are capped
- transient API errors are retried and never counted as a model failure
- every call is appended to a log, so an interrupted run resumes where it stopped
- a `--dry-run` estimates the run before spending anything

## Testing

The suite lives in `backend/tests/` (about 360 test functions) and runs fully offline with the
mock backend. Areas covered: Beta maths, capability registry, constraints, router, cascade
maths, policy, verification, executor, workflow, LLM client, simulated LLM, benchmark,
profiling, judge evaluation, API, configuration, PII detection, history, streaming and the
OpenAI-compatible gateway.

The API app is created through `create_app(services)`, so tests pass their own `Services` and
never touch real providers.

## How to extend

**Add a model.** Add an entry to `registry/models.json` with prices, context window and
capabilities. Set `enabled` to `true` only after verifying the price. Then profile it with the
profiling CLI.

**Add a deterministic check.** Create a class with a `name` and an async `run(ctx)` that returns
a `CheckResult`, or use `RuleCheck`. Pass it into `VerifierFactory.build` for the agent.

**Add an agent.** Add a `*_spec` function in `agents/` that returns a `CallSpec`, add its role
to `AgentRole`, and call it from the workflow.

**Change routing behaviour.** Adjust `RoutingPolicy` (floors, escalations, verification cost).
Floors should be tuned on validation data, not on the test split.

## OpenAI-compatible gateway

`app/gateway/` lets OpenAI clients use the router unchanged.

- `api/openai_schemas.py`: request, response and error models (unknown request fields are ignored;
  tool calls are reported as unsupported).
- `gateway/translate.py`: pure functions that turn an OpenAI request into a `CallSpec` and an accepted `CallTrace` into a completion. The client's `model` is ignored; routing hints come from `x-router-*` headers. `usage` describes the delivered answer, while the `router` block holds the total cost including rejected attempts.
- `gateway/routes.py`: `POST /v1/chat/completions` and `GET /v1/models`, bearer-key check,
  OpenAI-format errors under `/v1`, per-request budget and server-sent-event streaming. A
  refused call returns `422` on purpose, because OpenAI SDKs retry 5xx errors.
- `Services.plan_call` builds the executor and verifiers; `plan_run` reuses the same assembly.

Settings: `GATEWAY_MODE`, `GATEWAY_API_KEY`, `GATEWAY_MAX_COST_USD`, `GATEWAY_MAX_CALLS`.

The gateway also supports:

- `stream: true`: the full answer is verified before it is split into SSE chunks. The first
  chunk is a role-only chunk, the last includes the router block, and `stream_options`
  `include_usage` adds a usage chunk.
- `x-router-shadow: true`: run the routed answer beside the strongest-model incumbent, but
  return the incumbent answer. The response's `router.shadow` block reports the routed model,
  its verification result, both costs and `would_save_usd`.
- Personal-data detection: email, phone, card, SSN, Aadhaar and PAN formats force sensitive-data
  routing. The response reports only the kinds found, never the values.

Known limits: no tool calls; the judge sees only the last message of a conversation; the category
defaults to `reasoning` unless the client sends `x-router-category`.

## Known limits

- Capability profiles are per category, not per prompt difficulty.
- Profiles are read at start-up and are not updated from live traffic.
- The multi-agent workflow runs steps one after another (no parallel workers).
- No authentication or rate limiting on the API.
- Results and profiles are stored as JSON files, not in a database.
- Request history is stored in a local SQLite file (`data/history.sqlite`) and is not a database
  of record. It can be reset on an ephemeral host.

## Dashboard (frontend)

A single-page React app in `frontend/` that runs workflows against the API and shows how each
model was chosen.

| Area | Technology |
|---|---|
| UI | React 18, TypeScript (strict mode) |
| Build tool | Vite |
| Agent graph | React Flow (`@xyflow/react`) |
| Charts | Hand-written SVG (no chart library) |
| Styling | One CSS file with CSS variables; dark mode follows the operating system setting |

### Layout

```
frontend/src/
  main.tsx               entry point
  App.tsx                tabs (Overview, Savings, Live run, Models, Benchmark), health polling
  api.ts                 typed fetch wrapper: health, models, run, benchmark, history
  types.ts               TypeScript types that mirror backend/app/api/schemas.py
  format.ts              money, percent and time formatting helpers
  styles.css
  components/
    Overview.tsx         headline benchmark results and system explanation
    SavingsView.tsx      SQLite history, savings, model mix and recent calls
    ModelsView.tsx       catalog table, including disabled models
    RunForm.tsx          task, mode, judge, risk, category, budget, sensitive data
    Summary.tsx          outcome, cost, budget used, calls, escalations, latency tiles
    AgentGraph.tsx       planner, workers and synthesizer as a clickable graph
    TraceDetail.tsx      candidates table, escalations, attempts and checks for one call
    BenchmarkView.tsx    benchmark results from GET /benchmark
```

### How it works

- On load, the app asks `GET /health` every 4 seconds until the API answers. This covers free
  hosting that sleeps when idle.
- Running a workflow sends `POST /run` and stores the whole trace. Clicking an agent in the
  graph shows that call's routing decision, escalation reasons and verification checks.
- The Overview tab loads `GET /benchmark`; the Savings tab loads `/history/summary` and
  `/history/recent`; the Models tab loads `GET /models`.
- `types.ts` is copied by hand from the backend schemas, so change both together.

### Configuration and commands

The API address comes from `VITE_API_URL` at **build time** (default `http://localhost:8000`).
The browser calls the API directly, so the address must be reachable from the browser.

```bash
cd frontend
npm ci              # install exact versions from package-lock.json
npm run dev         # dev server at http://localhost:5173
npm run build       # type-check and build to dist/
```

### Docker

`frontend/Dockerfile` builds the site with Node, then serves the static files with nginx.
`docker-compose.yml` publishes it on port **5173**, because the backend's CORS list allows
`http://localhost:5173`. Serving it on another port needs `CORS_ORIGINS` set on the backend.